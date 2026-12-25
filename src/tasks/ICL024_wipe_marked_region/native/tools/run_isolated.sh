#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
gpu="$1"
shift
[[ "$gpu" =~ ^[0-7]$ ]]
slot="${ICL024_WORKER_SLOT:-0}"
[[ "$slot" =~ ^[0-9]+$ ]]
cache="$task_root/cache/gpu${gpu}_slot${slot}"
mkdir -p "$cache/tmp"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0
export OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=Y
export ROBODOJO_ASSET_ROOT=/nas/ouziyi/RoboDojo/.cache/robodojo_assets_repo/Assets
export ROBODOJO_KIT_PORTABLE_ROOT="$cache/kit"
export ROBODOJO_SIM_THREADS=4
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=2
export TMPDIR="$cache/tmp" IMAGEIO_FFMPEG_EXE=/usr/bin/ffmpeg
for key in XDG_CACHE_HOME XDG_CONFIG_HOME XDG_STATE_HOME XDG_DATA_HOME CUDA_CACHE_PATH \
    TRITON_CACHE_DIR TORCH_EXTENSIONS_DIR TORCH_HOME NUMBA_CACHE_DIR MPLCONFIGDIR OPTIX_CACHE_PATH \
    OMNI_KIT_CACHE_PATH OMNI_KIT_DATA_PATH ISAACSIM_CACHE_DIR CARB_APP_CACHE_PATH WARP_CACHE_PATH; do
    value="$cache/${key,,}"
    mkdir -p "$value"
    export "$key=$value"
done
code=/data0/ouziyi/workspace/RoboDojo
shared=/data0/ouziyi/workspace/Ego2SimSkill/baselines/WLA/robodojo
export PYTHONPATH="$shared:$code:$task_root/tools:$task_root/cache/python"
wait_for_capacity() {
    local min_gpu_mib="${ICL024_MIN_GPU_MIB:-12288}"
    local min_host_kib="${ICL024_MIN_HOST_KIB:-12582912}"
    local max_user_kib="${ICL024_MAX_USER_RSS_KIB:-96468992}"
    local gate="$task_root/cache/hard-worker-admission"
    local gate_fd user_rss=0 last_start=0 now
    while :; do
        if [[ "${ICL024_PROFILE:-clean}" == hard || "${ICL024_SHARED_ADMISSION:-0}" == 1 ]]; then
            exec {gate_fd}>"$gate.lock"
            flock "$gate_fd"
            if ! user_rss="$(ps -u "$UID" -o rss= | awk '{rss+=$1} END {printf "%.0f",rss}')" ||
               [[ ! "$user_rss" =~ ^[0-9]+$ ]] || (( user_rss > max_user_kib )); then
                printf 'Waiting for owner RAM headroom on GPU %s (owner RSS %s KiB)\n' "$gpu" "${user_rss:-unknown}" >&2
                exec {gate_fd}>&-
                sleep 45 || true
                continue
            fi
            now="$EPOCHSECONDS"
            if [[ -f "$gate.time" ]]; then read -r last_start <"$gate.time"; fi
        fi
        if ! gpu_free="$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)"; then
            printf 'GPU %s resource query interrupted; retrying in 15 s\n' "$gpu" >&2
            if [[ -n "${gate_fd:-}" ]]; then exec {gate_fd}>&-; fi
            sleep 15 || true
            continue
        fi
        gpu_free="${gpu_free//[[:space:]]/}"
        mem_available="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
        disk_free="$(df -Pk "$task_root" | awk 'NR==2 {print $4}')"
        if [[ "$gpu_free" =~ ^[0-9]+$ && "$mem_available" =~ ^[0-9]+$ && "$disk_free" =~ ^[0-9]+$ ]] &&
           (( gpu_free >= min_gpu_mib && mem_available >= min_host_kib && disk_free >= 4194304 &&
              user_rss <= max_user_kib && ${now:-30} - last_start >= 30 )); then
            if [[ -n "${gate_fd:-}" ]]; then
                printf '%s\n' "$now" >"$gate.time"
                exec {gate_fd}>&-
            fi
            break
        fi
        if [[ -n "${gate_fd:-}" ]]; then exec {gate_fd}>&-; fi
        printf 'Waiting for worker capacity on GPU %s (free GPU %s MiB, available host %s KiB, owner RSS %s KiB, free disk %s KiB)\n' \
            "$gpu" "$gpu_free" "$mem_available" "$user_rss" "$disk_free" >&2
        sleep 15 || true
    done
}
if [[ "${1:-}" == tools/run_episode.py ]]; then wait_for_capacity; fi
sandbox=(bwrap --die-with-parent --ro-bind / / --bind "$task_root" "$task_root"
    --bind "$TMPDIR" /tmp --bind "$TMPDIR" /var/tmp --dev-bind /dev /dev --proc /proc --chdir "$task_root"
    /data0/ouziyi/miniconda3/envs/RoboDojo/bin/python -B -u)
if [[ "${1:-}" != tools/run_episode.py ]]; then
    exec "${sandbox[@]}" "$@"
fi
shift
job_args=("$@")
source_snapshot="$(mktemp -d "$cache/tmp/executed-source.XXXXXXXX")"
cp -- "$task_root"/tools/*.py "$source_snapshot/"
python_at=${#sandbox[@]}
python_at=$((python_at - 3))
sdk_sandbox=("${sandbox[@]:0:python_at}" --ro-bind "$source_snapshot" "$task_root/tools" "${sandbox[@]:python_at}")
run_simulator() {
    # A wedged GPU physics step can hold an entire queue slot indefinitely.
    # Leave the attempt directory intact for inspection and queue recovery.
    timeout --signal=TERM --kill-after=20s "${ICL024_SIM_TIMEOUT:-25m}" \
        "${sdk_sandbox[@]}" tools/run_episode.py "$@"
}
rc=0
run_simulator "${job_args[@]}" || rc=$?
for delay in 25 45 60; do
    if (( rc == 0 )); then
        [[ "${ICL024_PROFILE:-clean}" == hard ]] || break
    elif (( rc != 143 && rc != 137 && rc != 134 )); then
        break
    fi
    restart="$cache/tmp/restart_${$}_${delay}.json"
    if ! "${sandbox[@]}" tools/prepare_interrupted.py "$restart" "${job_args[@]}"; then break; fi
    printf 'Simulator exit %s; retrying incomplete jobs after %s s\n' "$rc" "$delay" >&2
    sleep "$delay" || true
    wait_for_capacity
    rc=0
    run_simulator --batch "$restart" || rc=$?
done
"${sandbox[@]}" tools/finalize_captures.py "${job_args[@]}" || {
    if (( rc == 0 )); then rc=1; fi
}
exit "$rc"
