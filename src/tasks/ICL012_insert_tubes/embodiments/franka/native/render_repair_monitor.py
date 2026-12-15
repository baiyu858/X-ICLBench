"""Report only new repair deliveries, live frame progress and measured timings."""
import json
import statistics
import time
from pathlib import Path

from guard import atomic, resources

TASK = Path(__file__).resolve().parent.parent
REPORTS = TASK / "reports/render_repair"


def identity(record):
    try:
        fields = (Path("/proc") / str(record["pid"]) / "stat").read_text().split()
        return fields[2] not in ("Z", "X") and fields[21] == str(record["start_ticks"])
    except (KeyError, OSError, IndexError):
        return False


def check():
    now = time.time()
    progress = json.loads((REPORTS / "progress.json").read_text())
    heartbeat = json.loads((TASK / "runtime/heartbeat.json").read_text())
    worker = json.loads((TASK / "runtime/worker.json").read_text())
    controller = json.loads((TASK / "runtime/render_repair_controller.json").read_text())
    receipts = [json.loads(path.read_text()) for path in (REPORTS / "nas_uploads").glob("*.json")]
    receipts = [row for row in receipts if row["status"] == "verified"]
    recent = [row for row in receipts if now - row["verified_unix"] <= 7200]
    timings = [json.loads(path.read_text()) for path in (REPORTS / "timing").glob("*.json")]
    timings = [row for row in timings if now - row["completed_unix"] <= 7200]
    durations = [row["total_s"] for row in timings if row.get("total_s") is not None]
    rendering = progress["phase"] == "rendering" and progress.get("case") == heartbeat.get("source_episode")
    alerts = []
    if not identity(worker) or worker.get("poisoned"):
        alerts.append("resident_not_healthy")
    if progress["phase"] not in ("complete", "selected_cases_complete", "stopped_at_episode_boundary") and not identity(controller):
        alerts.append("controller_not_running")
    if progress["phase"] == "paused_on_error":
        alerts.append("pipeline_error_requires_diagnosis")
    if rendering and now - heartbeat["time"] > 90:
        alerts.append("render_progress_stale")
    res = resources()
    if res["system"]["free_bytes"] < 4 * 2**30 or res["data"]["free_bytes"] < 5 * 2**30 or res["fs"]["free_inodes"] < 5000:
        alerts.append("resource_floor")
    upload_log = TASK / "logs" / ("repair_upload_" + (progress.get("case") or "").replace("episode_", "episode").replace("/", "_") + ".log")
    state = dict(checked_unix=now, phase=progress["phase"], case=progress.get("case"),
        verified_count=len(receipts), cleaned_count=sum(row.get("local_cleanup", {}).get("completed", False) for row in receipts),
        frame=heartbeat.get("frame") if rendering else None, total_frames=heartbeat.get("total_frames") if rendering else None,
        heartbeat_age_s=round(now - heartbeat["time"], 2), stage_age_s=round(now - progress["updated_at"], 2),
        worker_alive=identity(worker), controller_alive=identity(controller), alerts=alerts,
        recent_2h_verified_count=len(recent), recent_2h_measured_cycle_count=len(durations),
        recent_2h_mean_success_cycle_s=statistics.mean(durations) if durations else None,
        recent_2h_mean_upload_verify_s=statistics.mean([row["elapsed_s"] for row in recent]) if recent else None,
        data_free_gib=round(res["data"]["free_bytes"] / 2**30, 3), system_free_gib=round(res["system"]["free_bytes"] / 2**30, 3),
        fs_free_inodes=res["fs"]["free_inodes"], upload_log_bytes=upload_log.stat().st_size if upload_log.exists() else None)
    atomic(REPORTS / "supervision.json", state)
    with (REPORTS / "supervision.jsonl").open("a") as stream:
        stream.write(json.dumps(state) + "\n")
    print(json.dumps(state), flush=True)
    return state


if __name__ == "__main__":
    check()
