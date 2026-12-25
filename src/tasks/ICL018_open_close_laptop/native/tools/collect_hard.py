"""Collect ICL018 Hard episodes from their paired human layout and the Clean expert."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import math
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
import time

from collect_clean import BATCH, ROOT, last_options, laptop_pose, read_result, wait_for_memory
from export_clean import read, write_json

DELIVERY = ROOT / "hard_collection"
ATTEMPTS = DELIVERY / "attempts"
PYTHON = os.environ.get("ROBODOJO_PYTHON", sys.executable)


def known_motion():
    for receipt in sorted((ROOT/"clean").glob("session_*.json")):
        entry = read(receipt)
        source = ROOT/entry["episode"]
        report = read(source/"diagnostic.json")
        origin = report.get("planned_capture_source")
        plan = ROOT/origin["episode"] if origin else source
        lookup = BATCH/entry["session"]/"antislip_probes.json"
        commands = read(lookup) if lookup.is_file() else []
        match = next((c for c in commands if Path(c[c.index("--output")+1])==plan),None)
        report = read(plan/"diagnostic.json")
        candidate = report.get("contact_candidate")
        if match:
            options = match[match.index("--expert")+1:]
        elif candidate:
            roll,pitch,station = candidate["roll_pitch_deg_and_edge_station_m"]
            options = ["--arm",str(candidate["arm"]),"--contact-edge",candidate["edge"],
                       "--grasp-roll-pitch",str(roll),str(pitch),"--edge-station",str(station),
                       "--search-grasp-yaw","--open-step-deg","4","--close-wrist-policy","reverse_regrasp"]
            lift = report.get("lip_lift",{}).get("requested_m")
            if lift:
                options.extend(["--lip-lift-mm",str(round(lift*1000))])
        else:
            continue
        yield laptop_pose(read(plan/"layout.json")), options


def measured_hard_motion():
    for arguments in sorted(ATTEMPTS.glob("session_*/plan_[0-9][0-9]_[0-9][0-9].args.json")):
        plan = arguments.with_name(arguments.name.removesuffix(".args.json"))
        report = read_result(plan)
        if not report.get("physical_result", {}).get("passed") or report.get("planner_backend") != "curobo":
            continue
        options = [option for option in read(arguments) if option not in ("--no-video", "--expert")]
        yield laptop_pose(read(plan / "layout.json")), options


def profiles(session, library, round_index):
    name = f"session_{session:03d}"
    x,y,yaw = laptop_pose(read(ROOT/"layouts/hard"/f"{name}.json"))
    ranked = sorted(library,key=lambda m: math.hypot(m[0][0]-x,m[0][1]-y)
                    + .12*abs(math.remainder(m[0][2]-yaw,2*math.pi)))
    limit = (.047,.059,.077,.087)[min(round_index,3)]
    first_rank = round_index * 2 % len(ranked)
    base = ["--expert","--hard","--session",str(session),"--asset-variant","closed_lid_antislip",
            "--faster-motion","--staged-release","--seating-retry","--edge-calibrated","--adaptive-wrist"]
    done = set()
    for rank, (pose, options) in enumerate(ranked[first_rank:] + ranked[:first_rank]):
        dx,dy = pose[0]-x,pose[1]-y
        scale = min(1.,limit/max(math.hypot(dx,dy),1e-12))
        adjustment = math.degrees(math.remainder(pose[2]-yaw,2*math.pi))
        variants = ((dx*scale,dy*scale,max(-10., min(10.,adjustment))),)
        if rank == 0:
            variants += ((0.,-.025,0.),)
        for dx,dy,angle in variants:
            flags = last_options([*options,*base[1:],"--layout-offset",f"{dx:.6f}",f"{dy:.6f}",
                                  "--layout-yaw-deg",f"{angle:.6f}"])
            key = tuple(flags)
            if key not in done:
                done.add(key)
                yield ["--expert",*flags]
        if len(done)>=5:
            break


def invoke(gpu, log_path, arguments, timeout):
    with log_path.open("a") as log:
        suffix = os.environ.get("ICL018_HARD_RUNTIME_SUFFIX", "_hard")
        minimum_ram_gib = 35 if suffix != "_hard" else 24
        wait_for_memory(gpu, log, minimum_kib=minimum_ram_gib * 1024 * 1024)
        process = subprocess.run(["timeout", "-k", "20", str(timeout), "bash",
                                  "tools/run_probe.sh", *arguments],
                                 cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 env=os.environ | {"ICL018_RUNTIME_SLOT": f"runtime_gpu{gpu}{suffix}"})
        print(f"Simulator exit status {process.returncode}", file=log, flush=True)


def simulate(gpu, output, flags):
    error = output / "error.txt"
    transient_error = error.is_file() and any(
        message in error.read_text() for message in (
            "UnboundLocalError: cannot access local variable 'os'", "CUDA out of memory", "CUDA error",
        )
    )
    if output.exists() and (transient_error or not any(
            (output / name).is_file() for name in ("diagnostic.json", "error.txt"))):
        archived = output.with_name(f"interrupted_{output.name}_{time.time_ns()}")
        output.rename(archived)
    if not output.exists():
        write_json(output.with_suffix(".args.json"), flags)
        invoke(gpu, output.with_suffix(".log"), ["--gpu", str(gpu), "--output", str(output), *flags], 1200)
    return read_result(output)


def recover_openings(parent, session, round_index):
    candidates = []
    for path in parent.glob("plan_*/partial_diagnostic.json"):
        report = read(path)
        contact = report.get("contact_candidate")
        samples = report.get("hinge_samples", [])
        peak = -min((row["measured_deg"] for row in samples), default=0.)
        if not contact or peak < (60. if round_index >= 3 else 87.):
            continue
        meta = read(path.parent / "layout.json")["_icl018"]
        dx, dy = meta.get("translation_from_human_candidate_m", (0., 0.))
        yaw = meta.get("yaw_from_human_candidate_deg", 0.)
        roll, pitch, station = contact["roll_pitch_deg_and_edge_station_m"]
        base = ["--expert", "--hard", "--session", str(session), "--asset-variant", "closed_lid_antislip",
                "--faster-motion", "--staged-release", "--seating-retry", "--edge-calibrated", "--adaptive-wrist",
                "--contact-edge", contact["edge"], "--arm", str(contact["arm"]),
                "--edge-station", str(station), "--grasp-roll-pitch", str(roll), str(pitch),
                "--layout-offset", str(dx), str(dy), "--layout-yaw-deg", str(yaw), "--open-angle", "94"]
        if report.get("lip_lift", {}).get("requested_m") in (.005, .008):
            base.extend(["--lip-lift-mm", str(round(report["lip_lift"]["requested_m"] * 1000))])
        drift = max((row["base_drift_m"] for row in samples if row["measured_deg"] >= -peak), default=0.)
        rank = (peak >= 92., -drift if peak >= 92. else peak)
        candidates.append((rank, base))
    picked = set()
    for _, base in sorted(candidates, key=lambda item: item[0], reverse=True):
        key = tuple(base)
        if key in picked:
            continue
        picked.add(key)
        common = [*base, "--open-step-deg", "4", "--close-step-deg", "3"]
        if round_index < 3:
            yield [*common, "--close-step-deg", "4", "--close-wrist-policy", "reverse_regrasp",
                   "--seat-after-release"]
            yield [*common, "--recover-open-grasp", "--close-wrist-policy", "feedback"]
        else:
            robust = [*common, "--recover-open-grasp", "--lookahead-open-wrist",
                      "--retain-opening-grip", "--close-wrist-policy", "reverse_regrasp"]
            mode = (round_index - 3) % 3
            if mode == 0:
                yield [*robust, "--alternate-close-regrasp", "--press-on-close-stall", "--press-after-reverse",
                       "--side-entry-press", "--press-centering", "--close-centering-mm", "4"]
                yield [*robust, "--screen-regrasp-closure", "--regrasp-edge", "left",
                       "--press-after-reverse", "--press-other-arm", "--press-top-edge"]
            elif mode == 1:
                yield [*robust, "--open-centering-mm", "8", "--open-vertical-feedback", "--regrasp-at", "60"]
                yield [*robust, "--regrasp-at", "70", "--regrasp-edge", "right", "--alternate-close-regrasp"]
            else:
                yield [*common, "--press-from-peak", "--finish-open-with-press", "--press-top-edge",
                       "--press-centering", "--side-entry-press"]
                yield [*common, "--open-vertical-feedback", "--open-centering-mm", "4",
                       "--closing-grip-mm", "2", "--close-wrist-policy", "feedback", "--seat-after-release"]
        if len(picked) == 2:
            break

def run_plan_group(gpu, parent, round_index, candidates):
    trials = [(parent / f"plan_{round_index:02d}_{i:02d}", ["--no-video", *options])
              for i, options in enumerate(candidates)]
    remaining = [(output, flags) for output, flags in trials if not output.exists()]
    if len(remaining) > 1:
        manifest = parent / f"group_{round_index:02d}.json"
        for output, flags in remaining:
            write_json(output.with_suffix(".args.json"), flags)
        write_json(manifest, [["--gpu", str(gpu), "--output", str(output), *flags]
                              for output, flags in remaining])
        invoke(gpu, manifest.with_suffix(".log"), ["--probe-group", str(manifest)], 1800)
    elif remaining:
        output, flags = remaining[0]
        simulate(gpu, output, flags)
    return [output for output, _ in trials if read_result(output).get("physical_result", {}).get("passed")]


def verified_capture(result):
    return (result.get("replay_validated") and result.get("dataset_validation", {}).get("passed")
            and result.get("hard_visual_quality", {}).get("passed")
            and result.get("hard_motion_clearance", {}).get("passed"))


def collect(gpu, session, library, round_index):
    parent = ATTEMPTS/f"session_{session:03d}"
    parent.mkdir(parents=True,exist_ok=True)
    if (DELIVERY/"episodes"/parent.name).exists() or (parent/"visual_pending.json").exists():
        return
    with (parent/"collection.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        plans = [(p, read_result(p)) for p in parent.glob("plan_[0-9][0-9]_[0-9][0-9]") if p.is_dir()]
        passed = [p for p, report in plans if report.get("physical_result", {}).get("passed")]
        candidates = list(profiles(session, library, round_index))
        if not passed and round_index > 0:
            recovery = recover_openings(parent, session, round_index)
            options = [*recovery, *candidates]
            passed.extend(run_plan_group(gpu, parent, round_index, options))
        else:
            for i, args in enumerate(candidates):
                if passed and (round_index < 2 or len(passed) > 1):
                    break
                output = parent / f"plan_{round_index:02d}_{i:02d}"
                result = simulate(gpu, output, ["--no-video", *args])
                if result.get("physical_result", {}).get("passed"):
                    passed.append(output)
        for plan in sorted(set(passed)):
            captures = sorted(parent.glob(f"{plan.name}_capture_[0-9][0-9]"))
            usable = [output for output in captures if verified_capture(read_result(output))]
            retry_start = max((int(output.name.rsplit("_", 1)[1]) for output in captures), default=-1) + 1
            for retry in range(retry_start, retry_start + 2):
                if usable:
                    break
                output = parent / f"{plan.name}_capture_{retry:02d}"
                result = simulate(gpu, output, ["--planned-capture", "--skip-warmup-step",
                                  "--replay-source", str(plan), "--hard-clutter-retry", str(retry),
                                  "--session", str(session)])
                if verified_capture(result):
                    usable.append(output)
            for output in usable:
                previous = sorted(parent.glob(f"{output.name}_replay_*"))
                for replay in previous:
                    if read_result(replay).get("replay_validated"):
                        break
                else:
                    for index in range(len(previous), len(previous) + 2):
                        replay = parent / f"{output.name}_replay_{index}"
                        result = simulate(gpu, replay, ["--no-video", "--replay-source", str(output),
                                                       "--session", str(session)])
                        if result.get("replay_validated"):
                            break
                    else:
                        continue
                frames = read(ROOT / "layouts/hard" / f"{parent.name}.json")["_icl018"]["frames"]
                subprocess.run([PYTHON, "-B", "tools/compare_clean_frames.py", str(output),
                                "--human-frames", *map(str, (frames[0], frames[2], frames[-1]))],
                               cwd=ROOT, check=True)
                write_json(parent / "visual_pending.json", {"session": parent.name, "episode": str(output),
                                                            "replay": str(replay)})
                print(parent.name, "awaiting visual review", flush=True)
                return
        print(parent.name,"retry queued",round_index,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus",type=int,nargs="+",required=True)
    parser.add_argument("--sessions",type=int,nargs="+",choices=range(75),default=list(range(75)))
    parser.add_argument("--round",type=int,default=0)
    parser.add_argument("--once",action="store_true")
    args = parser.parse_args()
    if args.round < 0:
        parser.error("Round must be nonnegative")
    if not 1 <= len(set(args.gpus)) == len(args.gpus) <= 4:
        parser.error("Use one to four distinct GPUs")
    ATTEMPTS.mkdir(parents=True,exist_ok=True)
    (DELIVERY/"episodes").mkdir(exist_ok=True)
    from shared_runtime.hard_lighting import build_hard_lighting_schedule
    from build_hard_layouts import BATCH_SEED
    from hard_profile import CATALOG, EVAL, TRAIN
    from register_clean import digest
    pairing = read(ROOT/"reference/hard/lighting_pairing.json")
    plan = {"lighting":build_hard_lighting_schedule(BATCH_SEED),"human_slot_pairing":pairing["slots"],
            "native_tabletop_height_m":.765,"table_mode":"solid_native_material",
            "clutter_count":10,"train_ids":TRAIN,"eval_ids":EVAL,"catalog_sha256":digest(CATALOG)}
    plan_path = DELIVERY/"batch_plan.json"
    if plan_path.is_file():
        if read(plan_path) != {**plan,"train_ids":list(TRAIN),"eval_ids":list(EVAL)}:
            raise ValueError("Hard batch settings differ from the frozen plan")
    else:
        write_json(plan_path,plan)
    library = list(known_motion())
    if not library:
        raise ValueError("No verified Clean motion profiles are available")
    index = args.round

    def worker(gpu,queue):
        while True:
            try:
                session = queue.get_nowait()
            except Empty:
                return
            try:
                collect(gpu, session, known, index)
            except (OSError, ValueError, subprocess.CalledProcessError) as error:
                print(f"session_{session:03d} GPU {gpu}: {error}",flush=True)

    while True:
        known = [*library, *measured_hard_motion()]
        queue = Queue()
        for session in dict.fromkeys(args.sessions):
            queue.put(session)
        with ThreadPoolExecutor(len(args.gpus)) as workers:
            for future in [workers.submit(worker,gpu,queue) for gpu in args.gpus]:
                future.result()
        if args.once or all((DELIVERY/"episodes"/f"session_{i:03d}").is_dir() for i in args.sessions):
            break
        index += 1
        available = sum((DELIVERY / "episodes" / f"session_{i:03d}").is_dir() for i in args.sessions)
        pending = sum((ATTEMPTS / f"session_{i:03d}" / "visual_pending.json").is_file()
                      and not (DELIVERY / "episodes" / f"session_{i:03d}").is_dir() for i in args.sessions)
        print(f"{available}/{len(args.sessions)} accepted, {pending} awaiting review", flush=True)
        time.sleep(30)


if __name__ == "__main__":
    main()
