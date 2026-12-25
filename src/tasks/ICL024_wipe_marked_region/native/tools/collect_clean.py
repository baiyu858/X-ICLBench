"""Prepare, resume and register the 75 source-linked clean episodes."""
import argparse
from collections import Counter, deque
import fcntl
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import json
from math import atan2, degrees
import os
from pathlib import Path
import re
import subprocess
import time

from register_clean import register
from collection_config import CLEAN, LAYOUTS, PROFILE, REPORTS, ROOT, motion_reference

RUN = ROOT/"tools/run_isolated.sh"
DEFAULT_ROUNDS = 10


def read(path):
    return json.loads(path.read_text())


def atomic_json(path, value):
    staged = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    staged.write_text(json.dumps(value, indent=2)+"\n")
    staged.replace(path)


def accepted():
    results = {}
    for marker in sorted(CLEAN.glob("session_*/acceptance.json")):
        report = read(marker)
        if report["passed"] is True:
            results[int(marker.parent.name.rsplit("_",1)[1])] = report
    if len({row["source_id"] for row in results.values()}) != len(results):
        raise RuntimeError("Duplicate source in clean acceptance records")
    return results


def progress():
    with (REPORTS/"status.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        done = accepted()
        atomic_json(REPORTS/"status.json",dict(
            status="complete" if len(done)==75 else "collecting",
            accepted=len(done), target=75, pending=[i for i in range(75) if i not in done]))


def simulator(gpu,slot, jobs, phase, run_id):
    prefix = REPORTS/f"{run_id}_gpu{gpu}_slot{slot}_{phase}"
    inputs = prefix.with_suffix(".json")
    atomic_json(inputs, jobs)
    environment = dict(os.environ, ICL024_WORKER_SLOT=str(slot))
    with prefix.with_suffix(".log").open("w") as output:
        result = subprocess.run(["bash",str(RUN),str(gpu),"tools/run_episode.py","--batch",str(inputs)],
                                cwd=ROOT,env=environment,stdout=output,stderr=subprocess.STDOUT)
        output.write(f"\nSimulator process exit code: {result.returncode}\n")
    return result.returncode


def paths(session):
    output = REPORTS/f"session_{session:03d}"
    output.mkdir(exist_ok=True)
    return output


def result(directory):
    f = directory/"result.json"
    try:
        return read(f) if f.is_file() else {}
    except (OSError,ValueError):
        return {}


def retry_options(session, attempts):
    if not attempts:
        return ()
    last = attempts[-1]
    phase = str(last.get("error","")).split(":",1)[0].lower()
    source_sha = hashlib.sha256((ROOT/"tools/run_episode.py").read_bytes()).hexdigest()
    setup = last.get("requested_layout",{})
    compared = ("arm","scale","offset","cloth_offset","cloth_yaw_offset_deg","grasp_style")
    defaults = {"cloth_yaw_offset_deg":0.,"grasp_style":"auto"}
    setup_key = tuple(setup.get(k,defaults.get(k)) for k in compared)
    same_setup = sum(tuple(a.get("requested_layout",{}).get(k,defaults.get(k)) for k in compared)
                     == setup_key for a in attempts)
    retry_clutter = PROFILE == "hard" and last.get("cloth_clutter_failure") and same_setup < 3
    if retry_clutter or (("tracking" in phase or phase == "return" or
         PROFILE == "hard" and "uncovered marks" in phase and sum(last.get("remaining_mark_cells",[])) <= 8)
            and same_setup == 1
            and last.get("task_source_sha256",{}).get("run_episode.py") != source_sha):
        option = ["--layout-scale",str(setup["scale"]),
                  "--offset",*(str(v) for v in setup["offset"]),
                  "--cloth-offset",*(str(v) for v in setup["cloth_offset"]),
                  "--cloth-yaw-offset-deg",str(setup.get("cloth_yaw_offset_deg",0.)),
                  "--grasp-style",setup.get("grasp_style","auto")]
        if setup["arm"] is not None:
            option.extend(("--arm",str(setup["arm"])))
        return tuple(option)
    if "force" in phase or "contact" in phase:
        if len(attempts)==1:
            return ("--preload",".00016",)
    from layout_routes import ANCHOR, BASES, ranked_routes
    human = read(LAYOUTS/f"session_{session:03d}.json")
    if len(attempts)>=4 and last.get("cloth_stability"):
        from layout_routes import flexible_retry_route
        selected = flexible_retry_route(human,attempts)
        if selected is not None:
            arm,scale,translation,correction,_ = selected
            style = "oblique" if "grasp_approach" in phase or len(attempts)%4==3 else "auto"
            return ("--arm",str(arm),"--layout-scale",str(scale),
                    "--offset",*(str(round(float(v),5)) for v in translation),
                    "--cloth-offset",*(str(round(float(v),5)) for v in correction),
                    "--grasp-style",style)
    routes = ranked_routes(human,broader=len(attempts)>=4)
    tried = set()
    for attempt in attempts:
        setup = attempt.get("requested_layout",{})
        if setup:
            tried.add((setup.get("arm"),setup.get("scale",1.),*setup.get("offset",[0.,0.]),
                       *setup.get("cloth_offset",[0.,0.]),setup.get("cloth_yaw_offset_deg",0.),
                       setup.get("grasp_style","auto")))
    for arm,scale,translation,correction,_ in routes:
        off = [round(float(v),5) for v in translation]
        cloth = [round(float(v),5) for v in correction]
        yaws = [0.]
        if len(attempts)>=6 and "grasp_approach" in phase:
            center = [x*scale+t+c+a for x,t,c,a in zip(human["cloth_center_m"],off,cloth,ANCHOR)]
            dx,dy = BASES[arm]-center
            heading = degrees(atan2(dy,dx))
            delta = (heading-degrees(human["cloth_yaw_rad"])+90.)%180.-90.
            yaws.insert(0,round(max(-35.,min(35.,delta)),2))
        styles = ("oblique","auto") if len(attempts)>=4 and phase.startswith("wipe_") else ("auto",)
        for yaw in yaws:
            for style in styles:
                key = (arm,scale,*off,*cloth,yaw,style)
                if key in tried or (scale==1. and off==[0.,0.] and cloth==[0.,0.]
                                    and yaw==0. and style=="auto" and arm==last.get("grasp_arm")):
                    continue
                return ("--arm",str(arm),"--layout-scale",str(scale),"--offset",*(str(v) for v in off),
                        "--cloth-offset",*(str(v) for v in cloth),"--cloth-yaw-offset-deg",str(yaw),
                        "--grasp-style",style)
    raise ValueError(f"No remaining layout route for session {session:03d}")


def worker(worker_info,sessions):
    gpu,slot = worker_info
    run_id = time.time_ns()
    plan_jobs, planned = [], {}
    for session in sessions:
        output = paths(session)
        capture_results = [status for path in output.glob("capture_*") if (status:=result(path))]
        physical_replay_failures = Counter(
            status["replay_attempt_from"] for status in capture_results
            if PROFILE == "hard" and "replay_attempt_from" in status and status.get("error","").startswith((
                "Excessive cloth/table force:", "Cloth collided with the parked arm",
                "Marks remain after wipe:", "Expected one gripper")))
        previous_plans = sorted(output.glob("plan_*"))
        for previous in previous_plans:
            if result(previous).get("passed") and physical_replay_failures[str(previous)] < 2:
                planned[session]=previous
                break
        if session in planned:
            continue
        attempts = [status for path in previous_plans if (status:=result(path))]
        failed_replays = sum(not status.get("physics_pass") for status in capture_results)
        if PROFILE == "clean" and not attempts and failed_replays < 2:
            planned[session] = motion_reference(session)
            continue
        index = len(attempts)
        option = retry_options(session,attempts)
        target = output/f"plan_{index:02d}_{run_id}"
        planned[session]=target
        plan_jobs.append(["--gpu",str(gpu),"--session",str(session),"--output",str(target),
                          "--no-video",*option])
    if plan_jobs and PROFILE == "clean":
        simulator(gpu,slot,plan_jobs,"plan",run_id)
    jobs, recordings = [], {}
    for session,plan in planned.items():
        if PROFILE == "hard" or result(plan).get("passed"):
            candidate = paths(session)/f"capture_{run_id}"
            recordings[session]=candidate
            jobs.append(["--gpu",str(gpu),"--session",str(session),"--output",str(candidate),
                         "--replay",str(plan)])
    if jobs:
        if PROFILE == "hard" and plan_jobs:
            simulator(gpu,slot,plan_jobs+jobs,"plan_and_capture",run_id)
        else:
            simulator(gpu,slot,jobs,"capture",run_id)
    outcome = {}
    for session in sessions:
        candidate = recordings.get(session)
        marker = CLEAN/f"session_{session:03d}"/"acceptance.json"
        if marker.is_file():
            outcome[session] = "accepted"
        elif candidate is None or not result(planned[session]).get("passed"):
            outcome[session] = result(planned[session]).get("error","Physics run produced no result")
        elif not result(candidate).get("passed"):
            outcome[session] = result(candidate).get("error","Capture produced no result")
        else:
            try:
                register(planned[session],candidate)
                outcome[session] = "accepted"
            except (OSError,ValueError,RuntimeError) as error:
                outcome[session] = "accepted" if marker.is_file() else str(error)
    atomic_json(REPORTS/f"{run_id}_gpu{gpu}_slot{slot}_outcome.json", outcome)
    return outcome


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",nargs="+",required=True,help="Physical GPU and isolated slot as GPU:SLOT")
    p.add_argument("--chunk",type=int,default=3)
    p.add_argument("--rounds",type=int,default=DEFAULT_ROUNDS)
    p.add_argument("--sessions",type=int,nargs="*",default=list(range(75)))
    args = p.parse_args()
    if any(not re.fullmatch(r"[0-7]:\d+",arg) for arg in args.workers):
        p.error("Workers must be GPU:SLOT")
    workers = [tuple(map(int,arg.split(":"))) for arg in args.workers]
    if len(set(workers)) != len(workers) or len({g for g,_ in workers}) > 4:
        p.error("Use distinct slots and at most four physical GPUs")
    if args.chunk < 1 or args.rounds < 1 or any(i not in range(75) for i in args.sessions):
        p.error("Invalid chunk, round or session")
    REPORTS.mkdir(parents=True,exist_ok=True)
    progress()
    pending = sorted(set(args.sessions)-set(accepted()))
    if PROFILE == "hard":
        pending.sort(key=lambda session: not any(
            result(plan).get("passed") for plan in (REPORTS/f"session_{session:03d}").glob("plan_*")))
    queue = deque(pending)
    attempts = dict.fromkeys(queue,0)
    with ThreadPoolExecutor(max_workers=len(workers)) as pool:
        idle = deque(workers)
        active = {}
        while queue or active:
            while idle and queue:
                done = accepted()
                sessions = []
                while queue and len(sessions) < args.chunk:
                    session = queue.popleft()
                    if session not in done:
                        sessions.append(session)
                if sessions:
                    slot = idle.popleft()
                    active[pool.submit(worker,slot,sessions)] = (slot,sessions)
            if not active:
                break
            completed, _ = wait(active,return_when=FIRST_COMPLETED)
            for future in completed:
                slot,sessions = active.pop(future)
                idle.append(slot)
                print(json.dumps(future.result()),flush=True)
                done = accepted()
                for session in sessions:
                    attempts[session] += 1
                    if session not in done and attempts[session] < args.rounds:
                        queue.append(session)
            progress()
    print(json.dumps(read(REPORTS/"status.json")),flush=True)


if __name__ == "__main__":
    main()
