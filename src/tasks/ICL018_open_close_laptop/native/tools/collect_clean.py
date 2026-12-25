"""Resume ICL018 Clean collection using the saved human layouts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "reports" / "clean_closed_batch"
WORKER_SUFFIX = {"extra": "_extra", "capture": "_capture"}.get(os.environ.get("ICL018_WORKER_SLOT"), "")


def read_result(directory):
    path = directory / "diagnostic.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def wait_for_memory(gpu, log, minimum_kib=24 * 1024 * 1024, minimum_vram_mib=12 * 1024):
    while True:
        with open("/proc/meminfo") as info:
            available = next(int(line.split()[1]) for line in info if line.startswith("MemAvailable:"))
        measured = subprocess.run(
            ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=False,
        )
        free_vram = int(measured.stdout.strip()) if measured.stdout.strip().isdigit() else 0
        if available >= minimum_kib and free_vram >= minimum_vram_mib:
            return
        print(f"Waiting for simulator memory (RAM {available // 1024} MiB, "
              f"GPU {gpu} {free_vram} MiB available)", file=log, flush=True)
        time.sleep(20)


def run_simulator(gpu, log_path, arguments):
    environment = os.environ | {"ICL018_RUNTIME_SLOT": f"runtime_gpu{gpu}{WORKER_SUFFIX}"}
    with log_path.open("a") as log:
        wait_for_memory(gpu, log)
        result = subprocess.run(
            ["timeout", "-k", "20", "900", "bash", str(ROOT / "tools/run_probe.sh"), *arguments],
            cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT, check=False,
        )
        log.write(f"\nSimulator exit status {result.returncode}\n")


def probe_arguments(gpu, output, arguments):
    return ["--gpu", str(gpu), "--output", str(output), *arguments]


def last_options(arguments):
    """Drop repeated options inherited from a prior full command."""
    options = {}
    for token in arguments:
        if token.startswith("--"):
            name = token
            options[name] = []
        else:
            options[name].append(token)
    return [token for name, values in options.items() for token in (name, *values)]


def run_probe(gpu, output, arguments):
    # Keep output from interrupted Kit processes for diagnosis while giving
    # the same planned candidate one fresh startup.
    interrupted = output.with_name(output.name + "_interrupted")
    if output.is_dir() and not interrupted.exists() and not (output / "diagnostic.json").is_file():
        errors = output / "error.txt"
        unusable_process = errors.is_file() and any(
            message in errors.read_text() for message in ("CUDA error", "CUDA out of memory")
        )
        if unusable_process or (not errors.is_file() and not (output / "partial_diagnostic.json").is_file()):
            output.rename(interrupted)
    if not output.exists():
        run_simulator(gpu, output.with_suffix(".log"), probe_arguments(gpu, output, arguments))
    return read_result(output)


def save_probe_manifest(path, commands):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(commands, indent=2) + "\n")
    temporary.replace(path)


def preflight_group(gpu, directory, prefix, trials):
    commands = []
    remaining = []
    for output, arguments in trials:
        probe = output.with_name(output.name + "_probe")
        command = probe_arguments(gpu, probe, ["--no-video", *arguments])
        commands.append(command)
        if not output.exists() and not probe.exists():
            remaining.append(command)
    if prefix.startswith("antislip") and commands:
        manifest = directory / "antislip_probes.json"
        with manifest.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            saved = json.loads(manifest.read_text()) if manifest.exists() else []
            existing = {row[row.index("--output") + 1]: row for row in saved}
            for row in remaining:
                existing[row[row.index("--output") + 1]] = row
            for row in commands:
                existing.setdefault(row[row.index("--output") + 1], row)
            updated = list(existing.values())
            if updated != saved:
                save_probe_manifest(manifest, updated)
    if len(remaining) < 2:
        return
    manifest = directory / f"{prefix}_group.json"
    save_probe_manifest(manifest, remaining)
    run_simulator(gpu, directory / f"{prefix}_probes.log", ["--probe-group", str(manifest)])


def previously_open_profiles(directory, closing_options):
    candidates = []
    for report_path in directory.glob("*/partial_diagnostic.json"):
        try:
            report = json.loads(report_path.read_text())
        except json.JSONDecodeError:
            continue
        samples = report.get("hinge_samples", [])
        if min((row["measured_deg"] for row in samples), default=0.) > -92.:
            continue
        candidate = report["contact_candidate"]
        layout = json.loads((report_path.parent / "layout.json").read_text())["_icl018"]
        dx, dy = layout.get("translation_from_human_candidate_m", [0., 0.])
        angle = round(-min(row["target_deg"] for row in samples))
        if angle not in (94, 96, 100):
            angle = 94
        roll, pitch, station = candidate["roll_pitch_deg_and_edge_station_m"]
        path = candidate["edge"], dx, dy, candidate["arm"], station, angle, (roll, pitch)
        closing = [*samples, *report.get("reverse_close_samples", [])]
        opening_end = min(range(len(closing)), key=lambda index: closing[index]["measured_deg"])
        drift = max(row["base_drift_m"] for row in closing[:opening_end + 1])
        candidates.append((drift, abs(closing[-1]["measured_deg"]), path))

    ranked = list(dict.fromkeys(path for _, _, path in sorted(candidates)))
    ranked.extend([("left", 0., -.025, 0, .109, 94, ()), ("left", -.020, -.040, 0, .109, 94, ())])
    return [
        (edge, dx, dy, ["--arm", str(arm), "--edge-station", str(station),
                        "--open-angle", str(angle), "--close-step-deg", step,
                        "--close-wrist-policy", wrist, "--closing-grip-mm", grip,
                        *(["--grasp-roll-pitch", *map(str, grasp)] if grasp else [])])
        for edge, dx, dy, arm, station, angle, grasp in list(dict.fromkeys(ranked))[:2]
        for step, wrist, grip in closing_options
    ]


def front_approach_profiles(directory):
    candidates = []
    for report_path in directory.glob("yaw_search_*_probe/partial_diagnostic.json"):
        report = json.loads(report_path.read_text())
        candidate = report.get("contact_candidate")
        if not candidate or candidate["edge"] != "front":
            continue
        peak = min((row["measured_deg"] for row in report.get("hinge_samples", [])), default=0.)
        if peak > -65.:
            continue
        layout = json.loads((report_path.parent / "layout.json").read_text())["_icl018"]
        dx, dy = layout.get("translation_from_human_candidate_m", [0., 0.])
        candidates.append((peak, dx, dy, candidate))
    if not candidates:
        return []
    _, dx, dy, candidate = min(candidates, key=lambda case: case[0])
    roll, pitch, station = candidate["roll_pitch_deg_and_edge_station_m"]
    common = [
        "--arm", str(candidate["arm"]), "--edge-station", str(station),
        "--grasp-roll-pitch", str(roll), str(pitch), "--search-grasp-yaw",
        "--open-step-deg", "4", "--open-angle", "94",
    ]
    return [
        ("front", x, y, [*common, "--close-step-deg", step,
                         "--close-wrist-policy", wrist, "--closing-grip-mm", grip])
        for x, y in ((dx, dy), (dx + .015, dy))
        for step, wrist, grip in (("4", "feedback", "2"), ("6", "reverse_regrasp", ".5"))
    ]


def laptop_pose(layout):
    laptop, = layout["Articulation"]["laptop"]
    x, y, _ = laptop["default_pos"]
    w, _, _, z = laptop["default_ori"]
    return x, y, 2 * math.atan2(z, w)


def neighboring_profiles(layout):
    x, y, yaw = laptop_pose(layout)
    candidates = []
    for diagnostic in BATCH.glob("session_*/antislip*_probe/diagnostic.json"):
        result = read_result(diagnostic.parent)
        if not result.get("physical_result", {}).get("passed"):
            continue
        measured_layout = json.loads((diagnostic.parent / "layout.json").read_text())
        metadata = measured_layout["_icl018"]
        original = json.loads((ROOT / "layouts/clean" / (metadata["session"] + ".json")).read_text())
        ref_x, ref_y, ref_yaw = laptop_pose(original)
        angle = abs(math.remainder(yaw - ref_yaw, 2 * math.pi))
        distance = math.hypot(x - ref_x, y - ref_y) + .15 * angle
        candidate = result["contact_candidate"]
        dx, dy = metadata.get("translation_from_human_candidate_m", [0., 0.])
        roll, pitch, station = candidate["roll_pitch_deg_and_edge_station_m"]
        wrist = "reverse_regrasp" if result.get("reverse_close_samples") else "nearest"
        profile = candidate["edge"], dx, dy, candidate["arm"], roll, pitch, station, wrist
        candidates.append((distance, profile))
    profiles = []
    for edge, dx, dy, arm, roll, pitch, station, wrist in dict.fromkeys(p for _, p in sorted(candidates)):
        options = ["--arm", str(arm), "--edge-station", str(station),
                   "--grasp-roll-pitch", str(roll), str(pitch), "--open-angle", "94",
                   "--close-wrist-policy", wrist, "--staged-release"]
        if edge == "front":
            options.extend(["--search-grasp-yaw", "--open-step-deg", "4"])
        profiles.append((edge, dx, dy, options))
        if len(profiles) == 3:
            break
    near_arm = 0 if x < 0 else 1
    profiles.append(("front", 0., -.035, [
        "--arm", str(near_arm), "--edge-station", ".067", "--search-grasp-yaw",
        "--open-step-deg", "4", "--open-angle", "94", "--close-wrist-policy", "feedback",
        "--staged-release",
    ]))
    return profiles


def reach_profiles(layout):
    x, _, yaw = laptop_pose(layout)
    near_arm = 0 if x < 0 else 1
    opposite_arm = 1 - near_arm
    inward = .018 if x < 0 else -.018
    front_yaw = 4. if yaw < 0 else -4.
    return [
        (edge, dx, dy, ["--arm", str(arm), "--edge-station", station,
                        "--search-grasp-yaw", "--open-step-deg", "4", "--open-angle", "94",
                        "--grasp-backoff-mm", depth, "--staged-release",
                        "--close-wrist-policy", "reverse_regrasp", "--layout-yaw-deg", str(angle)])
        for edge, arm, station, dx, dy, depth, angle in (
            ("front", near_arm, ".035", inward, -.052, "10", front_yaw),
            ("front", near_arm, ".105", inward, -.052, "14", front_yaw),
            ("front", opposite_arm, ".067", inward, -.052, "10", 0.),
            ("left", 0, ".109", inward, -.052, "14", front_yaw),
            ("right", 1, ".109", inward, -.052, "14", -front_yaw),
            ("front", near_arm, ".067", 0., -.058, "14", -front_yaw),
        )
    ]


def retune_profiles(directory, layout):
    prior = []
    for report_path in sorted(directory.glob("antislip*_probe/*diagnostic.json")):
        try:
            report = json.loads(report_path.read_text())
        except json.JSONDecodeError:
            continue
        candidate = report.get("contact_candidate")
        samples = report.get("hinge_samples", [])
        if not candidate or not samples:
            continue
        peak = min(samples, key=lambda sample: sample["measured_deg"])
        closing = report.get("reverse_close_samples", []) or samples
        rank = (max(0., 92. + peak["measured_deg"]),
                abs(closing[-1]["measured_deg"]), peak["base_drift_m"])
        metadata = json.loads((report_path.parent / "layout.json").read_text())["_icl018"]
        dx, dy = metadata.get("translation_from_human_candidate_m", [0., 0.])
        prior.append((rank, dx, dy, candidate))

    if not prior:
        return neighboring_profiles(layout)
    _, dx, dy, candidate = min(prior, key=lambda proposal: proposal[0])
    roll, pitch, station = candidate["roll_pitch_deg_and_edge_station_m"]
    common = [
        "--arm", str(candidate["arm"]), "--edge-station", str(station),
        "--grasp-roll-pitch", str(roll), str(pitch), "--staged-release",
        "--open-angle", "94", "--close-step-deg", "4",
    ]
    if candidate["edge"] == "front":
        common.extend(["--search-grasp-yaw", "--open-step-deg", "4"])
    return [
        (candidate["edge"], dx, dy, [*common, "--close-wrist-policy", wrist,
                                     "--layout-yaw-deg", str(yaw), "--grasp-backoff-mm", str(depth)])
        for yaw, depth, wrist in ((0, 14, "reverse_regrasp"), (-5, 14, "feedback"),
                                  (5, 14, "reverse_regrasp"), (0, 10, "feedback"))
    ]


def seating_profiles(directory, layout):
    manifest = directory / "antislip_probes.json"
    if not manifest.is_file():
        return retune_profiles(directory, layout)
    choices = []
    for command in json.loads(manifest.read_text()):
        probe = Path(command[command.index("--output") + 1])
        report = probe / "partial_diagnostic.json"
        if not report.is_file():
            continue
        result = json.loads(report.read_text())
        samples = result.get("hinge_samples", [])
        if min((row["measured_deg"] for row in samples), default=0.) > -92.:
            continue
        closing = result.get("reverse_close_samples", []) or samples
        rank = (abs(closing[-1]["measured_deg"]), closing[-1]["base_drift_m"])
        if rank[0] <= 25.:
            choices.append((rank, command[command.index("--expert") + 1:]))
    if not choices:
        return retune_profiles(directory, layout)
    return [
        ("left", 0., 0., [*args, "--seating-retry", "--staged-release",
                            "--closing-grip-mm", grip])
        for _, args in sorted(choices)[:2]
        for grip in (".5", "2", "3.5")
    ]


def measured_profiles(directory):
    manifest = directory / "antislip_probes.json"
    ranked = []
    for command in json.loads(manifest.read_text()) if manifest.is_file() else []:
        probe = Path(command[command.index("--output") + 1])
        report_path = probe / "partial_diagnostic.json"
        report = json.loads(report_path.read_text()) if report_path.is_file() else read_result(probe)
        samples = report.get("hinge_samples", [])
        contact = report.get("contact_candidate")
        if not samples or not contact:
            continue
        peak = -min(row["measured_deg"] for row in samples)
        drift = max(row["base_drift_m"] for row in samples)
        closing = report.get("reverse_close_samples") or samples
        rank = (max(0., 92. - peak), abs(closing[-1]["measured_deg"]), drift)
        ranked.append((rank, command[command.index("--expert") + 1:], contact))

    return sorted(ranked, key=lambda item: item[0])


def recovery_profiles(directory):
    profiles = []
    for (gap, _, drift), options, contact in measured_profiles(directory)[:2]:
        roll, pitch, station = contact["roll_pitch_deg_and_edge_station_m"]
        common = [*options, "--arm", str(contact["arm"]), "--edge-station", str(station),
                  "--grasp-roll-pitch", str(roll), str(pitch), "--staged-release",
                  "--seating-retry", "--close-step-deg", "3"]
        if gap <= 0 and drift < .025:
            variants = [
                ["--close-wrist-policy", "reverse_regrasp", "--alternate-close-regrasp",
                 "--closing-grip-mm", "2"],
                ["--close-wrist-policy", "feedback", "--press-close-at", "75",
                 "--close-centering-mm", "4"],
            ]
        elif drift >= .021:
            variants = [
                ["--open-centering-mm", centering, "--close-wrist-policy", "reverse_regrasp",
                 "--alternate-close-regrasp", "--closing-grip-mm", "2"]
                for centering in ("4", "8")
            ]
        else:
            # Reuse the measured grasp while allowing a different wrist branch.
            variants = [
                ["--front-wrist-range", "90", "--open-step-deg", "4", "--search-grasp-yaw",
                 "--grasp-backoff-mm", backoff, "--close-wrist-policy", "reverse_regrasp",
                 "--alternate-close-regrasp"]
                for backoff in ("10", "16")
            ]
        profiles.extend((contact["edge"], 0., 0., [*common, *extra]) for extra in variants)
    return profiles


def peak_press_profiles(directory, *, oblique=False):
    profiles = []
    for (gap, _, _), options, contact in measured_profiles(directory):
        if gap > 0 or "--press-from-peak" in options:
            continue
        edge = contact["edge"]
        press = [*options, "--press-from-peak", "--seating-retry", "--staged-release"]
        if oblique:
            press.append("--oblique-press")
            profiles.append((edge, 0., 0., [*press, "--press-other-arm"]))
        profiles.append((edge, 0., 0., press))
        if len(profiles) == 3:
            break
    return profiles[:3]


def finishing_press_profiles(directory):
    profiles = []
    for (gap, _, drift), options, contact in measured_profiles(directory):
        if not 0. < gap <= 12. or drift >= .024:
            continue
        profiles.append((contact["edge"], 0., 0., [*options, "--finish-open-with-press",
                                                    "--press-from-peak", "--seating-retry"]))
        if len(profiles) == 3:
            break
    return profiles


def wrist_preview_profiles(directory):
    profiles = []
    for (gap, _, drift), options, contact in measured_profiles(directory):
        if not 0. < gap <= 12 or drift >= .023 or "--finish-open-with-press" in options:
            continue
        profiles.append((contact["edge"], 0., 0., [*options, "--lookahead-open-wrist",
                         "--front-wrist-range", "90", "--press-on-close-stall",
                         "--alternate-close-regrasp", "--close-wrist-policy", "reverse_regrasp"]))
        if len(profiles) == 2:
            break
    return profiles


def near_endpoint_profiles(directory, *, expanded_only=False):
    profiles = []
    for (gap, _, drift), options, contact in measured_profiles(directory):
        if not 0. < gap <= 9. or drift >= .015:
            continue
        current = last_options(options)
        if "--finish-open-with-press" in current or "--regrasp-at" in current:
            continue
        offset = current.index("--layout-offset")
        if expanded_only and math.hypot(*map(float, current[offset + 1:offset + 3])) < .060:
            continue
        roll, pitch, station = contact["roll_pitch_deg_and_edge_station_m"]
        edge = contact["edge"]
        common = [*current, "--arm", str(contact["arm"]), "--grasp-roll-pitch", str(roll), str(pitch),
                  "--edge-station", str(station), "--lookahead-open-wrist", "--open-angle", "92.5",
                  "--open-step-deg", "4", "--search-grasp-yaw", "--front-wrist-range", "90",
                  "--press-on-close-stall", "--alternate-close-regrasp", "--seating-retry",
                  "--close-wrist-policy", "reverse_regrasp", "--staged-release"]
        for depth in ("10", "16"):
            profiles.append((edge, 0., 0., [*common, "--grasp-backoff-mm", depth]))
        if expanded_only:
            minimal = [*current, "--front-wrist-range", "90", "--open-angle", "92.5",
                       "--open-step-deg", "4", "--search-grasp-yaw", "--seating-retry"]
            profiles.append((edge, 0., 0., minimal))
            profiles.append((edge, 0., 0., [*minimal, "--close-wrist-policy", "feedback",
                                           "--close-centering-mm", "4"]))
            break
        if len(profiles) == 4:
            break
    return profiles


def lower_shear_profiles(directory):
    profiles = []
    for (gap, _, drift), options, contact in measured_profiles(directory):
        if drift < .020 or "--opening-grip-mm" in options:
            continue
        roll, pitch, station = contact["roll_pitch_deg_and_edge_station_m"]
        common = [
            *options, "--arm", str(contact["arm"]), "--edge-station", str(station),
            "--grasp-roll-pitch", str(roll), str(pitch), "--staged-release",
            "--seating-retry", "--alternate-close-regrasp", "--press-on-close-stall",
            "--close-centering-mm", "4", "--close-wrist-policy", "reverse_regrasp",
        ]
        variants = [("--opening-grip-mm", grip, "--open-centering-mm", centering)
                    for grip, centering in (("2", "8"), ("3.5", "4"))]
        if gap <= 0:
            variants.insert(0, ("--press-on-close-stall", "--closing-grip-mm", ".5"))
        profiles.extend((contact["edge"], 0., 0., [*common, *extra]) for extra in variants)
        if len(profiles) >= 4:
            break
    return profiles[:4]


def vertical_feedback_profiles(directory):
    profiles = []
    for (gap, _, drift), options, contact in measured_profiles(directory):
        if drift < .020 or "--brace-at-deg" in options or "--open-vertical-feedback" in options:
            continue
        roll, pitch, station = contact["roll_pitch_deg_and_edge_station_m"]
        common = [*options, "--arm", str(contact["arm"]), "--edge-station", str(station),
                  "--grasp-roll-pitch", str(roll), str(pitch), "--open-vertical-feedback",
                  "--press-on-close-stall", "--seating-retry", "--staged-release"]
        profiles.append((contact["edge"], 0., 0., [*common, "--open-centering-mm", "8"]))
        if gap > 0:
            profiles.append((contact["edge"], 0., 0., [*common, "--grasp-backoff-mm", "16"]))
        if len(profiles) >= 3:
            break
    return profiles[:3]


def bracing_profiles(directory):
    profiles = []
    for (gap, _, drift), options, contact in measured_profiles(directory):
        if drift < .020 or "--regrasp-at" in options or "--brace-at-deg" in options:
            continue
        angle = "18" if 92. - gap < 44. else "40"
        roll, pitch, station = contact["roll_pitch_deg_and_edge_station_m"]
        profiles.append((contact["edge"], 0., 0., [
            *options, "--arm", str(contact["arm"]), "--edge-station", str(station),
            "--grasp-roll-pitch", str(roll), str(pitch), "--brace-at-deg", angle,
            "--open-centering-mm", "4", "--staged-release", "--seating-retry",
            "--close-wrist-policy", "reverse_regrasp", "--press-on-close-stall",
            "--alternate-close-regrasp",
        ]))
        if len(profiles) == 2:
            break
    return profiles


def renewed_grasp_profiles(directory):
    profiles = []
    for (gap, _, drift), options, contact in measured_profiles(directory):
        if gap <= 0 or gap > 74 or drift >= .025 or "--regrasp-at" in options:
            continue
        edges = [edge for edge in ("left", "right", "front") if edge != contact["edge"]]
        common = [*options, "--recover-open-grasp", "--alternate-close-regrasp",
                  "--seating-retry", "--staged-release", "--press-on-close-stall",
                  "--close-wrist-policy", "reverse_regrasp"]
        profiles.extend((contact["edge"], 0., 0., [*common, "--regrasp-edge", edge])
                        for edge in edges)
        if len(profiles) >= 4:
            break
    return profiles


def durable_grasp_profiles(directory):
    profiles = []
    for (gap, _, drift), options, contact in measured_profiles(directory):
        if gap > 0 or drift >= .020 or "--press-from-peak" in options or "--regrip-at-peak-mm" in options:
            continue
        inherited = [flag for flag in last_options(options)
                     if flag not in ("--finish-open-with-press", "--press-other-arm")]
        edge = contact["edge"]
        common = [*inherited, "--screen-regrasp-closure", "--retain-opening-grip",
                  "--recover-open-grasp", "--alternate-close-regrasp", "--search-grasp-yaw",
                  "--open-step-deg", "4", "--close-step-deg", "3",
                  "--close-wrist-policy", "reverse_regrasp", "--seating-retry", "--staged-release"]
        for next_edge in ("front", "left"):
            profiles.append((edge, 0., 0., [*common, "--regrasp-edge", next_edge]))
        break
    return profiles


def adaptive_handoff_profiles(directory):
    profiles = []
    for (gap, closing, drift), options, contact in measured_profiles(directory):
        if (gap > 0 or drift >= .020 or "--press-from-peak" in options
                or "--regrip-at-peak-mm" in options or "--press-after-reverse" in options):
            continue
        edge = contact["edge"]
        common = [*options, "--staged-release", "--seating-retry", "--recover-open-grasp",
                  "--press-on-close-stall", "--alternate-close-regrasp",
                  "--close-wrist-policy", "reverse_regrasp", "--close-step-deg", "3",
                  "--close-centering-mm", "4"]
        if closing < 65.:
            variants = [
                ["--press-after-reverse", "--press-centering", "--side-entry-press"],
                ["--closing-grip-mm", "2", "--press-after-reverse"],
                ["--closing-grip-mm", "3.5", "--press-after-reverse", "--press-top-edge"],
            ]
        else:
            variants = [
                ["--regrasp-at", str(angle), "--regrasp-edge", next_edge, "--press-after-reverse"]
                for angle, next_edge in ((60, "left"), (64, "front"), (68, "left"), (70, "front"))
            ]
        profiles.extend((edge, 0., 0., [*common, *extra]) for extra in variants)
        break
    return profiles


def alternate_press_arm_profiles(directory):
    for (gap, closing, drift), options, contact in measured_profiles(directory):
        if gap > 0 or closing > 65. or drift >= .020 or "--press-other-arm" in options:
            continue
        common = [*options, "--press-after-reverse", "--press-centering", "--side-entry-press",
                  "--staged-release", "--seating-retry"]
        return [
            (contact["edge"], 0., 0., [*common, *variant])
            for variant in (["--press-other-arm"], ["--press-top-edge"], ["--press-other-arm", "--press-top-edge"])
        ]
    return []


def reset_grasp_profiles(directory):
    for (gap, _, drift), options, contact in measured_profiles(directory):
        if (gap > 0 or drift >= .020 or "--press-from-peak" in options
                or "--finish-open-with-press" in options or "--regrip-at-peak-mm" in options):
            continue
        common = [*options, "--reset-before-close-grasp", "--alternate-close-regrasp",
                  "--close-wrist-policy", "reverse_regrasp", "--staged-release", "--seating-retry"]
        return [
            (contact["edge"], 0., 0., [*common, *extra])
            for extra in (["--regrasp-edge", "left"],
                          ["--regrasp-edge", "right", "--other-arm-close-grasp"])
        ]
    return []


def regrasp_closing_profiles(directory):
    profiles = []
    for (gap, _, drift), options, contact in measured_profiles(directory):
        if gap > 0 or drift >= .025 or "--recover-open-grasp" not in options:
            continue
        common = [*options, "--seating-retry", "--staged-release", "--close-centering-mm", "4"]
        for wrist in ("reverse_regrasp", "feedback"):
            profiles.append((contact["edge"], 0., 0.,
                             [*common, "--close-wrist-policy", wrist, "--close-step-deg", "3"]))
        break
    return profiles


def screened_handoff_profiles(directory):
    profiles = []
    for (gap, _, drift), options, contact in measured_profiles(directory):
        if gap > 0 or drift >= .025 or "--regrasp-at" not in options:
            continue
        options = [flag for flag in last_options(options)
                   if flag not in ("--press-from-peak", "--press-other-arm",
                                   "--finish-open-with-press")]
        common = [*options, "--screen-regrasp-closure", "--alternate-close-regrasp",
                  "--seating-retry", "--staged-release", "--press-on-close-stall",
                  "--close-centering-mm", "4"]
        for wrist in ("reverse_regrasp", "feedback"):
            profiles.append((contact["edge"], 0., 0.,
                             [*common, "--close-wrist-policy", wrist, "--close-step-deg", "3"]))
        break
    return profiles


def early_handoff_profiles(directory):
    profiles = []
    for (gap, _, drift), options, contact in measured_profiles(directory):
        if not 0. < gap <= 12 or drift >= .022 or "--regrasp-at" in options:
            continue
        inherited = [flag for flag in last_options(options)
                     if flag not in ("--press-from-peak", "--press-other-arm",
                                     "--finish-open-with-press", "--recover-open-grasp")]
        edge = contact["edge"]
        common = [*inherited, "--screen-regrasp-closure", "--alternate-close-regrasp",
                  "--seating-retry", "--staged-release", "--press-on-close-stall",
                  "--close-wrist-policy", "reverse_regrasp", "--closing-grip-mm", "2"]
        alternate = ("left" if contact["arm"] == 0 else "right") if edge == "front" else "front"
        for angle, regrasp_edge in (("72", alternate), ("78", alternate), ("72", edge)):
            profiles.append((edge, 0., 0., [*common, "--regrasp-at", angle,
                                           "--regrasp-edge", regrasp_edge]))
        break
    return profiles


def endpoint_profiles(directory):
    profiles = []
    for (gap, _, _), options, contact in measured_profiles(directory):
        if gap > 0 or "--finish-open-with-press" not in options:
            continue
        inherited = [flag for flag in last_options(options)
                     if flag not in ("--finish-open-with-press", "--press-from-peak",
                                     "--press-other-arm")]
        for wrist, grip in (("reverse_regrasp", "2"), ("feedback", ".5")):
            profiles.append((contact["edge"], 0., 0., [*inherited, "--seating-retry",
                             "--press-on-close-stall", "--close-wrist-policy", wrist,
                             "--closing-grip-mm", grip]))
        break
    return profiles


def upright_profiles(directory):
    profiles = []
    for (gap, _, drift), options, contact in measured_profiles(directory):
        if gap > 0 or drift >= .025 or "--press-from-peak" in options:
            continue
        common = [*options, "--open-angle", "92.5", "--seating-retry", "--staged-release",
                  "--press-on-close-stall", "--alternate-close-regrasp", "--close-step-deg", "3"]
        for wrist, closing_grip in (("reverse_regrasp", ".5"), ("feedback", "2")):
            profiles.append((contact["edge"], 0., 0., [*common, "--close-wrist-policy", wrist,
                                                       "--closing-grip-mm", closing_grip]))
        break
    return profiles


def local_regrip_profiles(directory, *, aligned=False):
    profiles = []
    for (gap, _, drift), options, contact in measured_profiles(directory):
        if (gap > 0 or drift >= .025 or "--finish-open-with-press" in options
                or "--regrip-at-peak-mm" in options):
            continue
        inherited = [flag for flag in last_options(options)
                     if flag not in ("--press-from-peak", "--press-other-arm")]
        common = [*inherited, "--seating-retry", "--staged-release", "--close-centering-mm", "4",
                  "--close-wrist-policy", "feedback", "--close-step-deg", "3"]
        if aligned:
            common.append("--align-peak-grip")
        for shift in ("4", "8", "-6"):
            profiles.append((contact["edge"], 0., 0., [*common, "--regrip-at-peak-mm", shift]))
        break
    return profiles


def side_press_profiles(directory):
    profiles = []
    for (gap, _, drift), options, contact in measured_profiles(directory):
        if gap > 0 or drift >= .025 or "--side-entry-press" in options:
            continue
        inherited = [flag for flag in last_options(options)
                     if flag not in ("--press-other-arm", "--oblique-press")]
        common = [*inherited, "--press-from-peak", "--side-entry-press", "--seating-retry",
                  "--staged-release"]
        edge = contact["edge"]
        profiles.extend([(edge, 0., 0., common),
                         (edge, 0., 0., [*common, "--press-other-arm"])])
        break
    return profiles


def press_refinement_profiles(directory):
    profiles = []
    for (gap, closing, drift), options, contact in measured_profiles(directory):
        if gap > 0 or drift >= .025 or "--press-centering" in options:
            continue
        inherited = [flag for flag in last_options(options)
                     if flag not in ("--press-other-arm", "--oblique-press")]
        common = [*inherited, "--press-centering", "--seating-retry",
                  "--staged-release", "--side-entry-press"]
        if closing < 40.:
            variants = [[], ["--close-wrist-policy", "feedback", "--close-step-deg", "3",
                             "--closing-grip-mm", "2"]]
        else:
            common.extend(["--press-from-peak", "--press-top-edge"])
            variants = [[], ["--press-other-arm"]]
        profiles.extend((contact["edge"], 0., 0., [*common, *extra]) for extra in variants)
        break
    return profiles


def overhead_seating_profiles(directory):
    profiles = []
    for (gap, closing, drift), options, contact in measured_profiles(directory):
        if gap > 0 or not 10. <= closing <= 28. or drift >= .025 or "--overhead-seating" in options:
            continue
        profiles.append((contact["edge"], 0., 0., [*options, "--overhead-seating",
                         "--press-centering", "--seating-retry", "--staged-release"]))
        if len(profiles) == 3:
            break
    return profiles


def clearance_profiles(directory):
    profiles = []
    manifest = directory / "antislip_probes.json"
    for command in json.loads(manifest.read_text()) if manifest.is_file() else []:
        probe = Path(command[command.index("--output") + 1])
        error = probe / "error.txt"
        report = probe / "partial_diagnostic.json"
        if not error.is_file() or not report.is_file():
            continue
        failure = error.read_text()
        if ("No continuous clearance path after releasing the lid" not in failure
                and "Base shifted during lid release" not in failure):
            continue
        result = json.loads(report.read_text())
        if not any(sample["measured_deg"] <= -92. for sample in result.get("hinge_samples", [])):
            continue
        profile = command[command.index("--expert") + 1:]
        for gap in ("10", "18") if "Base shifted" in failure else ("14",):
            profiles.append(("front", 0., 0., [*profile, "--seating-retry", "--staged-release",
                                               "--release-gap-mm", gap]))
        if len(profiles) == 3:
            break
    return profiles


def released_seating_profiles(directory):
    profiles = []
    for (gap, closing, drift), options, contact in measured_profiles(directory):
        if gap > 0 or closing > 15. or drift >= .024 or "--seat-after-release" in options:
            continue
        common = [*options, "--seat-after-release", "--seating-retry", "--staged-release"]
        for release_gap in ("14", "18"):
            profiles.append((contact["edge"], 0., 0., [*common, "--release-gap-mm", release_gap]))
        break
    return profiles


def transferred_profiles(layout):
    """Move the current layout slightly toward a nearby verified grasp pose."""
    x, y, yaw = laptop_pose(layout)
    ranked = []
    for receipt_path in (ROOT / "clean").glob("session_*.json"):
        receipt = json.loads(receipt_path.read_text())
        source = ROOT / receipt["episode"]
        result = read_result(source)
        if "planned_capture_source" in result:
            source = ROOT / result["planned_capture_source"]["episode"]
            result = read_result(source)
        contact = result.get("contact_candidate")
        if not contact or result.get("regrasp"):
            continue
        saved = json.loads((source / "layout.json").read_text())
        ref_x, ref_y, ref_yaw = laptop_pose(saved)
        dx, dy = ref_x - x, ref_y - y
        dyaw = math.degrees(math.remainder(ref_yaw - yaw, 2 * math.pi))
        distance = math.hypot(dx, dy) + .0025 * abs(dyaw)
        scale = min(1., .059 / max(math.hypot(dx, dy), 1e-12))
        roll, pitch, station = contact["roll_pitch_deg_and_edge_station_m"]
        edge, arm = contact["edge"], contact["arm"]
        options = [
            "--arm", str(arm), "--edge-station", str(station),
            "--grasp-roll-pitch", str(roll), str(pitch), "--search-grasp-yaw",
            "--layout-yaw-deg", str(max(-8., min(8., dyaw))),
            "--open-angle", "94", "--open-step-deg", "4", "--front-wrist-range", "90",
            "--staged-release", "--alternate-close-regrasp", "--seating-retry",
            "--close-step-deg", "4", "--close-wrist-policy", "reverse_regrasp",
        ]
        lift = result.get("lip_lift", {}).get("requested_m")
        if lift:
            options.extend(["--lip-lift-mm", str(round(lift * 1000))])
        grasp = (edge, arm, roll, pitch, station)
        ranked.append((distance, grasp, (edge, dx * scale, dy * scale, options)))
    profiles = []
    seen = set()
    for _, grasp, profile in sorted(ranked, key=lambda item: item[0]):
        if grasp in seen:
            continue
        profiles.append(profile)
        seen.add(grasp)
        if len(profiles) == 6:
            break
    return profiles


def transferred_motion_profiles(directory, layout, *, fine=False, expanded=False):
    x, y, yaw = laptop_pose(layout)
    session = layout["_icl018"]["session"]
    ranked = []
    for peer in BATCH.glob("session_*"):
        if peer == directory or not (ROOT / "clean" / f"{peer.name}.json").exists():
            continue
        receipt = json.loads((ROOT / "clean" / f"{peer.name}.json").read_text())
        recorded = ROOT / receipt["episode"]
        capture = read_result(recorded)
        origin = capture.get("planned_capture_source")
        plan = (ROOT / origin["episode"]) if origin else recorded
        manifest = peer / "antislip_probes.json"
        if not manifest.exists():
            continue
        commands = json.loads(manifest.read_text())
        raw = next((cmd for cmd in commands if Path(cmd[cmd.index("--output") + 1]) == plan), None)
        if raw is None:
            continue
        pose = json.loads((plan / "layout.json").read_text())
        ref_x, ref_y, ref_yaw = laptop_pose(pose)
        dx, dy = ref_x - x, ref_y - y
        dyaw = math.degrees(math.remainder(ref_yaw - yaw, 2 * math.pi))
        distance = math.hypot(dx, dy) + .003 * abs(dyaw)
        source = last_options(raw[raw.index("--expert") + 1:])
        edge = source[source.index("--contact-edge") + 1]
        rank = 0 if "--recover-open-grasp" in source or "--lookahead-open-wrist" in source else 1
        if expanded:
            dx = float(max(-.025, min(.025, dx)))
        limit = .084 if expanded else .059
        scale = min(1., limit / max(math.hypot(dx, dy), 1e-12))
        dx, dy = dx * scale, dy * scale
        common = [*source, "--session", str(int(session[8:])), "--staged-release", "--seating-retry"]
        yaw_offset = f"{max(-8., min(8., dyaw)):.8f}"
        ranked.append((distance, rank, edge, common, dx, dy, yaw_offset))
    profiles = []
    for _, _, edge, options, dx, dy, yaw_offset in sorted(ranked, key=lambda row: row[:2])[:3]:
        offset = ["--layout-offset", f"{dx:.8f}", f"{dy:.8f}"]
        profiles.append((edge, dx, dy, [*options, *offset,
                                        "--layout-yaw-deg", yaw_offset]))
        if "--recover-open-grasp" in options and "--open-centering-mm" not in options:
            profiles.append((edge, dx, dy, [*options, *offset,
                                            "--layout-yaw-deg", yaw_offset,
                                            "--open-centering-mm", "8"]))
        if fine:
            scale = min(1., .059 / max(math.hypot(dx + .005, dy), 1e-12))
            adjusted_dx, adjusted_dy = (dx + .005) * scale, dy * scale
            profiles.append((edge, adjusted_dx, adjusted_dy, [
                *options, "--layout-offset", f"{adjusted_dx:.8f}", f"{adjusted_dy:.8f}",
                "--layout-yaw-deg", yaw_offset, "--open-vertical-feedback",
                "--close-centering-mm", "4",
            ]))
    return profiles


def yaw_refinement_profiles(directory, layout):
    profiles = []
    previous = measured_profiles(directory)
    for (_, _, _), options, contact in previous[:2]:
        inherited = [flag for flag in last_options(options)
                     if flag not in ("--press-from-peak", "--press-other-arm",
                                     "--finish-open-with-press")]
        edge = contact["edge"]
        for yaw in ("-12", "12"):
            profiles.append((edge, 0., 0., [*inherited, "--layout-yaw-deg", yaw,
                                           "--staged-release", "--seating-retry"]))
    if not profiles:
        return transferred_motion_profiles(directory, layout, fine=True)
    return profiles


def reach_margin_profiles(directory, layout):
    profiles = []
    for (gap, _, drift), options, contact in measured_profiles(directory):
        if gap > 0 or drift >= .020 or "--finish-open-with-press" in options:
            continue
        inherited = [flag for flag in last_options(options)
                     if flag not in ("--press-from-peak", "--press-other-arm")]
        edge = contact["edge"]
        arm = contact["arm"]
        arm_side = -1. if arm == 0 else 1.
        common = [*inherited, "--seating-retry", "--staged-release", "--close-step-deg", "3",
                  "--press-on-close-stall", "--close-wrist-policy", "reverse_regrasp"]
        for dx, dy, yaw in ((.012 * arm_side, -.058, 4. * arm_side),
                            (.022 * arm_side, -.055, -4. * arm_side),
                            (.010 * arm_side, -.059, 9. * arm_side)):
            profiles.append((edge, dx, dy, [*common, "--layout-offset", f"{dx:.6f}", f"{dy:.6f}",
                                           "--layout-yaw-deg", f"{yaw:.1f}"]))
        mirrored = reach_profiles(layout)[2]
        profiles.append(mirrored)
        break
    return profiles


def revalidation_profiles(receipt):
    source = ROOT / json.loads(receipt.read_text())["episode"]
    result = read_result(source)
    layout = json.loads((source / "layout.json").read_text())["_icl018"]
    dx, dy = layout.get("translation_from_human_candidate_m", [0., 0.])
    candidate = result["contact_candidate"]
    roll, pitch, station = candidate["roll_pitch_deg_and_edge_station_m"]
    peak_target = round(-min(row["target_deg"] for row in result["hinge_samples"]))
    if peak_target not in (94, 96, 100):
        peak_target = 94
    common = [
        "--arm", str(candidate["arm"]), "--edge-station", str(station),
        "--grasp-roll-pitch", str(roll), str(pitch), "--open-angle", str(peak_target),
    ]
    choices = [("4", "nearest", ".5"), ("4", "nearest", "2"), ("6", "reverse_regrasp", ".5")]
    if result.get("reverse_close_samples"):
        choices.insert(0, choices.pop())
    return [
        (candidate["edge"], x, y, [*common, "--close-step-deg", step,
                                  "--close-wrist-policy", wrist, "--closing-grip-mm", grip])
        for x, y, step, wrist, grip in (
            *((dx, dy, *choice) for choice in choices),
            (dx + .012, dy, "4", "feedback", "2"),
            (dx - .012, dy, "4", "feedback", "2"),
            (dx, dy - .012, "6", "reverse_regrasp", ".5"),
        )
    ]


def capture_antislip(gpu, session, *, aligned_first=False):
    name = f"session_{session:03d}"
    directory = BATCH / name
    pending = directory / "visual_pending_antislip.json"
    manifest = directory / "antislip_probes.json"
    if (pending.is_file() or not manifest.is_file()
            or (ROOT / "clean" / f"{name}.json").is_file()):
        return
    with (directory / "antislip_capture.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if not pending.is_file():
            capture_antislip_manifest(gpu, name, pending, manifest, aligned_first=aligned_first)
        if not pending.is_file():
            capture_direct(gpu, session)


def capture_direct(gpu, session):
    name = f"session_{session:03d}"
    directory = BATCH / name
    pending = directory / "visual_pending_antislip.json"
    manifest = directory / "antislip_probes.json"
    if pending.is_file() or not manifest.is_file():
        return
    for command in json.loads(manifest.read_text()):
        probe = Path(command[command.index("--output") + 1])
        if not read_result(probe).get("physical_result", {}).get("passed"):
            continue
        failed = probe.with_name(probe.name.removesuffix("_probe") + "_capture_retry")
        failure = read_result(failed)
        if not failure or (failure.get("replay_validated")
                           and failure.get("physical_result", {}).get("passed")):
            continue
        output = probe.with_name(probe.name.removesuffix("_probe") + "_direct")
        report = run_probe(gpu, output, command[command.index("--expert"):])
        if not (report.get("physical_result", {}).get("passed")
                and report.get("dataset_validation", {}).get("passed")):
            continue
        for suffix, extra in (("_replay", ["--no-video"]), ("_rendered_replay", [])):
            replay = output.with_name(output.name + suffix)
            evidence = run_probe(gpu, replay, [*extra, "--replay-source", str(output)])
            if evidence.get("replay_validated"):
                save_pending(pending, name, output, replay)
                return


def capture_retuned(gpu, session):
    name = f"session_{session:03d}"
    directory = BATCH / name
    pending = directory / "visual_pending_antislip.json"
    if pending.is_file() or (ROOT / "clean" / f"{name}.json").is_file():
        return
    for (gap, _, drift), options, _ in measured_profiles(directory):
        if gap > 0 or drift >= .025:
            continue
        for number, changes in enumerate((
            ["--close-wrist-policy", "feedback", "--close-centering-mm", "4"],
            ["--close-wrist-policy", "reverse_regrasp", "--closing-grip-mm", "2",
             "--press-on-close-stall", "--alternate-close-regrasp"],
            ["--open-centering-mm", "4", "--close-wrist-policy", "reverse_regrasp",
             "--press-on-close-stall", "--alternate-close-regrasp"],
        ), 1):
            output = directory / f"antislip_retuned_capture_{number:02d}"
            report = run_probe(gpu, output, ["--expert", *options, *changes,
                                            "--seating-retry", "--staged-release"])
            if not (report.get("physical_result", {}).get("passed")
                    and report.get("dataset_validation", {}).get("passed")):
                continue
            replay = output.with_name(output.name + "_rendered_replay")
            evidence = run_probe(gpu, replay, ["--replay-source", str(output)])
            if evidence.get("replay_validated"):
                save_pending(pending, name, output, replay)
                return
        return


def capture_antislip_manifest(gpu, name, pending, manifest, *, aligned_first=False):
    directory = manifest.parent
    for command in json.loads(manifest.read_text()):
        probe = Path(command[command.index("--output") + 1])
        if not read_result(probe).get("physical_result", {}).get("passed"):
            continue
        prefix = probe.name.removesuffix("_probe")
        variants = [directory / (prefix + suffix) for suffix in ("_capture", "_capture_retry")]
        # Kit can exit while constructing the scene, before any commands run.
        if all(path.is_dir() and not (path / "trajectory.jsonl").exists() for path in variants):
            variants.append(directory / (prefix + "_capture_startup_retry"))
        elif all(path.is_dir() and not read_result(path) for path in variants):
            variants.append(directory / (prefix + "_capture_process_retry"))
        aligned = directory / (prefix + "_capture_aligned")
        if aligned_first:
            variants.insert(0, aligned)
        else:
            variants.append(aligned)
        for output in variants:
            warmup = ["--skip-warmup-step"] if output.name.endswith("_capture_aligned") else []
            report = run_probe(gpu, output, ["--planned-capture", *warmup, "--replay-source", str(probe)])
            if not (report.get("physical_result", {}).get("passed")
                    and report.get("dataset_validation", {}).get("passed")):
                continue
            for suffix in ("_replay", "_replay_retry"):
                replay = output.with_name(output.name + suffix)
                evidence = run_probe(gpu, replay, ["--no-video", "--replay-source", str(output)])
                if evidence.get("replay_validated"):
                    save_pending(pending, name, output, replay)
                    return


def collect_session(gpu, session, mode):
    if mode in ("capture_antislip", "capture_aligned"):
        capture_antislip(gpu, session, aligned_first=mode == "capture_aligned")
        return
    if mode in ("capture_direct", "capture_retuned"):
        directory = BATCH / f"session_{session:03d}"
        with (directory / "antislip_capture.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            capture = capture_direct if mode == "capture_direct" else capture_retuned
            capture(gpu, session)
        return
    recovery = mode == "recovery"
    weighted = mode == "weighted"
    refine = mode == "refine"
    reuse_left_grasp = mode == "reuse_left_grasp"
    grip_sweep = mode == "grip_sweep"
    revalidate = mode in ("revalidate_antislip", "antislip_grasp_depth", "antislip_release", "antislip_release_retry", "antislip_yaw_adjust", "antislip_reverse_release")
    antislip = mode.startswith("antislip") or revalidate
    search_yaw = mode == "search_yaw"
    name = f"session_{session:03d}"
    receipt = ROOT / "clean" / f"{name}.json"
    if receipt.is_file() != revalidate:
        return
    directory = BATCH / name
    directory.mkdir(exist_ok=True)
    if recovery and not (directory / "needs_tuning").is_file():
        return
    pending = directory / ("visual_pending_antislip.json" if antislip else "visual_pending.json")
    if pending.is_file():
        return
    if antislip and mode == "antislip_neighbors" and any(
        read_result(path).get("physical_result", {}).get("passed")
        for path in directory.glob("antislip*_probe")
    ):
        return
    layout = json.loads((ROOT / "layouts" / "clean" / f"{name}.json").read_text())
    x, _, _ = layout["Articulation"]["laptop"][0]["default_pos"]
    edges = ("left", "right") if x < 0 else ("right", "left")
    primary = (.020, -.040) if session == 32 else (0., -.025)
    attempts = (
        (edges[0], *primary),
        (edges[1], 0., -.025),
        (edges[0], .020 if x < 0 else -.020, -.040),
    )
    profiles = [(edge, dx, dy, []) for edge, dx, dy in attempts]
    profiles.extend([
        (edges[0], *primary, ["--edge-station", ".101", "--open-angle", "94"]),
        (edges[1], 0., -.025, ["--edge-station", ".101", "--open-angle", "94"]),
    ])
    if weighted:
        # Reuse the grasp and layout of any closed-lid run that reached the
        # opening endpoint. The weighted asset addresses drift during closing.
        successful_opens = []
        for attempt in sorted(directory.glob("attempt_??")):
            report_path = attempt / "partial_diagnostic.json"
            if not report_path.is_file():
                continue
            report = json.loads(report_path.read_text())
            samples = report.get("hinge_samples", [])
            if min((sample["measured_deg"] for sample in samples), default=0.) > -92.:
                continue
            candidate = report["contact_candidate"]
            layout_data = json.loads((attempt / "layout.json").read_text())["_icl018"]
            dx, dy = layout_data.get("translation_from_human_candidate_m", [0., 0.])
            station = candidate["roll_pitch_deg_and_edge_station_m"][2]
            successful_opens.append((candidate["edge"], dx, dy, ["--edge-station", str(station)]))
        profiles = successful_opens + profiles
        if session == 10:
            profiles.insert(0, ("left", .020, -.040, []))
    if refine:
        tested = []
        for attempt in sorted(directory.glob("weighted_closed_*")):
            report_path = attempt / "partial_diagnostic.json"
            if not report_path.is_file():
                continue
            report = json.loads(report_path.read_text())
            samples = report.get("hinge_samples", [])
            if not samples:
                continue
            peak = min(sample["measured_deg"] for sample in samples)
            open_angle = round(-min(sample["target_deg"] for sample in samples))
            candidate = report["contact_candidate"]
            metadata = json.loads((attempt / "layout.json").read_text())["_icl018"]
            dx, dy = metadata.get("translation_from_human_candidate_m", [0., 0.])
            station = candidate["roll_pitch_deg_and_edge_station_m"][2]
            remaining_angle = abs(samples[-1]["measured_deg"]) if peak <= -92. else -peak + 100.
            tested.append((remaining_angle, candidate["edge"], dx, dy, station, open_angle))
        refined_profiles = []
        for _, edge, dx, dy, station, open_angle in sorted(tested):
            for step, centering, wrist in (("4", "0", "nearest"), ("6", "2", "current"),
                                           ("6", "0", "reverse_regrasp")):
                options = ("--edge-station", str(station), "--close-step-deg", step,
                           "--close-centering-mm", centering, "--close-wrist-policy", wrist)
                if open_angle in (94, 96, 100):
                    options += ("--open-angle", str(open_angle))
                profile = edge, dx, dy, options
                if profile not in refined_profiles:
                    refined_profiles.append(profile)
        profiles = refined_profiles[:6] or [
            (edge, dx, dy, (*extra, "--close-step-deg", "4"))
            for edge, dx, dy, extra in profiles
        ]
    if recovery:
        successful = [attempt for attempt in sorted(directory.glob("attempt_??"))
                      if read_result(attempt).get("physical_result", {}).get("passed")]
        for attempt in successful:
            replay = attempt.with_name(attempt.name + "_replay_retry")
            evidence = run_probe(gpu, replay, ["--no-video", "--replay-source", str(attempt)])
            if evidence.get("replay_validated") is True:
                save_pending(pending, name, attempt, replay)
                return
        left = .018 if x < 0 else -.018
        profiles = [
            (edges[1], left, -.035, ["--open-angle", "94"]),
            (edges[0], -left, -.040, ["--open-angle", "94", "--edge-station", ".101"]),
            (edges[1], 0., -.045, ["--open-angle", "100", "--edge-station", ".109"]),
        ]
    if reuse_left_grasp:
        profiles = [
            ("left", dx, dy, ["--arm", "0", "--edge-station", ".109",
                              "--open-angle", angle, "--close-step-deg", step,
                              "--close-wrist-policy", wrist])
            for dx, dy, angle, step, wrist in (
                (0., -.025, "94", "6", "reverse_regrasp"),
                (.020, -.040, "96", "4", "nearest"),
                (-.020, -.040, "94", "4", "nearest"),
                (0., -.025, "96", "6", "reverse_regrasp"),
            )
        ]
    if grip_sweep:
        profiles = [
            ("left", dx, dy, ["--arm", "0", "--edge-station", station,
                              "--open-angle", angle, "--close-step-deg", step,
                              "--close-wrist-policy", wrist, "--closing-grip-mm", grip])
            for dx, dy, station, angle, step, wrist in (
                (0., -.025, ".101", "94", "4", "nearest"),
                (0., -.025, ".109", "96", "6", "reverse_regrasp"),
                (.020, -.040, ".109", "96", "4", "nearest"),
            )
            for grip in ("2", "3.5")
        ]
    if antislip or mode == "measured_close":
        closing_options = (("4", "nearest", "2"), ("6", "reverse_regrasp", ".5")) if antislip else (
            ("4", "feedback", "2"), ("6", "reverse_regrasp", ".5"),
        )
        profiles = previously_open_profiles(directory, closing_options)
    if revalidate:
        profiles = revalidation_profiles(receipt)
    if mode in ("antislip_grasp_depth", "antislip_release", "antislip_release_retry"):
        edge, dx, dy, options = profiles[0]
        profiles = [
            (edge, dx, dy, [*options, "--grasp-backoff-mm", backoff, *extra])
            for backoff, extra in (
                [(depth, ["--staged-release"]) for depth in ("14", "12", "10", "16")]
                if mode.startswith("antislip_release") else [(depth, []) for depth in ("10", "14", "8", "16")]
            )
        ]
    if mode == "antislip_reverse_release":
        edge, dx, dy, options = profiles[0]
        profiles = [
            (edge, dx, dy, [*options, "--staged-release", "--close-wrist-policy", wrist,
                            "--grasp-backoff-mm", str(depth), "--closing-grip-mm", grip])
            for wrist, depth, grip in (
                ("reverse_regrasp", 14, ".5"), ("feedback", 14, "2"),
                ("reverse_regrasp", 16, ".5"), ("feedback", 16, "3.5"),
            )
        ]
    if mode == "antislip_yaw_adjust":
        edge, dx, dy, options = profiles[0]
        profiles = [
            (edge, dx, dy, [*options, "--staged-release", "--layout-yaw-deg", str(yaw),
                            "--grasp-backoff-mm", str(depth)])
            for yaw, depth in ((-5, 14), (5, 14), (-8, 12), (8, 12))
        ]
    if mode == "antislip_front":
        profiles = front_approach_profiles(directory)
        if not profiles:
            return
    if mode == "antislip_neighbors":
        profiles = neighboring_profiles(layout)
    if mode == "antislip_reach":
        profiles = reach_profiles(layout)
    if mode in ("antislip_seat", "antislip_press"):
        profiles = seating_profiles(directory, layout)
    if mode == "antislip_recovery":
        profiles = recovery_profiles(directory)
    if mode == "antislip_transfer":
        profiles = transferred_profiles(layout)
    if mode == "antislip_motion_transfer":
        profiles = transferred_motion_profiles(directory, layout)
    if mode == "antislip_recentered_transfer":
        profiles = transferred_motion_profiles(directory, layout, fine=True)
    if mode == "antislip_expanded_reach":
        profiles = transferred_motion_profiles(directory, layout, expanded=session in (28, 35, 40))
    if mode == "antislip_yaw_refinement":
        profiles = yaw_refinement_profiles(directory, layout)
    if mode == "antislip_reach_margin":
        profiles = reach_margin_profiles(directory, layout)
    if mode == "antislip_peak_press":
        profiles = peak_press_profiles(directory)
    if mode == "antislip_oblique_press":
        profiles = peak_press_profiles(directory, oblique=True)
    if mode == "antislip_finishing_press":
        profiles = finishing_press_profiles(directory)
    if mode == "antislip_wrist_preview":
        profiles = wrist_preview_profiles(directory)
    if mode == "antislip_near_endpoint":
        profiles = near_endpoint_profiles(directory)
    if mode == "antislip_near_expanded":
        profiles = near_endpoint_profiles(directory, expanded_only=True)
    if mode == "antislip_lower_shear":
        profiles = lower_shear_profiles(directory)
    if mode == "antislip_vertical_feedback":
        profiles = vertical_feedback_profiles(directory)
    if mode == "antislip_bracing":
        profiles = bracing_profiles(directory)
    if mode == "antislip_renewed_grasp":
        profiles = renewed_grasp_profiles(directory)
    if mode == "antislip_durable_grasp":
        profiles = durable_grasp_profiles(directory)
    if mode == "antislip_adaptive_handoff":
        profiles = adaptive_handoff_profiles(directory)
    if mode == "antislip_alternate_press_arm":
        profiles = alternate_press_arm_profiles(directory)
    if mode == "antislip_reset_grasp":
        profiles = reset_grasp_profiles(directory)
    if mode == "antislip_clearance":
        profiles = clearance_profiles(directory)
    if mode == "antislip_released_seating":
        profiles = released_seating_profiles(directory)
    if mode == "antislip_regrasp_closing":
        profiles = regrasp_closing_profiles(directory)
    if mode == "antislip_screened_handoff":
        profiles = screened_handoff_profiles(directory)
    if mode == "antislip_early_handoff":
        profiles = early_handoff_profiles(directory)
    if mode == "antislip_endpoint":
        profiles = endpoint_profiles(directory)
    if mode == "antislip_upright":
        profiles = upright_profiles(directory)
    if mode == "antislip_local_regrip":
        profiles = local_regrip_profiles(directory)
    if mode == "antislip_aligned_regrip":
        profiles = local_regrip_profiles(directory, aligned=True)
    if mode == "antislip_side_press":
        profiles = side_press_profiles(directory)
    if mode == "antislip_press_refinement":
        profiles = press_refinement_profiles(directory)
    if mode == "antislip_overhead_seating":
        profiles = overhead_seating_profiles(directory)
    if mode == "antislip_press":
        profiles = [(edge, dx, dy, [*options, "--seating-retry", "--staged-release",
                                     "--closing-grip-mm", grip])
                    for edge, dx, dy, options in profiles[:2] for grip in (".5", "2", "3.5")]
    if mode == "antislip_long_open":
        edge, dx, dy, options = retune_profiles(directory, layout)[0]
        station = float(options[options.index("--edge-station") + 1])
        profiles = [
            (edge, dx, dy, [*options, "--open-angle", angle, "--open-step-deg", step,
                            "--edge-station", str(station + delta), "--closing-grip-mm", grip,
                            "--close-wrist-policy", "reverse_regrasp"])
            for angle, step, delta, grip in (
                ("96", "4", 0., "2"), ("100", "6", 0., ".5"),
                ("96", "4", -.006 if station > .045 else .006, ".5"),
                ("96", "6", .004 if station < .11 else -.004, "3.5"),
            )
        ]
    if mode == "antislip_lip":
        prior = retune_profiles(directory, layout)
        proposals = [prior[0], *reach_profiles(layout)[1:3]]
        profiles = [
            (edge, dx, dy, [*options, "--lip-lift-mm", lift, "--staged-release"])
            for edge, dx, dy, options in proposals for lift in ("5", "8")
        ]
    if mode == "antislip_handoff_reverse":
        manifest = directory / "antislip_probes.json"
        commands = json.loads(manifest.read_text())
        ranked = []
        for command in commands:
            if "--regrasp-at" not in command:
                continue
            probe = Path(command[command.index("--output") + 1])
            report = probe / "partial_diagnostic.json"
            if not report.is_file():
                continue
            result = json.loads(report.read_text())
            peak = min((sample["measured_deg"] for sample in result.get("hinge_samples", [])), default=0.)
            if peak <= -92.:
                ranked.append((peak, command[command.index("--expert") + 1:]))
        profiles = [
            ("front", 0., 0., [*options, "--close-wrist-policy", "reverse_regrasp",
                               "--seating-retry", "--closing-grip-mm", grip])
            for _, options in sorted(ranked)[:2] for grip in (".5", "2")
        ]
    if mode == "antislip_handoff":
        edge, dx, dy, options = retune_profiles(directory, layout)[0]
        profiles = [
            (edge, dx, dy, [*options, "--regrasp-at", str(angle), "--regrasp-edge", second,
                            "--close-wrist-policy", "feedback", "--staged-release"])
            for angle, second in ((72, "left"), (72, "right"), (72, "front"), (65, "front"))
        ]
    if mode == "antislip_front_wrist":
        front = [profile for profile in retune_profiles(directory, layout) if profile[0] == "front"]
        if not front:
            front = reach_profiles(layout)
        profiles = [
            (edge, dx, dy, [*args, "--front-wrist-range", wrist,
                            "--staged-release", "--close-wrist-policy", "reverse_regrasp"])
            for edge, dx, dy, args in front[:3] if edge == "front"
            for wrist in ("80", "90")
        ]
    if mode in ("antislip_retune", "antislip_fine"):
        profiles = retune_profiles(directory, layout)
    if mode == "antislip_fine":
        edge, dx, dy, options = profiles[0]
        profiles = [
            (edge, x, y, [*options, "--close-wrist-policy", wrist, "--layout-yaw-deg", str(yaw),
                          "--grasp-backoff-mm", str(depth), "--closing-grip-mm", str(grip)])
            for x, y, yaw, depth, grip, wrist in (
                (dx, dy, -4, 14, .5, "reverse_regrasp"), (dx, dy, 4, 14, 2, "feedback"),
                (dx, dy, 0, 16, 2, "reverse_regrasp"), (dx, dy, 0, 12, 3.5, "feedback"),
                (dx * .8, dy * .8, 0, 14, 2, "nearest"),
            )
        ]
    if search_yaw:
        near_arm = 0 if x < 0 else 1
        profiles = [
            (edge, dx, dy, ["--search-grasp-yaw", "--arm", str(arm), "--edge-station", station,
                            "--open-angle", "94", "--close-step-deg", "4",
                            "--close-wrist-policy", "feedback"])
            for edge, arm, station, dx, dy in (
                (edges[0], near_arm, ".109", 0., -.030),
                (edges[1], near_arm, ".109", 0., -.045),
                ("front", near_arm, ".067", 0., -.035),
                (edges[0], 1 - near_arm, ".101", 0., -.035),
            )
        ]
    prefix = {
        "collect": "attempt", "recovery": "recovery", "weighted": "weighted_closed",
        "refine": "closing_replan", "reuse_left_grasp": "left_grasp",
        "grip_sweep": "closing_grip", "antislip": "antislip", "search_yaw": "yaw_search",
        "measured_close": "measured_close", "revalidate_antislip": "antislip",
        "antislip_front": "antislip", "antislip_grasp_depth": "antislip_grasp",
        "antislip_release": "antislip_release", "antislip_release_retry": "antislip_release_retry",
        "antislip_neighbors": "antislip_neighbors", "antislip_yaw_adjust": "antislip_yaw_adjust", "antislip_reverse_release": "antislip_reverse_release", "antislip_retune": "antislip_retune", "antislip_fine": "antislip_fine", "antislip_reach": "antislip_reach", "antislip_front_wrist": "antislip_front_wrist", "antislip_handoff": "antislip_handoff", "antislip_lip": "antislip_lip", "antislip_long_open": "antislip_long_open", "antislip_seat": "antislip_seat", "antislip_handoff_reverse": "antislip_handoff_reverse", "antislip_press": "antislip_press",
    }.get(mode, mode)
    asset = "closed_lid" if mode in ("collect", "recovery") else "closed_lid_weighted"
    if antislip:
        asset = "closed_lid_antislip"
    closing = "reverse" if mode in ("collect", "recovery") else "nearest"
    trials = []
    for number, (edge, dx, dy, extra) in enumerate(profiles, 1):
        output = directory / f"{prefix}_{number:02d}"
        if output.exists() and not (output / "diagnostic.json").is_file():
            continue
        arguments = [
            "--expert", "--session", str(session), "--contact-edge", edge,
            "--edge-calibrated", "--adaptive-wrist", "--asset-variant", asset,
            "--layout-offset", f"{dx:.8f}", f"{dy:.8f}", "--close-wrist-policy", closing,
            "--faster-motion", *extra,
        ]
        trials.append((output, last_options(arguments)))
    preflight = mode in ("search_yaw", "measured_close", "grip_sweep")
    prior_pass = any(
        read_result(output.with_name(output.name + "_probe")).get("physical_result", {}).get("passed")
        for output, _ in trials
    )
    if (antislip or preflight) and not prior_pass:
        preflight_group(gpu, directory, prefix, trials)
    for output, arguments in trials:
        if pending.is_file() or (not antislip and receipt.is_file()):
            return
        if (antislip or preflight) and not output.exists():
            probe = output.with_name(output.name + "_probe")
            preliminary = run_probe(gpu, probe, ["--no-video", *arguments])
            passed = preliminary.get("physical_result", {}).get("passed")
            if antislip and passed:
                return
            if not passed:
                continue
            arguments = ["--planned-capture", "--replay-source", str(probe)]
        result = run_probe(gpu, output, arguments)
        if not (result.get("physical_result", {}).get("passed") and result.get("dataset_validation", {}).get("passed")):
            continue
        replay = output.with_name(output.name + "_replay")
        evidence = run_probe(gpu, replay, ["--no-video", "--replay-source", str(output)])
        if evidence.get("replay_validated") is True:
            save_pending(pending, name, output, replay)
            return
    (directory / "needs_tuning").touch()


def save_pending(path, name, episode, replay):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{episode.name}")
    try:
        temporary.write_text(json.dumps({"session": name, "episode": str(episode), "replay": str(replay)},
                                        indent=2) + "\n")
        try:
            os.link(temporary, path)
        except FileExistsError:
            pass
    finally:
        temporary.unlink(missing_ok=True)


def worker(gpu, sessions, mode):
    lock_path = BATCH / f"gpu{gpu}{WORKER_SUFFIX}.lock"
    while True:
        try:
            session = sessions.get_nowait()
        except Empty:
            return
        if mode in ("capture_antislip", "capture_aligned"):
            directory = BATCH / f"session_{session:03d}"
            if not any(read_result(path).get("physical_result", {}).get("passed")
                       for path in directory.glob("antislip*_probe")):
                continue
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            collect_session(gpu, session, mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, nargs="+", required=True)
    parser.add_argument("--sessions", type=int, nargs="+", choices=range(75), required=True)
    parser.add_argument("--pipeline-slot", type=int, choices=(1, 2), default=1,
                        help="independent capture queue for a disjoint session list")
    mode_group = parser.add_mutually_exclusive_group()
    parser.set_defaults(mode="collect")
    for mode, description in (
        ("recovery", "retry failed captures"),
        ("weighted", "collect with the weighted laptop"),
        ("refine", "replan from previously tested approaches"),
        ("reuse_left_grasp", "test the left-arm grasp common to accepted layouts"),
        ("grip_sweep", "test lower grip force during closing"),
        ("antislip", "diagnose the higher-friction laptop underside"),
        ("antislip_front", "retry front-edge openings from measured hinge progress"),
        ("antislip_grasp_depth", "tune the pinch depth on an accepted layout"),
        ("antislip_release", "withdraw with a partially opened gripper near the table"),
        ("antislip_release_retry", "retry withdrawal against updated clearance routes"),
        ("antislip_neighbors", "reuse grasp parameters from similar human layouts"),
        ("antislip_retune", "refine grasp and small layout offsets using prior physical attempts"),
        ("antislip_fine", "try alternate closing controls on reachable layouts"),
        ("antislip_reach", "try reachable contact stations on hard-to-grasp human layouts"),
        ("antislip_front_wrist", "extend front-edge wrist search near the opening limit"),
        ("antislip_handoff", "test a mid-opening change of contact station"),
        ("antislip_handoff_reverse", "reverse the opening path after a mid-opening regrasp"),
        ("antislip_lip", "try lifting the lid edge before forming a full grasp"),
        ("antislip_long_open", "seek more margin above the minimum opening angle"),
        ("antislip_seat", "retry final seating from earlier physically reachable motions"),
        ("antislip_press", "search near-corner approach paths for final pressing"),
        ("antislip_recovery", "replan the most promising measured openings with endpoint-specific changes"),
        ("antislip_transfer", "reuse verified grasps with small changes toward a reachable human layout"),
        ("antislip_motion_transfer", "reuse the full contact sequence of nearby accepted episodes"),
        ("antislip_recentered_transfer", "replan nearby accepted motion with accurate bounded pose adjustment"),
        ("antislip_expanded_reach", "retry the three far layouts within a slightly expanded reachability adjustment"),
        ("antislip_yaw_refinement", "refine only the laptop yaw in the paired layout for reachability"),
        ("antislip_reach_margin", "move the tilted laptop slightly toward the arm's reachable side"),
        ("antislip_peak_press", "use the measured lid surface to press from the top of a verified opening"),
        ("antislip_oblique_press", "try angled pressing from the available arm at an upright lid"),
        ("antislip_finishing_press", "finish a near-upright opening from the inner lid surface"),
        ("antislip_wrist_preview", "choose a reachable wrist branch by planning ahead"),
        ("antislip_near_endpoint", "finish a near-passing opening with a revised grasp depth"),
        ("antislip_near_expanded", "refine the opening on the farther paired layouts"),
        ("antislip_lower_shear", "adjust clamping and horizontal contact feedback for layouts that slide"),
        ("antislip_vertical_feedback", "compensate for measured unintended base lift"),
        ("antislip_bracing", "support the base with the free arm during opening"),
        ("antislip_renewed_grasp", "recover a stalled opening by changing edges with measured grasp feedback"),
        ("antislip_durable_grasp", "regrasp before the upper opening limit if the fingers lose the lid"),
        ("antislip_adaptive_handoff", "use a lower-angle handoff and press after a successful reverse"),
        ("antislip_alternate_press_arm", "press the partially closed lid with the other arm"),
        ("antislip_reset_grasp", "reset the opening arm before finding a fresh closing grasp"),
        ("antislip_clearance", "retry a good opening that lacked clearance while releasing"),
        ("antislip_released_seating", "release a near-closed lid before pressing it fully shut"),
        ("antislip_regrasp_closing", "complete closing after the opening grasp was replaced"),
        ("antislip_screened_handoff", "require the mid-opening grasp to admit a continuous closing route"),
        ("antislip_early_handoff", "change the contact edge before a known upper opening limit"),
        ("antislip_endpoint", "reuse an upright opening and try measured closing paths"),
        ("antislip_upright", "target a verified opening just above 92 degrees and close from there"),
        ("antislip_local_regrip", "adjust the grasp at the open endpoint before closing"),
        ("antislip_aligned_regrip", "center both fingers on the measured upper lid edge"),
        ("antislip_side_press", "reach the lid's outer surface with lateral approach waypoints"),
        ("antislip_press_refinement", "refine seating pressure or contact near the top of an upright lid"),
        ("antislip_overhead_seating", "use a raised approach before low-angle lid seating"),
        ("antislip_yaw_adjust", "test small yaw adjustments on accepted layouts"),
        ("antislip_reverse_release", "reverse the measured opening route before withdrawal"),
        ("capture_antislip", "record five-camera playback of passed antislip diagnostics"),
        ("capture_aligned", "start capture with render-only warmup to match the saved plan"),
        ("capture_direct", "replan with five cameras after a playback fidelity failure"),
        ("capture_retuned", "run adjusted prior openings directly with the five-camera recording"),
        ("revalidate_antislip", "check accepted layouts with the same antislip asset"),
        ("search_yaw", "search alternate approach yaws"),
        ("measured_close", "replan closing from measured hinge progress"),
    ):
        mode_group.add_argument("--" + mode.replace("_", "-"), dest="mode",
                                action="store_const", const=mode, help=description)
    parser.add_argument("--watch", action="store_true",
                        help="continue checking for newly passed antislip diagnostics")
    args = parser.parse_args()
    if args.watch and args.mode not in ("capture_antislip", "capture_aligned"):
        parser.error("--watch requires a capture queue")
    if args.pipeline_slot != 1 and args.mode not in ("capture_antislip", "capture_aligned", "antislip_neighbors", "antislip_retune", "antislip_fine", "antislip_reach", "antislip_lip"):
        parser.error("--pipeline-slot requires a capture or diagnostic queue")
    if not 1 <= len(args.gpus) <= 4 or len(set(args.gpus)) != len(args.gpus):
        parser.error("supply one to four distinct GPUs")
    BATCH.mkdir(parents=True, exist_ok=True)
    sessions = Queue()
    lock_name = {
        "collect": "collection", "reuse_left_grasp": "left_grasp",
        "grip_sweep": "closing_grip", "search_yaw": "yaw_search",
    }.get(args.mode, args.mode) + ".lock"
    if args.pipeline_slot != 1:
        lock_name = f"{args.mode}_{args.pipeline_slot}.lock"
    if WORKER_SUFFIX == "_capture":
        suffix = "_2" if args.pipeline_slot == 2 else ""
        lock_name = f"{args.mode}_dedicated_capture{suffix}.lock"
    with (BATCH / lock_name).open("a") as manager:
        fcntl.flock(manager, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            for session in dict.fromkeys(args.sessions):
                sessions.put(session)
            with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
                jobs = [pool.submit(worker, gpu, sessions, args.mode) for gpu in args.gpus]
                for job in jobs:
                    job.result()
            if not args.watch:
                return
            progress = ROOT / "clean_collection/status.json"
            if progress.is_file() and json.loads(progress.read_text())["accepted_count"] == 75:
                return
            time.sleep(30)


if __name__ == "__main__":
    main()
