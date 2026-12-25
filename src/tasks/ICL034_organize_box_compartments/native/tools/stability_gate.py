"""Check a consecutive pilot batch and its independent replay before formal collection."""
import argparse
import json
from pathlib import Path

from collect import ROOT, check, save


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", nargs="+", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    args = parser.parse_args()
    pilots = [path.resolve() for path in args.pilot]
    replay = args.replay.resolve()
    for path in [*pilots, replay]:
        path.relative_to(ROOT)
    if len(pilots) != 10 or not all(check(path) for path in pilots):
        raise SystemExit("Ten consecutive accepted expert runs are required")
    records = [read(path / "seed.json") for path in pilots]
    if len({row["seed"] for row in records}) != 10 or len({row["source_layout_sha256"] for row in records}) != 10:
        raise SystemExit("Pilot seeds and layouts must all be distinct")
    if {row["seed"] % 4 for row in records} != set(range(4)):
        raise SystemExit("Pilot must cover all four layout families")
    replay_result = read(replay / "result.json")
    replay_layout = read(replay / "seed.json")["source_layout_sha256"]
    if (replay_result.get("mode") != "replay" or replay_result.get("success") is not True
            or replay_result.get("strict_success") is not True or len(replay_result.get("final_frames", [])) != 8
            or not replay_result.get("modalities", {}).get("passed")
            or read(replay / "exit_code.json")["process_exit_code"] != 0
            or replay_layout not in {row["source_layout_sha256"] for row in records}):
        raise SystemExit("Independent command-stream replay did not pass")
    save(ROOT / "reports/stability_gate.json", {"passed": True, "sources": list(map(str, pilots)),
                                               "replay": str(replay), "pilot_count": len(pilots)})


if __name__ == "__main__":
    main()
