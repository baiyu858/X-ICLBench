"""Preserve incomplete attempts and return only the interrupted jobs for retry."""
import json
from pathlib import Path
import sys
import time

from collection_config import CLEAN

ROOT = Path(__file__).resolve().parents[1]


def main(argv):
    destination = Path(argv[0]).resolve()
    destination.relative_to(ROOT)
    parameters = argv[1:]
    jobs = json.loads(Path(parameters[1]).read_text()) if parameters[:1] == ["--batch"] else [parameters]
    remaining = []
    for job in jobs:
        session = int(job[job.index("--session")+1])
        if "--flexible-cloth" not in job and (CLEAN/f"session_{session:03d}"/"acceptance.json").is_file():
            continue
        if "--replay" in job:
            plan = Path(job[job.index("--replay")+1]).resolve()
            plan.relative_to(ROOT)
            try:
                if json.loads((plan/"result.json").read_text()).get("passed") is False:
                    continue
            except (OSError, ValueError):
                pass
        output = Path(job[job.index("--output")+1]).resolve()
        output.relative_to(ROOT)
        try:
            result = json.loads((output/"result.json").read_text())
            if "passed" in result:
                continue
        except (OSError, ValueError):
            pass
        if output.exists():
            preserved = output.with_name(f"{output.name}.interrupted_{time.time_ns()}")
            output.rename(preserved)
        remaining.append(job)
    if not remaining:
        return 1
    destination.write_text(json.dumps(remaining,indent=2)+"\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
