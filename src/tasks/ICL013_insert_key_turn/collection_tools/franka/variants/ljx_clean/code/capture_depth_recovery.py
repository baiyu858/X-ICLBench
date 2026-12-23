"""Bind a capture-order-only change to the exact same qualified physics."""
import hashlib
import json
from pathlib import Path

from qualification_identity import motion_sha

CASE = "hard/episode061"
ERROR = "cam_right_wrist: empty or invalid 640x480 depth"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def approved_priority(task, source):
    if source != CASE:
        return None
    root = Path(task) / "reports/wrist_depth_failures"
    mark = root / "hard_episode061_priority_retry.json"
    if not mark.is_file():
        return None
    ticket = json.loads(mark.read_text())
    assert ticket["source"] == source and ticket["camera"] == "cam_right_wrist"
    assert len(ticket["failures"]) == 2 and len({r["name"] for r in ticket["failures"]}) == 2
    for row in ticket["failures"]:
        proof = (root / row["name"]).resolve()
        assert proof.parent == root and proof.name.startswith("hard_episode061_current_")
        assert sha(proof) == row["sha256"]
        d = json.loads(proof.read_text())
        assert d["source"] == source and d["error"] == ERROR
        assert d["preserved_archive_verified"] and d["local_cleanup_completed"]
    return ticket


def allowed_cache(task, source, qualification, expected_before):
    ticket = approved_priority(task, source)
    if ticket is None:
        return False
    task = Path(task)
    qualification = Path(qualification).resolve()
    prior = task / "runtime/staged_wrist061/key_control_before.py"
    current = task / "code/key_control.py"
    return (qualification == task / ticket["qualification"]
            and sha(qualification) == ticket["qualification_sha256"]
            and expected_before == ticket["before_code_sha256"] == sha(prior)
            and sha(current) == ticket["after_code_sha256"]
            and motion_sha(prior) == motion_sha(current) == ticket["motion_sha256"])
