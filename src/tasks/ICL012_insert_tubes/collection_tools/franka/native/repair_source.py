"""Fetch only original trajectory/configuration files and verify prior NAS hashes."""
import json
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path

import nas_publish
from guard import atomic, resources

TASK = Path(__file__).resolve().parent.parent
REPORTS = TASK / "reports/render_repair"
BAK = "/nas/ouziyi/datasets/sim_franka/ICL012_insert_tubes_bak"


def fetch(case):
    scene = json.loads((TASK / "inputs/franka" / case / "effective_scene.json").read_text())
    split, name = scene["output_relpath"].split("/")
    receipt = json.loads((TASK / "reports/nas_uploads" / (split + "_" + name + ".json")).read_text())
    assert receipt["source_episode"] == case and receipt["status"] == "verified"
    expected = {key: value for key, value in receipt["manifest"].items()
                if not key.endswith(".mp4") and Path(key).name != "depth.parquet"}
    dest = TASK / "runtime/replay_sources" / case.replace("/", "_")
    started = time.monotonic()
    reused = dest.is_dir() and nas_publish.inventory(dest) == expected
    if not reused:
        partial = dest.with_name(dest.name + ".partial")
        partial.mkdir(parents=True, exist_ok=True)
        c = nas_publish.sink_config()
        ssh = ["ssh", "-F", "/dev/null", "-T", "-p", str(c["port"]), "-i", c["identity_file"],
               "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=yes",
               "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
               "-o", "HostKeyAlias=" + c["host_key_alias"]] + nas_publish.multiplex_options()
        env = os.environ.copy()
        env.pop("LD_LIBRARY_PATH", None)
        p = subprocess.run(["rsync", "-rt", "--whole-file", "--partial", "--protect-args", "--timeout=90",
            "--exclude=*.mp4", "--exclude=depth.parquet", "-e", shlex.join(ssh),
            c["host"] + ":" + BAK + "/" + split + "/" + name + "/", str(partial) + "/"],
            capture_output=True, text=True, env=env, timeout=300)
        assert p.returncode == 0, p.stderr[-3000:]
        assert nas_publish.inventory(partial) == expected, "Original metadata differs from prior verified NAS manifest"
        assert not dest.exists(), "Unexpected existing source: preserve for diagnosis"
        partial.rename(dest)
    REPORTS.mkdir(exist_ok=True)
    audit = dict(case=case, source_nas=BAK + "/" + split + "/" + name, local_path=str(dest),
                 source_manifest=expected, elapsed_s=time.monotonic() - started, reused=reused,
                 bytes=sum(row["size"] for row in expected.values()), checked_unix=time.time())
    atomic(REPORTS / ("fetch_" + split + "_" + name + ".json"), audit)
    return dest, audit


def cleanup(split, name):
    receipt_path = REPORTS / "nas_uploads" / (split + "_" + name + ".json")
    receipt = json.loads(receipt_path.read_text())
    assert receipt["status"] == "verified"
    payload = TASK / split / name
    if not payload.exists():
        assert receipt.get("local_cleanup", {}).get("completed")
        return
    assert payload.resolve() == payload and not payload.is_symlink()
    assert nas_publish.inventory(payload) == receipt["manifest"]
    files = [path for path in payload.rglob("*") if path.is_file()]
    assert all(path.stat().st_nlink == 1 for path in files)
    keys = {(path.stat().st_dev, path.stat().st_ino) for path in files}
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            descriptors = list((proc / "fd").iterdir())
        except OSError:
            continue
        for fd in descriptors:
            try:
                info = fd.stat()
            except OSError:
                continue
            assert (info.st_dev, info.st_ino) not in keys, str(fd)
    audit_dir = REPORTS / "delivered" / split / name
    audit_dir.mkdir(parents=True, exist_ok=True)
    for filename in ("result.json", "validation.json", "storage_validation.json", "effective_scene.json",
                     "actual_scene.json", "render_replay_validation.json", "modalities.json", "render_checkpoint.json",
                     "render_contact_sheet.jpg"):
        if (payload / filename).exists():
            shutil.copy2(payload / filename, audit_dir / filename)
    released = sum(path.stat().st_blocks * 512 for path in files)
    shutil.rmtree(payload)
    receipt["local_cleanup"] = dict(completed=True, unique_allocated_bytes_freed=released, time=time.time(),
        active_inode_references=False, nlink_all_one=True, resources_after=resources())
    atomic(receipt_path, receipt)
    source = TASK / "runtime/replay_sources" / receipt["source_episode"].replace("/", "_")
    if source.is_dir():
        fetch_audit = json.loads((REPORTS / ("fetch_" + split + "_" + name + ".json")).read_text())
        assert nas_publish.inventory(source) == fetch_audit["source_manifest"]
        source_files = [path for path in source.rglob("*") if path.is_file()]
        assert all(path.stat().st_nlink == 1 for path in source_files)
        source_keys = {(path.stat().st_dev, path.stat().st_ino) for path in source_files}
        for proc in Path("/proc").glob("[0-9]*"):
            try:
                descriptors = list((proc / "fd").iterdir())
            except OSError:
                continue
            for fd in descriptors:
                try:
                    info = fd.stat()
                except OSError:
                    continue
                assert (info.st_dev, info.st_ino) not in source_keys, str(fd)
        shutil.rmtree(source)
