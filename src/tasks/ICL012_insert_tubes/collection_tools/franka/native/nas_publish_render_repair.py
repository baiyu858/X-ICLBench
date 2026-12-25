"""Use the established atomic NAS publisher with an independent repair ledger."""
import hashlib
import time
from pathlib import Path
import nas_publish
from guard import atomic

TASK = Path(__file__).resolve().parent.parent
nas_publish.RECEIPTS = TASK / "reports/render_repair/nas_uploads"
REMOTE_SCRIPT = TASK / "code/render_repair_remote.py"
nas_publish.REMOTE = REMOTE_SCRIPT.read_text()
nas_publish.multiplex_options = lambda: [
    "-o", "ControlMaster=auto", "-o", "ControlPersist=900", "-o",
    "ControlPath=" + str(TASK / "runtime/nas_mux.sock")]

_remote = nas_publish.remote


def remote_with_timings(config, payload, timeout=600):
    proof = _remote(config, payload, timeout=timeout)
    if payload["mode"] == "verify":
        directory = TASK / "reports/render_repair/publish_phases"
        directory.mkdir(exist_ok=True)
        atomic(directory / (payload["split"] + "_" + payload["name"] + ".json"),
               dict(proof=proof, completed_unix=time.time(),
                    remote_script_sha256=hashlib.sha256(REMOTE_SCRIPT.read_bytes()).hexdigest(),
                    wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    manifest_id=payload["manifest_id"]))
    return proof


nas_publish.remote = remote_with_timings

# Keep transfer and phase progress visible to the session supervisor. The
# underlying publisher still hashes, atomically publishes and rechecks all files.
_run = nas_publish.subprocess.run


def progress_run(command, *args, **kwargs):
    if command and command[0] == "rsync":
        kwargs.update(capture_output=False, stdout=None, stderr=None)
        result = _run(command, *args, **kwargs)
        result.stdout = result.stderr = ""
        return result
    return _run(command, *args, **kwargs)


nas_publish.subprocess.run = progress_run

if __name__ == "__main__":
    nas_publish.main()
