"""Release GPU slots once an ICL025 Hard capture has closed its files."""
import json
import os
from pathlib import Path
import signal
import time

ROOT = Path(__file__).resolve().parents[2]
COLLECTION = ROOT / 'hard_collection'


def blocked_startup(active, directory):
    trace = directory / 'trajectory.jsonl'
    log = Path(active['log'])
    if trace.is_file() and trace.stat().st_size:
        return None
    size = log.stat().st_size
    with log.open('rb') as stream:
        stream.seek(max(0, size-16384))
        recent = stream.read()
    if (not directory.exists() and recent.count(b'second slot waiting') >= 8
            and recent.rstrip().splitlines()[-1].startswith(b'[ICL025] GPU')):
        return 'released a slot waiting for GPU or host memory'
    if (time.time() - log.stat().st_mtime >= 75.
            and (b'ERROR_OUT_OF_DEVICE_MEMORY' in recent or b'cudaErrorMemoryAllocation' in recent)):
        return 'released after RTX ran out of memory'
    return None


def main():
    status_path = COLLECTION / 'status.json'
    stopped = set()
    while True:
        if status_path.is_file():
            status = json.loads(status_path.read_text())
            if status['status'] in ('completed', 'audit_failed', 'candidates_exhausted', 'drained'):
                return
            for active in status['active']:
                directory = Path(active['path'])
                pid = active['pid']
                failure = directory / 'failure.txt'
                result = directory / 'episode.json'
                if pid in stopped:
                    continue
                try:
                    complete = (result.is_file() and not failure.is_file() and
                                time.time() - result.stat().st_mtime >= 18.)
                    rejected = failure.is_file() and time.time() - failure.stat().st_mtime >= 30.
                    startup_failure = None if complete or rejected else blocked_startup(active, directory)
                    if not (complete or rejected or startup_failure):
                        continue
                    cmdline = (Path('/proc') / str(pid) / 'cmdline').read_bytes().split(b'\0')
                    if str(directory).encode() not in cmdline or b'--hard' not in cmdline:
                        continue
                    os.killpg(pid, signal.SIGTERM)
                except (FileNotFoundError, ProcessLookupError):
                    continue
                stopped.add(pid)
                message = 'released after payload close' if complete else startup_failure or 'released after a failure'
                print(directory.name, message, flush=True)
        time.sleep(8.)


if __name__ == '__main__':
    main()
