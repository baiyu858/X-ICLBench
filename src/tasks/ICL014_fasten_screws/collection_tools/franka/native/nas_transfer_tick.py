"""Read-only progress for this task's active rsync; never replace its transport."""
from pathlib import Path
import json
import time

B = Path(__file__).resolve().parents[1]
REPORT = B / 'reports/nas_current_transfer_supervision.json'


def tick():
    prior = json.loads(REPORT.read_text()) if REPORT.exists() else {}
    old = {row['identity']: row for row in prior.get('transfers', [])}
    now = time.time()
    transfers = []
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            args = proc.joinpath('cmdline').read_bytes().split(b'\0')
            if Path(args[0].decode()).name != 'rsync' or not any(str(B / 'attempts').encode() in arg for arg in args):
                continue
            stat = proc.joinpath('stat').read_text().split()
            if stat[2] in ('Z', 'X'):
                continue
            counters = dict((key, int(value)) for key, value in
                            (line.split(':', 1) for line in proc.joinpath('io').read_text().splitlines()))
            identity = proc.name + ':' + stat[21]
            before = old.get(identity)
            elapsed = now - prior['time'] if before else None
            rate = (counters['wchar'] - before['wchar']) / elapsed if elapsed and elapsed > 0 else None
            transfers.append({'identity': identity, 'pid': int(proc.name), 'wchar': counters['wchar'],
                              'rsync_pipe_written_MiB': round(counters['wchar'] / 2**20, 2),
                              'recent_pipe_MiB_s': round(rate / 2**20, 3) if rate is not None else None})
        except (OSError, IndexError, UnicodeError):
            continue
    report = {'time': now, 'transfers': transfers,
              'basis': 'rsync bytes written to its SSH pipe; progress indicator, not remote checksum proof'}
    temporary = REPORT.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2))
    temporary.replace(REPORT)
    print(json.dumps(report))


if __name__ == '__main__':
    tick()
