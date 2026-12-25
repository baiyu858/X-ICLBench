"""Background allowlisted maintenance, separate from the 30-second monitor."""
import argparse, fcntl, time
from run_guard import TASK, RUNTIME, atomic_json, cleanup_cycle, snapshot_mirror

p=argparse.ArgumentParser();p.add_argument('--backup',action='store_true');args=p.parse_args()
with (RUNTIME/'maintenance.lock').open('a') as lock:
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit(0)
    report={'started':time.time()}
    try:report['cleanup']=cleanup_cycle()
    except Exception as exc:
        report['cleanup']={'time':time.time(),'error':repr(exc),'paused_pending_agent_review':True}
        atomic_json(TASK/'reports/cleanup_paused.json',report['cleanup'])
    if args.backup:
        try:report['backup']=snapshot_mirror()
        except Exception as exc:report['backup']={'time':time.time(),'error':repr(exc)}
    report['completed']=time.time()
    atomic_json(RUNTIME/'maintenance_receipt.json',report)
