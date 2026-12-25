"""Low-cost 30-second monitor. Heavy maintenance never blocks monitoring."""
import fcntl, json, os, subprocess, sys, time
from pathlib import Path
from run_guard import TASK, RUNTIME, admission, atomic_json

def main():
    lock=(RUNTIME/'watchdog.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    last_cleanup=0;last_backup=0;maintenance=None
    while True:
        report=admission()
        try:
            pid=json.loads((RUNTIME/'worker.json').read_text())['pid']
            os.kill(pid,0);report.update(worker_alive=True,worker_pid=pid)
        except (OSError,KeyError,ValueError):report['worker_alive']=False
        hb=RUNTIME/'heartbeat.json'
        if hb.exists():
            try:
                heartbeat=json.loads(hb.read_text());report['heartbeat']=heartbeat
                report['progress_age_s']=time.time()-heartbeat['time']
                report['progress_stalled']=heartbeat.get('capture',False) and report['progress_age_s']>300
            except (OSError,ValueError,KeyError):report['heartbeat_unreadable']=True
        receipt=RUNTIME/'maintenance_receipt.json'
        if receipt.exists():
            try:report['last_maintenance']=json.loads(receipt.read_text())
            except (OSError,ValueError):report['maintenance_receipt_unreadable']=True
        interval=300 if report['cleanup_pressure'] else 1800
        if (maintenance is None or maintenance.poll() is not None) and time.time()-last_cleanup>interval:
            backup=time.time()-last_backup>6*3600
            command=[sys.executable,str(TASK/'code/maintenance_worker.py')]
            if backup:command.append('--backup')
            with (RUNTIME/'maintenance.log').open('ab') as log:
                maintenance=subprocess.Popen(command,stdout=log,stderr=log,start_new_session=True)
            last_cleanup=time.time()
            if backup:last_backup=time.time()
        report['maintenance_running']=maintenance is not None and maintenance.poll() is None
        report['automatic_cleanup_paused']=(TASK/'reports/cleanup_paused.json').exists()
        atomic_json(TASK/'reports/watchdog_status.json',report)
        if not report['passed'] or not report['worker_alive'] or report.get('progress_stalled'):
            atomic_json(RUNTIME/'admission_hold.json',report)
        else:(RUNTIME/'admission_hold.json').unlink(missing_ok=True)
        time.sleep(30)

if __name__=='__main__':main()
