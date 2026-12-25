"""Read-only runtime digest, invoked by the supervising agent after waking."""
import json,time
from run_guard import TASK,RUNTIME

def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return {}
now=time.time();watch=read(TASK/'reports/watchdog_status.json');hb=read(RUNTIME/'heartbeat.json');batch=read(TASK/'reports/batch_progress.json');index=read(TASK/'reports/delivered_index.json');cleanup=read(TASK/'reports/last_cleanup.json')
digest={'time':now,'delivered':index.get('delivered'),'target':150,
        'stage':batch.get('stage'),'source':batch.get('current_source'),
        'attempt':batch.get('current_attempt'),'worker_pid':watch.get('worker_pid'),
        'worker_alive':watch.get('worker_alive'),'capture':hb.get('capture'),
        'frame':hb.get('frame'),'phase':hb.get('phase'),
        'heartbeat_age_s':round(now-hb.get('time',0),1),'monitor_age_s':round(now-watch.get('time',0),1),
        'admission_passed':watch.get('passed'),'admission_errors':watch.get('errors'),
        'free_GiB':{k:round(v['available_bytes']/2**30,2) for k,v in watch.get('resources',{}).items()},
        'fs_free_inodes':watch.get('resources',{}).get('fs',{}).get('free_inodes'),
        'cleanup_paused':read(TASK/'reports/cleanup_paused.json') or False,
        'last_cleanup_deleted_bytes':cleanup.get('deleted_bytes'),
        'last_cleanup_delivery_check':cleanup.get('protected_after'),
        'batch_error':batch.get('error')}
with (TASK/'reports/agent_wake_history.jsonl').open('a') as stream:stream.write(json.dumps(digest)+'\n')
print(json.dumps(digest,ensure_ascii=False))
