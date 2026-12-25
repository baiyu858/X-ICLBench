"""Read-only status of this task's real processes and episode evidence."""
from pathlib import Path
import json,os,subprocess

ROOT=Path(__file__).resolve().parents[3]

def read(path):
    try:return json.loads(path.read_text())
    except (OSError,json.JSONDecodeError):return {}

def report():
    runs=[]
    for directory in sorted((ROOT/'reports').iterdir(),key=lambda p:p.stat().st_mtime,reverse=True):
        if not directory.is_dir() or not (directory/'launch.json').exists():continue
        result=read(directory/'result.json');motion=read(directory/'motion_progress.json')
        runs.append({'directory':str(directory),'stage':read(directory/'progress.json').get('stage'),
            'last_event':motion.get('events',[])[-1:] if motion else [],
            'completed':result.get('completed_objects',motion.get('completed_objects',[])),
            'success':result.get('success'),'accepted':read(directory/'exit_code.json').get('accepted'),
            'diagnostic_passed':result.get('diagnostic_manipulation_passed'),
            'error':result.get('error'),'exit':read(directory/'exit_code.json'),
            'heartbeat':read(directory/'worker_heartbeat.json')})
        if len(runs)>=8:break
    processes=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            if p.stat().st_uid!=os.getuid():continue
            argv=(p/'cmdline').read_bytes().decode().split('\0')
            if any(str(ROOT) in word for word in argv) and any(word.endswith(('/scene.py','/launch.py','/supervisor.py','/collect.py')) for word in argv):
                processes.append({'pid':int(p.name),'argv':argv})
        except (OSError,UnicodeError):continue
    return {'task_id':'ICL028','collection':read(ROOT/'reports/collection_summary.json'),
            'background':read(ROOT/'automation/state.json'),'processes':processes,'recent_runs':runs}

if __name__=='__main__':print(json.dumps(report(),ensure_ascii=False,indent=2))
