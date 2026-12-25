"""Read only our process identities; summarize current task runs and datasets."""
from pathlib import Path
import json,datetime
ROOT=Path(__file__).resolve().parents[1]

def read(path):
    try:return json.loads(path.read_text())
    except (FileNotFoundError,json.JSONDecodeError):return {}

def main():
    latest={}
    processes=list((ROOT/'reports').glob('*/process.json'))+list((ROOT/'reports/attempts').glob('*/process.json'))
    for file in sorted(processes,key=lambda p:p.stat().st_mtime):
        run=file.parent;launch=read(run/'launch.json');gpu=launch.get('gpu')
        if gpu is None:continue
        process=read(file);pid=process.get('child_pid');cmd=Path('/proc')/str(pid)/'cmdline'
        try:active=str(run) in cmd.read_bytes().decode(errors='replace')
        except FileNotFoundError:active=False
        result=read(run/'result.json');motion=read(run/'motion_progress.json');events=motion.get('events') or [{}]
        item={'gpu':gpu,'run':run.name,'active':active,'phase':events[-1].get('phase',read(run/'progress.json').get('stage')),
              'object':events[-1].get('object'),'step':events[-1].get('step'),
              'complete_task':result.get('complete_task'),'success':result.get('success'),
              'diagnostic_passed':result.get('diagnostic_manipulation_passed')}
        if result.get('error'):item['error']=result['error'][:220]
        if item['phase']=='replay_recorded_motor_commands':
            try:
                with (run/'trajectory.jsonl').open('rb') as f:
                    f.seek(0,2);f.seek(max(0,f.tell()-65536));tail=f.read().splitlines()
                item['step']=json.loads(tail[-1])['step']
            except (OSError,ValueError,IndexError,KeyError):pass
        latest[gpu]=item
    report={'updated_at':datetime.datetime.now().isoformat(),
            'dataset_counts':{p:len(list((ROOT/'datasets'/p).glob('episode_*'))) for p in ('clean','hard')},
            'latest_per_gpu':[latest[g] for g in sorted(latest)]}
    (ROOT/'reports/LIVE_STATUS.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(report,indent=2,ensure_ascii=False))

if __name__=='__main__':main()
