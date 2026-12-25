"""Ordered single-scene collection, strict acceptance, persistent state, no blind retries."""
import argparse, fcntl, json, subprocess, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from run_guard import TASK, RUNTIME, admission, atomic_json, _verified_nas_receipt
from resident_client import execute

def refresh_index():
    mapping = json.loads((TASK / 'reports/source_output_mapping.json').read_text())
    index_path=TASK/'reports/delivered_index.json'
    previous=json.loads(index_path.read_text()) if index_path.exists() else {}
    previous_durations={row.get('output_episode'):row.get('duration_s')
                        for row in previous.get('episodes',[])}
    delivered = []
    for row in mapping:
        path = TASK / row['output_episode'] / 'result.json'
        if path.is_file():
            result = json.loads(path.read_text())
            if not result.get('accepted') or result.get('source_episode') != row['source_episode']:
                row['status']='pending'
                continue
            duration=result['frames']/30
            row['duration_s']=duration
        else:
            duration=row.get('duration_s',previous_durations.get(row['output_episode']))
        manifest=_verified_nas_receipt(Path(row['output_episode']),row['source_episode'])
        if manifest is not None:
            if duration is None:
                raise RuntimeError('Verified NAS episode lacks its recorded duration: '+row['output_episode'])
            row['status']='delivered';row['duration_s']=duration
            delivered.append({'source_episode':row['source_episode'],'output_episode':row['output_episode'],
                              'video':str(path.parent/'video.mp4'),'duration_s':duration,'accepted':True})
        elif path.is_file():
            row['status']='accepted_local';row['duration_s']=duration
        else:
            row['status']='pending'
    atomic_json(TASK/'reports/source_output_mapping.json', mapping)
    atomic_json(TASK/'reports/delivered_index.json', {'target_total':150,'delivered':len(delivered),
                'undelivered':150-len(delivered),'complete':len(delivered)==150,'episodes':delivered})
    return mapping


def publish_episode(row):
    output_path=Path(row['output_episode'])
    episode_number=int(output_path.name.replace('episode',''))
    publisher=Path('/root/autodl-tmp/ljx-f/icl053_nas_publish.py')
    published=subprocess.run([sys.executable,str(publisher),output_path.parts[0],str(episode_number),
                              '--cleanup-local'],capture_output=True,text=True,timeout=7200)
    if published.returncode:
        raise RuntimeError('NAS publication failed; local output retained: '+(published.stderr or published.stdout)[-3000:])
    receipt=json.loads(published.stdout)
    if (receipt.get('status')!='verified' or receipt.get('episode')!=output_path.name
            or receipt.get('split')!=output_path.parts[0]):
        raise RuntimeError('NAS publisher returned an unexpected receipt: '+published.stdout[-2000:])
    return receipt

def main(split, limit=None):
    lock=(RUNTIME/'collector.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state={'phase':'ordered_collection','split':split,'batch_started':True,'target_total':150,'time':time.time(),
           'pipeline':{'active_simulations':1,'publisher_workers':1,'maximum_local_episode_buffers':2}}
    progress=TASK/'reports/batch_progress.json'
    pipeline=TASK/'reports/publication_pipeline.json'
    done=0;pending=None
    executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='icl053_nas')

    def finish_pending(wait):
        nonlocal pending
        if pending is None or (not wait and not pending[0].done()):return
        future,row,started=pending
        receipt=future.result()  # Publisher verifies every NAS hash before cleanup.
        pending=None
        mapping=refresh_index()
        summary={'episode':receipt['episode'],'nas_path':receipt['nas_path'],
                 'bytes':receipt['total_bytes'],'elapsed_s':receipt['elapsed_s']}
        state.update(delivered_count=sum(r['status']=='delivered' for r in mapping),
                     nas_receipt=summary,background_publication=None,time=time.time())
        atomic_json(progress,state)
        atomic_json(pipeline,{'status':'idle','last_verified':row['source_episode'],
                             'receipt':summary,'time':time.time(),'maximum_pending_publishers':1})
        print(json.dumps({'event':'nas_verified_local_cleaned','source':row['source_episode'],
                          'delivered':state['delivered_count'],**summary}),flush=True)

    def queue_publication(row):
        nonlocal pending
        if pending is not None:raise RuntimeError('Bounded NAS queue already occupied')
        queued=time.time();row=dict(row)
        pending=(executor.submit(publish_episode,row),row,queued)
        summary={'source_episode':row['source_episode'],'output_episode':row['output_episode'],'queued':queued}
        state.update(stage='nas_publishing',background_publication=summary,time=queued)
        atomic_json(progress,state)
        atomic_json(pipeline,{'status':'publishing','pending':summary,'time':queued,
                             'maximum_pending_publishers':1,'maximum_local_episode_buffers':2})

    try:
        for row in refresh_index():
            finish_pending(wait=False)
            if not row['source_episode'].startswith(split+'/') or row['status']=='delivered':continue
            if limit is not None and done>=limit:break
            if row['status']=='accepted_local':
                finish_pending(wait=True)
                state.update(current_source=row['source_episode'],time=time.time())
                queue_publication(row);done+=1
                continue
            gate=admission()
            if not gate['passed'] and pending is not None:
                finish_pending(wait=True);gate=admission()
            if not gate['passed']:
                raise RuntimeError('Admission hold: '+str(gate['errors']))
            case=row['source_episode'];output=row['output_episode']
            attempt=f"{output.replace('/','_')}_{time.strftime('%Y%m%dT%H%M%S')}_{time.time_ns()%1000000:06d}"
            state.update(current_source=case,current_attempt=attempt,stage='recording',time=time.time(),resource_gate=gate)
            atomic_json(progress,state)
            strategy_file=('hard_strategy.py' if case.startswith('hard/') else
                           'source002_strategy.py' if case=='clean/ICL053_episode_002' else
                           'task_strategy.py')
            code=("c.capture=False\n"
                  "c.out=RUNTIME/'collector_preparation';c.out.mkdir(exist_ok=True);c.report={};c.timing={}\n"
                  "batch=batch.load_module(TASK/'code/batch_runtime.py','icl053_batch')\n"
                  "controls=batch.load_module(TASK/'code/pilot_control.py','icl053_controls');c.__class__=controls.PilotControl\n"
                  "boundary=batch.load_module(TASK/'code/planner_boundary.py','icl053_boundary');boundary.install(c)\n"
                  f"strategy=batch.load_module(TASK/'code'/{strategy_file!r},'icl053_strategy')\n"
                  f"batch.run_case(c,{case!r},{attempt!r},strategy)\n")
            receipt=execute(code)
            state['resident_receipt']=receipt
            if receipt['status']!='ok':
                raise RuntimeError('Physical recording failed: '+receipt.get('error','unknown'))
            state.update(stage='independent_validation',time=time.time());atomic_json(progress,state)
            post=subprocess.run([sys.executable,str(TASK/'code/finalize_delivery.py'),str(TASK/'attempts'/attempt)],
                                capture_output=True,text=True,timeout=300)
            (TASK/'attempts'/attempt/'publication.log').write_text(post.stdout+'\n'+post.stderr)
            if post.returncode:
                raise RuntimeError('Independent validation failed: '+post.stderr[-2000:])
            # At most one closed accepted episode uploads while the next
            # scene is collected. Drain it before queueing another delivery.
            finish_pending(wait=True)
            mapping=refresh_index()
            accepted_row=next(r for r in mapping if r['source_episode']==case)
            state.update(delivered_count=sum(r['status']=='delivered' for r in mapping))
            queue_publication(accepted_row);done+=1
        finish_pending(wait=True)
        mapping=refresh_index()
        remaining=sum(r['source_episode'].startswith(split+'/') and r['status']!='delivered' for r in mapping)
        state.update(stage='split_queue_finished' if remaining==0 else 'batch_limit_reached',split_remaining=remaining,delivered_count=sum(r['status']=='delivered' for r in mapping),time=time.time());atomic_json(progress,state)
    except BaseException as exc:
        # A capture failure never abandons the already accepted predecessor.
        # A publication failure leaves both accepted local episodes for resume.
        try:finish_pending(wait=True)
        except BaseException as publication_exc:state['pending_publication_error']=repr(publication_exc)
        state.update(stage='paused_for_repair',error=repr(exc),time=time.time());atomic_json(progress,state)
        print(json.dumps(state),flush=True)
        raise
    finally:
        executor.shutdown(wait=True,cancel_futures=False)
        lock.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--split',choices=['clean','hard'],required=True);parser.add_argument('--limit',type=int)
    args=parser.parse_args();main(args.split,args.limit)
