"""Evidence-only gate: diagnostics and mismatched versions never unlock collection."""
from pathlib import Path
import argparse,hashlib,json
from launch import ROOT,source_hashes,task_hashes,acceptance,save,now,request_metadata

def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return {}

def fingerprint(hashes=None):
    return hashlib.sha256(json.dumps(task_hashes(hashes),sort_keys=True).encode()).hexdigest()

def trials():
    current=task_hashes();rows=[]
    paths=list((ROOT/'reports').glob('expert_*'))+list((ROOT/'reports/attempts').glob('*'))
    for out in sorted(paths,key=lambda p:p.name):
        launch=read(out/'launch.json');request=request_metadata(launch);result=read(out/'result.json');exit_info=read(out/'exit_code.json')
        if request['mode']!='expert' or request['max_objects']!=5 or request['object_order']:continue
        if not exit_info or task_hashes(read(out/'executed_source_sha256.json'))!=current:continue
        manifest=read(out/'layout_manifest.json')
        if manifest.get('profile')!='clean':continue
        rows.append({'seed':manifest.get('seed'),'style':manifest.get('layout_style'),'output':str(out.resolve()),
            'accepted':acceptance(result,exit_info),'error':result.get('error'),'started_at':launch.get('at','')})
    return sorted(rows,key=lambda r:r['started_at'])

def assess(rows,replays,config):
    # Keep first attempt per seed. Repeated easy seeds cannot manufacture stability.
    unique={}
    for row in rows:unique.setdefault(row['seed'],row)
    ordered=list(unique.values());window=ordered[-config.get('window',config.get('distinct_attempts',10)):]
    accepted=[row for row in window if row['accepted']]
    consecutive=0
    for row in reversed(window):
        if not row['accepted']:break
        consecutive+=1
    sources={row['output'] for row in ordered if row['accepted']}
    replay_sources={r['source'] for r in replays if r.get('accepted') and r.get('source') in sources}
    if config.get('mode')=='success_rate':
        rate=len(accepted)/len(window) if window else 0.
        checks={'minimum_completed':len(window)>=config['minimum_completed'],
            'minimum_success_rate':rate>=config['minimum_success_rate']}
        return {'passed':all(checks.values()),'checks':checks,'distinct_attempts':len(window),
            'accepted':len(accepted),'success_rate':rate,'consecutive_accepted':consecutive,
            'replayed_sources':sorted(replay_sources),'trials':window}
    checks={'distinct_attempts':len(window)>=config['distinct_attempts'],
        'minimum_accepted':len(accepted)>=config['minimum_accepted'],
        'consecutive_accepted':consecutive>=config['consecutive_accepted'],
        'three_human_layout_styles':{row['style'] for row in accepted}=={0,1,2},
        'independent_replays':len(replay_sources)>=config['independent_replays']}
    return {'passed':all(checks.values()),'checks':checks,'distinct_attempts':len(window),'accepted':len(accepted),
        'consecutive_accepted':consecutive,'replayed_sources':sorted(replay_sources),'trials':window}

def report():
    current=task_hashes();replays=[]
    for out in (ROOT/'reports').glob('replay_*'):
        if task_hashes(read(out/'executed_source_sha256.json'))!=current:continue
        result=read(out/'result.json');exit_info=read(out/'exit_code.json');provenance=read(out/'replay_provenance.json')
        replays.append({'output':str(out),'source':provenance.get('source'),'accepted':acceptance(result,exit_info)})
    policy=read(ROOT/'configs/collection_policy.json');r=assess(trials(),replays,policy['stable_gate'])
    r.update(at=now(),task_fingerprint=fingerprint(),thresholds=policy['stable_gate'])
    save(ROOT/'reports/stability_gate.json',r);return r

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.parse_args();r=report()
    print(json.dumps(r,ensure_ascii=False,indent=2));raise SystemExit(0 if r['passed'] else 2)
