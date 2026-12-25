"""Final immutable-artifact/contract/coverage audit; replay proofs are separate."""
from pathlib import Path
import hashlib,json
from launch import ROOT,save,acceptance,task_hashes,now
from stability_gate import read
from dataset_contract import compatible,compatible_layout,near_duplicate,fingerprint,descriptor

REQUIRED=['video.mp4','video_left_wrist.mp4','video_right_wrist.mp4','video_left_front.mp4','video_right_front.mp4',
          'depth.parquet','joint.parquet','ee_pose.parquet','ee_delta.parquet','action.parquet','camera_pose.parquet',
          'source_layout.json','layout_manifest.json','scene_profile.json','commands.jsonl','trajectory.jsonl','video_frames.jsonl']

def sha256(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024**2),b''):digest.update(block)
    return digest.hexdigest()

def artifact_receipt(out):
    out=Path(out).resolve();out.relative_to(ROOT)
    files={}
    for name in REQUIRED:
        p=out/name
        if not p.is_file() or not p.stat().st_size:raise RuntimeError('Missing/empty '+str(p))
        files[name]={'bytes':p.stat().st_size,'sha256':sha256(p)}
    receipt={'created_at':now(),'files':files};save(out/'artifact_receipt.json',receipt);return receipt

def audit(summary):
    errors=[];rows=[];seen=set();styles={0:0,1:0,2:0};current=task_hashes();layouts=[];near_pairs=[]
    diversity=read(ROOT/'configs/collection_policy.json')['layout_diversity']
    episodes=summary.get('accepted',[])
    if len(episodes)!=75:errors.append(f'Expected 75 accepted episodes, found {len(episodes)}')
    for item in episodes:
        out=Path(item['output']).resolve();out.relative_to(ROOT)
        result=read(out/'result.json');exit_info=read(out/'exit_code.json');manifest=read(out/'layout_manifest.json')
        if not acceptance(result,exit_info):errors.append(str(out)+': contract/exit/modality failure')
        if not compatible_layout(read(out/'executed_source_sha256.json'),manifest,current):errors.append(str(out)+': incompatible data contract or unregistered layout generator')
        seed=manifest.get('seed')
        if seed in seen:errors.append(str(out)+': duplicate seed')
        seen.add(seed)
        if manifest.get('profile')!='clean':errors.append(str(out)+': non-Clean data')
        for previous in layouts:
            if near_duplicate(manifest,previous,diversity):near_pairs.append([previous['seed'],seed])
        layouts.append(manifest)
        style=manifest.get('layout_style');styles[style]=styles.get(style,0)+1
        receipt=read(out/'artifact_receipt.json').get('files',{})
        for name in REQUIRED:
            p=out/name;record=receipt.get(name,{})
            if not p.is_file() or p.stat().st_size!=record.get('bytes') or sha256(p)!=record.get('sha256'):
                errors.append(str(p)+': artifact integrity failure')
        rows.append({'seed':seed,'style':style,'output':str(out),'dataset_path':item.get('dataset_path'),
                     'frames':result.get('video_frames'),'layout_fingerprint':fingerprint(manifest),
                     'controller_task_hashes':task_hashes(read(out/'executed_source_sha256.json'))})
    if any(styles.get(style,0)<5 for style in (0,1,2)):errors.append('Insufficient coverage of three human layout styles')
    if near_pairs:errors.append('Near-duplicate initial layouts: '+str(near_pairs))
    save(ROOT/'reports/clean_layout_diversity.json',{'at':now(),'passed':not near_pairs,'near_pairs':near_pairs,
        'thresholds':diversity,'episodes':len(layouts),'distinct_seeds':len(seen),'styles':styles,
        'object_position_spans_m':{name:{'x':max((descriptor(m)[i][0] for m in layouts),default=0)-min((descriptor(m)[i][0] for m in layouts),default=0),
            'y':max((descriptor(m)[i][1] for m in layouts),default=0)-min((descriptor(m)[i][1] for m in layouts),default=0)}
            for i,name in enumerate(('pack_box','blue_arch','green_long','green_small','red_small','cyan_small'))}})
    result={'at':now(),'passed':not errors,'errors':errors,'count':len(episodes),'styles':styles,'episodes':rows,
            'scope':'Previously decoded synchronized modalities, immutable file hashes, strict task contract, compatible scene/physics/sensors/contracts and initial-layout diversity; controller versions recorded'}
    save(ROOT/'reports/final_audit.json',result)
    with (ROOT/'DATASET_INDEX.jsonl').open('w') as stream:
        for row in rows:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    return result
