import json,hashlib,time
from pathlib import Path
from refresh_inventory import save
T=Path(__file__).resolve().parents[1];old=Path('/root/ljx-f/sim_migration_20261123/handoff_originals/extracted/root/autodl-tmp/ljx-f/fs_mirror/official/ICL005_beat_block_hammer')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
proof=[];rows=[];deps=[]
for split in ['clean','hard']:
 existing={x['name'] for x in json.loads((T/'reports'/('live_franka_'+split+'_listing.json')).read_text())}
 for src in sorted((T/'source/x5'/split).iterdir()):
  if not src.is_dir():continue
  for p in src.glob('*.json'):
   if p.name in ['listing.json','video_clocks.json']:continue
   q=old/'source/x5'/split/src.name/p.name;proof.append(dict(path=str(p),sha256=sha(p),legacy_match=q.is_file() and sha(p)==sha(q)))
  n=int(src.name[-3:]);clock=json.loads((src/'video_clocks.json').read_text())['video.mp4'];out=f'episode_{n:03d}'
  row=dict(source_episode=split+'/'+src.name,source_number=n,source_path='/nas/ouziyi/datasets/sim/ICL005_beat_block_hammer/'+split+'/'+src.name,source_video=clock,source_layout_sha256=sha(src/'official_layout.json'),franka_limit_s=clock['duration_s']+4,output_episode=split+'/'+out,existing_path='/nas/ouziyi/datasets/sim_franka/ICL005_beat_block_hammer/'+split+'/'+out if out in existing else None,action='audit_existing' if out in existing else 'collect_missing',status='audit_pending' if out in existing else 'pending')
  rows.append(row)
  if split=='hard':
   hard=json.loads((src/'hard_scene.json').read_text())
   for item in hard['distractors']:
    a=item['asset'];p=Path(a['resolved_path'])
    if not p.is_file():p=T/'assets/shared/recovered'/a['id']/'object.usdc'
    assert p.is_file() and sha(p)==a['sha256'],p
    for rel,h in a.get('dependencies',{}).items():assert sha(Path(a['catalog_directory'])/rel)==h
    deps.append(dict(source=row['source_episode'],id=a['id'],path=str(p),sha256=a['sha256']))
assert len(rows)==150 and all(x['legacy_match'] for x in proof)
save(T/'reports/current_source_binding.json',dict(passed=True,checked_unix=time.time(),rows=proof,dependencies=deps))
save(T/'reports/source_output_mapping.json',dict(policy='current_flow_audit_existing_missing_only_no_overwrite_20261124',rows=rows))
print('sources',len(rows),'source records',len(proof),'hard dependencies',len(deps),'missing',sum(r['action']=='collect_missing' for r in rows));print('sample',next(r['source_episode'] for r in rows if r['action']=='collect_missing'))
