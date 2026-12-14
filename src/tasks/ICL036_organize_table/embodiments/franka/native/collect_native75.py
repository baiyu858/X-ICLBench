"""Resumable 75 clean + 75 hard collector; successful episodes alone fill quotas."""
import argparse,copy,datetime,fcntl,hashlib,json,os,random,shutil,signal,subprocess,sys,time
from pathlib import Path
TASK=Path(__file__).resolve().parent
P=TASK.parents[2]
HARDWARE=TASK.parent/'franka_config/franka.yml'
STYLES=['red_white_diamond','sage_white_woven','yellow_white_woven','beige','purple','blue']

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def prepare(root):
 from native_collection_variation import make_texture
 if (root/'plan.json').exists():raise FileExistsError('Plan already exists; resume instead')
 root.mkdir(parents=True,exist_ok=True)
 for name in ['specs','textures','source','logs']:(root/name).mkdir(exist_ok=True)
 base=json.loads((TASK/'configs/native_initial_layout.json').read_text())
 randomization=json.loads((TASK/'configs/robodojo_organize_table_randomization.json').read_text())
 inventory=json.loads((TASK/'configs/clutter_inventory_episode039.json').read_text())
 pool=[]
 for o in inventory['assets']:
  if max(o['extents_m'][:2])>.13:continue
  o=copy.deepcopy(o)
  suffix=o['usd'].split('/native_tasks/',1)[-1]
  o['usd']='/data0/kangning/workspace/ICL036_organize_table_v13_fixedanchors_50mm_20261115/icl053/native_tasks/'+suffix
  if not Path(o['usd']).is_file():continue
  if digest(o['usd'])!=o['asset_sha256']:continue
  pool.append(o)
 if len(pool)<6:raise RuntimeError('Insufficient approved ICL053 clutter assets')
 for style in STYLES:make_texture(style,root/'textures'/f'{style}.png')
 for p in TASK.glob('*.py'):
  if p.name not in {'icl036_parallel_scheduler.py','icl036_parallel_worker.py'}:shutil.copy2(p,root/'source'/p.name)
 shutil.copy2(TASK/'runtime_entry.sh',root/'source'/'runtime_entry.sh')
 for n in ['native_initial_layout.json','clutter_inventory_episode039.json','collection_protocol.json','native_keyboard_alignment.json','robodojo_organize_table_randomization.json']:shutil.copy2(TASK/'configs'/n,root/'source'/n)
 rows=[]
 for i in range(1,76):
  for split in ('clean','hard'):
   row=dict(episode_id=i,split=split,state='pending',accepted_path=None,attempts=[])
   for attempt in range(1,4):
    seed=36111100+(100000 if split=='hard' else 0)+i*101+attempt;rr=random.Random(seed);settings=copy.deepcopy(base)
    settings.pop('bowl_front_region',None)
    settings['coordinate_frame']='Table'
    settings['episode_seed']=seed
    settings['positions_xy_m']={}
    settings['initial_object_yaw_deg']={}
    for label,ranges in randomization['items'].items():
     x_range=ranges.get('franka_x_m',ranges['x_m'])
     y_range=ranges.get('franka_y_m',ranges['y_m'])
     settings['positions_xy_m'][label]=[round(rr.uniform(*(x_range if axis=='x' else y_range)),5) for axis in ('x','y')]
     settings['initial_object_yaw_deg'][label]=round(rr.uniform(*ranges['yaw_deg']),5)
    settings['fixture_positions_xy_m']={}
    for label,ranges in randomization['fixture_ranges_m'].items():
     if label in {'drawer','monitor'}:continue
     offset=base.get('fixture_offsets_xy_m',{}).get(label,[0.0,0.0])
     settings['fixture_positions_xy_m'][label]=[round(rr.uniform(*ranges[axis+'_m'])+offset[index],5) for index,axis in enumerate(('x','y'))]
    spec=dict(task='ICL036_organize_table',episode_id=i,split=split,attempt=attempt,seed=seed,layout_id=0,randomization_profile='robodojo_organize_table',randomization_source=randomization['source'],layout_settings=settings,clutter=[])
    if split=='hard':
     spec.update(table_style=STYLES[(i-1)%6],table_texture=str(root/'textures'/f'{STYLES[(i-1)%6]}.png'),light_rgb=rr.choice([[1.,.88,.88],[.88,1.,.88],[.88,.90,1.]]),light_intensity_factor=round(rr.uniform(.8,1.2),4),background_rgb=[round(rr.uniform(.18,.65),4) for _ in range(3)])
     selected=rr.sample(pool,3)
     for o,(x,y) in zip(selected,[(.56,.14),(.56,.30),(.56,.46)]):
      o=copy.deepcopy(o);o['xy']=[round(x+rr.uniform(-.012,.012),5),round(y+rr.uniform(-.015,.015),5)];spec['clutter'].append(o)
    sp=root/'specs'/f'{split}_{i:03d}_attempt_{attempt:02d}.json';row['attempts'].append(dict(spec=str(sp),specification=spec,state='pending',seed=seed))
   rows.append(row)
 plan=dict(task='ICL036_organize_table',quota={'clean':75,'hard':75},created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),hardware_path=str(HARDWARE),hardware_sha256=digest(HARDWARE),source_hashes={**{p.name:digest(p) for p in TASK.glob('*.py') if p.name not in {'icl036_parallel_scheduler.py','icl036_parallel_worker.py'}},'runtime_entry.sh':digest(TASK/'runtime_entry.sh'),'configs/robodojo_organize_table_randomization.json':digest(TASK/'configs/robodojo_organize_table_randomization.json')},clutter_inventory_sha256=digest(TASK/'configs/clutter_inventory_episode039.json'),base_layout_settings=base,provenance=dict(strategy='verified fast v6',pilot_seed=36111202,pilot_expert_sha256='c9ac73427133d9bb3a7759a81b9b363196f45ae593888accb996c2284f47453d',randomization_profile='robodojo_organize_table',randomization_config_sha256=digest(TASK/'configs/robodojo_organize_table_randomization.json'),franka_layout_adaptation='Keep drawer and monitor fixed at native Franka reference positions. Interpolate the two anchor displacement vectors across X for object positions, then enforce collision and Franka reachability checks; retain 10 mm grasp waypoint tolerance and 25 mm physical lift verification.',formal_quota_credit_for_pilot=False),episodes=rows)
 write(root/'plan.json',plan);write(root/'status.json',dict(state='prepared',accepted={'clean':0,'hard':0},total=150))
 return plan

def accept(run,final,spec):
 report=json.loads((run/'result.json').read_text())
 if report.get('error') or not report.get('task_success') or not report.get('pilot_success') or not report.get('parquet_validation',{}).get('passed'):
  details=report.get('error') or report.get('failure_reason') or report.get('failure_stage') or 'task_success/pilot_success/parquet checks did not pass'
  raise ValueError('Physical / synchronized data checks failed: '+str(details)[:800])
 episode=Path(report['episode_directory']);files=['video.mp4','video_left_wrist.mp4','video_right_wrist.mp4','video_left_front.mp4','video_right_front.mp4','depth.parquet','joint.parquet','ee_pose.parquet','ee_delta.parquet','action.parquet','camera_pose.parquet','source_layout.json','provenance.json','video_frames.jsonl']
 if any(not (episode/n).is_file() or (episode/n).stat().st_size==0 for n in files):raise ValueError('Required recording files missing')
 # Independent CPU real-support and full video-decode audit; no GPU application.
 command=['bash',str(TASK/'runtime_entry.sh'),str(TASK/'validate_native_tableware_demo.py'),'--run-root',str(run),'--episode',str(episode)]
 v=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=600)
 if v.returncode:
  diagnostic=' '.join(v.stdout.split())[-1200:]
  raise ValueError('Independent support/video audit failed: '+(diagnostic or f'exit code {v.returncode}'))
 shutil.copy2(run/'result.json',episode/'result.json')
 shutil.copy2(run/'episode_spec_used.json',episode/'episode_spec_used.json')
 # T32 conversion follows the independent audit because that audit refreshes result.json.
 import importlib
 sys.path.insert(0,str(TASK.parent))
 adapter=importlib.import_module('franka_config.t32_json')
 adapter.align_episode(episode)
 json_report=adapter.validate_json(episode)
 write(episode/'t32_json_validation.json',json_report)
 # Preserve raw native report plus acceptance provenance in the final directory.
 write(episode/'collection_acceptance.json',dict(accepted=True,split=spec['split'],episode_id=spec['episode_id'],seed=spec['seed'],attempt=spec['attempt'],run_root=str(run),physical_task_checks=True,synchronized_modalities=True,independent_support_video_audit=True,t32_public_json=json_report,accepted_at=datetime.datetime.now(datetime.timezone.utc).isoformat()))
 final.parent.mkdir(parents=True,exist_ok=True)
 if final.exists() or final.is_symlink():raise FileExistsError(final)
 shutil.copytree(run/'code',episode/'code',dirs_exist_ok=True)
 shutil.move(str(episode),str(final))
 episode.symlink_to(final,target_is_directory=True)
 return report

def retain_failed_head_video(run):
 run=Path(run)
 candidates=list(run.rglob('video.mp4'))
 head=candidates[0] if len(candidates)==1 else None
 if head is not None and not head.resolve().is_relative_to(run.resolve()):head=None
 for path in sorted(run.rglob('*'),key=lambda p:len(p.parts),reverse=True):
  if path==head:continue
  if path.is_file() or path.is_symlink():path.unlink()
  elif path.is_dir() and not any(path.iterdir()):path.rmdir()
 if head is not None and head != run/'video.mp4':
  head.replace(run/'video.mp4')
  for path in sorted(run.rglob('*'),key=lambda p:len(p.parts),reverse=True):
   if path.is_dir() and not any(path.iterdir()):path.rmdir()
 if run.is_dir() and not any(run.iterdir()):run.rmdir()

def register_failure_retention(root):
 sys.path.insert(0,'/data0/kangning/workspace/ICL036_organize_table_v13_fixedanchors_50mm_20261115')
 import failure_retention
 root=Path(root).resolve()
 with (failure_retention.CONTROL/'batches.register.lock').open('a') as gate:
  fcntl.flock(gate,fcntl.LOCK_EX)
  registry=failure_retention.read(failure_retention.REGISTRY)
  batches=registry.setdefault('batches',[])
  existing=next((b for b in batches if Path(b['root'])==root),None)
  if existing is None:
   batches.append(dict(task='036_parallel',root=str(root),adapter='slots',jobs='slot_status',head_video='video.mp4',log_suffixes=['.log'],head_mapping_source='native_tableware_expert.py:69 cam_head; failed head relocated byte-for-byte to attempt root video.mp4'))
   failure_retention.atomic(failure_retention.REGISTRY,registry)
  elif existing.get('adapter')!='slots' or existing.get('head_video')!='video.mp4':
   raise ValueError('Conflicting failure-retention registration: '+str(root))
 failure_retention.ensure_service()
 return failure_retention

def close_failed_attempt(root,out,row,log):
 retain_failed_head_video(out)
 register_failure_retention(root).record_closed_failure(root,out,row['episode_id'],log=log)

def run(root,gpu):
 root=root.resolve()
 for name in ('logs','attempts'):(root/name).mkdir(parents=True,exist_ok=True)
 register_failure_retention(root)
 lock=(root/'collector.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 plan=json.loads((root/'plan.json').read_text());status_path=root/'status.json'
 def status(state,**extra):
  counts={s:sum(e['state']=='accepted' and e['split']==s for e in plan['episodes']) for s in ('clean','hard')}
  write(status_path,dict(state=state,accepted=counts,total=150,gpu=gpu,host=os.uname().nodename,updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),**extra));print(state,counts,extra,flush=True)
 def check_sources():
  if digest(HARDWARE)!=plan['hardware_sha256']:return 'Public Franka configuration changed'
  for n,h in plan['source_hashes'].items():
   if digest(TASK/n)!=h:return 'Collection source changed: '+n
  return None
 for row in plan['episodes']:
  if row['state']=='accepted':continue
  reason=check_sources()
  if reason:status('paused_config_changed',reason=reason);return 75
  final=root/'accepted'/row['split']/f"episode_{row['episode_id']:03d}"
  if final.exists() or final.is_symlink():status('paused_existing_output',path=str(final));return 75
  for attempt in row['attempts']:
   if attempt['state']=='failed':continue
   spec=attempt.get('specification') or json.loads(Path(attempt['spec']).read_text())
   if not Path(attempt['spec']).exists():write(Path(attempt['spec']),spec)
   name=f"{row['split']}_{row['episode_id']:03d}_attempt_{spec['attempt']:02d}";out=root/'attempts'/name;log=root/'logs'/f'{name}.log'
   if out.exists():status('paused_incomplete_attempt',path=str(out),reason='Review interrupted attempt before resume');return 75
   if shutil.disk_usage(P).free<25*1024**3:status('paused_disk',free_gib=shutil.disk_usage(P).free/1024**3);return 75
   command=['/data0/ouziyi/miniconda3/envs/RoboDojo/bin/python','-S',str(P/'bin/autodl-resource-run'),'--gpu',str(gpu),'--reserve-ram-gib','20','--min-gpu-free-mib','24576','--','bash',str(TASK/'runtime_entry.sh'),'-u','native_tableware_demo.py','--gpu',str(gpu),'--execute','--seed',str(spec['seed']),'--episode-spec',attempt['spec'],'--out',str(out)]
   status('running',episode=row['episode_id'],split=row['split'],attempt=spec['attempt'],output=str(out),log=str(log))
   with log.open('w') as f:
    child=subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,cwd='/tmp')
    def stop(sig,_):
     os.killpg(child.pid,signal.SIGTERM);raise SystemExit(128+sig)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:rc=child.wait(timeout=3600)
    except subprocess.TimeoutExpired:
     os.killpg(child.pid,signal.SIGTERM)
     try:child.wait(timeout=30)
     except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
     rc=124
   if rc==75:
    status('paused_resources',exit_code=rc,log=str(log),measurements=log.read_text(errors='replace')[-1600:])
    close_failed_attempt(root,out,row,log);return 75
   try:
    if rc:
     lines=log.read_text(errors='replace').splitlines()
     diagnostic=' '.join(lines[-12:])[-1200:]
     raise RuntimeError(f'Runtime exit code {rc}: {diagnostic or "no runtime diagnostic"}')
    report=accept(out,final,spec);attempt.update(state='accepted',output=str(out));row.update(state='accepted',accepted_path=str(final),frames=report['frames'])
    write(root/'plan.json',plan);status('episode_accepted',episode=row['episode_id'],split=row['split'],output=str(final));break
   except Exception as exc:
    attempt.update(state='failed',error=str(exc),output=str(out));write(root/'plan.json',plan);status('attempt_failed',episode=row['episode_id'],split=row['split'],error=str(exc))
    close_failed_attempt(root,out,row,log)
  if row['state']!='accepted':status('paused_repair_needed',episode=row['episode_id'],split=row['split'],reason='Three attempts failed; no failed data counted');return 1
 status('complete');return 0

def main():
 a=argparse.ArgumentParser(__doc__);a.add_argument('--root',type=Path,required=True);a.add_argument('--prepare',action='store_true');a.add_argument('--gpu',type=int);args=a.parse_args()
 if args.prepare:prepare(args.root);print('Prepared',args.root);return 0
 if args.gpu is None:a.error('--gpu required for collection')
 return run(args.root,args.gpu)
if __name__=='__main__':raise SystemExit(main())
