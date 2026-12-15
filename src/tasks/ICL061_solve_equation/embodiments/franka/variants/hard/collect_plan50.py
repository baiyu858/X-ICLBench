"""Bounded, resumable ICL061 clean or paired collection."""
import argparse,csv,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
sys.path.insert(0,'/data0/ouziyi/workspace/Ego2SimSkill/baselines/WLA/robodojo')
from franka_config import load_config
PYTHON=os.environ.get('ROBODOJO_PYTHON','/data0/ouziyi/miniconda3/envs/RoboDojo/bin/python')

def write(path,value):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)

def validate_and_publish(attempt,row,dest):
 import imageio.v2 as io
 import numpy as np
 import pyarrow.parquet as pq
 r=json.loads((attempt/'result.json').read_text())
 if not r.get('robot_task_success') or r.get('official_reward')!=1 or r.get('status')!='completed':raise ValueError(r.get('error','Task did not pass'))
 if r.get('cleanup_errors'):raise ValueError('Output cleanup failed')
 if row.get('forbidden_regions_xy_m'):
  from icl061_exclusion import REGIONS,validate_hard_scene
  if row['forbidden_regions_xy_m']!=list(REGIONS) or r.get('forbidden_regions_xy_m')!=list(REGIONS):
   raise ValueError('Forbidden-region policy mismatch')
  if row['split']=='hard':validate_hard_scene(json.loads((attempt/'hard_scene.json').read_text()))
 if row.get('candidate_visibility_policy')=='all_loose_above_equation_v1':
  from icl061_exclusion import validate_visible_candidates
  validate_visible_candidates(json.loads(Path(row['layout']).read_text()),row['selected_label'])
  if not r.get('head_projection',{}).get('passed'):
   raise ValueError('Head-camera candidate projection missing')
 if row.get('camera_stand')=='icl010_v21_camera_stand':
  stand=r.get('camera_stand') or {}
  if (stand.get('source_sha256')!=row.get('camera_stand_source_sha256')
      or stand.get('code_sha256')!=row.get('camera_stand_code_sha256')
      or stand.get('usd')!='/data0/ouziyi/workspace/RoboDojo/Assets/Object/RoboDojo/Geometry/camera_stand/00000/object.usd'
      or set(stand.get('stage_prims',[]))!={
          '/World/CameraStand','/World/CameraStandTopMount','/World/CameraStandClamp'}):
   raise ValueError('ICL010 camera stand missing or incomplete')
 if row.get('equation_support')=='yanting_single_white_sheet_v1':
  sheet=r.get('equation_support') or {}
  asset=attempt/'equation_support.usd'
  pads=[obj for group in json.loads(Path(row['layout']).read_text())['Geometry'].values()
        for obj in group if str(obj.get('label','')).startswith('mat')]
  expected_width=(len(pads)-1)*.085+.10
  if (not asset.is_file() or hashlib.sha256(asset.read_bytes()).hexdigest()!=sheet.get('sha256')
      or sheet.get('source_code_sha256')!='498df859b9c023c222190ad7e1288170567c8e8c1ae6e327c95a563888e2cc28'
      or sheet.get('hidden_pad_count')!=len(pads)
      or abs(sheet.get('visual_width_m',0)-expected_width)>1e-8
      or abs(sheet.get('visual_depth_m',0)-.20)>1e-8
      or not sheet.get('official_pad_colliders_retained')):
   raise ValueError('Yanting white equation sheet missing or wrong size')
 if row['split']=='hard':
  hard=json.loads((attempt/'hard_scene.json').read_text())
  frozen=row.get('shared_hard')
  from shared_runtime.hard_scene import POLICY_VERSION
  if not frozen or hard.get('status')!='applied' or hard.get('policy_version')!=POLICY_VERSION:
   raise ValueError('Shared Hard scene was not applied')
  if frozen.get('policy_version') != POLICY_VERSION:
   r['hard_policy_migration']={'planned':frozen.get('policy_version'),'applied':POLICY_VERSION}
  if hard['config']['clutter_pool_sha256']!=frozen['pool_sha256'] or hard['catalog']['sha256']!=frozen['catalog_sha256']:
   raise ValueError('Shared Hard clutter pool/catalog mismatch')
  if len(hard['distractors']) not in (9,10,11) or any(abs(d['scale']-1.)>1e-8 for d in hard['distractors']):
   raise ValueError('Shared Hard distractor count or physical scale mismatch')
  if abs(hard['placement']['tabletop_z']-frozen['tabletop_z'])>1e-8:
   raise ValueError('Shared Hard table height mismatch')
  if hard['lighting_generalization']['episode_index']!=frozen['episode_index']:
   raise ValueError('Shared Hard lighting episode mismatch')
  if row.get('head_visible_clutter_policy')=='shared_assets_head_perimeter_v1':
   view=hard.get('head_visible_clutter') or {}
   ids={item['asset']['id'] for item in hard['distractors']}
   if (view.get('policy')!=row['head_visible_clutter_policy']
       or view.get('count')!=len(hard['distractors'])
       or view.get('total')!=len(hard['distractors'])
       or set(view.get('assets',{}))!=ids
       or not view.get('original_scale')
       or any(item['visible_fraction']<.80 for item in view['assets'].values())):
    raise ValueError('Hard clutter is not fully visible in head-camera projection')
 n=r['frames'];fps=r['fps'];videos={}
 if fps != 30:raise ValueError(f'ICL061 requires 30 FPS, got {fps}')
 files=list(attempt.glob('*.mp4'))
 expected_videos={'video.mp4','video_left_wrist.mp4','video_right_wrist.mp4',
                  'video_left_front.mp4','video_right_front.mp4'}
 if {f.name for f in files}!=expected_videos:raise ValueError('Expected standard five camera streams')
 # Drop the renderer warmup frame so every RGB frame matches one recorded action.
 for f in files:
  reader=io.get_reader(str(f));meta=reader.get_meta_data();count=reader.count_frames();reader.close()
  if count!=n+1 or abs(meta['fps']-fps)>1e-6:raise ValueError('Video/state timeline mismatch')
  tmp=f.with_name('trim_'+f.name)
  cmd=['ffmpeg','-y','-v','error','-i',str(f),'-vf','trim=start_frame=1,setpts=PTS-STARTPTS',
       '-an','-r',str(fps),'-c:v','libx264','-preset','fast','-crf','18',str(tmp)]
  # Use bundled ffmpeg when the host has none.
  import imageio_ffmpeg
  cmd[0]=imageio_ffmpeg.get_ffmpeg_exe();subprocess.run(cmd,check=True,timeout=120)
  rr=io.get_reader(str(tmp));output_fps=rr.get_meta_data()['fps'];actual=sum(1 for _ in rr);rr.close()
  if actual!=n or abs(output_fps-30)>1e-6:raise ValueError('Trimmed video frame count/FPS mismatch')
  tmp.replace(f);videos[f.name]={'frames':n,'fps':fps}
 modalities=json.loads((attempt/'modalities.json').read_text())
 if modalities.get('format')!='icl061_shared_five_camera_franka_v1' or modalities.get('frames')!=n or modalities.get('fps')!=30:
  raise ValueError('Missing or invalid common five-camera modality metadata')
 cameras={'cam_head','cam_left_wrist','cam_right_wrist','cam_left_front','cam_right_front'}
 if set(modalities['cameras'])!=cameras:raise ValueError('Incomplete camera metadata')
 index=[json.loads(line) for line in (attempt/'video_frames.jsonl').read_text().splitlines()]
 if len(index)!=n or [item['frame_idx'] for item in index]!=list(range(n)):
  raise ValueError('Video/Parquet frame index mismatch')
 expected_times=np.arange(n)/30
 if not np.allclose([item['timestamp'] for item in index],expected_times,atol=1e-9):
  raise ValueError('Video timestamps are not 30 FPS')
 tables={name:pq.read_table(attempt/(name+'.parquet')) for name in ('joint','ee_pose','ee_delta','action')}
 for name,table in tables.items():
  if table.num_rows!=n or table['frame_idx'].to_pylist()!=list(range(n)) or not np.allclose(table['timestamp'].to_numpy(),expected_times,atol=1e-9):
   raise ValueError(f'{name}: frame/timestamp mismatch')
  if any(col.null_count for col in table.columns):raise ValueError(f'{name}: null values')
 for side in ('left','right'):
  for name,prefix,count in (
      ('joint',f'{side}_arm_joint_states_',7),('joint',f'{side}_ee_joint_states_',2),
      ('ee_pose',f'{side}_arm_joint_state_ee_pose_absolute_',7),
      ('ee_delta',f'{side}_arm_joint_state_ee_delta_cartesian_',6),
      ('action',f'{side}_joint_target_',9)):
   if any(prefix+str(i) not in tables[name].column_names for i in range(count)):
    raise ValueError(f'{name}: incomplete {side} Franka fields')
  pose=np.column_stack([tables['ee_pose'][f'{side}_arm_joint_state_ee_pose_absolute_{i}'].to_numpy() for i in range(7)])
  delta=np.column_stack([tables['ee_delta'][f'{side}_arm_joint_state_ee_delta_cartesian_{i}'].to_numpy() for i in range(6)])
  if not np.isfinite(pose).all() or not np.isfinite(delta).all() or not np.allclose(np.linalg.norm(pose[:,3:],axis=1),1.,atol=1e-4):
   raise ValueError(f'{side}: invalid EE poses/deltas')
  from scipy.spatial.transform import Rotation
  rotation=Rotation.from_quat(pose[:,[4,5,6,3]])
  expected=np.zeros_like(delta);expected[1:,:3]=np.diff(pose[:,:3],axis=0)
  expected[1:,3:]=(rotation[1:]*rotation[:-1].inv()).as_rotvec()
  if not np.allclose(delta,expected,atol=1e-6):raise ValueError(f'{side}: EE delta is not measured pose difference')
 seen={name:set() for name in cameras}
 depth_file=pq.ParquetFile(attempt/'depth.parquet')
 for batch in depth_file.iter_batches(batch_size=16):
  for item in batch.to_pylist():
   name,frame=item['cam_name'],item['frame_idx']
   if name not in cameras or frame in seen[name] or not 0<=frame<n:
    raise ValueError('Duplicate or unknown depth frame')
   if (item['depth_width'],item['depth_height'])!=(640,480) or item['depth_dtype']!='uint16_le' or item['depth_scale_m']!=.001 or not item['aligned_depth_to_color'] or len(item['depth_data'])!=640*480*2 or item['depth_nbytes']!=640*480*2:
    raise ValueError('Invalid depth frame encoding/dimensions')
   if not np.frombuffer(item['depth_data'],dtype='<u2').any():raise ValueError('Empty depth frame')
   seen[name].add(frame)
 if any(ids!=set(range(n)) for ids in seen.values()):raise ValueError('Missing five-camera depth frames')
 poses=pq.read_table(attempt/'camera_pose.parquet')
 if poses.num_rows!=5*n:raise ValueError('Missing camera pose rows')
 for item in poses.to_pylist():
  if item['cam_name'] not in cameras or not 0<=item['frame_idx']<n or len(item['camera_to_world'])!=16:
   raise ValueError('Invalid camera pose')
 replay=dict(task='ICL061_solve_equation',split=row['split'],episode_id=row['episode_id'],
             sim_seed=r['sim_seed'],layout=row['layout'],layout_sha256=row['layout_sha256'],
             franka_config_sha256=row['franka_config_sha256'],
             hard_scene=row.get('shared_hard'),
             applied_hard_policy_version=hard['policy_version'] if row['split']=='hard' else None,
             applied_hard_scene_file='hard_scene.json' if row['split']=='hard' else None)
 write(attempt/'replay.json',replay)
 r.update(accepted=True,split=row['split'],episode_id=row['episode_id'],episode_name=row['episode_name'],
    dataset_validation={'task_reward':True,'dual_arm_state':True,'five_rgb_streams':True,'five_depth_streams':True,
                        'joint_ee_pose_ee_delta_parquet':True,'frames':n,'warmup_removed':True,
                        'shared_hard_scene':row['split']=='hard'},
    collection_scope='five RGB MP4, five-camera depth Parquet, Franka joint/EE/action and camera pose Parquet')
 write(attempt/'result.json',r)
 for f in list(attempt.glob('ICL061_episode_000*')):
  name=f.name.replace('ICL061_episode_000',row['episode_name'],1)
  if f.name!=name:f.rename(f.with_name(name))
 write(attempt/(row['episode_name']+'.json'),r)
 dest.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(attempt),str(dest))
 return r

def main():
 p=argparse.ArgumentParser(__doc__);p.add_argument('--plan-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
 p.add_argument('--only-split',choices=('clean','hard'),help='Collect only one split while preserving the other split')
 p.add_argument('--pilot-only',action='store_true',help='Run episode 000 of the selected split only')
 p.add_argument('--max-workers',type=int,default=2)
 p.add_argument('--gpu-allowlist',help='Comma-separated physical GPU indices for this split')
 p.add_argument('--remote-shared-gpu',action='store_true',
                help='On the new server, allow GPU sharing with >=32 GiB free and omit the old Unix-user RSS cap')
 p.add_argument('--allow-shared-gpu',action='store_true',
                help='Allow an occupied GPU when enough memory remains; keep this host resource guard')
 p.add_argument('--thirty-gib-headroom',action='store_true',
                help='On zyserver, use 30 GiB below host and memoryguard limits')
 p.add_argument('--max-attempts',type=int,default=4)
 a=p.parse_args()
 if a.pilot_only and not a.only_split:p.error('--pilot-only requires --only-split')
 if not 1<=a.max_workers<=2:p.error('--max-workers must be 1 or 2')
 if a.max_attempts<1:p.error('--max-attempts must be positive')
 allowed_gpus={int(x) for x in a.gpu_allowlist.split(',')} if a.gpu_allowlist else None
 plan=a.plan_dir.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
 rows=json.loads((plan/'plan.json').read_text());manifest=json.loads((plan/'manifest.json').read_text())
 clean_ids=sorted(row['episode_id'] for row in rows if row['split']=='clean')
 hard_ids=sorted(row['episode_id'] for row in rows if row['split']=='hard')
 if (clean_ids not in (list(range(25)),list(range(75)))
     or hard_ids not in ([],list(range(25)))):
  raise ValueError('ICL061 Franka episodes must be 25 paired or 75 clean, numbered from 000')
 if not hard_ids and a.only_split!='clean':
  raise ValueError('A clean-only plan requires --only-split clean')
 if len(rows) not in (25,50,75) or (hard_ids and len(clean_ids)!=25):
  raise ValueError('ICL061 Franka scope is 25 clean + 25 hard or 75 clean only')
 load_config()  # Re-read the shared Franka defaults on every launch.
 frozen_common=load_config(plan/'franka_config_input.yml')
 if frozen_common['_sha256']!=manifest['common_config_sha256']:
  raise ValueError('Frozen Franka config differs from plan; rebuild before collection')
 if hashlib.sha256((plan/'plan.json').read_bytes()).hexdigest()!=manifest['plan_sha256']:raise ValueError('Plan hash mismatch')
 if hashlib.sha256((HERE/'configs/franka_grasp.yml').read_bytes()).hexdigest()!=manifest['grasp_config_sha256']:raise ValueError('Motion config differs from plan')
 for row in rows:
  if hashlib.sha256(Path(row['layout']).read_bytes()).hexdigest()!=row['layout_sha256']:raise ValueError('Layout hash mismatch')
 if a.only_split:rows=[row for row in rows if row['split']==a.only_split]
 if a.pilot_only:rows=[row for row in rows if row['episode_id']==0]
 state_path=out/'batch_status.json';states=json.loads(state_path.read_text()) if state_path.exists() else {}
 for row in rows:states.setdefault(row['output_relpath'],{'status':'pending','attempts':0})
 logdir=out/'logs';logdir.mkdir(exist_ok=True)
 active={};gate='hard/ICL061_episode_000' if a.only_split!='clean' else None
 # Hard pilot must pass before releasing remaining episodes.
 order=sorted(rows,key=lambda r:(r['output_relpath']!=gate,r['split'],r['episode_id']))
 keys={r['output_relpath'] for r in rows}
 while True:
  busy={v['gpu'] for v in active.values()}
  for key,v in list(active.items()):
   if v['process'].poll() is None:
    if time.time()-v['start']>1800:v['process'].terminate()
    continue
   v['log'].close();row=v['row'];st=states[key]
   try:
    result=validate_and_publish(v['attempt'],row,out/key);st.update(status='passed',frames=result['frames'],output=str(out/key))
    print('PASS',key,flush=True)
   except Exception as exc:
    st.update(status='failed' if st['attempts']>=a.max_attempts else 'pending',error=str(exc));print('FAIL',key,str(exc),flush=True)
   del active[key]
  gate_failed=gate is not None and states[gate]['status']=='failed'
  if gate_failed:
   write(state_path,states)
   write(out/'progress.json',{'total':len(rows),'passed':sum(states[k]['status']=='passed' for k in keys),'failed':1,'running':[],
       'hard_pilot_passed':False,'status':'stopped_hard_pilot_failed','root':str(out)})
   raise RuntimeError('Hard pilot failed after the configured retries; remaining collection not started')
  pending=[r for r in order if states[r['output_relpath']]['status']=='pending' and r['output_relpath'] not in active]
  if gate is not None and states[gate]['status']!='passed':pending=[r for r in pending if r['output_relpath']==gate]
  resource_note=None
  if pending and len(active)<a.max_workers:
   # A large free-memory number alone can still describe a GPU occupied by
   # another Isaac job. Wait for a genuinely idle card before launching.
   data=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.free,utilization.gpu',
                                 '--format=csv,noheader,nounits'],text=True)
   eligible=[]
   for line in data.splitlines():
    try:i,used,free,util=map(int,line.split(','))
    except ValueError:continue
    if (i not in busy and free>=12288 and
        (a.remote_shared_gpu or a.allow_shared_gpu or (used<=4096 and util<=10)) and
        (allowed_gpus is None or i in allowed_gpus)):eligible.append((free,i))
   meminfo=Path('/proc/meminfo').read_text()
   available_kib=int(next(line.split()[1] for line in meminfo.splitlines()
                          if line.startswith('MemAvailable:')))
   user_rss_kib=sum(int(value) for value in subprocess.check_output(
       ['ps','-U',str(os.getuid()),'-o','rss='],text=True).split())
   cgroup_remaining_gib=float('inf')
   if a.remote_shared_gpu:
    cgroup=Path('/sys/fs/cgroup')
    cgroup_limit=(cgroup/'memory.max').read_text().strip()
    cgroup_remaining_gib=(float('inf') if cgroup_limit=='max' else
                          (int(cgroup_limit)-int((cgroup/'memory.current').read_text()))/1024**3)
   host_floor=30 if a.thirty_gib_headroom else (32 if a.remote_shared_gpu else 48)
   account_ceiling=70 if a.thirty_gib_headroom else 65
   if (available_kib<host_floor*1024*1024
       or (not a.remote_shared_gpu and user_rss_kib>account_ceiling*1024*1024)
       or (a.remote_shared_gpu and cgroup_remaining_gib<(30 if a.thirty_gib_headroom else 52))):
    eligible=[];resource_note='paused_resource_guard'
   elif not eligible:
    resource_note='waiting_for_idle_gpu'
   if eligible:
    gpu=max(eligible)[1];row=pending[0];key=row['output_relpath'];st=states[key];st['attempts']+=1
    attempt=out/'attempts'/row['split']/(row['episode_name']+f"_try{st['attempts']:02d}")
    attempt.parent.mkdir(parents=True,exist_ok=True)
    log=(logdir/(row['split']+'_'+row['episode_name']+f"_try{st['attempts']:02d}.log")).open('w')
    layout=json.loads(Path(row['layout']).read_text())
    objects={obj.get('label'):obj for group in layout['Rigid'].values() for obj in group}
    xy=objects[row['selected_label']]['default_pos']
    import yaml
    common=yaml.safe_load((plan/'franka_config_input.yml').read_text())
    first_arm=min(('left','right'),key=lambda name:sum((xy[i]-common['robot']['arms'][name]['base_pos'][i])**2 for i in (0,1)))
    chosen_arm=first_arm if st['attempts']%2==1 else ('right' if first_arm=='left' else 'left')
    cmd=[PYTHON,'-u',str(HERE/'icl061_demo.py'),'--plan',str(plan/'plan.json'),'--case',f"{row['split']}:{row['episode_id']:03d}",
      '--layout',row['layout'],'--out',str(attempt),'--gpu',str(gpu),'--franka-config',str(plan/'franka_config_input.yml'),
      '--active-arm',chosen_arm]
    if a.thirty_gib_headroom:
     cmd=[sys.executable,str(HERE/'work/icl061_resource_run30.py'),
          '--gpu',str(gpu),'--min-gpu-free-mib','12288',
          *(['--container'] if a.remote_shared_gpu else []),'--',*cmd]
    elif not a.remote_shared_gpu:
     cmd=['/home/kangning/.local/bin/robodojo-resource-run',
          '--gpu',str(gpu),'--reserve-ram-gib','20','--max-user-rss-gib','85',
          '--min-gpu-free-mib','12288','--',*cmd]
    else:
     launcher=os.environ.get('ROBODOJO_REMOTE_LAUNCHER',
         '/root/autodl-fs/kangning/icl010_place_dual_shoes_25504/project/bin/robodojo-resource-run-autodl')
     cmd=[PYTHON,launcher,'--gpu',str(gpu),'--reserve-ram-gib','20',
          '--min-gpu-free-mib','12288','--',*cmd]
    proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    active[key]={'process':proc,'log':log,'gpu':gpu,'row':row,'attempt':attempt,'start':time.time()}
    st.update(status='running',gpu=gpu,pid=proc.pid,log=str(log.name));print('START',key,'GPU',gpu,flush=True)
  write(state_path,states)
  progress={'total':len(rows),'passed':sum(states[k]['status']=='passed' for k in keys),'failed':sum(states[k]['status']=='failed' for k in keys),
   'running':list(active),'hard_pilot_passed':gate is not None and states[gate]['status']=='passed','root':str(out),
   'status':'running' if active else resource_note or ('completed' if not pending else 'pending'),
   'pilot_only':a.pilot_only}
  write(out/'progress.json',progress)
  if resource_note=='paused_resource_guard' and not active:
   print('PAUSED resource guard: host MemAvailable or account RSS threshold; no new episode launched',flush=True)
   break
  if not active and all(states[k]['status'] in ('passed','failed') for k in keys):break
  time.sleep(5)
 print('FINISHED',progress,flush=True)
if __name__=='__main__':main()
