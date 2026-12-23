"""ICL002 hanging mug with dual Franka scene and physical single-arm expert.
Five-camera ICL053 recording structure, seven joints per arm. GPU validation required.
"""
import argparse,json,os,sys,subprocess,traceback,math,time,hashlib
from pathlib import Path
HERE=Path('/root/autodl-tmp/ljx-f/fs_mirror/official/ICL002_hanging_mug/code/project/native_tasks/icl002_hanging_mug_franka_right_fast30_close_smooth')
REPO=Path(os.environ.get('ROBODOJO_ROOT','/data0/ouziyi/workspace/RoboDojo'))
SHARED=Path(os.environ.get('ROBODOJO_SHARED_RUNTIME','/data0/ouziyi/workspace/Ego2SimSkill/baselines/WLA/robodojo'))
T02_PACKAGE=Path(os.environ.get('ICL002_T02_PACKAGE',str(SHARED/'task_packages/T02_hanging_mug')))
sys.path.insert(0,str(HERE.parents[1]))
sys.path.insert(0,os.environ.get("FRANKA_CONFIG_PACKAGE_ROOT",str(HERE.parents[1])))
from hard_support import apply_lighting, spawn_clutter, ClutterGuard
from franka_config import load_task_bundle,save_task_bundle,apply_scene_config,front_specs
from native_tasks.icl002_hanging_mug_franka_layout50.common_profile import capture_clock,resolve_task_asset,select_execution_arm,task_asset_identity,validate_x5_pairing
sys.path[:0]=[str(HERE),str(HERE.parent/'icl010_shoebox_aligned_release_v19'),str(SHARED),str(REPO),str(T02_PACKAGE/'tools')]

wall_started=time.perf_counter()
import yaml
p=argparse.ArgumentParser(__doc__)
p.add_argument('--preview-cameras',action='store_true')
p.add_argument('--config',type=Path,default=HERE/'scene_icl002.yml')
p.add_argument('--franka-config',type=Path)
p.add_argument('--side',choices=['left','right'],default='right')
p.add_argument('--table-style',default='clean',choices=['clean','red_white_diamond','sage_white_woven','yellow_white_woven','beige','purple','blue'])
p.add_argument('--franka-usd',type=Path)
p.add_argument('--asset-root',type=Path)
p.add_argument('--gpu',type=int,default=1);p.add_argument('--graphics-gpu',type=int)
p.add_argument('--episode-id',type=int,default=0);p.add_argument('--seed',type=int,default=0)
p.add_argument('--out',type=Path,required=True);p.add_argument('--preflight',action='store_true')
p.add_argument('--tracking-settle-seconds',type=float,default=8.)
p.add_argument('--motion-backend',choices=['curobo','dls'])
p.add_argument('--reuse-carry-plans',action='store_true')
p.add_argument('--speed-profile',choices=['cautious','balanced'],default='cautious')
p.add_argument('--tracking-stall-seconds',type=float,default=3.)
a=p.parse_args()
if not (math.isfinite(a.tracking_settle_seconds) and math.isfinite(a.tracking_stall_seconds) and a.tracking_settle_seconds>0 and a.tracking_stall_seconds>0):p.error('Tracking time budgets must be positive finite seconds')
from icl010_output import create_output_directory
requested_out=a.out.resolve();a.out=create_output_directory(requested_out)
if a.out!=requested_out:print(f'[OUTPUT] Existing directory preserved: {requested_out}',flush=True)
print(f'[OUTPUT] {a.out}',flush=True)
bundle=load_task_bundle(a.franka_config);common=bundle['common']
common['_task_side_override']=a.side
requested_scene=yaml.safe_load(a.config.read_text())
execution_side,arm_selection=select_execution_arm(requested_scene,common,a.side)
# Hardware initial pose is authoritative in the central franka.yml.
DT,RECORDING_FPS=capture_clock(bundle);common_snapshot=save_task_bundle(a.out,bundle)
print('[FRANKA CONFIG] '+common['_source']+' sha256='+common['_sha256'],flush=True)
SC=apply_scene_config(yaml.safe_load(a.config.read_text()),common,include_table=False);SC.setdefault('motion',{});SC['motion']['backend']=a.motion_backend or SC['motion'].get('backend','curobo');CAM=SC['cameras'];ROB=SC['robots'];TCP=ROB['tcp_offset_m'];GRIP_OPEN=float(ROB['gripper_open_m']);GRIP_CLOSE=float(ROB['gripper_close_m'])
frozen_layout=a.config.with_name('layout.json')
if frozen_layout.is_file():
 frozen=json.loads(frozen_layout.read_text())
 if frozen['scene_sha256']!=hashlib.sha256(a.config.read_bytes()).hexdigest():
  raise RuntimeError('Frozen layout and scene YAML hash mismatch')
 (a.out/'layout.json').write_text(frozen_layout.read_text())
if requested_scene.get('x5_pairing'):
 for filename,hash_key in [('source_layout.json','source_layout_sha256'),('source_scene_metadata.json','source_metadata_sha256')]:
  payload=(a.config.parent/filename).read_bytes()
  if hashlib.sha256(payload).hexdigest()!=requested_scene['x5_pairing'][hash_key]:raise RuntimeError('Paired source snapshot changed: '+filename)
  (a.out/filename).write_bytes(payload)
from icl010_speed import configure_motion,minimum_duration
SC['motion']=configure_motion(SC['motion'],a.speed_profile)
from shared_runtime.table_appearance import sample_table_appearance,HARD_TABLE_STYLES
SC['table_appearance']=dict(SC['table_appearance_source'])
SC['future_hard_table_styles']=list(HARD_TABLE_STYLES)
# Keep a candidate's fingertip clearance when the authoritative TCP convention changes.
grasp_cfg=SC.get('grasp',{})
reference_tcp=float(grasp_cfg.get('tcp_reference_m',TCP))
for candidate in grasp_cfg.get('candidates',[]):candidate['tcp_height_m']=float(candidate['tcp_height_m'])+reference_tcp-TCP
grasp_cfg['tcp_reference_m']=TCP
SC.setdefault('workspace_policy',{})
SC['workspace_policy']['table_front_y_m']=float(SC['table']['center'][1]-SC['table']['size'][1]/2)
SC['workspace_policy']['table_top_z_m']=float(SC['table']['center'][2]+SC['table']['size'][2]/2)
SC['workspace_policy']['table_source']=SC['source_layout']
SC['workspace_policy']['reason']='Table geometry and object layout preserved from paired X5 source'
if a.franka_usd is None:a.franka_usd=Path(common['robot']['usd_path'])
for spec in SC['objects'].values():spec['usd']=str(resolve_task_asset(spec['usd'],T02_PACKAGE,a.config.resolve().parent))
task_assets={name:task_asset_identity(spec) for name,spec in SC['objects'].items()}
pairing_validation=validate_x5_pairing(SC,common)
catalog_override=os.environ.get('ICL002_CLUTTER_CATALOG')
if catalog_override and SC.get('collection_plan'):
 SC['collection_plan']['shared_clutter_catalog']=catalog_override
(a.out/'scene_config_used.yml').write_text(yaml.safe_dump(SC,sort_keys=False))
report={'task':'ICL002','robot':'dual_franka','accepted':False,'robot_task_success':False,'independent_task_success':False,'instruction':SC['task']['instruction'],'status':'preflight','action_contract':'one_held_joint_target_per_observation_v1','limitations':['Hard adaptation requires physical and visual sample validation.']}
report['franka_config']=common_snapshot
report['arm_selection']=arm_selection
report['task_assets']=task_assets
report['x5_pairing_validation']=pairing_validation
report['table_appearance']=SC['table_appearance']
report['speed_profile']=a.speed_profile
report['timing']={'render_read_wall_s':0.,'observation_storage_wall_s':0.,'video_encode_wall_s':0.,'capture_count':0}
def save():
 report['wall_elapsed_s']=time.perf_counter()-wall_started
 (a.out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
from icl010_asset_paths import resolve_assets
asset_root,a.franka_usd,missing,candidates=resolve_assets(SC,REPO,a.asset_root,a.franka_usd)
os.environ['ROBODOJO_ASSET_ROOT']=str(asset_root.resolve())
required=[asset_root/'Robots/franka/panda.urdf',HERE/'franka_curobo_reference.yml',REPO/'env/robot_manager/robot_config/franka.py',REPO/'third_party/IsaacLab/apps/isaaclab.python.headless.rendering.kit']+[Path(o['usd']) for o in SC['objects'].values()]
required.extend(Path(o['usd']) for o in SC.get('distractors',[]))
missing.extend(str(x) for x in required if not x.is_file())
report['asset_resolution']={'root':str(asset_root),'franka_usd':str(a.franka_usd),'candidates':candidates}
gpu=subprocess.run(['nvidia-smi','-i',str(a.gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True)
report['preflight']={'asset_root':str(asset_root),'franka_usd':str(a.franka_usd),'missing_files':missing,'gpu_available':gpu.returncode==0,'gpu_output':(gpu.stdout+gpu.stderr).strip(),'passed':not missing and gpu.returncode==0}
if gpu.returncode==0 and float(gpu.stdout.strip())<12288:report['preflight'].update(passed=False,error='Requires at least 12 GiB free GPU memory')
save();print(json.dumps(report['preflight'],indent=2),flush=True)
if a.preflight:raise SystemExit(0 if report['preflight']['passed'] else 2)
if not report['preflight']['passed']:report['status']='blocked_preflight';save();raise RuntimeError('Preflight failed')
os.environ['TMPDIR']=str(a.out/'tmp');Path(os.environ['TMPDIR']).mkdir()
os.environ.setdefault('SETUPTOOLS_SCM_PRETEND_VERSION','0.0.0')
captures={};modalities=None;observation_trace=None;video_index=None;records=None;cap={'frame':0};rc=1
