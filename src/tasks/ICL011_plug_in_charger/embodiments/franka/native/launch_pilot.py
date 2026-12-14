"""Unique ICL011 control entry: atomic admission, resident reuse, first clean pilot."""
import os,sys,json,subprocess,time,fcntl,uuid,hashlib
from pathlib import Path
from preflight import check,T,C
RUNTIME=T/'runtime';RUNTIME.mkdir(exist_ok=True)
def identity(pid):
 p=Path('/proc')/str(pid);stat=(p/'stat').read_text().split();cmd=(p/'cmdline').read_bytes().split(b'\0')
 if stat[2] in ['Z','X'] or str(T/'code/resident_worker.py').encode() not in cmd:raise RuntimeError('Stale resident identity')
 return stat[21]
def live():
 p=RUNTIME/'worker.json'
 if not p.exists():return None
 x=json.loads(p.read_text());assert identity(x['pid'])==x['start_ticks'];return x
with (T/'runs/controller.lock').open('a') as controller_lock:
 fcntl.flock(controller_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (RUNTIME/'active_pilot.json').exists():raise RuntimeError('Existing pilot must be reconciled before a second submission')
 worker=live()
 if worker is None:
  gate=check(reserve=True);gpu=gate['selected_gpu']['index'];env=os.environ.copy()
  baseline=Path('/proc/55436/environ')
  if baseline.exists():
   approved=['PYTHONPATH','ROBODOJO_ROOT','ROBODOJO_KIT_EXTENSIONS']
   for kv in baseline.read_bytes().split(b'\0'):
    k,sep,v=kv.partition(b'=')
    if sep and k.decode() in approved:env[k.decode()]=v.decode()
  if not env.get('ROBODOJO_ROOT'):raise RuntimeError('Existing validated Isaac/RoboDojo environment unavailable')
  env.update(ICL011_GPU=str(gpu),ROBODOJO_ASSET_ROOT=str(T/'assets/shared/Assets'),FRANKA_CONFIG='/autodl-fs/data/kangning/franka_config/franka.yml',TMPDIR=str(RUNTIME),XDG_CACHE_HOME=str(RUNTIME/'cache'),ROBODOJO_KIT_PORTABLE_ROOT=str(RUNTIME/'kit'),PYTHONPYCACHEPREFIX=str(RUNTIME/'pycache'),TORCH_EXTENSIONS_DIR=str(RUNTIME/'torch_extensions'),CUDA_CACHE_PATH=str(RUNTIME/'cuda_cache'),NUMBA_CACHE_DIR=str(RUNTIME/'numba_cache'),SETUPTOOLS_SCM_PRETEND_VERSION='0.0.0',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
  log=(T/'logs/resident.log').open('ab');p=subprocess.Popen(['/autodl-fs/data/ouziyi/isaac51/bin/python','-u',str(T/'code/resident_worker.py')],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  (RUNTIME/'launch.json').write_text(json.dumps({'pid':p.pid,'gpu':gpu,'created':time.time()},indent=2));reservation=C/'resources/reservations'/('ICL011_'+json.loads((T/'reports/claim.json').read_text())['claim_id']+'.json')
  with (C/'resources/admission.lock').open('a') as lk:
   fcntl.flock(lk,fcntl.LOCK_EX);r=json.loads(reservation.read_text());r['processes']=[{'pid':p.pid,'start_ticks':Path('/proc',str(p.pid),'stat').read_text().split()[21]}];r['status']='resident_starting';reservation.write_text(json.dumps(r,indent=2))
  print('Started single ICL011 resident',p.pid,'GPU',gpu,flush=True)
  for _ in range(240):
   if p.poll() is not None:raise RuntimeError('Resident launch failed; inspect owned log before retry')
   worker=live()
   if worker:break
   time.sleep(1)
  else:raise TimeoutError('Resident startup incomplete; do not relaunch blindly')
 if (RUNTIME/'command.py').exists():raise RuntimeError('A command is already pending')
 prior=RUNTIME/'last_result.json'
 if prior.exists():prior.rename(RUNTIME/('last_result_'+uuid.uuid4().hex+'.json'))
 token=uuid.uuid4().hex[:8];out=T/'attempts'/('clean_episode000_pilot_'+time.strftime('%Y%m%dT%H%M%S',time.gmtime())+'_'+token)
 code="""selected_case='clean/episode000'
if 'env' not in globals():exec(compile((TASK/'code/initialize_pilot.py').read_text(),str(TASK/'code/initialize_pilot.py'),'exec'),globals())
if not (RUNTIME/'actual_scene.json').exists():exec(compile('from pxr import UsdShade'+(TASK/'code/initialize_pilot.py').read_text().split('from pxr import UsdShade',1)[1],'<scene_readback_recovery>','exec'),globals())
import importlib,pilot_control,task_strategy,planner_boundary
exec(compile((TASK/'code/pilot_control.py').read_text(),str(TASK/'code/pilot_control.py'),'exec'),pilot_control.__dict__);exec(compile((TASK/'code/task_strategy.py').read_text(),str(TASK/'code/task_strategy.py'),'exec'),task_strategy.__dict__)
c=pilot_control.PilotControl(globals());planner_boundary.install(c);c.reset()
c.begin_recording(OUT)
try:
 evaluation=task_strategy.run_task(c);c.finish_recording(evaluation=evaluation)
except BaseException as e:
 import traceback
 c.finish_recording(error=traceback.format_exc());raise
""".replace('OUT',repr(str(out)))
 queued=RUNTIME/'command.queued.py';queued.write_text(code);queued.replace(RUNTIME/'command.py');(RUNTIME/'active_pilot.json').write_text(json.dumps({'attempt':str(out),'pid':worker['pid'],'status':'submitted','time':time.time()},indent=2));print('Pilot submitted',out,flush=True)
