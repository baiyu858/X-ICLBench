"""Freeze successful physical preflight planner answers for the identical source retry.

Actual physics, measured control and independent acceptance still run normally.
Only state-matched plans are reused; other calls use the native planner.
"""
import json,copy,hashlib,numpy as np
from pathlib import Path
_active=None

def plain(value):
 if value.__class__.__module__.startswith('omegaconf'):
  from omegaconf import OmegaConf
  return plain(OmegaConf.to_container(value,resolve=True))
 if isinstance(value,np.ndarray):return value.tolist()
 if isinstance(value,np.generic):return value.item()
 if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
 if isinstance(value,(list,tuple)):return [plain(v) for v in value]
 return value

def restore():
 global _active
 if _active:
  for obj,name,original in _active['originals']:setattr(obj,name,original)
 _active=None

def install(control,mode,entries=None):
 global _active
 restore();session=dict(mode=mode,entries=entries if entries is not None else [],index=0,originals=[],max_input_delta=0.,used=set(),fresh_calls=0)
 _active=session
 for arm,robot in control.robots.items():
  planner=control.rm.planner[robot.robot_name]
  for name in ['plan_path','solve_ik_to_joint','plan_joint']:
   original=getattr(planner,name);session['originals'].append((planner,name,original))
   def wrapper(*args,_arm=arm,_name=name,_original=original,**kwargs):
    inputs=plain(args);keywords=plain(kwargs)
    if mode=='record':
     result=_original(*args,**kwargs);session['entries'].append(dict(arm=_arm,method=_name,args=inputs,kwargs=keywords,result=plain(result)));return result
    source_q=control.effective['effective_layout']['Geometry']['key_slot'][0]['default_ori']
    moving_side=abs(1-2*(source_q[1]**2+source_q[2]**2))<.95
    if moving_side and (control.phase.startswith('park_key_clearance') or 'side_grasp_readiness' in control.report or control.bimanual.started):
     session['fresh_calls']+=1
     return _original(*args,**kwargs)
    critical=getattr(control,'fresh_source_key_stage_active',False) or control.phase.startswith(('descend_','trial_lift_','key_align','key_insert','insert_dwell','key_turn','key_withdraw'))
    # A nearby joint start can still induce a millimetre-scale initial path jump.
    # Contact operations use current native plans, as in the passed preflight.
    operating=bool(control.bimanual.started and not control.bimanual.completed)
    if critical or operating:
     session['fresh_calls']+=1
     return _original(*args,**kwargs)
    position_limit=.0005 if critical else .010
    quaternion_limit=.002 if critical else .05
    matches=[]
    for index,entry in enumerate(session['entries']):
     if entry['result'].get('status')!='Success' or index in session['used'] or (entry['arm'],entry['method'])!=(_arm,_name) or keywords!=entry['kwargs'] or len(inputs)!=len(entry['args']):continue
     score=0.;maximum=0.;valid=True
     for i,(actual,expected) in enumerate(zip(inputs,entry['args'])):
      a=np.asarray(actual,dtype=float);b=np.asarray(expected,dtype=float)
      if a.shape!=b.shape:valid=False;break
      delta=float(np.max(np.abs(a-b)));maximum=max(maximum,delta)
      if i==1 and _name!='plan_joint' and a.shape==(7,):
       position=float(np.max(np.abs(a[:3]-b[:3])));orientation=float(min(np.max(np.abs(a[3:]-b[3:])),np.max(np.abs(a[3:]+b[3:]))))
       if position>position_limit or orientation>quaternion_limit:valid=False;break
       score+=position*100+orientation
      else:
       limit=(.004 if critical and i==1 else .04) if i==0 or _name=='plan_joint' else 1e-7
       if delta>limit:valid=False;break
       score+=delta
     if valid:matches.append((score,index,maximum))
    if not matches:
     session['fresh_calls']+=1;return _original(*args,**kwargs)
    _,index,maximum=min(matches);session['used'].add(index);session['index']+=1;session['max_input_delta']=max(session['max_input_delta'],maximum)
    return copy.deepcopy(session['entries'][index]['result'])
   setattr(planner,name,wrapper)
 return session

def save(control,session):
 from qualification_identity import motion_sha
 data=dict(source=control.source_case,recipe=control.recipe,motion_sha256=motion_sha(control.TASK/'code/key_control.py'),hardware_sha256=control.common['_sha256'],entries=session['entries'])
 p=control.RUNTIME/'qualified_plan_cache.json';q=p.with_suffix('.tmp');q.write_text(json.dumps(plain(data)));q.replace(p)
 return dict(path=str(p),entries=len(data['entries']),sha256=hashlib.sha256(p.read_bytes()).hexdigest())

def begin_replay(control):
 from qualification_identity import motion_sha
 # Side-resting native locks move before grasp; approximate cached IK/joint
 # answers can be stale even when their inputs pass static-source tolerances.
 source_q=control.effective['effective_layout']['Geometry']['key_slot'][0]['default_ori']
 moving_side=abs(1-2*(source_q[1]**2+source_q[2]**2))<.95
 if moving_side:
  control.report['live_side_native_planning']=dict(policy='Reuse qualified static-key free plans only; all calls from key parked through moving lock/operation/return are fresh native',moving_lock_cached_answer_replay=False)
 p=control.RUNTIME/'qualified_plan_cache.json'
 if not p.exists():return None
 d=json.loads(p.read_text())
 if d['source']!=control.source_case:return None
 assert d['source']==control.source_case,'Qualified planner source changed'
 if d['recipe']!=control.recipe:
  physical=lambda value:{key:item for key,item in value.items() if key not in ['status','qualification_scope']}
  assert moving_side and physical(d['recipe'])==physical(control.recipe),'Qualified physical planner recipe changed'
  control.report['qualified_cache_nonphysical_metadata_reconciled']=True
 assert d['motion_sha256']==motion_sha(control.TASK/'code/key_control.py') and d['hardware_sha256']==control.common['_sha256'],'Qualified physical controller changed'
 session=install(control,'replay',d['entries']);return dict(entries=len(d['entries']),cache_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),mode='physically re-execute qualified plans with bounded measured starts and goals')

def finish_replay():
 session=_active
 if not session or session['mode']!='replay':return None
 proof=dict(reused_calls=session['index'],fresh_calls=session['fresh_calls'],available_entries=len(session['entries']),max_input_component_delta=session['max_input_delta'])
 restore()
 return proof
