from pathlib import Path
import json,os,time,uuid,fcntl
B=Path(__file__).resolve().parents[1];R=B/'runtime'
def live():
 d=json.loads((R/'worker.json').read_text());stop=B/'reports/resource_stop.json';assert not stop.exists() or json.loads(stop.read_text()).get('worker_pid')!=d['pid'],'Worker is shutting down after resource stop; cannot reuse';p=Path('/proc')/str(d['pid']);assert p.joinpath('stat').read_text().split()[21]==d['start_ticks'];assert str(B/'code/resident_worker.py').encode() in p.joinpath('cmdline').read_bytes();assert p.joinpath('status').read_text().split('State:')[1].split()[0] not in ['Z','X'];return d['pid']
def execute(code,timeout=1800):
 with (R/'client.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);pid=live();token=uuid.uuid4().hex
  code="import types,sys\nhotload=types.ModuleType('hotload')\nexec(compile((TASK/'code/hotload.py').read_bytes(),str(TASK/'code/hotload.py'),'exec'),hotload.__dict__)\nsys.modules['hotload']=hotload\n"+code
  assert not (R/'command.py').exists();assert not (R/'POISONED').exists()
  wrapper="import traceback,time,json,os\ntry:\n exec(compile("+repr(code)+",'<client>', 'exec'),globals())\n result={'status':'ok'}\nexcept BaseException as exc:\n traceback.print_exc();result={'status':'error','error':repr(exc),'traceback':traceback.format_exc()}\nresult.update(token="+repr(token)+",pid=os.getpid(),time=time.time())\n(RUNTIME/'receipt.json').write_text(json.dumps(result,indent=2))\n"
  p=R/'queued.py';p.write_text(wrapper);os.replace(p,R/'command.py');started=time.monotonic()
  while time.monotonic()-started<timeout:
   assert live()==pid
   if (R/'receipt.json').exists():
    d=json.loads((R/'receipt.json').read_text())
    if d['token']==token:return d
   time.sleep(2)
  raise TimeoutError('Pending command still owns resident; inspect before retry')
def execute_readonly(code,timeout=180):
 """Run diagnostics in a copied namespace; preserve resident bindings and physics."""
 body="""def _icl014_readonly_runner():
 scope_root=globals()
 protected=('env','rm','robots','home','targets','grips','rigid','geometry','common','r','stage','layout','cfg','effective','TASK','RUNTIME','bundle','c')
 identities={key:scope_root[key] for key in protected}
 control=scope_root['c'];assert not control.capture
 frame_before=control.frames;physical_before=int(scope_root['env'].sim.sim.current_time_step_index)
 robot_before=scope_root['json'].dumps(scope_root['common']['robot'],sort_keys=True,default=str)
 isolated_scope=dict(scope_root)
 try:
  exec(compile(PROBE_SOURCE,'<icl014-readonly-diagnostic>','exec'),isolated_scope,isolated_scope)
 finally:
  assert all(scope_root[key] is value for key,value in identities.items()),'Read-only probe replaced a resident binding'
  assert not control.capture and control.frames==frame_before,'Read-only probe advanced task frames'
  assert int(scope_root['env'].sim.sim.current_time_step_index)==physical_before,'Read-only probe advanced physics'
  assert scope_root['json'].dumps(scope_root['common']['robot'],sort_keys=True,default=str)==robot_before,'Read-only probe modified robot configuration'
  assert control.r is scope_root['common']['robot'] and scope_root['r'] is scope_root['common']['robot'],'Resident robot configuration binding is invalid'
try:
 _icl014_readonly_runner()
finally:
 del _icl014_readonly_runner
"""
 return execute(body.replace('PROBE_SOURCE',repr(code)),timeout=timeout)

if __name__=='__main__':
 import sys
 start=time.monotonic()
 while not (R/'worker.json').exists():
  r=json.loads((B/'reports/resource_reservation.json').read_text());assert r['status']=='active',r
  if time.monotonic()-start>600:raise TimeoutError('Resident launch readiness timeout')
  time.sleep(2)
 print(json.dumps(execute(Path(sys.argv[1]).read_text()),indent=2))
