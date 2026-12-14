import importlib,importlib.util,traceback,hashlib
import hotload
contact=hotload.load('contact_kinematics',TASK/'code/contact_kinematics.py')
c.__class__=hotload.load('controls',TASK/'code/controls.py').Control
if hasattr(c,'fk'):c.fk.__class__=contact.ContactKinematics
strategy=hotload.load('icl014_strategy',TASK/'code/strategy.py')
exec(compile((TASK/'code/inspect_scene_command.py').read_text(),str(TASK/'code/inspect_scene_command.py'),'exec'),globals())
c.frames=0;c.step=0;c.capture=False;c.diagnostic_mode=True
c.out=TASK/'reports'/('physical_diagnostic_'+time.strftime('%Y%m%dT%H%M%S'));c.out.mkdir()
c.report={'status':'diagnostic_running','accepted':False,'physical_clock_limit_s':80,'code_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (TASK/'code').glob('*.py')}}
c.diagnostic_trace=(c.out/'task_trace.jsonl').open('w',buffering=131072)
began=time.perf_counter()
try:strategy.run(c);c.report.update(status='diagnostic_physics_passed',frames=c.frames,physical_duration_s=c.frames/30,final_pairs=[c.metric(i) for i in range(3)])
except BaseException as exc:c.report.update(status='diagnostic_failed',frames=c.frames,physical_duration_s=c.frames/30,error=repr(exc),traceback=traceback.format_exc());traceback.print_exc()
finally:c.report['ik_profile']={'calls':getattr(c.fk,'solve_calls',0),'wall_s':getattr(c.fk,'solve_wall_s',0.)} if hasattr(c,'fk') else {};c.report['wall_s']=time.perf_counter()-began;c.diagnostic_mode=False;c.diagnostic_trace.close();c.save()
print('DIAGNOSTIC_RESULT',json.dumps(c.report),flush=True)
