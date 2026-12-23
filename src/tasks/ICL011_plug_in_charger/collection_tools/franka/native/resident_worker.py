"""One task-local Kit process and one reusable scene; commands are serialized."""
import os,sys,time,json,traceback,fcntl
from pathlib import Path
TASK=Path(__file__).resolve().parents[1];RUNTIME=TASK/'runtime';RUNTIME.mkdir(exist_ok=True)
lock=(TASK/'runs/resident.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
sys.path[:0]=[str(TASK/'code'),'/autodl-fs/data/kangning','/autodl-fs/data/kangning/icl059_franka_nas_exact150_20261116/code_v5','/autodl-fs/data/kangning/icl061_solve_equation_x5_20261113/code']
from icl059_launch import launch_app,configure_native_asset_paths
started=time.monotonic();app=launch_app(Path(os.environ['ROBODOJO_ROOT']),int(os.environ['ICL011_GPU']),RUNTIME/'kit.log');configure_native_asset_paths(TASK/'assets/shared/Assets')
identity={'pid':os.getpid(),'start_ticks':Path('/proc/self/stat').read_text().split()[21],'status':'ready','launch_s':time.monotonic()-started};(RUNTIME/'worker.json').write_text(json.dumps(identity));print('ICL011_RESIDENT_READY',identity,flush=True)
while app.is_running():
 cmd=RUNTIME/'command.py'
 if not cmd.exists():time.sleep(.1);continue
 code=cmd.read_text();cmd.unlink();start=time.monotonic()
 try:exec(compile(code,str(cmd),'exec'),globals());result={'status':'ok'}
 except BaseException as e:result={'status':'error','error':repr(e),'traceback':traceback.format_exc()};traceback.print_exc()
 result.update(pid=os.getpid(),elapsed_s=time.monotonic()-start);(RUNTIME/'last_result.json').write_text(json.dumps(result,indent=2));print('ICL011_COMMAND_DONE',result,flush=True)
