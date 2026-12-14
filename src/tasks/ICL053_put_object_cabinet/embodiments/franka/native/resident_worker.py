"""Task-local resident Isaac process. Commands reload task code without relaunching Kit."""
import os,sys,time,json,traceback
from pathlib import Path
RUNTIME=Path('/root/autodl-tmp/ljx-f/icl053_pilot_runtime')
TASK=Path('/root/autodl-fs/ljx-f/official/ICL053_put_object_cabinet')
sys.path[:0]=[str(TASK/'code'),str(TASK/'source/x5'),'/autodl-fs/data/kangning','/autodl-fs/data/kangning/icl050_franka_x5_20261117/code','/autodl-fs/data/kangning/icl059_franka_nas_exact150_20261116/code_v5']
from icl059_launch import launch_app
import faulthandler
faulthandler.enable()
faulthandler.cancel_dump_traceback_later()
start=time.monotonic()
app=launch_app(Path(os.environ['ROBODOJO_ROOT']),int(os.environ.get('ICL053_GPU','0')),RUNTIME/'kit.log')
faulthandler.enable(all_threads=True)
state={'pid':os.getpid(),'status':'ready','launch_s':time.monotonic()-start}
(RUNTIME/'worker.json').write_text(json.dumps(state))
print('RESIDENT_READY '+json.dumps(state),flush=True)
while app.is_running():
    command=RUNTIME/'command.py'
    if command.exists():
        code=command.read_text();command.unlink();began=time.monotonic()
        try:
            exec(compile(code,str(command),'exec'),globals());result={'status':'ok'}
        except BaseException as e:
            traceback.print_exc();result={'status':'error','error':repr(e),'traceback':traceback.format_exc()}
        result.update(elapsed_s=time.monotonic()-began,pid=os.getpid())
        (RUNTIME/'last_result.json').write_text(json.dumps(result,indent=2))
        with (RUNTIME/'command_journal.jsonl').open('a') as journal:journal.write(json.dumps(result)+'\n')
        print('COMMAND_DONE '+json.dumps(result),flush=True)
    else:
        time.sleep(.1)
