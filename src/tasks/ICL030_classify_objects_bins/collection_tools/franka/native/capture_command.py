import importlib,traceback,shutil,datetime
import controls,strategy
importlib.reload(controls);importlib.reload(strategy)
c.__class__=controls.Control
name='clean_episode000_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')
out=TASK/'attempts'/name
from capture_admission import gate
assert gate()['passed'],'Capture storage reservation is not available'
exec(compile((TASK/'code/reset_pilot_command.py').read_text(),'reset_before_recording','exec'),globals())
c.begin(out)
shutil.copy2(RUNTIME/'actual_scene.json',out/'actual_scene.json')
try:
 strategy.run(c)
except BaseException as e:
 traceback.print_exc();c.finish({'message':str(e),'traceback':traceback.format_exc()});raise
else:c.finish()
print('CAPTURE_CANDIDATE',out,flush=True)
