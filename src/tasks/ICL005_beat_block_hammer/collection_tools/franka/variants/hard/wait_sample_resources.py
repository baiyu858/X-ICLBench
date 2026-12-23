import time,json,os
from pathlib import Path
from sample_admission import gate,save,T
while True:
 try:
  p=gate();save(T/'runtime/bootstrap_status.json',dict(task='ICL005',phase='resource_wait' if not p['passed'] else 'sample_resources_available',source='hard/episode007',updated=time.time(),controller_pid=os.getpid(),gate=p,next_step='admit single resident after full current delivery audit'))
  print(json.dumps(dict(updated=time.time(),checks=p['checks'],gpu_free_mib=p['gpu_free_mib'],data_free_bytes=p['resources']['data']['free_bytes'])),flush=True)
 except Exception as e:print(repr(e),flush=True)
 time.sleep(30)
