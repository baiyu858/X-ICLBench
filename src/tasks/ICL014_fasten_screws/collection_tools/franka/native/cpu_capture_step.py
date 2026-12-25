"""Byte-checked single-environment CPU readout of existing render products."""
from pathlib import Path
import json,time,types,statistics
import numpy as np

def cpu_step(manager,env_ids=None,cam_ids=None):
 if env_ids is None:env_ids=[0]
 assert list(env_ids)==[0] and manager.num_envs==1
 if cam_ids is None:cam_ids=list(range(len(manager.cameras[0])))
 result=[]
 for cam_id in cam_ids:
  view=manager.tiled_cameras[cam_id];width,height=view.camera_resolution;assert tuple(view.tiled_resolution)==(width,height)
  payload={}
  for name in manager.annotator_type[cam_id]:
   assert name in ('rgb','distance_to_image_plane')
   annotator_name='rgba' if name=='rgb' else name
   value=view._annotators[annotator_name].get_data(device='cpu');info={}
   if isinstance(value,dict):info=value.get('info',{});value=value['data']
   if hasattr(value,'numpy'):value=value.numpy()
   array=np.asarray(value);channels=4 if name=='rgb' else 1
   assert array.size==height*width*channels,(name,array.shape)
   array=np.ascontiguousarray(array.reshape(height,width,channels)).copy()
   payload[name]=[{'data':array,'info':info}]
  result.append(payload)
 return result

def equal_payloads(standard,fast):
 from shared_runtime.lerobot_storage import encode_depth_uint16_mm
 for left,right in zip(standard,fast):
  a=np.asarray(left['rgb'][0]['data']);z=np.asarray(right['rgb'][0]['data'])
  if a.dtype!=np.uint8 or z.dtype!=np.uint8 or not np.array_equal(a,z):return False
  a=encode_depth_uint16_mm(left['distance_to_image_plane'][0]['data']);z=encode_depth_uint16_mm(right['distance_to_image_plane'][0]['data'])
  if not np.array_equal(a,z):return False
 return len(standard)==len(fast)

def verified_cpu_step(manager,env_ids=None,cam_ids=None):
 native=manager._icl014_native_capture_step;c=manager._icl014_capture_control
 if not manager._icl014_cpu_capture_step_enabled:return native(env_ids=env_ids,cam_ids=cam_ids)
 checking=c.capture and manager._icl014_dynamic_read_checks<150;standard=None;native_s=None
 if checking and manager._icl014_dynamic_read_checks%2==0:
  began=time.perf_counter();standard=native(env_ids=env_ids,cam_ids=cam_ids);native_s=time.perf_counter()-began
 began=time.perf_counter()
 try:fast=cpu_step(manager,env_ids,cam_ids)
 except Exception as exc:
  if any(word in str(exc).lower() for word in ('cuda context','physx abort','physx internal cuda')):
   (c.RUNTIME/'POISONED').write_text(repr(exc));raise
  report=manager._icl014_cpu_read_report;report.update(enabled=False,dynamic_fallback_reason=repr(exc));manager._icl014_cpu_capture_step_enabled=False
  (c.RUNTIME/'capture_cpu_read_probe.json').write_text(json.dumps(report,indent=2))
  if c.capture:(c.out/'capture_cpu_read_probe.json').write_text(json.dumps(report,indent=2))
  return standard if standard is not None else native(env_ids=env_ids,cam_ids=cam_ids)
 fast_s=time.perf_counter()-began
 if checking:
  if standard is None:
   began=time.perf_counter();standard=native(env_ids=env_ids,cam_ids=cam_ids);native_s=time.perf_counter()-began
  equal=equal_payloads(standard,fast);manager._icl014_dynamic_read_checks+=len(fast);manager._icl014_dynamic_native_s.append(native_s);manager._icl014_dynamic_fast_s.append(fast_s);report=manager._icl014_cpu_read_report;report['dynamic_camera_frames_checked']=manager._icl014_dynamic_read_checks
  if not equal:report.update(enabled=False,dynamic_fallback_reason='Moving-scene RGB/depth mismatch');manager._icl014_cpu_capture_step_enabled=False
  if not equal or manager._icl014_dynamic_read_checks>=150:
   report['dynamic_checks_passed']=bool(equal and manager._icl014_dynamic_read_checks>=150);report['dynamic_native_read_median_s']=statistics.median(manager._icl014_dynamic_native_s);report['dynamic_candidate_read_median_s']=statistics.median(manager._icl014_dynamic_fast_s);report['dynamic_timing_order']='Alternating native-first and CPU-first on the same rendered frame'
   if equal and report['dynamic_candidate_read_median_s']>report['dynamic_native_read_median_s']*1.05:report.update(enabled=False,dynamic_fallback_reason='CPU readout slower than native in moving-frame paired timing');manager._icl014_cpu_capture_step_enabled=False
   (c.RUNTIME/'capture_cpu_read_probe.json').write_text(json.dumps(report,indent=2));(c.out/'capture_cpu_read_probe.json').write_text(json.dumps(report,indent=2))
  return fast if equal and manager._icl014_cpu_capture_step_enabled else standard
 return fast

def configure(c):
 manager=c.env.capture_manager;report_path=c.RUNTIME/'capture_cpu_read_probe.json'
 if not hasattr(manager,'_icl014_native_capture_step'):manager._icl014_native_capture_step=manager.step
 native=manager._icl014_native_capture_step
 if report_path.exists():report=json.loads(report_path.read_text())
 else:
  report={'version':1,'enabled':False,'single_environment':manager.num_envs==1,'physical_timing_changed':False,'camera_products_changed':False,'rgb_dtype':'uint8','depth_schema_unchanged':True}
  baseline=[];candidate=[];renders=[];checked=0
  from shared_runtime.lerobot_storage import encode_depth_uint16_mm
  try:
   assert manager.num_envs==1 and len(manager.tiled_cameras)==5
   for _ in range(10):c.env.render()
   # Prime the existing products before any media timeline is opened.
   c.env.sim_step(render=True)
   for iteration in range(8):
    began=time.perf_counter();c.env.render();renders.append(time.perf_counter()-began)
    if iteration%2:
     began=time.perf_counter();fast=cpu_step(manager,[0],list(range(5)));candidate.append(time.perf_counter()-began)
     began=time.perf_counter();standard=native(env_ids=[0],cam_ids=list(range(5)));baseline.append(time.perf_counter()-began)
    else:
     began=time.perf_counter();standard=native(env_ids=[0],cam_ids=list(range(5)));baseline.append(time.perf_counter()-began)
     began=time.perf_counter();fast=cpu_step(manager,[0],list(range(5)));candidate.append(time.perf_counter()-began)
    for left,right in zip(standard,fast):
     rgb_a=np.asarray(left['rgb'][0]['data']);rgb_b=np.asarray(right['rgb'][0]['data']);assert rgb_a.dtype==rgb_b.dtype==np.uint8 and np.array_equal(rgb_a,rgb_b),'RGB byte mismatch'
     depth_a=encode_depth_uint16_mm(left['distance_to_image_plane'][0]['data']);depth_b=encode_depth_uint16_mm(right['distance_to_image_plane'][0]['data']);assert np.array_equal(depth_a,depth_b),'Depth uint16-mm mismatch'
     checked+=1
   # Omit the first iteration from the speed decision to avoid cold read cost.
   old=statistics.median(baseline[1:]);new=statistics.median(candidate[1:]);render=statistics.median(renders[1:]);saving=(old-new)/max(render+old,1e-9)
   report.update(enabled=new<old*.95 and saving>.01,checked_camera_frames=checked,rgb_exactly_equal=True,depth_uint16_mm_exactly_equal=True,baseline_read_median_s=old,candidate_read_median_s=new,render_median_s=render,estimated_render_plus_read_saving_fraction=saving,baseline_read_s=baseline,candidate_read_s=candidate,render_s=renders)
  except Exception as exc:
   report.update(enabled=False,reason=repr(exc),checked_camera_frames=checked)
   if any(word in str(exc).lower() for word in ('cuda context','physx abort','physx internal cuda')):
    (c.RUNTIME/'POISONED').write_text(repr(exc));raise
  report_path.write_text(json.dumps(report,indent=2));print('CPU_CAPTURE_READ_PROBE',json.dumps(report),flush=True)
 if report.get('enabled'):
  report.update(dynamic_camera_frames_checked=0,dynamic_checks_passed=False,dynamic_check_delivery=c.effective['delivery_relative']);report.pop('dynamic_fallback_reason',None)
  manager._icl014_capture_control=c;manager._icl014_cpu_read_report=report;manager._icl014_dynamic_read_checks=0;manager._icl014_dynamic_native_s=[];manager._icl014_dynamic_fast_s=[];manager.step=types.MethodType(verified_cpu_step,manager);manager._icl014_cpu_capture_step_enabled=True
 else:
  manager.step=native;manager._icl014_cpu_capture_step_enabled=False
 report_path.write_text(json.dumps(report,indent=2))
 return report
