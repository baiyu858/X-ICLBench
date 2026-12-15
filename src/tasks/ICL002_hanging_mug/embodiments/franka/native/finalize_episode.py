for c in captures.values():
 try:c['writer'].close()
 except Exception as exc:report.setdefault('close_errors',[]).append(str(exc));rc=1
if records:records.close()
if video_index:video_index.close()
if observation_trace:
 try:observation_trace.close()
 except Exception as exc:report.setdefault('close_errors',[]).append(str(exc));rc=1
if modalities:
 try:report['data_validation']=modalities.close(cap['frame'],report['camera_videos'])
 except Exception as exc:report['data_validation']={'passed':False,'error':str(exc)};rc=1
if captures:
 try:
  from shared_runtime.multi_camera_capture import validate_camera_videos
  report['camera_validation']={'passed':True,'decoded_frames':validate_camera_videos(a.out,report,cap['frame'],fps=CAM['fps'],include_third_person=True)}
 except Exception as exc:report['camera_validation']={'passed':False,'error':str(exc)};rc=1
report['exit_code']=rc

save()
if modalities and report.get('data_validation',{}).get('passed') and report.get('camera_validation',{}).get('passed'):
 try:
  from franka_config.t32_json import align_episode,validate_json
  align_episode(a.out)
  json_validation=validate_json(a.out)
  aligned=json.loads((a.out/'result.json').read_text())
  aligned['json_validation']=json_validation
  (a.out/'result.json').write_text(json.dumps(aligned,ensure_ascii=False,indent=2)+'\n')
 except Exception as exc:
  rc=1;report['status']='failed_json_alignment';report['json_validation']={'passed':False,'error':str(exc)}
  report['exit_code']=rc;save()
