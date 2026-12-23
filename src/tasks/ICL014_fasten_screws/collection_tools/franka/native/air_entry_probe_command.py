assert not c.capture
recovery_module=hotload.load('air_entry_recovery',TASK/'code/air_entry_recovery.py');tool=np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])
try:
 entry_choice=recovery_module.prepare(c,0,tool);report={'passed':True,'yaw_degrees':entry_choice['yaw_degrees'],'rejected_candidates':entry_choice['rejected_candidates'],'entry_segments':len(entry_choice['entry_paths'])}
except Exception as exc:report={'passed':False,'error':str(exc)}
(RUNTIME/'air_entry_probe.json').write_text(json.dumps(report,indent=2));print('AIR_ENTRY_PROBE',json.dumps(report),flush=True)
