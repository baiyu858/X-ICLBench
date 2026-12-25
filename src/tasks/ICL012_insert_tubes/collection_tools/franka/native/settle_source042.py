import importlib.util,json,time,numpy as np
spec=importlib.util.spec_from_file_location('icl012_control',TASK/'code/control.py');controller=importlib.util.module_from_spec(spec);spec.loader.exec_module(controller);c=controller.Control(globals());c.reset('clean/episode_042');c.env.sim.sim.forward();c.env.render();started=time.monotonic();states=[];stable=0
for frame in range(180):
 c.tick('diagnostic_passive_source_settle',1)
 snapshot={label:c.state(label) for label in c.rigid};states.append({'frame':frame,'tubes':snapshot})
 quiet=all(s['speed']<.005 and s['angular_speed']<.25 for s in snapshot.values());stable=stable+1 if quiet else 0
 if stable>=9:break
c.env.sim.sim.forward();c.env.render();c.health()
report={'source':'clean/episode_042','raw_source_layout_reapplied':True,'manual_pose_edits':0,'extra_settle_frames':frame+1,'consecutive_quiet_frames':stable,'settled':stable>=9,'history':states,'wall_s':time.monotonic()-started,'contact_report_api_reverted':True}
(TASK/'reports/layout042_passive_settle_probe.json').write_text(json.dumps(report,indent=2));print('PASSIVE_SETTLE_DONE',json.dumps({k:v for k,v in report.items() if k!='history'}),flush=True)
