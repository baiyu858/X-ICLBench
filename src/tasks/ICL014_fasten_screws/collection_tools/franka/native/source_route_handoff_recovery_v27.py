"""Source-recorded handoffs for scoped cross-side approach failures."""
import numpy as np
import hashlib
from pathlib import Path
import hotload
from scipy.spatial.transform import Rotation

def finish_pair(c,i,tool):
 nut='nut'+str(i);bolt='bolt'+str(i);side='left' if c.pose(bolt)[0][0]<0 else 'right'
 c.joint_velocity_limits=np.array([2.1,2.1,2.1,2.1,2.5,2.5,2.5])
 if c.metric(i)['depth_m']<.00925:c.grips[side]=0.;c.tick(f'{nut}_tighten_grasp',6)
 # Retain the entry grasp. Wrist range is prepared before pickup.
 # Native threaded mesh contact needs real rotation, even though the recorded
 # source success contract does not mandate a minimum turn count.
 for stroke in range(9):
  metric=c.metric(i)
  if metric['xy_m']>.004 or metric['axis_deg']>15:raise RuntimeError('Thread contact lost alignment before rotation '+nut)
  if metric['depth_m']>=.00925 and metric['xy_m']<.003 and metric['axis_deg']<15:break
  hp,hr=c.hand(side);np_,nr=c.pose(nut);rel=hr.T@(np_-hp);start=np_.copy();base=hr.copy();yaw_sign=-1.
  seed=np.asarray(c.rm.get_joint(c.robots[side])[0]);paths=[];planner=c.rm.planner[c.robots[side].robot_name]
  stroke_angle=min(np.radians(180),max(np.radians(15),(.0095-metric['depth_m'])/.003*2*np.pi))
  achieved_angle=0.
  for angle in np.linspace(stroke_angle/max(1,int(np.ceil(stroke_angle/np.radians(5)))),stroke_angle,max(1,int(np.ceil(stroke_angle/np.radians(5))))):
   rotation=Rotation.from_rotvec([0,0,yaw_sign*angle]).as_matrix()@base;descent=min(.003*angle/(2*np.pi),max(0,.0095-metric['depth_m']));goal_nut=start-[0,0,descent]
   try:path,q=c.contact_plan(side,seed,goal_nut-rotation@rel,rotation)
   except RuntimeError as exc:
    c.report.setdefault('rotation_preflight_limits',[]).append({'nut':nut,'stroke':stroke,'rejected_degrees':float(np.degrees(angle)),'reason':str(exc)});break
   paths.extend(path['position']);seed=q;achieved_angle=angle
  if achieved_angle<np.radians(30):raise RuntimeError('Insufficient verified rotation range '+nut)
  c.report.setdefault('planned_strokes',[]).append({'nut':nut,'stroke':stroke,'degrees':float(np.degrees(achieved_angle))});c.save()
  c.run_path(side,{'status':'Success','position':paths},f'{nut}_tighten_{stroke}',duration=max(.3,achieved_angle/3.0))
  c.tick(f'{nut}_thread_settle',6);now=c.metric(i);c.report.setdefault('tightening_metrics',[]).append(dict(stroke=stroke,**now));c.save()
  if now['xy_m']>.004 or now['axis_deg']>15:raise RuntimeError('Thread contact lost alignment '+nut)
  if now['depth_m']>=.00925 and now['xy_m']<.003 and now['axis_deg']<15:break
  c.grips[side]=.035;c.tick(f'{nut}_ratchet_open',6)
  c.run_path(side,{'status':'Success','position':paths[::-1]},f'{nut}_ratchet_reset',duration=max(.3,achieved_angle/3.0))
  hp,hr=c.hand(side);np_,nr=c.pose(nut);c.local(side,hp+(np_-start),hr,f'{nut}_ratchet_recenter',duration=.12);c.tick(f'{nut}_ratchet_recenter_settle',6);c.grips[side]=0.;c.tick(f'{nut}_ratchet_regrasp',8)
 c.grips[side]=.04;c.tick(f'{nut}_release',12);hp,hr=c.hand(side);c.move(side,hp+[0,0,.06],hr,f'{nut}_retreat',tcp=False);planner=c.rm.planner[c.robots[side].robot_name];hotload.load('routing',c.TASK/'code/routing.py').home(c,side,f'{nut}_home')
 final=c.metric(i);c.report.setdefault('released_pairs',[]).append(final);c.save()
 if final['xy_m']>=.003 or final['axis_deg']>=15 or final['depth_m']<.008:raise RuntimeError('Released pair failed source physical contract '+nut+': '+str(final))


# Targeted source-route recovery. This helper commands robot joints/grippers only.
_HANDOFF_LAYOUT_SHA=None
_RECOVERY_LAYOUTS={'b5d53770cb9d8d5fb8355bd896b03207dad7528128eda78ff3535cd523d3b723': {'source_delivery': 'clean/episode032', 'source_result': '@TASK_ROOT@/source/x5/clean/seed_000431/result.json', 'source_result_sha256': '3698e4213801222ae301567a27f05b08808adde0392da975de00e15b5f27e011', 'handoffs': {'0': {'object': 'nut0', 'donor_arm': 0, 'receiver_arm': 1, 'target_position_m': [0.0, -0.31, 0.7736418843269348], 'measured_position_m': [-0.0004386889049783349, -0.3100707530975342, 0.7736419439315796], 'placement_error_xy_m': 0.0004443579144808518}}, 'reason': 'Tracking error nut0_approach: 0.401130630374463', 'maximum_causal_attempts': 1, 'qualified': False}, 'ff22d5c07e057aa6ceeda897b7450d3eb796f7170a35bcd017d2ea6b8dfc365d': {'source_delivery': 'clean/episode033', 'source_result': '@TASK_ROOT@/source/x5/clean/seed_000433/result.json', 'source_result_sha256': '77706d1720d992e1dc2979c529a3d2146b63cb8574b05671b5236cefeb395005', 'handoffs': {'0': {'object': 'nut0', 'donor_arm': 1, 'receiver_arm': 0, 'target_position_m': [0.0, -0.34, 0.7736418843269348], 'measured_position_m': [0.0002457064692862332, -0.34021875262260437, 0.7736419439315796], 'placement_error_xy_m': 0.0003289747390688014}, '2': {'object': 'nut2', 'donor_arm': 0, 'receiver_arm': 1, 'target_position_m': [0.0, -0.31, 0.7736418843269348], 'measured_position_m': [-0.00029444825486280024, -0.31007450819015503, 0.7736419439315796], 'placement_error_xy_m': 0.0003037289008176978}}, 'reason': "Planning failed nut0_approach: {'result_is_none': True}", 'maximum_causal_attempts': 1, 'qualified': False}, 'baf9c5b94ae0323c9e62591e4fdc149ad9e8f453ca7684912899fbab46cd23d7': {'source_delivery': 'clean/episode034', 'source_result': '@TASK_ROOT@/source/x5/clean/seed_000434/result.json', 'source_result_sha256': 'd9689bc59cf52058c67ad3148809c97a279583e89fb8e245e974a8e9081b0e49', 'handoffs': {'0': {'object': 'nut0', 'donor_arm': 0, 'receiver_arm': 1, 'target_position_m': [0.0, -0.31, 0.7736418843269348], 'measured_position_m': [-0.0005920925177633762, -0.3101542890071869, 0.7736419439315796], 'placement_error_xy_m': 0.0006118648930361104}, '1': {'object': 'nut1', 'donor_arm': 1, 'receiver_arm': 0, 'target_position_m': [0.0, -0.34, 0.7736418843269348], 'measured_position_m': [0.00037088742828927934, -0.34027042984962463, 0.7736418843269348], 'placement_error_xy_m': 0.0004590095729187183}}, 'reason': "Planning failed nut0_approach: {'result_is_none': True}", 'maximum_causal_attempts': 1, 'qualified': False}, '74845af09424ad8427f131a49a505ff5e813ab65efc86012a959519907955556': {'source_delivery': 'clean/episode038', 'source_result': '@TASK_ROOT@/source/x5/clean/seed_000445/result.json', 'source_result_sha256': 'd7526f65edd27b8868d32cc324786b15beea48b7f2db6048d47d0c7c1b6bb002', 'handoffs': {'1': {'object': 'nut1', 'donor_arm': 0, 'receiver_arm': 1, 'target_position_m': [0.0, -0.31, 0.7736418843269348], 'measured_position_m': [-0.00042139034485444427, -0.31005650758743286, 0.7736420035362244], 'placement_error_xy_m': 0.0004251622398261988}, '2': {'object': 'nut2', 'donor_arm': 1, 'receiver_arm': 0, 'target_position_m': [0.0, -0.34, 0.7736418843269348], 'measured_position_m': [0.0002458977687638253, -0.34022048115730286, 0.7736419439315796], 'placement_error_xy_m': 0.0003302690621427079}}, 'reason': "Planning failed nut1_approach: {'result_is_none': True}", 'maximum_causal_attempts': 1, 'qualified': False}, 'd165d41b3a6f07fd5f922946c0bf96eb623511cbc09115ccc37f4a45cea3ce72': {'source_delivery': 'clean/episode041', 'source_result': '@TASK_ROOT@/source/x5/clean/seed_000449/result.json', 'source_result_sha256': '9fa75465199726d9556fe52f96cef67fd92059d42766535aa04474f33619ecf3', 'handoffs': {'0': {'object': 'nut0', 'donor_arm': 0, 'receiver_arm': 1, 'target_position_m': [0.0, -0.31, 0.7736418843269348], 'measured_position_m': [-0.00044074890320189297, -0.31006085872650146, 0.7736419439315796], 'placement_error_xy_m': 0.0004449307589558762}, '1': {'object': 'nut1', 'donor_arm': 1, 'receiver_arm': 0, 'target_position_m': [0.0, -0.34, 0.7736418843269348], 'measured_position_m': [0.0002444586716592312, -0.34023424983024597, 0.7736419439315796], 'placement_error_xy_m': 0.0003385749918698233}}, 'reason': 'Tracking error nut0_approach: 0.40177887181965966', 'maximum_causal_attempts': 1, 'qualified': False}, '3c771f5e18623b5f3003f8081d3f065dce4bb2c3a6bab0ff76986fc17feb81df': {'source_delivery': 'clean/episode045', 'source_result': '@TASK_ROOT@/source/x5/clean/seed_000458/result.json', 'source_result_sha256': 'f5faf9e2cab64970261698fa2fb3f93571e3864478ffcc1dafbaafd4114249ec', 'handoffs': {'0': {'object': 'nut0', 'donor_arm': 1, 'receiver_arm': 0, 'target_position_m': [0.0, -0.34, 0.7736418843269348], 'measured_position_m': [0.000493612140417099, -0.34033167362213135, 0.7736420035362244], 'placement_error_xy_m': 0.0005946934813707492}}, 'reason': "Planning failed nut0_approach: {'result_is_none': True}", 'maximum_causal_attempts': 1, 'qualified': False}, 'd93b1fae190d51b03ec60ffe5b3049ee8973e42c702edf4d29655e4752307a5c': {'source_delivery': 'clean/episode050', 'source_result': '@TASK_ROOT@/source/x5/clean/seed_000478/result.json', 'source_result_sha256': '0892869fda110504abd175eab7d5b9020d1bb8aae7a9d8a1db7ab7ebc5a88544', 'handoffs': {'0': {'object': 'nut0', 'donor_arm': 0, 'receiver_arm': 1, 'target_position_m': [0.0, -0.31, 0.7736418843269348], 'measured_position_m': [-0.00044008917757309973, -0.31007787585258484, 0.7736419439315796], 'placement_error_xy_m': 0.00044692631678251303}}, 'reason': 'Tracking error nut0_approach: 0.40542550676238376', 'maximum_causal_attempts': 1, 'qualified': False}, '7b50bdbc1a6dae31b1dd0f1fed735a1b24774b71898ce12ac3496a6c7da63330': {'source_delivery': 'clean/episode055', 'source_result': '@TASK_ROOT@/source/x5/clean/seed_000487/result.json', 'source_result_sha256': 'a9791b42000f66f17d10b69bb05831de8bda8e81dccdeb625dc2ad7d935c2b13', 'handoffs': {'1': {'object': 'nut1', 'donor_arm': 1, 'receiver_arm': 0, 'target_position_m': [0.0, -0.34, 0.7736418843269348], 'measured_position_m': [0.00024172640405595303, -0.34022194147109985, 0.7736419439315796], 'placement_error_xy_m': 0.0003281610443239388}}, 'reason': "Planning failed nut1_approach: {'result_is_none': True}", 'maximum_causal_attempts': 1, 'qualified': False}, '90a4bb636ebd11d0013c7d6f43d2c11a9261980260ca2c86f2970de17641f1ac': {'source_delivery': 'clean/episode056', 'source_result': '@TASK_ROOT@/source/x5/clean/seed_000492/result.json', 'source_result_sha256': '636a55fcf229b54f69bee5e2649d897498e9cdfddf690570d53935de40e7c7f7', 'handoffs': {'1': {'object': 'nut1', 'donor_arm': 0, 'receiver_arm': 1, 'target_position_m': [0.0, -0.31, 0.7736418843269348], 'measured_position_m': [-0.0004540652735158801, -0.3100508749485016, 0.7736419439315796], 'placement_error_xy_m': 0.00045690648167660125}}, 'reason': 'Tracking error nut1_approach: 0.3485020983861165', 'maximum_causal_attempts': 1, 'qualified': False}, 'ad576b9c21a691939d00895a6c91bc214fc087ab0b5a37f202cfce5da9297c18': {'source_delivery': 'clean/episode058', 'source_result': '@TASK_ROOT@/source/x5/clean/seed_000495/result.json', 'source_result_sha256': '4ea1d96df957657e5dab3c271506116b59b40b33a9497bbff4eef24adec742a7', 'handoffs': {'1': {'object': 'nut1', 'donor_arm': 0, 'receiver_arm': 1, 'target_position_m': [0.0, -0.31, 0.7736418843269348], 'measured_position_m': [-0.0002904630091506988, -0.31006187200546265, 0.7736419439315796], 'placement_error_xy_m': 0.0002969796369195184}}, 'reason': 'Tracking error nut1_approach: 0.40651571999163355', 'maximum_causal_attempts': 1, 'qualified': False}, 'b0678526f301224b751b07b3d554d3e8429e6f2f63f2ea4479187ac8ef12c771': {'source_delivery': 'clean/episode074', 'source_result': '@TASK_ROOT@/source/x5/clean/seed_000532/result.json', 'source_result_sha256': '7470ea6afb4da9d601aa8dd9d338a0558b18df927cd132be3a00f8908309d599', 'handoffs': {'0': {'object': 'nut0', 'donor_arm': 1, 'receiver_arm': 0, 'target_position_m': [0.0, -0.34, 0.7736418843269348], 'measured_position_m': [0.00024518428836017847, -0.3402230441570282, 0.7736419439315796], 'placement_error_xy_m': 0.0003314574350396983}}, 'reason': "Planning failed nut0_approach: {'result_is_none': True}", 'maximum_causal_attempts': 1, 'qualified': False}, '3d97b09ae2bbb74c6b1b65a7b34ec92da51c206ae9158b276f35dcd20b4f8694': {'source_delivery': 'clean/episode043', 'source_result': '@TASK_ROOT@/source/x5/clean/seed_000454/result.json', 'source_result_sha256': 'de4222838daf49925c3a09dcc6061823885af396849abf385dd8abe74359bf5c', 'handoffs': {'1': {'object': 'nut1', 'donor_arm': 1, 'receiver_arm': 0, 'target_position_m': [0.0, -0.34, 0.7736418843269348], 'measured_position_m': [0.0004899011109955609, -0.3403433561325073, 0.7736419439315796], 'placement_error_xy_m': 0.0005982445422108381}, '2': {'object': 'nut2', 'donor_arm': 0, 'receiver_arm': 1, 'target_position_m': [0.0, -0.31, 0.7736418843269348], 'measured_position_m': [-0.0005995320389047265, -0.31017905473709106, 0.7736420035362244], 'placement_error_xy_m': 0.0006256990207344179}}, 'reason': "Planning failed nut1_approach: {'result_is_none': True}", 'maximum_causal_attempts': 1, 'qualified': False}, '91b63db059f93c12820ec98ca674856adf7f31c93d5056623d3329d1cca29f18': {'source_delivery': 'clean/episode048', 'source_result': '@TASK_ROOT@/source/x5/clean/seed_000473/result.json', 'source_result_sha256': '76156bf542bc88de171be8a1f295d142636a149cd6ec01d543fb299215e8d177', 'handoffs': {'1': {'object': 'nut1', 'donor_arm': 1, 'receiver_arm': 0, 'target_position_m': [0.0, -0.34, 0.7736418843269348], 'measured_position_m': [0.0002311403804924339, -0.3401985168457031, 0.7736419439315796], 'placement_error_xy_m': 0.0003046880593690796}}, 'reason': "Planning failed nut1_approach: {'result_is_none': True}", 'maximum_causal_attempts': 1, 'qualified': False}, 'e1df91f26931e199f05d15f48c7b1fff181bbf21b10d2f8dd46eeac85fe7c683': {'source_delivery': 'clean/episode049', 'source_result': '@TASK_ROOT@/source/x5/clean/seed_000474/result.json', 'source_result_sha256': '963c034a109738469fa1f34716e3c1ea29131f715fe58b7eccd8bc5533a8d392', 'handoffs': {'2': {'object': 'nut2', 'donor_arm': 0, 'receiver_arm': 1, 'target_position_m': [0.0, -0.31, 0.7736418843269348], 'measured_position_m': [-0.0005948611069470644, -0.31013357639312744, 0.7736419439315796], 'placement_error_xy_m': 0.0006096740025285843}}, 'reason': 'Measured right-arm cross-side nut2 descent infeasible after first two released pairs passed in v25', 'maximum_causal_attempts': 1, 'qualified': False}, 'd1a5fb4f5a39e7b24fb001f92f1a74e962ef94b0ebaa6ed516b5f46b456ce8e1': {'source_delivery': 'clean/episode066', 'source_result': '@TASK_ROOT@/source/x5/clean/seed_000518/result.json', 'source_result_sha256': 'caa89342cc009be83e2fbb6ac36a46ec396a752acef9a38aa375c156b471c353', 'handoffs': {'1': {'object': 'nut1', 'donor_arm': 1, 'receiver_arm': 0, 'target_position_m': [0.0, -0.34, 0.7736418843269348], 'measured_position_m': [0.00024342288088519126, -0.3402208387851715, 0.7736419439315796], 'placement_error_xy_m': 0.00032867075923249245}}, 'reason': 'Source handoff qualified; reset-feed finish reached only7.28mm after9 strokes; retry with measured cumulative helix', 'maximum_causal_attempts': 1, 'qualified': False}, 'd0dcf6d11ddb14cd18b559e07d15b453006178733154402ad66157b0b9d2c566': {'source_delivery': 'clean/episode013', 'source_result': '@TASK_ROOT@/source/x5/clean/seed_000356/result.json', 'source_result_sha256': '9d65d2e9c4651fed889244ad5dfe5518c9f2e79193ddf2dfec576305bcf8edd1', 'handoffs': {'1': {'object': 'nut1', 'donor_arm': 1, 'receiver_arm': 0, 'target_position_m': [0.0, -0.31, 0.7736418843269348], 'measured_position_m': [0.00020645720360334963, -0.3102017045021057, 0.7736419439315796], 'placement_error_xy_m': 0.00028863347534447456}}, 'reason': 'Short-segment feedback passed nut0; nut1 cross-side approach failed tracking; source used staged handoff', 'maximum_causal_attempts': 1, 'qualified': False}}

def source_handoff(c,i):
 if str(i) not in _RECOVERY_LAYOUTS[c.report.get('source_layout_sha256')]['handoffs']:return
 assert c.report.get('source_layout_sha256')==_HANDOFF_LAYOUT_SHA,'Source handoff trial is scoped to the preserved layout'
 nut='nut'+str(i);position,rotation=c.pose(nut);bolt_position,_=c.pose('bolt'+str(i));donor='left' if position[0]<0 else 'right';receiver='left' if bolt_position[0]<0 else 'right'
 assert donor!=receiver,'Expected opposite-side source pickup and placement arms'
 tool=Rotation.from_rotvec([0,0,np.radians(-60)]).as_matrix()@np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])
 request=_RECOVERY_LAYOUTS[c.report['source_layout_sha256']]['handoffs'][str(i)];assert donor==('left' if request['donor_arm']==0 else 'right') and receiver==('left' if request['receiver_arm']==0 else 'right');park=np.array(request['target_position_m']);start_frame=c.frames
 c.report.setdefault('source_handoffs',[]).append({'nut':nut,'donor':donor,'receiver':receiver,'source_position_m':position.tolist(),'target_position_m':park.tolist(),'source_route':_RECOVERY_LAYOUTS[c.report['source_layout_sha256']]['source_result'],'start_frame':start_frame,'accepted':False});entry=c.report['source_handoffs'][-1];c.save()
 c.grips[donor]=.04;c.move(donor,position+[0,0,.09],tool,f'{nut}_handoff_donor_approach')
 goal=position+[0,0,.002]-tool@np.array([0,0,c.r['tcp_offset_m']]);c.line_hand(donor,goal,tool,f'{nut}_handoff_descend')
 c.grips[donor]=.016;c.tick(f'{nut}_handoff_grasp',18)
 before=c.pose(nut)[0];hp,hr=c.hand(donor);c.line_hand(donor,hp+[0,0,.08],tool,f'{nut}_handoff_lift');lifted=c.pose(nut)[0]
 if lifted[2]-before[2]<.045:raise RuntimeError('Physical grasp did not lift source handoff '+nut)
 hp,hr=c.hand(donor);measured,_=c.pose(nut);relative=hr.T@(measured-hp)
 c.move(donor,park+[0,0,.08]-tool@relative,tool,f'{nut}_handoff_transfer',tcp=False)
 c.tick(f'{nut}_handoff_transfer_settle',12)
 hp,hr=c.hand(donor);measured,_=c.pose(nut);new_relative=hr.T@(measured-hp)
 if np.linalg.norm(new_relative-relative)>.012:raise RuntimeError('Nut slipped before source handoff placement '+nut)
 c.line_hand(donor,park+[0,0,.002]-tool@new_relative,tool,f'{nut}_handoff_place',speed=.07)
 c.grips[donor]=.04;c.tick(f'{nut}_handoff_release',18)
 hp,hr=c.hand(donor);c.line_hand(donor,hp+[0,0,.08],hr,f'{nut}_handoff_retreat')
 hotload.load('routing',c.TASK/'code/routing.py').home(c,donor,f'{nut}_handoff_donor_home')
 c.tick(f'{nut}_handoff_stable',12);measured,rotation=c.pose(nut);xy=float(np.linalg.norm(measured[:2]-park[:2]));z=float(abs(measured[2]-park[2]));axis=float(np.degrees(np.arccos(np.clip(rotation[2,2],-1,1))))
 entry.update(measured_position_m=measured.tolist(),placement_error_xy_m=xy,placement_error_z_m=z,axis_deg=axis,end_frame=c.frames);c.save()
 if xy>.015 or z>.005:raise RuntimeError('Nut slipped outside source handoff parking region '+nut)
 if axis>15:raise RuntimeError('Nut tilted during source handoff placement '+nut)
 entry['accepted']=True;c.save()

def _run_source_route(c,start_index=0):
 c.tick('initial_source_state' if start_index==0 else 'diagnostic_resume',6)
 for i in range(start_index,3):
  c.record_motion_history=True;c.motion_history={s:[np.asarray(c.rm.get_joint(c.robots[s])[0]).copy()] for s in c.robots}
  c.joint_velocity_limits=np.full(7,1.8)
  nut='nut'+str(i);bolt='bolt'+str(i);source_handoff(c,i);p,nr=c.pose(nut);bp,br=c.pose(bolt);side='left' if bp[0]<0 else 'right'
  # A fixed top-down hand orientation, and a measured grasp offset throughout.
  tool=Rotation.from_rotvec([0,0,np.radians(-60)]).as_matrix()@np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])
  c.grips[side]=.04;c.move(side,p+[0,0,.09],tool,f'{nut}_approach');hand_goal=p+[0,0,.002]-tool@np.array([0,0,c.r['tcp_offset_m']]);c.line_hand(side,hand_goal,tool,f'{nut}_descend')
  c.grips[side]=.016;c.tick(f'{nut}_grasp',18)
  before=c.pose(nut)[0];hp,hr=c.hand(side);c.line_hand(side,hp+[0,0,.08],tool,f'{nut}_lift');lifted=c.pose(nut)[0]
  if lifted[2]-before[2]<.045:raise RuntimeError('Physical grasp did not lift '+nut)
  hp,hr=c.hand(side);np_,nr=c.pose(nut);rel=hr.T@(np_-hp);bolt_top=c.box(bolt)[1][2];nut_low_local=c.bounds[nut][0][2];entry_root_z=bolt_top-nut_low_local-.0035
  c.report.setdefault('grasp_offsets',[]).append({'nut':nut,'hand_relative_nut':rel.tolist(),'phase':'after_lift'});c.save()
  above=np.array([bp[0],bp[1],entry_root_z+.025]);c.move(side,above-tool@rel,tool,f'{nut}_transfer',tcp=False)
  # Settle and centre the carried nut before any bolt contact. Correct in air,
  # where lateral corrections cannot push against a thread rim.
  c.tick(f'{nut}_air_settle',18)
  for air_correction in range(3):
   hp,hr=c.hand(side);np_,nr=c.pose(nut);delta=above-np_
   if np.linalg.norm(delta)<.0005:break
   delta*=min(1.,.006/max(np.linalg.norm(delta),1e-12))
   c.local(side,hp+delta,tool,f'{nut}_air_center',duration=.25);c.tick(f'{nut}_air_center_settle',12)
  c.report.setdefault('air_entry_metrics',[]).append(c.metric(i));c.save()
  # Re-read the contact grasp offset after acceleration; do not teleport the nut.
  hp,hr=c.hand(side);np_,nr=c.pose(nut);newrel=hr.T@(np_-hp)
  if np.linalg.norm(newrel-rel)>.012:raise RuntimeError('Nut slipped before insertion '+nut)
  rel=newrel;entry=np.array([bp[0],bp[1],entry_root_z]);c.line_hand(side,entry-tool@rel,tool,f'{nut}_thread_entry',speed=.07)
  # Wait for the final local stroke, then correct using measured nut pose.
  c.tick(f'{nut}_entry_converge',18)
  for correction in range(4):
   if c.metric(i)['axis_deg']>15:raise RuntimeError('Nut tilted beyond entry safety bound '+nut)
   measured=c.pose(nut)[0];delta=entry-measured
   if np.linalg.norm(delta[:2])<.001 and abs(delta[2])<.001:break
   if np.linalg.norm(delta)>.012:delta*=.012/np.linalg.norm(delta)
   hp,hr=c.hand(side);c.local(side,hp+delta,hr,f'{nut}_entry_correction',duration=.25);c.tick(f'{nut}_entry_correction_settle',12)
  entry_metric=c.metric(i);c.report.setdefault('entry_metrics',[]).append(entry_metric);c.save()
  if entry_metric['xy_m']>.003:raise RuntimeError('Nut/bolt thread-entry alignment exceeded 3 mm '+nut)
  if entry_metric['depth_m']<.0025:raise RuntimeError('Thread contact lost: insufficient load-bearing entry before reorientation '+nut)
  finish_pair(c,i,tool)
 for s in c.robots:
  c.grips[s]=.04;hotload.load('routing',c.TASK/'code/routing.py').home(c,s,'both_arms_home_'+s)
 c.tick('final_stable',60)

def _run_bounded_source_route(c,start_index=0):
 import types
 sentinel=object();prior=c.__dict__.get('tick',sentinel);original_tick=c.tick
 def bounded_tick(self,phase,n=1):
  for _ in range(n):
   if not self.capture and self.frames>=getattr(self,'qualification_frame_cap',2400):raise RuntimeError('Complete-episode physical clock limit reached in source handoff qualification')
   original_tick(phase,1)
 c.tick=types.MethodType(bounded_tick,c)
 try:return _run_source_route(c,start_index=start_index)
 finally:
  if prior is sentinel:c.__dict__.pop('tick',None)
  else:c.tick=prior


def assess_open_pregrasp(seed,goal,points,positions,origin,endpoint_rotation_error,max_rotation_error):
 seed=np.asarray(seed);goal=np.asarray(goal);points=np.asarray(points);positions=np.asarray(positions);origin=np.asarray(origin);axis=goal-origin
 fraction=np.clip(((positions-origin)@axis)/max(float(np.dot(axis,axis)),1e-12),0,1)
 stats={'joint_excursion_rad':float(np.max(np.abs(points-seed))),'endpoint_error_m':float(np.linalg.norm(positions[-1]-goal)),'max_hand_line_deviation_m':float(np.max(np.linalg.norm(positions-(origin+fraction[:,None]*axis),axis=1))),'min_hand_z_m':float(positions[:,2].min()),'max_hand_z_m':float(positions[:,2].max()),'endpoint_rotation_error_rad':float(endpoint_rotation_error),'max_rotation_error_rad':float(max_rotation_error)}
 passed=stats['joint_excursion_rad']<=1.2 and stats['endpoint_error_m']<=.001 and stats['max_hand_line_deviation_m']<=.025 and stats['min_hand_z_m']>=min(origin[2],goal[2])-.0005 and stats['max_hand_z_m']<=max(origin[2],goal[2])+.03 and stats['endpoint_rotation_error_rad']<=.025 and stats['max_rotation_error_rad']<=.06
 return bool(passed),stats

def run(c,start_index=0):
 global _HANDOFF_LAYOUT_SHA
 _HANDOFF_LAYOUT_SHA=c.report.get('source_layout_sha256');assert _HANDOFF_LAYOUT_SHA in _RECOVERY_LAYOUTS
 record=_RECOVERY_LAYOUTS[_HANDOFF_LAYOUT_SHA];source=Path(record['source_result']);assert hashlib.sha256(source.read_bytes()).hexdigest()==record['source_result_sha256']
 c.report['source_route_recovery_v27']={'source_result_sha256':record['source_result_sha256'],'targeted_handoff_nuts':list(record['handoffs']),'source_layout_and_final_contract_unchanged':True,'maximum_causal_attempts':1}
 import types
 sentinel=object();previous=c.__dict__.get('contact_plan',sentinel);original=c.contact_plan
 def scoped_contact(self,side,seed,goal,rotation):
  try:return original(side,seed,goal,rotation)
  except RuntimeError:
   phase=getattr(self,'_local_phase_context','')
   if phase not in {f'nut{j}_handoff_descend' for j in range(3)} or self.grips[side]<.035 or self.report.get('source_layout_sha256')!=_HANDOFF_LAYOUT_SHA:raise
   planner=self.rm.planner[self.robots[side].robot_name];quat=Rotation.from_matrix(rotation).as_quat();path=planner.plan_path(seed,np.r_[goal,quat[3],quat[:3]].tolist(),self.robots[side].entity_origin_pose)
   if path['status']!='Success':raise
   points=np.asarray(path['position']);base=np.asarray(self.robots[side].entity_origin_pose);poses=[self.fk.fk(q,base) for q in points];positions=np.asarray([p for p,r in poses]);origin=self.fk.fk(seed,base)[0];rotation_errors=[float(Rotation.from_matrix(r@rotation.T).magnitude()) for p,r in poses]
   passed,stats=assess_open_pregrasp(seed,goal,points,positions,origin,rotation_errors[-1],max(rotation_errors));self.report.setdefault('source_handoff_pregrasp_envelope_checks',[]).append(dict(frame=self.frames,phase=phase,side=side,passed=passed,**stats));self.save()
   if not passed:raise
   self.report.setdefault('source_handoff_pregrasp_branch_recovery',[]).append({'frame':self.frames,'phase':phase,'position':points.tolist(),'hand_positions_m':positions.tolist(),'collision_checked':True,'gripper_open':True,'envelope':stats});self.save()
   return path,points[-1]
 c.contact_plan=types.MethodType(scoped_contact,c)
 try:return _run_bounded_source_route(c,start_index=start_index)
 finally:
  if previous is sentinel:c.__dict__.pop('contact_plan',None)
  else:c.contact_plan=previous
