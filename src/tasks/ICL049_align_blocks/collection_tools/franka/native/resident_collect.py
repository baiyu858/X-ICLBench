"""Recollect from original source poses in the one existing physical scene."""
import copy,hashlib,json,time,traceback,shutil,sys
from pathlib import Path
from run_franka import atomic,sha
from franka_config import load_task_bundle,save_task_bundle,apply_native_home
from icl061_control import ICL061MetaControl
ROOT=Path(__file__).resolve().parents[1]
def collect(previous,output,row=None):
    import numpy as np,run_franka
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    env=previous.env;app=run_franka.RESIDENT_APP;row=row or previous.row;plan=previous.plan;arm_sides=('left','right')
    bundle=load_task_bundle(config_path=ROOT/'configs/franka.yml');common=bundle['common'];r=common['robot']
    assert common['_sha256']==plan['franka_config_sha256']
    save_task_bundle(out,bundle)
    for name in ['native_config_used.yml','franka_curobo.yml','camera_stand_used.json']:
        q=previous.out/name
        if q.is_file():shutil.copy2(q,out/name)
    from icl061_scene import tabletop_layout
    for label,path in row['assets'].items():assert path==previous.row['assets'][label] and sha(path)==row['asset_sha256'][label]
    for section in ['Table','Room','Ground','Background','Geometry']:assert row['layout'][section]==previous.row['layout'][section],section
    atomic(out/'layout.json',tabletop_layout(row['layout'],common));atomic(out/'source_correspondence.json',row)
    report={'task':plan['task'],'status':'running','source_episode':row['source_episode'],'episode_id':row['episode_id'],'robot_task_success':False,'independent_task_success':False,'frames':0,'duration_limit_s':24,'head_video':'video.mp4','resident_reused':True,'reset_from_source':True,'camera_stand':previous.report['camera_stand']}
    def save():atomic(out/'result.json',report)
    save()
    # Native setters restore all initial object poses and velocities before any captured frame.
    env.sim_step(render=False)
    # Complete prior graphics/physics work before replacing visual references.
    import torch
    torch.cuda.synchronize()
    env.render()
    app.update()
    stage=env.scene_manager.stage
    # Clutter nodes and the dome light persist; replay_hard switches visibility
    # and transforms instead of recycling RTX geometry identifiers.
    from replay_hard import replay_hard
    report['hard_scene']=replay_hard(env,row,out)
    for groups in row['layout']['Rigid'].values():
        for spec in groups:
            obj=previous.rigid[spec['label']]
            obj.set_world_pose(position=np.asarray(spec['default_pos']),orientation=np.asarray(spec['default_ori']))
            zero=obj._backend_utils.convert(np.zeros(3),obj._device)
            obj.set_linear_velocity(zero);obj.set_angular_velocity(zero)
    apply_native_home(env,common,['left','right'])
    env.sim_step(render=False)
    report['reset_source_poses']={k:previous.pose(k)[0].tolist() for k in previous.rigid}
    modalities=None;recorders={};frames=0;passed=False;started=time.monotonic()
    try:
        from shared_runtime.tiled_video_capture import RGBVideoRecorder
        from scene_evidence import setup as setup_evidence
        contact_subscription=setup_evidence(env,row,out,report)
        from scipy.spatial.transform import Rotation
        from pxr import Usd,UsdGeom
        from icl061_modalities import ICL061Modalities,VIDEO_FILES
        from icl061_synchronization import capture_step
        from icl061_motion import plan_joint_with_graph
        rm=env.robot_manager;robots=dict(zip(arm_sides,rm.robot_list));home={s:rm.get_joint(rob)[0].copy() for s,rob in robots.items()};targets=copy.deepcopy(home);grips={s:r['gripper_open_m'] for s in arm_sides};fps=30
        modalities=ICL061Modalities(out,env,robots,rm,common,fps=fps)
        for cam,filename in VIDEO_FILES.items():
            rec=RGBVideoRecorder(env,out/filename,camera_name=cam,fps=fps,every_steps=1,episode_writer=modalities);recorders[cam]=rec;rec.warmup(render_frames=10 if len(recorders)==1 else 1)
        modalities.arm_after_warmup();origin=int(env.sim.sim.current_time_step_index);report['timeline_origin_sim_step']=origin;recording_step=0
        rigid={str(o.instance_config['label']):o for o in env.scene_manager.get_objects(env_ids=[0],object_type='rigid').values()}
        geometry={str(o.instance_config['label']):o for o in env.scene_manager.get_objects(env_ids=[0],object_type='geometry').values()}
        lm=env.scene_manager.layout_manager
        def pose(label):
            inst=lm.get_instance_name(label=label,env_idx=0);p,q=lm.get_instance_pose(inst_name=inst,env_idx=0);return np.asarray(p),Rotation.from_quat([*q[1:],q[0]]).as_matrix()
        def hand(s):
            p=np.asarray(rm.get_real_endpose(robots[s],is_relative=False)[0]);return p[:3],Rotation.from_quat([*p[4:7],p[3]]).as_matrix()
        def bounds(obj):
            # Fabric moves rigid bodies without updating their USD transforms.
            # Compose original local geometry with the measured physics pose.
            box=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default']).ComputeUntransformedBound(env.scene_manager.stage.GetPrimAtPath(obj.prim_path)).ComputeAlignedRange()
            low,high=np.asarray(box.GetMin()),np.asarray(box.GetMax());scale=np.asarray(obj.instance_config.get('scale',[1.,1.,1.]));label=str(obj.instance_config['label']);p,rot=pose(label)
            corners=np.array([[x,y,z] for x in [low[0],high[0]] for y in [low[1],high[1]] for z in [low[2],high[2]]]);world=(corners*scale)@rot.T+p
            return world.min(axis=0),world.max(axis=0)
        physics_callbacks=[]
        def tick(phase):
            nonlocal frames,recording_step
            if frames>=720:raise RuntimeError('Duration limit: strictly below 24s; reject this attempt')
            if time.monotonic()-started>1800:raise RuntimeError('Worker wall deadline')
            info={}
            for s,rob in robots.items():
                info[rm.process_name(rob.arm_name)]={'position':targets[s].tolist(),'velocity':[0.]*7};info[rm.process_name(rob.gripper_name)]={'position':[grips[s]]*2,'velocity':[0.,0.]}
            env.step([ICL061MetaControl(info)]);target=capture_step(frames,env.dt,fps)
            while recording_step<target:
                env.sim_step(render=recording_step+1==target);recording_step+=1;[callback() for callback in physics_callbacks]
            env.sim.sim.forward();absolute=int(env.sim.sim.current_time_step_index);assert absolute-origin==recording_step
            modalities.set_context(frame=frames,phase=phase,step=recording_step,timestamp=recording_step*env.dt,absolute_step=absolute,targets={s:targets[s].tolist() for s in arm_sides},gripper_targets={s:[grips[s]]*2 for s in arm_sides})
            # All five cameras share the same rendered physics state. Prime
            # it once, then read the other four products without four extra
            # identical render passes. No physics tick is skipped.
            render=env.render
            try:
                for index,rec in enumerate(recorders.values()):
                    if index:env.render=lambda:None
                    rec.capture(force=True)
            finally:env.render=render
            trace={'frame_idx':frames,'step':recording_step,'timestamp':recording_step*env.dt,'phase':phase,'objects':{k:pose(k)[0].tolist() for k in rigid},'orientations':{k:pose(k)[1].tolist() for k in rigid}}
            with (out/'object_trace.jsonl').open('a') as f:f.write(json.dumps(trace)+'\n')
            frames+=1
            if frames%30==0:report.update(frames=frames,video_duration_s=frames/30);save()
        def run_path(s,path,phase):
            if path['status']!='Success':raise RuntimeError('Planning failed '+phase+': '+str(path.get('diagnostics')))
            positions=np.asarray(path['position']);start=rm.get_joint(robots[s])[0];positions=np.vstack([start,positions]);times=np.r_[0,np.cumsum(np.max(np.abs(np.diff(positions,axis=0)),axis=1)/1.9)]
            n=max(2,int(np.ceil(times[-1]*fps))+1);ts=np.linspace(0,max(times[-1],1e-6),n)
            for t in ts:
                targets[s]=np.array([np.interp(t,times,positions[:,j]) for j in range(7)]);tick(phase)
            for _ in range(30):
                tick(phase+'_track')
                if np.max(np.abs(rm.get_joint(robots[s])[0]-positions[-1]))<.012:break
        def move(s,pos,rot,phase,tcp=False,preplanned=None):
            rot=np.asarray(rot);pos=np.asarray(pos,dtype=float)
            if tcp:pos=pos-rot@np.array([0,0,r['tcp_offset_m']])
            q=Rotation.from_matrix(rot).as_quat();goal=pos.tolist()+[q[3],*q[:3]];rob=robots[s];planner_obj=rm.planner[rob.robot_name]
            path=preplanned if preplanned is not None else planner_obj.plan_path(rm.get_joint(rob)[0],goal,rob.entity_origin_pose)
            report['current_phase']=phase;report.setdefault('motion_plans',[]).append({'phase':phase,'arm':s,'goal':goal,'status':path['status']});save();run_path(s,path,phase)
            measured,_=hand(s)
            report['motion_plans'][-1].update(measured=measured.tolist(),tracking_error_m=float(np.linalg.norm(measured-pos)),joint_target=targets[s].tolist(),joint_measured=rm.get_joint(rob)[0].tolist(),gripper_measured=rm.get_end_effector_real_val(rob)[0].tolist(),frame=frames);save()
            if np.linalg.norm(measured-pos)>.018:raise RuntimeError('Tracking error '+phase)
        from types import SimpleNamespace
        from task_strategy import run_task
        ctx=SimpleNamespace(env=env,row=row,plan=plan,report=report,out=out,r=r,common=common,rm=rm,robots=robots,home=home,targets=targets,grips=grips,arm_sides=arm_sides,rigid=rigid,geometry=geometry,pose=pose,hand=hand,bounds=bounds,tick=tick,run_path=run_path,move=move,save=save,callbacks=physics_callbacks)
        globals()['ACTIVE_CONTEXT']=ctx
        from audit_active_scene import audit
        audit(ctx)
        checks=run_task(ctx)
        for s in arm_sides:
            grips[s]=r['gripper_open_m'];run_path(s,plan_joint_with_graph(rm.planner[robots[s].robot_name],rm.get_joint(robots[s])[0],home[s]),s+'_home')
        for _ in range(60):tick('final_settle')
        home_error=max(float(np.max(np.abs(rm.get_joint(robots[s])[0]-home[s]))) for s in arm_sides)
        contact_ok=report['contacts']['tool_robot']>0 and all(n>0 for n in report['contacts']['tool_cubes'].values()) and not report['contacts']['direct_robot_cube']
        passed=checks['passed'] and home_error<.06 and frames<720 and contact_ok
        report['contact_passed']=contact_ok
        report.update(status='completed' if passed else 'failed',robot_task_success=bool(checks['passed']),independent_task_success=bool(passed),independent_checks=checks,home_joint_max_error=home_error,video_duration_s=frames/30)
        atomic(out/'independent_validation.json',dict(checks,home_error=home_error,duration_s=frames/30));save()
    except BaseException as exc:
        traceback.print_exc();report.update(status='failed',error=repr(exc),traceback=traceback.format_exc());passed=False;save()
    finally:
        errors=[]
        for cam,rec in recorders.items():
            try:rec.close()
            except Exception as exc:errors.append([cam,repr(exc)])
        if modalities is not None:
            try:report['modalities']=modalities.close(expected_frames=frames)
            except Exception as exc:errors.append(['modalities',repr(exc)])
        if errors:passed=False;report.update(status='failed',cleanup_errors=errors,robot_task_success=False,independent_task_success=False)
        report.update(frames=frames,video_duration_s=frames/30,exit_code=0 if passed else 1,writers_closed=not errors);save();atomic(out/'writers_closed.json',{'all_managed_writers_closed':not errors,'errors':errors,'frames':frames})
        sys.stdout.flush();sys.stderr.flush()
        globals()['LAST_ENV']=env
        globals()['LAST_REPORT']=report
    return 0 if passed else 1
