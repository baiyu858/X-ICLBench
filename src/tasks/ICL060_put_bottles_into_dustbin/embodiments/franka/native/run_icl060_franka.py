
"""ICL060 source-corresponding dual-Franka expert. Successful video <=30 seconds."""
import argparse, copy, hashlib, json, os, sys, time, traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(HERE),'/autodl-fs/data/kangning']
from franka_config import load_task_bundle,save_task_bundle,apply_native_home,install_native_robot_factory,native_camera_profile,physics_dt
from icl061_scene import tabletop_layout,planner_table
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,x):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v))+'\n');t.replace(p)
def collision_scene(layout,base):
    import numpy as np
    from scipy.spatial.transform import Rotation
    model=planner_table(layout,base)
    bw,bx,by,bz=base[3:];br=Rotation.from_quat([bx,by,bz,bw]).as_matrix()
    item=layout['Geometry']['dustbin'][0];q=item['default_ori'];rot=Rotation.from_quat([*q[1:],q[0]]).as_matrix();scale=np.asarray(item['scale']);center=np.asarray(item['default_pos'])
    walls=[([x,0,0],[.02,.25,.22]) for x in [-.115,.115]]+ [([0,y,0],[.21,.02,.22]) for y in [-.115,.115]]+ [([0,0,-.074],[.25,.25,.072])]
    for i,(offset,dims) in enumerate(walls):
        pos=br.T@(center+rot@(np.asarray(offset)*scale)-np.asarray(base[:3]));q=Rotation.from_matrix(br.T@rot).as_quat()
        model['cuboid']['bin_wall_'+str(i)]={'dims':(np.asarray(dims)*scale).tolist(),'pose':pos.tolist()+[float(q[3]),*map(float,q[:3])]}
    return model
def main():
    a=argparse.ArgumentParser();a.add_argument('--gpu',type=int,required=True);a.add_argument('--case',type=int,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--preflight',action='store_true');args=a.parse_args()
    plan=json.loads((ROOT/'plan.json').read_text());row=next(x for x in plan['rows'] if x['episode_id']==args.case and x['split']=='clean')
    out=args.out;out.mkdir(parents=True,exist_ok=False)
    bundle=load_task_bundle();common=bundle['common'];r=common['robot'];assert common['_sha256']==plan['franka_config_sha256']
    for label,path in row['assets'].items():assert sha(path)==row['asset_sha256'][label],label
    layout=tabletop_layout(row['layout'],common)
    for section in ['Rigid','Geometry']:
        for group in layout.get(section,{}).values():
            for obj in group:
                if obj.get('label')=='camera_stand':continue
                original=next(x for g in row['layout'].get(section,{}).values() for x in g if x.get('label')==obj.get('label'))
                assert obj['default_pos'][:2]==original['default_pos'][:2] and obj['default_ori']==original['default_ori'] and obj.get('scale')==original.get('scale')
    save_task_bundle(out,bundle);atomic(out/'layout.json',layout);atomic(out/'source_correspondence.json',row)
    resources=bundle['resources']['environment'];REPO=Path(resources['robodojo_root']);SHARED=Path(resources['shared_runtime_python_root']);sys.path[:0]=[str(SHARED),str(REPO)]
    from shared_runtime.asset_paths import asset_root
    import yaml
    assets=asset_root(REPO);planner_source=assets/'Robots/franka/curobo_tmp.yml'
    planner=yaml.safe_load(planner_source.read_text().replace('${ASSETS_PATH}/Assets/Robots/franka',str(assets/'Robots/franka')))
    planner['robot_cfg']['kinematics']['asset_root_path']=str(assets/'Robots/franka')
    planner_path=out/'franka_curobo.yml';planner_path.write_text(yaml.safe_dump(planner))
    head_profile=native_camera_profile(common,'head');wrist_profile=native_camera_profile(common,'wrist');side='left';arm_sides=('left','right')
    config={'robots':{'base_pos':r['arms'][side]['base_pos'],'base_quat_wxyz':r['arms'][side]['base_quat_wxyz']}}
    report={'task':'ICL060_put_bottles_into_dustbin','status':'preflight','source_episode':row['source_episode'],'episode_id':args.case,'robot_task_success':False,'independent_task_success':False,'frames':0,'duration_limit_s':30,'head_video':'video.mp4'}
    def save():atomic(out/'result.json',report)
    save()
    if args.preflight:return 0
    app=env=modalities=None;recorders={};frames=0;passed=False;started=time.monotonic()
    try:
        selection = {'index': int(args.gpu)}
        args.gpu = selection['index']
        report['gpu_selection'] = selection
        save()
        print('[ICL060 GPU SELECT] '+json.dumps(selection), flush=True)
        from icl061_launch import launch_app
        app = launch_app(REPO, args.gpu, out/'kit.log')
        import numpy as np
        from omegaconf import OmegaConf
        from shared_runtime.official_environment import load_official_config, reset_official_environment, register_camera_type, CameraProfile
        from shared_runtime.tiled_video_capture import RGBVideoRecorder
        from shared_runtime.render_sync import configure_render_sync, render_sync_diagnostics
        cfg = configure_render_sync(load_official_config(REPO, 'put_bottles_into_dustbin', 0, 0,
            camera_profile=head_profile, capture_depth=True))
        # Configure asset globals before native modules take wildcard snapshots.
        from icl061_control import ICL061MetaControl, install_gripper_name_fix
        from task.RoboDojo.tasks.put_bottles_into_dustbin import put_bottles_into_dustbin as OriginalTask
        class BottleTask(OriginalTask):
            def run_reward(self): return None
        cfg.sim.dt=physics_dt(common)
        cfg.sim.render_interval = round(1/(physics_dt(common)*common['cameras']['fps']))
        OmegaConf.update(cfg, 'sim.frequency_settings',
            {'/app/runLoops/main/rateLimitFrequency':common['cameras']['fps']}, force_add=True)
        arm_sides = ('left','right')
        cfg.robot.robots = OmegaConf.create([{'robot_type':'arm','robot_name':'franka','coupled':False,
            'default_root_pos':r['arms'][name]['base_pos'],
            'default_root_rot':r['arms'][name]['base_quat_wxyz'],
            'need_planner':True, 'grasp_perfect_direction':'top_down'} for name in arm_sides])
        cfg.robot.planner_override_path = str(planner_path)
        cfg.robot.support_surface_z_m=float(layout['Table']['default_pos'][2]+layout['Table']['scale'][2]/2)
        cfg.robot.planner_scene_model = OmegaConf.create(planner_table(layout,
            config['robots']['base_pos']+config['robots']['base_quat_wxyz']))
        # Franka has no native wrist camera declaration.
        for key in ('cam_left_wrist', 'cam_right_wrist'):
            if key in cfg.camera.annotator: del cfg.camera.annotator[key]
        wrist=common['cameras']['wrist']
        register_camera_type(head_profile)
        register_camera_type(wrist_profile)
        for index, name in enumerate(arm_sides):
            camera_name='cam_'+name+'_wrist'
            cfg.camera[camera_name] = OmegaConf.create({'camera': {'type':wrist_profile.camera_type,'mesh':'pinhole',
                'mount_link':f'robot{index}/'+wrist['mount_link'],'pos':wrist['pos'],'ori':wrist['quat_wxyz']}})
            cfg.camera.annotator[camera_name] = OmegaConf.create({'enabled':True,
                'rgb_capture':{'type':'rgb','device':'cpu'},
                'distance_to_image_plane_capture':{'type':'distance_to_image_plane','device':'cpu'}})
        for name, front in common['cameras']['front'].items():
            profile = CameraProfile(position=tuple(front['pos']), quaternion_wxyz=tuple(front['quat_wxyz']),
                resolution=tuple(front['resolution']), focal_length_mm=front['focal_length_mm'],
                horizontal_aperture_mm=front['horizontal_aperture_mm'], vertical_aperture_mm=front['vertical_aperture_mm'],
                clipping_range_m=tuple(front['clipping_range_m']), fps=common['cameras']['fps'], camera_name=name)
            register_camera_type(profile)
            cfg.camera[name] = OmegaConf.create({'camera':{'type':profile.camera_type,'mesh':'pinhole',
                'pos':front['pos'],'ori':front['quat_wxyz']}})
            cfg.camera.annotator[name] = OmegaConf.create({'enabled':True,
                'rgb_capture':{'type':'rgb','device':'cpu'},
                'distance_to_image_plane_capture':{'type':'distance_to_image_plane','device':'cpu'}})
        # Fixtures used during initial setup match the exact saved effective layout.
        cfg.scene.Table.scale = list(layout['Table']['scale'])
        cfg.scene.Table.default_pos = list(layout['Table']['default_pos'])

        (out/'native_config_used.yml').write_text(OmegaConf.to_yaml(cfg))
        print('[ICL060] initializing official put_bottles_into_dustbin with Franka', flush=True)
        install_native_robot_factory(common)
        from task_packages.ICL060_put_bottles_into_dustbin.tools.expert.scene import local_asset_loading
        from env.robot_manager.robot_manager import RobotManager
        original_setup = RobotManager._setup_planner
        def arm_planner_setup(manager, arm):
            manager.planner_scene_model = OmegaConf.create(collision_scene(layout, arm.entity_origin_pose))
            return original_setup(manager, arm)
        RobotManager._setup_planner = arm_planner_setup
        with local_asset_loading(row['assets']):
            env = BottleTask(cfg, app)
            install_gripper_name_fix(env.robot_manager)
            reset_official_environment(env, layout, 0)
        RobotManager._setup_planner = original_setup
        from franka_config.level_table_stand import ensure_level_head_camera_stand
        report['camera_stand'] = ensure_level_head_camera_stand(env.scene_manager.stage, common)
        report['camera_stand']['implementation_sha256'] = hashlib.sha256(
            (Path(bundle['resources_source']).parent/'level_table_stand.py').read_bytes()).hexdigest()
        (out/'camera_stand_used.json').write_text(json.dumps(report['camera_stand'],indent=2)+'\n')
        save()

        apply_native_home(env,common,list(arm_sides))
        from scipy.spatial.transform import Rotation
        from pxr import Usd,UsdGeom
        from icl061_modalities import ICL061Modalities,VIDEO_FILES
        from icl061_synchronization import capture_step
        from icl061_motion import plan_joint_with_graph
        rm=env.robot_manager;robots=dict(zip(arm_sides,rm.robot_list));home={s:rm.get_joint(rob)[0].copy() for s,rob in robots.items()};targets=copy.deepcopy(home);grips={s:r['gripper_open_m'] for s in arm_sides};fps=30
        modalities=ICL061Modalities(out,env,robots,rm,common,fps=fps)
        for cam,filename in VIDEO_FILES.items():
            rec=RGBVideoRecorder(env,out/filename,camera_name=cam,fps=fps,every_steps=1,episode_writer=modalities);recorders[cam]=rec;rec.warmup()
        modalities.arm_after_warmup();origin=int(env.sim.sim.current_time_step_index);report['timeline_origin_sim_step']=origin;recording_step=0
        rigid={str(o.instance_config['label']):o for o in env.scene_manager.get_objects(env_ids=[0],object_type='rigid').values()}
        geometry={str(o.instance_config['label']):o for o in env.scene_manager.get_objects(env_ids=[0],object_type='geometry').values()}
        lm=env.scene_manager.layout_manager
        def pose(label):
            inst=lm.get_instance_name(label=label,env_idx=0);p,q=lm.get_instance_pose(inst_name=inst,env_idx=0);return np.asarray(p),Rotation.from_quat([*q[1:],q[0]]).as_matrix()
        def hand(s):
            p=np.asarray(rm.get_real_endpose(robots[s],is_relative=False)[0]);return p[:3],Rotation.from_quat([*p[4:7],p[3]]).as_matrix()
        def bounds(obj):
            box=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default']).ComputeWorldBound(env.scene_manager.stage.GetPrimAtPath(obj.prim_path)).ComputeAlignedRange();return np.asarray(box.GetMin()),np.asarray(box.GetMax())
        def tick(phase):
            nonlocal frames,recording_step
            if frames>=900:raise RuntimeError('Duration limit: 30s; reject this attempt')
            if time.monotonic()-started>1800:raise RuntimeError('Worker wall deadline')
            info={}
            for s,rob in robots.items():
                info[rm.process_name(rob.arm_name)]={'position':targets[s].tolist(),'velocity':[0.]*7};info[rm.process_name(rob.gripper_name)]={'position':[grips[s]]*2,'velocity':[0.,0.]}
            env.step([ICL061MetaControl(info)]);target=capture_step(frames,env.dt,fps)
            while recording_step<target:env.sim_step(render=recording_step+1==target);recording_step+=1
            env.sim.sim.forward();absolute=int(env.sim.sim.current_time_step_index);assert absolute-origin==recording_step
            modalities.set_context(frame=frames,phase=phase,step=recording_step,timestamp=recording_step*env.dt,absolute_step=absolute,targets={s:targets[s].tolist() for s in arm_sides},gripper_targets={s:[grips[s]]*2 for s in arm_sides})
            for rec in recorders.values():rec.capture(force=True)
            frames+=1
        def run_path(s,path,phase):
            if path['status']!='Success':raise RuntimeError('Planning failed '+phase+': '+str(path.get('diagnostics')))
            positions=np.asarray(path['position']);start=rm.get_joint(robots[s])[0];positions=np.vstack([start,positions]);times=np.r_[0,np.cumsum(np.max(np.abs(np.diff(positions,axis=0)),axis=1)/1.6)]
            n=max(2,int(np.ceil(times[-1]*fps))+1);ts=np.linspace(0,max(times[-1],1e-6),n)
            for t in ts:
                targets[s]=np.array([np.interp(t,times,positions[:,j]) for j in range(7)]);tick(phase)
            for _ in range(3):tick(phase+'_track')
        def move(s,pos,rot,phase,tcp=False):
            rot=np.asarray(rot);pos=np.asarray(pos,dtype=float)
            if tcp:pos=pos-rot@np.array([0,0,r['tcp_offset_m']])
            q=Rotation.from_matrix(rot).as_quat();goal=pos.tolist()+[q[3],*q[:3]];rob=robots[s];planner_obj=rm.planner[rob.robot_name]
            path=planner_obj.plan_path(rm.get_joint(rob)[0],goal,rob.entity_origin_pose)
            report['current_phase']=phase;report.setdefault('motion_plans',[]).append({'phase':phase,'arm':s,'goal':goal,'status':path['status']});save();run_path(s,path,phase)
            measured,_=hand(s)
            if np.linalg.norm(measured-pos)>.018:raise RuntimeError('Tracking error '+phase)
        for _ in range(6):tick('initial')
        bin_low,bin_high=bounds(geometry['dustbin']);bin_pos,bin_rot=pose('dustbin');report['bin_bounds']=[bin_low.tolist(),bin_high.tolist()];initial={name:pose(name)[0].tolist() for name in ['bottle0','bottle1']};report['initial_object_positions']=initial;save()
        for index,label in enumerate(['bottle0','bottle1']):
            pos,obj_rot=pose(label);low,high=bounds(rigid[label]);center=(low+high)/2
            s=min(arm_sides,key=lambda k:np.linalg.norm(pos[:2]-np.asarray(r['arms'][k]['base_pos'][:2])))
            axis=obj_rot[:,2].copy();axis[2]=0
            if np.linalg.norm(axis)<.1:axis=np.array([0.,1.,0.])
            axis/=np.linalg.norm(axis);profile=int(os.environ.get('ICL060_GRASP_PROFILE','0'));center[:2]+=axis[:2]*[0.,-.006,.006][profile%3];jaw=np.array([-axis[1],axis[0],0.])*(-1 if profile%3==1 else 1);down=np.array([0.,0.,-1.]);grasp_rot=np.column_stack([jaw,np.cross(down,jaw),down]);center[2]=max(center[2]-.002,layout['Table']['default_pos'][2]+layout['Table']['scale'][2]/2+.013)
            approach=center.copy();approach[2]+= .13
            move(s,approach,grasp_rot,label+'_approach',tcp=True);move(s,center,grasp_rot,label+'_descend',tcp=True)
            grips[s]=r['gripper_close_m']
            for _ in range(10):tick(label+'_close')
            before=pose(label)[0].copy();lift=center.copy();lift[2]=max(center[2]+.18,bin_high[2]+.16)
            move(s,lift,grasp_rot,label+'_lift',tcp=True)
            now,orot=pose(label)
            if now[2]-before[2]<.06:raise RuntimeError('Physical grasp failed '+label)
            hp,hr=hand(s);relative_rot=hr.T@orot;relative_pos=hr.T@(now-hp)
            upright=np.eye(3);desired_hr=upright@relative_rot.T
            desired_object=np.array([now[0],now[1],bin_high[2]+.16]);move(s,desired_object-desired_hr@relative_pos,desired_hr,label+'_upright')
            offset=bin_rot@np.array([(-.044 if index==0 else .044),0.,0.]);desired_object=np.array([bin_pos[0]+offset[0],bin_pos[1]+offset[1],bin_high[2]+.14])
            move(s,desired_object-desired_hr@relative_pos,desired_hr,label+'_above_bin')
            # Keep fingers above the rim; let gravity deposit the unchanged model.
            local_box=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default']).ComputeUntransformedBound(env.scene_manager.stage.GetPrimAtPath(rigid[label].prim_path)).ComputeAlignedRange();bottom_offset=max(.02,-float(local_box.GetMin()[2]))
            desired_object[2]=bin_high[2]+bottom_offset+.015
            move(s,desired_object-desired_hr@relative_pos,desired_hr,label+'_release_height')
            grips[s]=r['gripper_open_m']
            for _ in range(8):tick(label+'_release')
            hp,hr=hand(s);hp[2]+=.12;move(s,hp,hr,label+'_retreat')
            planner_obj=rm.planner[robots[s].robot_name];path=plan_joint_with_graph(planner_obj,rm.get_joint(robots[s])[0],home[s]);run_path(s,path,label+'_home')
        for _ in range(18):tick('final_settle')
        checks={}
        for label in ['bottle0','bottle1']:
            p,_=pose(label);local=bin_rot.T@(p-bin_pos);scale=np.asarray(layout['Geometry']['dustbin'][0]['scale']);inside=bool(abs(local[0])<.105*scale[0] and abs(local[1])<.105*scale[1] and bin_low[2]-.005<p[2]<bin_high[2]+.03);checks[label]={'position':p.tolist(),'bin_local':local.tolist(),'inside':inside}
        home_error=max(float(np.max(np.abs(rm.get_joint(robots[s])[0]-home[s]))) for s in arm_sides)
        passed=all(x['inside'] for x in checks.values()) and home_error<.06 and frames<=900
        report.update(status='completed' if passed else 'failed',robot_task_success=passed,independent_task_success=passed,independent_checks=checks,home_joint_max_error=home_error,video_duration_s=frames/30)
        atomic(out/'independent_validation.json',{'passed':passed,'checks':checks,'home_error':home_error,'duration_s':frames/30});save()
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
        if app is not None:os._exit(0 if passed else 1)
    return 0 if passed else 1
if __name__=='__main__':raise SystemExit(main())
