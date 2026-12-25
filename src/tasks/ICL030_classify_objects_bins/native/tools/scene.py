"""Official scene/robot/classification reward with task-local assets and layouts."""
from pathlib import Path
import argparse,copy,hashlib,json,os,site,sys,traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT/'runtime/RoboDojo'

def arr(v):
    if hasattr(v,'detach'):v=v.detach().cpu().numpy()
    return np.asarray(v)

def save(path,value):Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')

def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--profile',required=True);p.add_argument('--mode',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--replay-source',type=Path);p.add_argument('--max-objects',type=int,default=7)
    p.add_argument('--object-order',nargs='+')
    p.add_argument('--episode-index',type=int)
    a=p.parse_args();out=a.output;app=env=recorder=None
    # SDK segfaults repeatedly truncated the asynchronous180s Python stack dump.
    # Keep progress files and native SDK logs; do not walk interpreter frames
    # asynchronously while Kit/Warp/PhysX are running.
    save(out/'diagnostics_policy.json',{'periodic_python_stack_dump':False,
        'signal_python_stack_dump':False,'progress_files':['progress.json','motion_progress.json'],
        'reason':'Disabled after21 exit139 attempts truncated periodic interpreter stack dumps; validation ongoing'})
    result={'task_id':'ICL030','success':False,'scene_smoke_passed':False,'complete_task':False,'accepted_episode':False}
    def mark(stage):
        print('[ICL030] '+stage,flush=True);save(out/'progress.json',{'stage':stage})
    try:
        from layout import sample
        layout,manifest=sample(a.seed,a.profile)
        if a.replay_source:
            layout=json.loads((a.replay_source/'source_layout.json').read_text());manifest=json.loads((a.replay_source/'layout_manifest.json').read_text())
            a.seed=manifest['seed'];a.profile=manifest['profile']
        if a.profile=='hard':
            if a.replay_source:a.episode_index=manifest['hard_episode_index']
            if a.episode_index is None or not 0<=a.episode_index<75:raise ValueError('Hard requires final episode index0..74')
            manifest['hard_episode_index']=a.episode_index
        save(out/'source_layout.json',layout);save(out/'layout_manifest.json',manifest)
        from shared_runtime.gpu_identity import resolve_gpu_selection
        from shared_runtime.official_launch import launch_official_app
        selection=resolve_gpu_selection(a.gpu,graphics_order="kit_pci");save(out/'gpu_selection.json',selection)
        mark('launching_official_app')
        app=launch_official_app(REPO,a.gpu,isolate_cuda=True,gpu_selection=selection,
            extra_kit_args=f'--portable-root {ROOT / ("runtime/kit_gpu"+str(a.gpu))} --/log/file={out / "kit.log"} --/app/settings/persistent=false --/app/extensions/registryEnabled=false')
        mark('app_started')
        import isaacsim
        for base in site.getsitepackages():
            for ext in Path(base).glob('isaacsim/exts/isaacsim.core.*'):
                if (ext/'isaacsim').is_dir() and str(ext/'isaacsim') not in list(isaacsim.__path__):isaacsim.__path__.append(str(ext/'isaacsim'))
        from shared_runtime.official_environment import load_official_config,complete_native_fixture_layout
        from shared_runtime.official_scene import create_official_scene,reset_official_scene,DEFAULT_SCENE_PROFILE
        from shared_runtime.render_sync import configure_render_sync,render_sync_diagnostics
        from dataclasses import replace
        from omegaconf import OmegaConf
        cfg=load_official_config(REPO,'classify_objects_by_language',0,a.seed,capture_depth=True)
        cfg.task_env=OmegaConf.create({});configure_render_sync(cfg)
        layout=complete_native_fixture_layout(layout,cfg.scene)
        # Official replay expects category_name; the preset uses default. Without
        # normalization it silently selects a missing historical 16k HDR instead.
        bg=layout.get('Background')
        if isinstance(bg,dict) and 'category_name' not in bg and 'default' in bg:
            bg['category_name']=bg['default']
        manifest['source_layout_sha256']=hashlib.sha256(json.dumps(layout,sort_keys=True).encode()).hexdigest()
        save(out/'source_layout.json',layout);save(out/'layout_manifest.json',manifest)
        import env.scene_manager.layout_manager as lm
        lm.OBJECTS_PATH=str(ROOT/'assets/Object/RoboDojo')
        from task_env import icl030_classify_objects_bins
        profile=DEFAULT_SCENE_PROFILE
        mark('creating_official_saved_layout')
        env,cfg,visuals=create_official_scene(REPO,'icl030_classify_objects_bins',0,a.seed,app,layout,
            profile=profile,native_config=cfg,task_factory=icl030_classify_objects_bins,capture_depth=True)
        save(out/'scene_profile.json',visuals);save(out/'render_sync.json',render_sync_diagnostics(env))
        save(out/'asset_physics_profile.json',env.asset_physics_report)
        manifest['asset_physics_profile']=env.asset_physics_report;save(out/'layout_manifest.json',manifest)
        if a.profile=='hard':
            from hard_profile import apply,verify_lighting
            hard=apply(env,out,a.seed,a.episode_index)
            verify_lighting(env,out,hard,'before')
            manifest['hard_scene']={'episode_index':a.episode_index,'batch_seed':hard['lighting_generalization']['batch_seed'],'plan_sha256':hard['plan_sha256']}
        dt=float(cfg.sim.dt)
        manifest['simulation_timing']={'physics_dt_s':dt,'recording_fps':30,
            'commands':'native motor requests at every physics step in commands.jsonl',
            'ee_delta':'observed TCP xyz displacement between recorded frames, following shared Parquet schema'}
        save(out/'layout_manifest.json',manifest)
        objects={str(obj.instance_config['label']):obj for kind in ('rigid','geometry') for obj in env.scene_manager.get_objects(env_ids=[0],object_type=kind).values()
                 if str(obj.instance_config.get('label','')) in {x['label'] for x in manifest['objects']}}
        actual_types={name:type(obj).__name__ for name,obj in objects.items()}
        save(out/'runtime_object_types.json',actual_types)
        for item in manifest['objects']:
            expected='GeometryObject' if item['kind']=='Geometry' else 'RigidObject'
            if actual_types.get(item['label'])!=expected:raise RuntimeError('Runtime body type mismatch: '+item['label'])
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools,UsdUtils,Sdf
        from isaacsim.core.prims import RigidPrim
        physics_interface=get_physx_simulation_interface()
        def bind_state_view():
            sid=UsdUtils.StageCache.Get().GetId(env.scene_manager.stage).ToLongInt()
            ids={name:PhysicsSchemaTools.sdfPathToInt(Sdf.Path(obj.prim_path)) for name,obj in objects.items()}
            rigid_paths={obj.prim_path:name for name,obj in objects.items() if actual_types[name]=='RigidObject'}
            view=RigidPrim(prim_paths_expr=list(rigid_paths),name='icl030_measured_rigid_state',reset_xform_properties=False)
            view.initialize()
            index={rigid_paths[path]:i for i,path in enumerate(view.prim_paths)}
            if set(index)!=set(rigid_paths.values()):raise RuntimeError('Batched state inventory mismatch')
            save(out/'physics_state_transport.json',{'mode':'native PhysX RigidPrim batched read-only transforms and velocities',
                 'body_index':index,'stage_id':sid,'pose_or_velocity_writes':False})
            return sid,ids,view,index
        stage_id,body_ids,body_view,body_index=bind_state_view()
        def state():
            states={}
            positions,quaternions=body_view.get_world_poses()
            positions=arr(positions);quaternions=arr(quaternions);velocities=arr(body_view.get_velocities())
            for name,obj in objects.items():
                geometry=name not in body_index
                if geometry:pos,quat=obj.get_world_pose();linear=angular=[0.,0.,0.]
                else:
                    i=body_index[name];pos,quat=positions[i],quaternions[i]
                    linear=velocities[i,:3].tolist();angular=velocities[i,3:].tolist()
                states[name]={'position_m':arr(pos).reshape(3).tolist(),'quaternion_wxyz':arr(quat).reshape(4).tolist(),
                              'linear_velocity_mps':linear,'angular_velocity_radps':angular,'body_type':'static' if geometry else 'dynamic',
                              'physx_sleeping':None if geometry else bool(physics_interface.is_sleeping(stage_id,body_ids[name]))}
            return states
        def settle():
            last=None;stable=0;history=[]
            for tick in range(25):
                for _ in range(round(.2/dt)):env.sim_step(render=False)
                now=state();max_speed=max(np.linalg.norm(s['linear_velocity_mps']) for s in now.values())
                max_angular=max(np.linalg.norm(s['angular_velocity_radps']) for s in now.values())
                drift=max(np.linalg.norm(np.asarray(now[n]['position_m'])-last[n]['position_m']) for n in now) if last is not None else 1.
                history.append({'time_s':(tick+1)*.2,'max_speed_mps':float(max_speed),'max_angular_radps':float(max_angular),'max_drift_m':float(drift)})
                save(out/'settling_latest_inventory.json',now)
                stable=stable+1 if max_speed<.015 and max_angular<.2 and drift<.001 else 0
                last=now
                if stable>=3:return history
            save(out/'settling_failure_report.json',history)
            raise RuntimeError('Objects failed physical settling: '+str(history[-3:]))
        mark('settling_physics')
        save(out/'settling_report.json',settle())
        initial=state();save(out/'settled_inventory.json',initial)
        manifest['settled_initial_state']=initial;save(out/'layout_manifest.json',manifest)
        if set(initial)!={x['label'] for x in manifest['objects']}:raise RuntimeError('Inventory mismatch')
        if a.mode!='smoke':
            from expert import run
            result.update(run(env,cfg,objects,state,manifest,out,dt,max_objects=a.max_objects,replay_source=a.replay_source,object_order=a.object_order))
            if a.profile=='hard':verify_lighting(env,out,hard,'after')
        else:
            from core.common.episode_recorder import EpisodeRecorder
            capture=EpisodeRecorder(env,cfg,out,dt)
            recorder=capture
            timeline=[]
            mark('recording_five_camera_smoke')
            for step in range(round(2./dt)):
                env.sim_step(render=False);capture.tick(step+1)
            final=state();save(out/'final_inventory.json',final)
            drift={k:float(np.linalg.norm(np.array(final[k]['position_m'])-initial[k]['position_m'])) for k in initial}
            if any(v>.005 or not np.isfinite(v) for v in drift.values()):raise RuntimeError('Unstable asset: '+str(drift))
            capture.close();recorder=None
            save(out/'capture_summary.json',capture.summary)
            save(out/'state_drift.json',drift)
            from validate_episode import validate_modalities
            validation=validate_modalities(out,require_dynamic=False);save(out/'modality_validation.json',validation)
            if not validation['passed']:raise RuntimeError('Modality validation failed: '+str(validation))
            # T01's validated lifecycle recreates TaskEnv after an episode:
            # a soft reset retains contacts/render products from the old layout.
            mark('recreate_official_scene_for_saved_layout_replay')
            env.close();env=None
            cfg=load_official_config(REPO,'classify_objects_by_language',0,a.seed,capture_depth=True)
            cfg.task_env=OmegaConf.create({});configure_render_sync(cfg)
            env,cfg,replay_visuals=create_official_scene(REPO,'icl030_classify_objects_bins',0,a.seed,app,layout,
                profile=profile,native_config=cfg,task_factory=icl030_classify_objects_bins,capture_depth=True)
            save(out/'recreated_scene_profile.json',replay_visuals)
            objects={str(obj.instance_config['label']):obj for kind in ('rigid','geometry') for obj in env.scene_manager.get_objects(env_ids=[0],object_type=kind).values()
                     if str(obj.instance_config.get('label','')) in {x['label'] for x in manifest['objects']}}
            stage_id,body_ids,body_view,body_index=bind_state_view()
            save(out/'reset_settling_report.json',settle())
            reset=state();save(out/'reset_inventory.json',reset)
            reset_error={k:float(np.linalg.norm(np.array(reset[k]['position_m'])-initial[k]['position_m'])) for k in initial}
            if any(v>.008 for v in reset_error.values()):raise RuntimeError('Layout reset error: '+str(reset_error))
            result.update(scene_smoke_passed=True,reset_error_m=reset_error,position_drift_m=drift,video_frames=capture.frames,
                          replay_initialization='fresh native TaskEnv, following T01; soft reset not used')
            mark('SMOKE_PASS')
    except BaseException as exc:
        result.update(error=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc());print(result['traceback'],flush=True)
    finally:
        save(out/'result.json',result)
        if recorder is not None:
            try:recorder.close()
            except Exception:traceback.print_exc()
        if env is not None:
            try:env.close()
            except Exception:traceback.print_exc()
        if app is not None:
            try:app.close(wait_for_replicator=False)
            except Exception:traceback.print_exc()
    return 0 if result.get('scene_smoke_passed') or result.get('success') or result.get('diagnostic_manipulation_passed') else 1

if __name__=='__main__':raise SystemExit(main())
