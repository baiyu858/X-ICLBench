"""Recorded, narrow adaptation of source-matched ICL050 collector."""
from pathlib import Path
import shutil
T=Path(__file__).resolve().parents[1]
p=T/'code/run_franka.py';s=p.read_text()
def rep(a,b):
 global s
 assert a in s,a[:150]
 s=s.replace(a,b)
rep('"""ICL020 source-corresponding dual-Franka expert. Successful video <=30 seconds."""','"""Source-bound ICL050 physical collector; per-source X5+4s limits."""')
rep('    plan=json.loads',"    import resource_gate\n    assert globals().get('LAST_ENV') is None,'Prior scene must be released'\n    plan=json.loads")
rep('    bundle=load_task_bundle();',"    assert out.resolve().is_relative_to(Path('/root/icl_runtime_pool/ICL050_arrange_largest_number/attempts'))\n    bundle=load_task_bundle(config_path=ROOT/'configs/franka.yml',resources_path=ROOT/'configs/resources.json');")
rep("    os.environ['ROBODOJO_ASSET_ROOT']=str(ROOT/'asset_registry')","    os.environ['ROBODOJO_ASSET_ROOT']=str(ROOT/'assets/shared/runtime_base')")
rep("'duration_limit_s':30,","'duration_limit_s':row['duration_limit_s'],'source_duration_s':row['source_duration_s'],")
rep("        from icl061_launch import launch_app\n        app = launch_app(REPO, args.gpu, out/'kit.log')","        app = globals()['RESIDENT_APP']")
rep("        OriginalTask=getattr(importlib.import_module('task.RoboDojo.tasks.'+native_task),native_task)","        OriginalTask=getattr(importlib.import_module('task.RoboDojo.tasks.'+native_task),native_task)\n        import env.scene_manager.layout_manager as native_layout_manager\n        native_layout_manager.OBJECTS_PATH=str(ROOT/'assets/shared/runtime_base/Object/RoboDojo')")
rep("            reset_official_environment(env, {k:v for k,v in layout.items() if k!='ReferenceClutter'}, 0)","            reset_official_environment(env, {k:v for k,v in layout.items() if k!='ReferenceClutter'}, 0, table_color=None)")
rep("            (Path(bundle['resources_source']).parent/'level_table_stand.py').read_bytes()","            Path(__import__('inspect').getfile(ensure_level_head_camera_stand)).read_bytes()")
rep("        from replay_hard import replay_hard,apply_shared_lighting\n        if row['split']=='hard':report['hard_scene']=replay_hard(env,row,out)\n        else:report['lighting']=apply_shared_lighting(env,'white',out)","        from exact_scene import apply_source_scene,setup_evidence\n        report['source_scene']=apply_source_scene(env,row,out)\n        contact_subscription=setup_evidence(env,row,out,report)")
rep("            if frames>=900:raise RuntimeError('Duration limit: 30s; reject this attempt')","            if (frames+1)/30>row['duration_limit_s']+1e-8:raise RuntimeError('Per-source X5+4s duration limit')\n            if frames%30==0:\n                guard=resource_gate.runtime_guard()\n                if not guard['passed']:raise RuntimeError('Resource protection '+str(guard['errors']))\n                atomic(ROOT/'runtime/heartbeat.json',dict(time=time.time(),frame=frames,phase=phase,out=str(out),pid=os.getpid()))")
rep('            frames+=1',"            from exact_scene import record_physics\n            record_physics(env,row,out,report,frames,recording_step,phase,robots,home,grips,common)\n            frames+=1")
rep("        for _ in range(9):tick('final_settle')","        for _ in range(60):tick('final_settle')")
rep("        passed=checks['passed'] and home_error<.06 and frames<=900","        passed=checks['passed'] and home_error<.06 and frames/30<=row['duration_limit_s']+1e-8")
rep("        if app is not None:os._exit(0 if passed else 1)","        globals()['LAST_ENV']=env\n        globals()['LAST_REPORT']=report")
rep("    save_task_bundle(out,bundle);atomic(out/'layout.json',layout);atomic(out/'source_correspondence.json',row)","    save_task_bundle(out,bundle);atomic(out/'layout.json',layout);atomic(out/'source_correspondence.json',row)\n    atomic(out/'code_hashes.json',{p.name:sha(p) for p in HERE.glob('*.py')})\n    import tarfile\n    with tarfile.open(out/'code_snapshot.tar.gz','w:gz') as tar:\n        for q in HERE.glob('*.py'):tar.add(q,arcname='code/'+q.name)")
p.write_text(s)
# Preserve authoritative X5 table; remove only old camera prop.
p=T/'code/icl061_scene.py';assert 'Preserve the exact X5' in p.read_text()
# All caches land in the system shared pool, including legacy kit portable root.
p=T/'runtime/activate.sh';s=p.read_text().replace('icl059-38084','icl050-38084').replace('$ICL050_TASK/runtime/cache','/root/icl_runtime_pool/ICL050_arrange_largest_number/cache');p.write_text(s)
# The resident entry leaves one app alive across attempts.
shutil.copy2(T/'code/task_strategy.py',T/'source/task_strategy_original.py')
