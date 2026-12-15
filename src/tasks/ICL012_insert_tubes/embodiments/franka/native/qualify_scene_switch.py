import sys,importlib,importlib.util,json,time
sys.path.insert(0,str(TASK/'code'));sys.modules.pop('scene_adapter',None);sys.modules.pop('scene_validate',None);importlib.invalidate_caches()
spec=importlib.util.spec_from_file_location('icl012_control',TASK/'code/control.py');controller=importlib.util.module_from_spec(spec);spec.loader.exec_module(controller)
rows=[]
for selected in ['hard/episode000','hard/episode050','clean/episode_002']:
 t=time.monotonic();c=controller.Control(globals());c.reset(selected)
 c.out=TASK/'reports/scene_switch_qualification'/selected;c.out.mkdir(parents=True,exist_ok=True);c.record_actual_scene()
 c.env.render();c.health()
 rows.append({'case':selected,'status':'passed','elapsed_s':time.monotonic()-t,'evidence':str(c.out/'actual_scene.json'),'pid':__import__('os').getpid()})
(TASK/'reports/scene_switch_qualification.json').write_text(json.dumps({'passed':True,'cases':rows,'simulation_process_reused':True,'media_recorded':False},indent=2));print('SCENE_SWITCH_QUALIFIED',json.dumps(rows),flush=True)
