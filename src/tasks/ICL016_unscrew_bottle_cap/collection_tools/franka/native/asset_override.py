from contextlib import contextmanager,ExitStack
from pathlib import Path

@contextmanager
def local_assets(assets,row):
    from env.scene_manager.scene_manager import SceneManager
    from env.scene_manager.objects.rigid import RigidObject
    from pxr import PhysxSchema
    from env.scene_manager import layout_manager
    with ExitStack() as stack:
        previous_objects_path=layout_manager.OBJECTS_PATH
        stack.callback(setattr,layout_manager,'OBJECTS_PATH',previous_objects_path)
        layout_manager.OBJECTS_PATH=str(Path(assets['body']).parents[3])
        spec=row.get('scene_metadata',{}).get('holder_collision_geometry')
        if spec:
            from t15_interaction import hollow_holder_loading
            stack.enter_context(hollow_holder_loading(spec))
        parts={}
        original=SceneManager.create_scene_object;original_physics=RigidObject._setup_physics
        def create(manager,env_id,asset_to_spawn,prim_path,inst_cfg,default_pos,default_ori,scale):
            label=inst_cfg.get('label')
            if label in assets:asset_to_spawn=str(Path(assets[label]).resolve(strict=True));inst_cfg['usd_path']=asset_to_spawn
            obj=original(manager,env_id,asset_to_spawn,prim_path,inst_cfg,default_pos,default_ori,scale)
            if label in ['body','cap']:
                parts[label]=obj.prim_path
                if set(parts)=={'body','cap'}:
                    from thread_constraint import attach_thread
                    attach_thread(manager.stage,parts['body'],parts['cap'])
            return obj
        def reported_physics(obj):
            original_physics(obj)
            PhysxSchema.PhysxContactReportAPI.Apply(obj.stage.GetPrimAtPath(obj.usd_prim_path)).CreateThresholdAttr().Set(0.)
        SceneManager.create_scene_object=create;RigidObject._setup_physics=reported_physics
        try:yield
        finally:SceneManager.create_scene_object=original;RigidObject._setup_physics=original_physics
