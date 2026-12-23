from contextlib import contextmanager,ExitStack
from pathlib import Path

@contextmanager
def local_assets(assets,row):
    from env.scene_manager.scene_manager import SceneManager
    from env.scene_manager.objects.rigid import RigidObject
    from pxr import PhysxSchema
    with ExitStack() as stack:
        spec=row.get('scene_metadata',{}).get('holder_collision_geometry')
        if spec:
            from t15_interaction import hollow_holder_loading
            stack.enter_context(hollow_holder_loading(spec))
        original=SceneManager.create_scene_object;original_physics=RigidObject._setup_physics
        def create(manager,env_id,asset_to_spawn,prim_path,inst_cfg,default_pos,default_ori,scale):
            label=inst_cfg.get('label')
            if label in assets:asset_to_spawn=str(Path(assets[label]).resolve(strict=True));inst_cfg['usd_path']=asset_to_spawn
            return original(manager,env_id,asset_to_spawn,prim_path,inst_cfg,default_pos,default_ori,scale)
        def reported_physics(obj):
            original_physics(obj)
            PhysxSchema.PhysxContactReportAPI.Apply(obj.stage.GetPrimAtPath(obj.usd_prim_path)).CreateThresholdAttr().Set(0.)
        SceneManager.create_scene_object=create;RigidObject._setup_physics=reported_physics
        try:yield
        finally:SceneManager.create_scene_object=original;RigidObject._setup_physics=original_physics
