from contextlib import contextmanager,ExitStack
from pathlib import Path

@contextmanager
def local_assets(assets,row):
    from env.scene_manager.scene_manager import SceneManager
    from env.scene_manager.objects.rigid import RigidObject
    from pxr import PhysxSchema
    import env.scene_manager.layout_manager as layout_manager
    original_metadata = layout_manager.load_object_metadata
    original_desc = layout_manager.load_desc_info

    def mapped_directory(model_directory, index):
        category = Path(model_directory).name
        if category in assets:
            return str(Path(assets[category]).parent.parent)
        return model_directory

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
        layout_manager.load_object_metadata = lambda directory, index: original_metadata(
            mapped_directory(directory, index), index
        )
        layout_manager.load_desc_info = lambda directory, index, key='Rigid': original_desc(
            mapped_directory(directory, index), index, key
        )
        try:
            yield
        finally:
            SceneManager.create_scene_object=original
            RigidObject._setup_physics=original_physics
            layout_manager.load_object_metadata=original_metadata
            layout_manager.load_desc_info=original_desc
