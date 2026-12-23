from contextlib import contextmanager
from pathlib import Path
@contextmanager
def local_assets(assets):
    from env.scene_manager.scene_manager import SceneManager
    original=SceneManager.create_scene_object
    def create(manager,env_id,asset_to_spawn,prim_path,inst_cfg,default_pos,default_ori,scale):
        label=inst_cfg.get('label')
        if label in assets:asset_to_spawn=str(Path(assets[label]).resolve(strict=True));inst_cfg['usd_path']=asset_to_spawn
        return original(manager,env_id,asset_to_spawn,prim_path,inst_cfg,default_pos,default_ori,scale)
    SceneManager.create_scene_object=create
    try:yield
    finally:SceneManager.create_scene_object=original
