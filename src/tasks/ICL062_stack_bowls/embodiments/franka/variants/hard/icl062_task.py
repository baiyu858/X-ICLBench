"""Native bowl task lifecycle; model substitution is scoped to scene reset."""
from contextlib import contextmanager
from task.RoboDojo.tasks.stack_bowls import StackBowlsCommon
from env.environment.task_env import TaskEnv
class StackBowlsThree(StackBowlsCommon,TaskEnv):
    pass

@contextmanager
def local_asset_loading(assets):
    from env.scene_manager.scene_manager import SceneManager
    loaded=[]
    original=SceneManager.create_scene_object
    def create(manager, env_id, asset_to_spawn, prim_path, inst_cfg, default_pos, default_ori, scale):
        if inst_cfg.get('label') in assets:
            asset_to_spawn=assets[inst_cfg['label']]
            inst_cfg['usd_path']=asset_to_spawn
            loaded.append({'label':inst_cfg['label'],'path':asset_to_spawn})
        return original(manager,env_id,asset_to_spawn,prim_path,inst_cfg,default_pos,default_ori,scale)
    SceneManager.create_scene_object=create
    try:
        yield loaded
        assert {a['label'] for a in loaded}==set(assets),'Not all frozen bowl models were loaded'
    finally:SceneManager.create_scene_object=original
