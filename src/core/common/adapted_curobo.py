"""cuRobo bridge for older /World/Robot_N scene collectors.

Collect enabled USD collision shapes rather than importing any task package.
New collectors should use NativeCuroboBackend and the official scene interface.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy
import sys
import numpy as np
from core.common.asset_paths import curobo_config_path
from core.common.curobo_planning import CuroboPlanningBackend, quaternion
from core.common.curobo_scene import mounted_table_scene

class AdaptedCuroboBackend(CuroboPlanningBackend):

    def __init__(self, episode):
        import yaml
        self.env = episode
        sys.path.insert(0, str(episode.repo))
        from env.planner_manager.curobo_planner import CuroboPlanner
        path = curobo_config_path(episode.repo)
        config = yaml.safe_load(path.read_text())
        height = 0.765 - float(episode.configs[0]['default_root_pos'][2])
        (self.table, self.table_policy) = mounted_table_scene(config['robot_cfg']['kinematics'], table_height=height)
        joints = [f'joint{i}' for i in range(1, 7)]
        self.planner = CuroboPlanner(robot_origin_pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], active_joints_name=joints, all_joints=joints, dt=getattr(episode, 'physics_dt', 1 / 240), yml_path=str(path), table_height=height, compute_device=f'cuda:{episode.args.render_gpu}', scene_model=self.scene(0, None))
        episode.result.update(planner_backend='curobo', planner_scene_policy=self.table_policy, collision_scope='cuRobo self/table and enabled USD collision-shape box proxies; no full mesh collision proof')

    def scene(self, index, carried, phase=None):
        from pxr import Usd, UsdGeom, UsdPhysics
        stage = self.env.world.stage
        base = self.env.arms[index].kine.base
        model = copy.deepcopy(self.table)
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy'])
        own = f'/World/Robot_{index}'
        for prim in Usd.PrimRange(stage.GetPrimAtPath('/World')):
            path = str(prim.GetPath())
            if path == own or path.startswith(own + '/'):
                continue
            if path == '/World/Table' or path.startswith('/World/Table/'):
                continue
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
                continue
            bound = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if bound.IsEmpty():
                continue
            (low, high) = (np.array(bound.GetMin()), np.array(bound.GetMax()))
            center = base[:3, :3].T @ ((low + high) / 2 - base[:3, 3])
            if carried and (path == f'/World/{carried}' or path.startswith(f'/World/{carried}/')):
                center = np.array([100.0, 100.0, 100.0])
            model['cuboid']['shape_' + str(len(model['cuboid']))] = {'dims': np.maximum(high - low, 0.0001).tolist(), 'pose': center.tolist() + quaternion(base[:3, :3].T)}
        return model
