"""Native RobotManager planning against measured task/fixture/other-arm proxies.

Task-specific obstacle exemptions must be supplied by overriding exclude_obstacle.
These box proxies do not prove full mesh or contact-force collision safety.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy
import numpy as np
from core.common.curobo_planning import CuroboPlanningBackend, quaternion
from core.common.native_x5 import robot_root as robot_prim_root

def geometry_collision_paths(stage, path):
    """Keep separate native colliders instead of filling an assembly's gaps."""
    from pxr import Usd, UsdPhysics
    root = stage.GetPrimAtPath(path)
    if not root.IsValid():
        raise RuntimeError(f'Missing native planner obstacle: {path}')
    paths = []
    for prim in Usd.PrimRange(root):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
            continue
        paths.append(str(prim.GetPath()))
    return paths or [path]

class NativeCuroboBackend(CuroboPlanningBackend):

    def __init__(self, episode):
        self.env = episode
        self.planner = episode.manager.planner[episode.manager.robot_list[0].robot_name]
        self.table = copy.deepcopy(self.planner.scene_model)
        episode.result.update(planner_backend='curobo', planner_instance='native RobotManager.planner', collision_scope='native self/table and measured task/fixture/other-arm box proxies; no full mesh collision proof')
        self.initialize_motion_scene()

    @property
    def stage(self):
        return self.env.stage if hasattr(self.env, 'stage') else self.env.world.stage

    def planning_bounds(self, name, low, high):
        return (low, high)

    def exclude_obstacle(self, name, carried, phase):
        return name == carried

    def initialize_motion_scene(self):
        """Allocate the native motion planner against all measured obstacle proxies."""
        model = self.scene(0, None)
        original_model = self.planner.scene_model
        try:
            self.planner.scene_model = model
            config = self.planner._build_motion_planner_cfg(1)
        finally:
            self.planner.scene_model = original_model
        previous = self.planner.motion_planner
        replacement = type(previous)(config)
        try:
            replacement.warmup(enable_graph=self.planner.use_graph_planner, num_warmup_iterations=5)
        except BaseException:
            replacement.destroy()
            raise
        self.planner.motion_planner = replacement
        previous.destroy()
        self.env.result['planner_scene_initialization'] = {'cuboid_count': len(model.get('cuboid', {})), 'policy': 'allocate before warmup using the complete measured scene', 'native_planner_parameters_preserved': True}

    def scene(self, index, carried, phase=None):
        from pxr import Usd, UsdGeom
        base = self.env.arms[index].kine.base
        model = copy.deepcopy(self.table)
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy'])
        entries = [(name, obj.prim_path) for (name, obj) in self.env.native_objects.items()]
        for (name, obj) in self.env.native_env.scene_manager.get_objects(env_ids=[0], object_type='geometry').items():
            entries += [(name, path) for path in geometry_collision_paths(self.stage, obj.prim_path)]
        entries.extend((f'hard/{name}', path)
                       for name, path in getattr(self.env, 'planner_clutter_paths', {}).items())
        other = self.env.manager.robot_key[1 - index]
        root = robot_prim_root(other, self.stage)
        entries += [(f'other_arm/{link}', root + '/' + link) for link in ('base_link', 'link1', 'link2', 'link3', 'link4', 'link5', 'link6', 'link7', 'link8', 'camera_base', 'camera')]
        proxies = {}
        for (number, (name, path)) in enumerate(entries):
            prim = self.stage.GetPrimAtPath(path)
            if not prim.IsValid():
                raise RuntimeError(f'Missing native planner obstacle: {path}')
            bound = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if bound.IsEmpty():
                continue
            (low, high) = (np.array(bound.GetMin()), np.array(bound.GetMax()))
            (low, high) = self.planning_bounds(name, low, high)
            center = base[:3, :3].T @ ((low + high) / 2 - base[:3, 3])
            if self.exclude_obstacle(name, carried, phase):
                center = np.array([100.0, 100.0, 100.0])
            model.setdefault('cuboid', {})[f'obstacle_{number}'] = {'dims': np.maximum(high - low, 0.0001).tolist(), 'pose': center.tolist() + quaternion(base[:3, :3].T)}
            proxies[f'obstacle_{number}'] = {'object': name, 'prim_path': path, 'world_low_m': low.tolist(), 'world_high_m': high.tolist(), 'carried': name == carried}
        self.env.result.setdefault('native_collision_proxies', {})[str(index)] = proxies
        return model
