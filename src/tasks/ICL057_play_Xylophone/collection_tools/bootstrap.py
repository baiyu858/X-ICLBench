"""Select complete local cuRobo sources before importing the native task."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import inspect, os, sys
from pathlib import Path
from contextlib import contextmanager

def configure(repo):
    os.environ.setdefault('SETUPTOOLS_SCM_PRETEND_VERSION', '0.0.0')
    root = Path(os.environ.get('ROBODOJO_CUROBO_ROOT', _public_path('${ROBODOJO_CUROBO_ROOT}')))
    if not (root / 'curobo/_src/motion/motion_planner.py').is_file():
        root = Path(repo) / 'third_party/curobo'
    if not (root / 'curobo').is_dir():
        raise FileNotFoundError('Complete cuRobo source tree missing')
    for finder in list(sys.meta_path):
        if getattr(finder, '__module__', '').startswith('__editable___nvidia_curobo'):
            sys.meta_path.remove(finder)
    sys.path[:0] = [str(root), str(repo)]
    original = inspect.getmodule

    def frame_module(obj, _filename=None):
        if inspect.isframe(obj):
            module = sys.modules.get(obj.f_globals.get('__name__'))
            if module is not None and vars(module) is obj.f_globals:
                return module
        return original(obj, _filename)
    inspect.getmodule = frame_module
    return str(root)

@contextmanager
def single_episode_planner():
    """Keep native solves; defer unused batch warmup and disable CUDA graph capture."""
    from env.planner_manager.curobo_planner import BatchMotionPlanner, CuroboPlanner
    batch = BatchMotionPlanner.warmup
    alternate = CuroboPlanner._prewarm_alternate_modes
    build = CuroboPlanner._build_motion_planner_cfg
    robot = CuroboPlanner._build_robot_and_scene_cfg

    def bounded(self, *args, **kwargs):
        (config, scene) = robot(self, *args, **kwargs)
        from .repair_policy import restrict_planner_robot
        self.icl057_joint_bounds = restrict_planner_robot(config)
        return (config, scene)

    def eager(self, *args, **kwargs):
        self.use_cuda_graph = False
        return build(self, *args, **kwargs)
    BatchMotionPlanner.warmup = lambda *a, **k: None
    CuroboPlanner._prewarm_alternate_modes = lambda self: None
    CuroboPlanner._build_motion_planner_cfg = eager
    CuroboPlanner._build_robot_and_scene_cfg = bounded
    try:
        yield
    finally:
        BatchMotionPlanner.warmup = batch
        CuroboPlanner._prewarm_alternate_modes = alternate
        CuroboPlanner._build_motion_planner_cfg = build
        CuroboPlanner._build_robot_and_scene_cfg = robot
