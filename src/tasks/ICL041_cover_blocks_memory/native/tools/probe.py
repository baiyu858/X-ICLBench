import argparse
from pathlib import Path

from layouts import layout_for, native_layout
from shared_runtime.gpu_identity import resolve_gpu_selection
from shared_runtime.official_launch import launch_official_app

parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=int, required=True)
args = parser.parse_args()
repo = Path.cwd() / "runtime/RoboDojo"
selection = resolve_gpu_selection(args.gpu, graphics_order="kit_pci")
print(selection, flush=True)
app = launch_official_app(repo, args.gpu, isolate_cuda=True, gpu_selection=selection,
                          isaaclab_root=repo / "third_party/IsaacLab",
                          extra_kit_args="--/app/settings/persistent=false --/app/extensions/registryEnabled=false")
print("KIT_READY", flush=True)
env = None
try:
    from shared_runtime.official_environment import create_official_environment, load_official_config
    from shared_runtime.official_scene import create_official_scene
    from shared_runtime.render_sync import configure_render_sync
    from task.RoboDojo.tasks.cover_blocks import cover_blocks
    cfg = load_official_config(repo, "cover_blocks", 0, 41000, capture_depth=True)
    configure_render_sync(cfg)
    env, _, _ = create_official_scene(repo, "cover_blocks", 0, 41000, app, native_layout(layout_for(0)),
                                       native_config=cfg, task_factory=cover_blocks, capture_depth=True)
    for obj in env.scene_manager.get_objects(env_ids=[0], object_type="rigid").values():
        print(obj.instance_config, obj.get_world_pose(), obj.prim_path, flush=True)
    from pxr import Usd, UsdPhysics
    for obj in env.scene_manager.get_objects(env_ids=[0], object_type="rigid").values():
        if obj.instance_config["label"] == "cup0":
            for prim in Usd.PrimRange(env.scene_manager.stage.GetPrimAtPath(obj.prim_path)):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    print("CUP_COLLIDER", prim.GetPath(), UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get())
    print("SCENE_READY", flush=True)
finally:
    if env is not None:
        env.close()
    app.close(wait_for_replicator=False)
