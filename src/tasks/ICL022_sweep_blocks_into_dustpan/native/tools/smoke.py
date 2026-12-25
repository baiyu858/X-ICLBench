"""Confirm the native sweep scene and all five RGB-D streams on one physical GPU."""
import argparse
import json
from pathlib import Path

from shared_runtime.asset_paths import asset_root
from shared_runtime.gpu_identity import resolve_gpu_selection
from shared_runtime.official_scene import create_official_scene, launch_official_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--layout', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    repo = Path('/data0/ouziyi/workspace/RoboDojo')
    layout = args.layout or asset_root(repo) / 'Eval_Layout/RoboDojo/arx_x5/0/sweep_blocks_0.json'
    layout_spec = json.loads(layout.read_text())
    selection = resolve_gpu_selection(args.gpu, graphics_order='kit_pci')
    print('GPU selection', selection, flush=True)
    app = launch_official_app(repo, args.gpu, gpu_selection=selection, isolate_cuda=True,
                              extra_kit_args="--/app/settings/persistent=false --/app/extensions/registryEnabled=false")
    print("Isaac app ready", flush=True)
    env = recorder = None
    try:
        from contextlib import nullcontext
        from build_scene import local_assets
        with local_assets() if args.layout else nullcontext():
            env, _, visuals = create_official_scene(repo, 'sweep_blocks', selection['cuda_gpu'],
                                                   22000, app, layout_spec, capture_depth=True)
        print('scene initialized', flush=True)
        from shared_runtime.tiled_video_capture import RGBVideoRecorder

        class DepthAudit:
            def __init__(self):
                self.frames = []

            def record_depth(self, camera_name, depth):
                return dict(camera=camera_name, shape=list(depth.shape))

            def record_frame(self, index, depth_metadata=None):
                self.frames.append(dict(index=index, depth=depth_metadata))

        audit = DepthAudit()
        recorder = RGBVideoRecorder(env, args.output/'video.mp4', camera_name='cam_head',
                                    fps=30, every_steps=1, all_cameras=True,
                                    include_third_person=True, episode_writer=audit)
        recorder.warmup(render_frames=10)
        if recorder.frame_count == 0:
            recorder.capture(force=True)
        objects = [o.instance_config['label'] for o in
                   env.scene_manager.get_objects(env_ids=[0], object_type='rigid').values()]
        recorder.close()
        videos = recorder.camera_videos
        recorder = None
        if len(videos) != 5 or not audit.frames or len(audit.frames[0]['depth']) != 5:
            raise RuntimeError('expected five RGB-D streams')
        (args.output/'smoke.json').write_text(json.dumps(
            dict(passed=True, objects=objects, visuals=visuals, videos=videos,
                 frames=audit.frames), default=str, indent=2)+'\n')
    finally:
        if recorder is not None:
            recorder.close()
        if env is not None:
            env.close()
        app.close(wait_for_replicator=False)


if __name__ == '__main__':
    main()
