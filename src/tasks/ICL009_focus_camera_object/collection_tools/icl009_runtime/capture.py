import json
import time
from pathlib import Path

import numpy as np

from core.common.lerobot_storage import DepthParquetWriter
from core.common.multi_camera_capture import CAMERA_FILES, THIRD_PERSON_CAMERA_FILES


CAMERA_NAMES = (
    "cam_head",
    "cam_left_wrist",
    "cam_right_wrist",
    "cam_left_front",
    "cam_right_front",
)
DATASET_SCHEMA = "icl009_toy_camera_five_rgb_joint_world_ee_depth_v1"


class EpisodeWriter:
    def __init__(self, episode):
        self.episode = episode
        self.output_dir = Path(episode.output_dir)
        self.depth_frame_counts = {}
        self.depth_writer = DepthParquetWriter(self.output_dir / "depth.parquet")
        self.index = (self.output_dir / "video_frames.jsonl").open("w", encoding="utf-8")

    def native_step(self):
        env = getattr(self.episode, "native_env", None)
        sim = getattr(env, "sim", None)
        return int(sim._sim_step_counter)

    def record_depth(self, camera_name, depth):
        if camera_name not in CAMERA_NAMES:
            raise ValueError(f"Unexpected camera depth stream: {camera_name}")
        depth = np.asarray(depth, dtype=np.float32)
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        if depth.ndim != 2 or not np.isfinite(depth).any():
            raise RuntimeError(f"{camera_name}: invalid depth image {depth.shape}")
        metadata = self.depth_writer.record(
            camera_name,
            depth,
            timestamp=self.episode.step_count * self.episode.physics_dt,
            step=self.episode.step_count,
            native_physics_step=self.native_step(),
        )
        self.depth_frame_counts[camera_name] = self.depth_writer.counts[camera_name]
        return metadata

    def record_frame(self, frame, depth_metadata):
        if set(depth_metadata) != set(CAMERA_NAMES):
            raise RuntimeError("Every recorded frame requires all five RGB/depth views")
        native_step = self.native_step()
        timestamp = self.episode.step_count * self.episode.physics_dt
        for metadata in depth_metadata.values():
            if (
                metadata["frame"] != frame
                or metadata["step"] != self.episode.step_count
                or metadata["native_physics_step"] != native_step
                or abs(metadata["timestamp"] - timestamp) > 1e-12
            ):
                raise RuntimeError("RGB/depth streams do not share one physical step")
        self.index.write(
            json.dumps(
                {
                    "frame": frame,
                    "step": self.episode.step_count,
                    "time_s": timestamp,
                    "native_physics_step": native_step,
                    "depth": depth_metadata,
                }
            )
            + "\n"
        )
        self.index.flush()
        if frame % 64 == 63:
            # Release only unreachable objects and unused native allocation caches.
            # Image/depth precision, synchronization and all physical checks are unchanged.
            import gc,ctypes
            gc.collect()
            import pyarrow as pa
            pa.default_memory_pool().release_unused()
            libc=ctypes.CDLL(None)
            libc.malloc_trim(0)


    def close(self):
        self.index.close()
        self.depth_writer.close()


def validate_recorded_cameras(output_dir, result):
    from core.common.multi_camera_capture import validate_camera_videos

    files = dict(CAMERA_FILES)
    files.update(THIRD_PERSON_CAMERA_FILES)
    return validate_camera_videos(
        output_dir,
        result,
        result["video_frames"],
        include_third_person=True,
    )
