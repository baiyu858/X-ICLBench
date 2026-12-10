"""Shared LeRobot-compatible episode storage helpers.

The Simate beta ``build_tower`` exporter is the reference layout: one
materialized directory per successful episode, narrow Parquet tables for the
joint/Cartesian streams, and a depth table containing little-endian uint16
millimetres.  Imports are lazy so collectors that only write native traces do
not need pyarrow until export time.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from pathlib import Path
DEPTH_SCALE_M = 0.001
DEPTH_DTYPE = 'uint16_le'

class DepthParquetWriter:
    """Incrementally write metric depth frames to one Parquet file."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = None
        self._closed = False
        self._counts = {}

    def record(self, camera_name, depth, *, timestamp=None, step=None, native_physics_step=None):
        if self._closed:
            raise RuntimeError('Depth writer is already closed')
        import pyarrow as pa
        encoded = encode_depth_uint16_mm(depth)
        frame = self._counts.get(camera_name, 0)
        row = {'frame_idx': frame, 'cam_name': str(camera_name), 'depth_data': encoded.tobytes(), 'depth_width': int(encoded.shape[1]), 'depth_height': int(encoded.shape[0]), 'depth_dtype': DEPTH_DTYPE, 'depth_nbytes': int(encoded.nbytes), 'depth_scale_m': DEPTH_SCALE_M, 'aligned_depth_to_color': True}
        timing = (timestamp, step, native_physics_step)
        if any((value is not None for value in timing)):
            if any((value is None for value in timing)):
                raise ValueError('Depth timing requires timestamp, step and native_physics_step together')
            row.update(timestamp=float(timestamp), step=int(step), native_physics_step=int(native_physics_step))
        table = pa.Table.from_pylist([row])
        if self._writer is None:
            import pyarrow.parquet as pq
            self._writer = pq.ParquetWriter(self.path.with_suffix(self.path.suffix + '.tmp'), table.schema, compression='zstd')
        self._writer.write_table(table)
        self._counts[camera_name] = frame + 1
        metadata = {'file': self.path.name, 'frame': frame, 'width': row['depth_width'], 'height': row['depth_height'], 'dtype': DEPTH_DTYPE, 'unit': 'millimetre', 'scale_m': DEPTH_SCALE_M, 'meaning': 'distance_to_image_plane'}
        if timestamp is not None:
            metadata.update(timestamp=float(timestamp), step=int(step), native_physics_step=int(native_physics_step))
        return metadata

    @property
    def counts(self):
        return dict(self._counts)

    def close(self):
        if self._writer is not None:
            self._writer.close()
            self._writer = None
            import os
            import pyarrow.parquet as pq
            staged = self.path.with_suffix(self.path.suffix + '.tmp')
            rows = sum((batch.num_rows for batch in pq.ParquetFile(staged).iter_batches(batch_size=16)))
            if rows != sum(self._counts.values()):
                raise ValueError('Depth file verification failed before publication')
            os.replace(staged, self.path)
        self._closed = True

def depth_precision_report(max_range_m=2.0):
    """Return the quantisation contract used by the shared depth exporter."""
    return {'dtype': DEPTH_DTYPE, 'scale_m': DEPTH_SCALE_M, 'absolute_quantization_m': DEPTH_SCALE_M, 'maximum_representable_m': 65535 * DEPTH_SCALE_M, 'range_checked_m': float(max_range_m), 'adequate_for_tabletop': float(max_range_m) <= 65.535}

def encode_depth_uint16_mm(depth_m):
    """Convert a metric depth image to lossless little-endian uint16 mm.

    Invalid/negative values are encoded as zero. Values beyond uint16 range
    fail loudly instead of silently wrapping, which protects episode validity.
    """
    import numpy as np
    depth = np.asarray(depth_m, dtype=np.float32)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if depth.ndim != 2:
        raise ValueError(f'Expected HxW depth image, got {depth.shape}')
    finite = np.isfinite(depth) & (depth >= 0)
    scaled = np.zeros(depth.shape, dtype=np.float64)
    scaled[finite] = np.rint(depth[finite] / DEPTH_SCALE_M)
    if np.any(scaled > 65535):
        raise ValueError('Depth exceeds uint16 millimetre range')
    return np.ascontiguousarray(scaled.astype('<u2'))

def write_lerobot_modalities(trajectory, episode_dir, depth_frames=None):
    """Write buildtower-compatible Parquet modalities from an HDF5 trace.

    ``trajectory`` must contain the Simate state datasets. ``depth_frames`` is
    optional and may be a mapping from camera name to iterable HxW metric
    arrays; when supplied, ``depth.parquet`` is emitted with one row per frame
    and raw uint16-mm bytes.
    """
    import h5py
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    (trajectory, episode_dir) = (Path(trajectory), Path(episode_dir))
    episode_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(trajectory, 'r') as h5:
        timestamps = np.asarray(h5['timestamps'], dtype=np.float64)
        n = len(timestamps)

        def write_wide(name, keys):
            columns = {'frame_idx': np.arange(n, dtype=np.int64), 'timestamp': timestamps}
            for key in keys:
                values = np.asarray(h5[f'state/{key}'])
                if len(values) != n:
                    raise ValueError(f'{key} length {len(values)} != {n}')
                if values.ndim == 1:
                    columns[key] = values.astype(np.float32)
                else:
                    for j in range(values.shape[1]):
                        columns[f'{key}_{j}'] = values[:, j].astype(np.float32)
            pq.write_table(pa.table(columns), episode_dir / name, compression='zstd')
        write_wide('joint.parquet', ['left_arm_joint_states', 'right_arm_joint_states', 'left_ee_joint_states', 'right_ee_joint_states'])
        write_wide('ee_pose.parquet', ['left_arm_joint_state_ee_pose_absolute', 'right_arm_joint_state_ee_pose_absolute'])
        write_wide('ee_delta.parquet', ['left_arm_joint_state_ee_delta_cartesian', 'right_arm_joint_state_ee_delta_cartesian'])
    if depth_frames is not None:
        rows = []
        for (camera, frames) in depth_frames.items():
            for (frame_idx, depth) in enumerate(frames):
                encoded = encode_depth_uint16_mm(depth)
                rows.append({'frame_idx': frame_idx, 'cam_name': camera, 'depth_data': encoded.tobytes(), 'depth_width': int(encoded.shape[1]), 'depth_height': int(encoded.shape[0]), 'depth_dtype': DEPTH_DTYPE, 'depth_nbytes': len(encoded.tobytes()), 'depth_scale_m': DEPTH_SCALE_M, 'aligned_depth_to_color': True})
        pq.write_table(pa.Table.from_pylist(rows), episode_dir / 'depth.parquet', compression='zstd')
    return {'joint_parquet': str(episode_dir / 'joint.parquet'), 'ee_pose_parquet': str(episode_dir / 'ee_pose.parquet'), 'ee_delta_parquet': str(episode_dir / 'ee_delta.parquet'), 'depth_parquet': str(episode_dir / 'depth.parquet') if depth_frames is not None else None, 'depth_format': 'uint16 little-endian millimetres; scale_m=0.001'}
