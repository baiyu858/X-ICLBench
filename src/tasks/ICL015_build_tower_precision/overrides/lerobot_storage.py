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
    """Incrementally write metric depth frames to one Parquet file.

    Opt-in per-camera buffering improves temporal compression without changing
    row encoding or schema. Counts/returned indexes include buffered rows;
    close() must be called to flush trailing frames and finish the footer.
    Raw buffered bytes are bounded by camera_count * buffer_size * frame_bytes
    (plus Arrow/compressor working memory). Row order may group cameras when
    buffering is enabled; (cam_name, frame_idx) remains the unique index.
    """

    def __init__(self, path, *, buffer_frames_per_camera=1, compression_level=None):
        if isinstance(buffer_frames_per_camera, bool) or not isinstance(buffer_frames_per_camera, int) or buffer_frames_per_camera < 1:
            raise ValueError('buffer_frames_per_camera must be a positive integer')
        if compression_level is not None and (isinstance(compression_level, bool) or not isinstance(compression_level, int)):
            raise ValueError('compression_level must be an integer or None')
        self.buffer_frames_per_camera = buffer_frames_per_camera
        self.compression_level = compression_level
        self._pending = {}
        self._schema = None
        self._closed = False
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = None
        self._counts = {}

    def record(self, camera_name, depth, *, timestamp=None, step=None, native_physics_step=None):
        import pyarrow as pa
        if self._closed:
            raise RuntimeError('Cannot record depth after close')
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
            self._schema = table.schema
            from core.common.nas_integrity import VerifiedNasFile
            self._nas_sink = VerifiedNasFile(self.path)
            self._writer = pq.ParquetWriter(self._nas_sink, self._schema, compression='zstd', compression_level=self.compression_level)
        if not table.schema.equals(self._schema):
            raise ValueError('Depth rows must use a consistent timing schema')
        pending = self._pending.setdefault(camera_name, [])
        pending.append(row)
        if len(pending) >= self.buffer_frames_per_camera:
            self._flush_camera(camera_name)
        self._counts[camera_name] = frame + 1
        metadata = {'file': self.path.name, 'frame': frame, 'width': row['depth_width'], 'height': row['depth_height'], 'dtype': DEPTH_DTYPE, 'unit': 'millimetre', 'scale_m': DEPTH_SCALE_M, 'meaning': 'distance_to_image_plane'}
        if timestamp is not None:
            metadata.update(timestamp=float(timestamp), step=int(step), native_physics_step=int(native_physics_step))
        return metadata

    @property
    def counts(self):
        return dict(self._counts)

    def _flush_camera(self, camera_name):
        import pyarrow as pa
        rows = self._pending[camera_name]
        if rows:
            table = pa.Table.from_pylist(rows, schema=self._schema)
            self._writer.write_table(table, row_group_size=len(rows))
            rows.clear()

    def close(self):
        if self._writer is not None:
            for camera_name in self._pending:
                self._flush_camera(camera_name)
            self._writer.close()
            try:
                self._nas_sink.finish()
            finally:
                self._nas_sink.close()
            self._writer = None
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
