"""Finish and validate new episodes using the shared on-disk layout."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from collection_pipeline.resource_paths import expand_path
from core.common.camera_profile import OFFICIAL_RESOLUTION
from core.common.lerobot_storage import DEPTH_DTYPE, DEPTH_SCALE_M
from core.common.multi_camera_capture import CAMERA_FILES, THIRD_PERSON_CAMERA_FILES
from core.common.nas_integrity import sha256_file


class EpisodeOutput:
    """Validate files produced by the task's native recorders."""

    videos = {**CAMERA_FILES, **THIRD_PERSON_CAMERA_FILES}
    trajectories = ('joint.parquet', 'ee_pose.parquet', 'ee_delta.parquet')

    def __init__(self, directory):
        self.directory = Path(directory)

    def finish(self, split, result, layout_source):
        layout = self.directory / 'layout.json'
        source = layout if layout.exists() or layout.is_symlink() else layout_source(self.directory)
        layout_data = self._file(source.name).read_bytes()
        self._json_object(layout_data, source.name)
        self._file('trajectory.jsonl')
        frames = self._video_timestamps(result)
        self._validate_depth(len(frames))
        self._validate_trajectories(frames)
        if split == 'hard':
            self._validate_hard()
        if source != layout:
            with TemporaryDirectory(dir=self.directory, prefix='.layout-') as staging:
                temporary = Path(staging) / layout.name
                temporary.write_bytes(layout_data)
                temporary.replace(layout)

    def _file(self, filename):
        path = self.directory / filename
        if path.parent != self.directory:
            raise ValueError(f'Expected an episode-root filename: {filename}')
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f'Missing or empty episode file: {filename}')
        return path

    @staticmethod
    def _json_object(data, filename):
        value = json.loads(data)
        if not isinstance(value, dict) or not value:
            raise ValueError(f'Expected a nonempty JSON object: {filename}')
        return value

    def _video_timestamps(self, result):
        videos = result.get('camera_videos', {})
        if not isinstance(videos, dict) or videos.keys() != self.videos.keys():
            raise ValueError('Expected metadata for all five RGB cameras')
        for camera, filename in self.videos.items():
            self._file(filename)
            metadata = videos[camera]
            if not isinstance(metadata, dict) or metadata.get('file') != filename:
                raise ValueError(f'Incorrect RGB filename for {camera}')
        timestamps = []
        with self._file('video_frames.jsonl').open() as stream:
            for index, line in enumerate(stream):
                row = self._json_object(line, 'video_frames.jsonl')
                time = row.get('time_s', row.get('timestamp'))
                depth = row.get('depth')
                if (row.get('frame', row.get('frame_idx')) != index
                        or not isinstance(time, (float, int)) or not math.isfinite(time)
                        or time < 0 or (timestamps and time < timestamps[-1])):
                    raise ValueError(f'Invalid RGB timeline at frame {index}')
                if (not isinstance(depth, dict) or depth.keys() != self.videos.keys()
                        or any(not isinstance(meta, dict) or meta.get('frame') != index
                               for meta in depth.values())):
                    raise ValueError(f'RGB frame {index} lacks matching depth indices')
                timestamps.append(time)
        if (len(timestamps) < 2 or timestamps[0] == timestamps[-1]
                or any(v.get('frames') != len(timestamps) for v in videos.values())):
            raise ValueError('RGB streams disagree with video_frames.jsonl')
        return timestamps

    def _validate_depth(self, frames):
        import pyarrow as pa
        import pyarrow.parquet as pq

        depth = pq.ParquetFile(self._file('depth.parquet'))
        columns = ('cam_name', 'frame_idx', 'depth_width', 'depth_height',
                   'depth_dtype', 'depth_nbytes', 'depth_scale_m', 'aligned_depth_to_color')
        missing = set((*columns, 'depth_data')) - set(depth.schema.names)
        if missing or depth.metadata.num_rows != frames * len(self.videos):
            raise ValueError(f'Incomplete five-camera depth table: {sorted(missing)}')
        if not pa.types.is_binary(depth.schema_arrow.field('depth_data').type):
            raise ValueError('Depth payload must be binary')
        seen = {camera: set() for camera in self.videos}
        for batch in depth.iter_batches(columns=columns, batch_size=1024):
            for row in batch.to_pylist():
                camera, index = row['cam_name'], row['frame_idx']
                width, height = row['depth_width'], row['depth_height']
                if (camera not in seen or not isinstance(index, int) or not 0 <= index < frames
                        or index in seen[camera]
                        or (width, height) != OFFICIAL_RESOLUTION or row['depth_nbytes'] != width * height * 2
                        or row['depth_dtype'] != DEPTH_DTYPE
                        or row['depth_scale_m'] != DEPTH_SCALE_M or row['aligned_depth_to_color'] is not True):
                    raise ValueError(f'Invalid or duplicate depth row for {camera} frame {index}')
                seen[camera].add(index)

    def _validate_trajectories(self, frames):
        import pyarrow.parquet as pq

        timestamps = None
        for filename in self.trajectories:
            parquet = pq.ParquetFile(self._file(filename))
            names = parquet.schema.names
            if (not {'timestamp', 'frame_idx'} <= set(names)
                    or not all(any(name.startswith(side + '_') for name in names)
                               for side in ('left', 'right'))):
                raise ValueError(f'Incomplete dual-arm trajectory columns: {filename}')
            table = parquet.read(columns=['frame_idx', 'timestamp']).to_pydict()
            times = table['timestamp']
            if (len(times) < 2 or table['frame_idx'] != list(range(len(times)))
                    or any(not isinstance(t, (int, float)) or not math.isfinite(t) for t in times)
                    or times[0] == times[-1]
                    or any(b < a for a, b in zip(times, times[1:]))):
                raise ValueError(f'Invalid trajectory timeline: {filename}')
            if timestamps is not None and timestamps != times:
                raise ValueError(f'Trajectory timelines disagree: {filename}')
            timestamps = times
        # Some native collectors sample states each physics step, others on each RGB frame.
        first_interval = timestamps[1] - timestamps[0]
        last_interval = timestamps[-1] - timestamps[-2]
        if frames[0] < timestamps[0] - first_interval or frames[-1] > timestamps[-1] + last_interval:
            raise ValueError('The trajectory timeline does not cover the RGB recording')

    def _validate_hard(self):
        manifest = self._file('hard_scene.json')
        scene = self._json_object(manifest.read_bytes(), manifest.name)
        if scene.get('status') != 'applied':
            raise ValueError('Hard scene was not recorded as applied')
        overlay = self._file('hard_scene_overrides.usda')
        catalog = self._file('distractor_catalog.json')
        self._json_object(catalog.read_bytes(), catalog.name)
        self._verify_hash(overlay, scene.get('overrides_sha256'))
        self._verify_hash(catalog, (scene.get('catalog') or {}).get('sha256'))
        texture = (scene.get('table') or {}).get('texture_file')
        if texture:
            self._verify_hash(self._file(texture), (scene.get('applied_table') or {}).get('texture_sha256'))
        for light in scene.get('lighting', ()):
            if light.get('texture'):
                self._resolve_asset(light['texture'])
        for item in scene.get('distractors', ()):
            asset = item.get('asset', {})
            if asset.get('resolved_path'):
                self._resolve_asset(asset['resolved_path'])

    def _resolve_asset(self, value):
        expanded = Path(expand_path(value))
        path = expanded if expanded.is_absolute() else self.directory / expanded
        if not path.is_file():
            raise ValueError(f'Missing Hard asset: {value}')

    @staticmethod
    def _verify_hash(path, expected):
        if expected and sha256_file(path) != expected:
            raise ValueError(f'Hard scene checksum mismatch: {path.name}')
