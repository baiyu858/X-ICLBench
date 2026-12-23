"""Check the five-camera ICL010 episode without loading the simulator."""
import json
import subprocess
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from tasks.ICL001_pick_place_block.collection_tools.franka.native.icl001_storage_schema import SCHEMA_VERSION


def validate(out):
    out = Path(out)
    result = json.loads((out / 'result.json').read_text())
    meta = json.loads((out / 'modalities.json').read_text())
    frames, fps = result['frames'], meta['fps']
    if frames <= 0 or fps != 30 or meta['dataset_schema_version'] != SCHEMA_VERSION:
        raise ValueError('Invalid ICL010 frame count, cadence, or storage schema')
    if len(meta['cameras']) != 5 or meta['frames'] != frames or list(out.glob('*.hdf5')):
        raise ValueError('Expected one timeline and exactly five Parquet/MP4 views')

    timeline = [json.loads(line) for line in (out / 'video_frames.jsonl').read_text().splitlines()]
    indices = list(range(frames))
    timestamps = [frame['timestamp'] for frame in timeline]
    clock = [frame['step'] for frame in timeline]
    dt = meta['physics_dt_s']
    if ([frame['frame_idx'] for frame in timeline] != indices
            or clock != np.floor(np.arange(frames) / (fps * dt) + .5).astype(int).tolist()
            or not np.allclose(timestamps, np.asarray(clock) * dt, atol=1e-9, rtol=0)):
        raise ValueError('The ICL010 timeline is not aligned to the configured physics clock')

    counts = {}
    for name, columns in {'joint':20, 'ee_pose':16, 'ee_delta':8,
                          'ee_delta_pose6':14, 'action':20}.items():
        table = pq.read_table(out / (name + '.parquet'))
        if (table.num_rows != frames or table.num_columns != columns
                or table['frame_idx'].to_pylist() != indices
                or not np.allclose(table['timestamp'].to_numpy(), timestamps, atol=1e-9, rtol=0)
                or any(field.type != pa.float32() or not np.isfinite(table[field.name].to_numpy()).all()
                       for field in table.schema if field.name not in ('frame_idx', 'timestamp'))):
            raise ValueError(f'{name}: invalid ICL010 state or action stream')
        counts[name] = table.num_rows

    for name in ('depth', 'camera_pose'):
        source = pq.ParquetFile(out / (name + '.parquet'))
        observed = {camera: [] for camera in meta['cameras']}
        for batch in source.iter_batches(columns=['cam_name', 'frame_idx']):
            for entry in batch.to_pylist():
                observed[entry['cam_name']].append(entry['frame_idx'])
        if any(values != indices for values in observed.values()):
            raise ValueError(f'{name}: missing, duplicate or unordered camera frames')
        counts[name] = source.metadata.num_rows
    cameras = {}
    for camera, spec in meta['cameras'].items():
        filename, resolution = spec['file'], spec['resolution']
        path = out / filename
        command = ['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
                   '-show_entries', 'stream=nb_read_frames,width,height,r_frame_rate,codec_name',
                   '-of', 'json', str(path)]
        stream, = json.loads(subprocess.check_output(command, text=True))['streams']
        if (int(stream['nb_read_frames']) != frames or stream['r_frame_rate'] != '30/1'
                or stream['codec_name'] != 'h264'
                or [stream['width'], stream['height']] != resolution):
            raise ValueError(f'{camera}: video and metadata disagree')
        cameras[camera] = stream

    report = {'passed': bool(result['robot_task_success'] and result['independent_task_success']),
              'frames': frames, 'schema': SCHEMA_VERSION, 'parquet_rows': counts, 'videos': cameras}
    (out / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
    return report
