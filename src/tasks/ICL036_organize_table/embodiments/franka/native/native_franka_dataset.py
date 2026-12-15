"""Franka adapter for the project's shared bounded Parquet recorder.

The upstream writer currently assumes six arm joints. Keep its schema, depth
encoding and lifecycle, extending its buffered rows to seven arm / two fingers.
No upstream files or other tasks are modified.
"""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from shared_runtime.synchronized_parquet import SynchronizedParquet


def capture_due(step,frames,dt,fps):
    return step>=max(1,int(np.floor(frames/fps/dt+.5)))


class FrankaParquet(SynchronizedParquet):
    def append(self, timestamp, robots, depths, camera_matrices):
        legacy = {}
        for side in ('left', 'right'):
            item = robots[side]
            self._vector(item['joint'], 7, side+' Franka joints')
            self._vector(item['target'], 9, side+' Franka targets')
            legacy[side] = dict(item, joint=item['joint'][:6], target=item['target'][:8])
        # Superclass flushes inside append. Defer that flush until the seventh
        # joint and ninth command are included, including at chunk boundaries.
        self._extending = True
        try:
            super().append(timestamp, legacy, depths, camera_matrices)
            for side in ('left', 'right'):
                self.rows['joint'][-1][side+'_arm_joint_states_6'] = np.float32(robots[side]['joint'][6])
                self.rows['action'][-1][side+'_joint_target_8'] = np.float32(robots[side]['target'][8])
        finally:
            self._extending = False
        if self.frames % self.chunk_frames == 0:
            self.flush()

    def flush(self):
        if not getattr(self, '_extending', False):
            super().flush()


class FrankaModalities:
    def __init__(self, env, adapter, output, common):
        self.env, self.adapter, self.common = env, adapter, common
        self.output = Path(output)
        self.depths, self.paths, self.mounts = {}, {}, {}
        self.step = 0
        self.dt = float(env.dt)
        self.index = None
        self.writer = None
        self.validation = None
        self.closed = False

    @staticmethod
    def array(value):
        if hasattr(value, 'detach'):
            value = value.detach().cpu().numpy()
        return np.asarray(value, dtype=float)

    def configure(self, camera_videos):
        from pxr import Usd, UsdGeom
        stage = self.env.scene_manager.stage
        manager = self.env.camera_manager
        resolutions = {}
        for name in camera_videos:
            if name in self.common['cameras']['front']:
                path = '/World/'+name
                spec = self.common['cameras']['front'][name]
            else:
                camera = manager.cameras[0][list(manager.camera_names[0]).index(name)]
                path = camera.prim_path
                spec = self.common['cameras']['head' if name == 'cam_head' else 'wrist']
            self.paths[name] = path
            resolutions[name] = tuple(spec['resolution'])
            camera_videos[name]['prim_path'] = path
            camera_videos[name]['resolution'] = list(spec['resolution'])
            if 'wrist' in name:
                side = 'left' if 'left' in name else 'right'
                asset = self.asset(side)
                bi = asset.body_names.index(self.common['robot']['tcp_parent_link'])
                hand = self.hand_matrix(asset, bi)
                camera_world = np.asarray(UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
                self.mounts[name] = (side, np.linalg.inv(hand) @ camera_world)
                camera_videos[name]['hand_to_camera'] = self.mounts[name][1].tolist()
        names = self.common['robot']['arm_joint_names'] + self.common['robot']['finger_joint_names']
        self.writer = FrankaParquet(self.output, resolutions,
            {side: names for side in ('left','right')}, fps=self.common['cameras']['fps'],
            tcp_offset_m=[0., 0., self.common['robot']['tcp_offset_m']], chunk_frames=4)
        self.writer.metadata.update(robot='dual_franka', arm_dof=7, finger_dof=2,
            arm_dof_per_side=7, action_dof_per_side=9,
            ee_point='measured panda_hand world pose + local Z * configured tcp_offset_m',
            ee_delta='world XYZ measured current minus previous observation; first frame zero; not commanded action',
            physics_dt_s=self.dt,
            camera_pose='measured panda_hand world pose @ fixed wrist mount; USD camera world pose for fixed cameras')
        self.camera_videos = camera_videos
        self.index = (self.output/'video_frames.jsonl').open('w')

    def asset(self, side):
        robot = self.adapter._robot(side)
        return self.env.robot_manager.robot_key[self.env.robot_manager.robot_list.index(robot)]

    def hand_matrix(self, asset, body_index):
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_quat(np.roll(self.array(asset.data.body_link_quat_w[0,body_index]), -1)).as_matrix()
        matrix[:3, 3] = self.array(asset.data.body_link_pos_w[0,body_index])
        return matrix

    def record_depth(self, name, depth):
        if name in self.depths:
            raise RuntimeError('Duplicate depth camera '+name)
        self.depths[name] = np.asarray(depth).copy()
        return dict(file='depth.parquet', frame=self.writer.frames, dtype='uint16_le', scale_m=.001)

    def record_frame(self, index, depth_metadata):
        from pxr import Usd, UsdGeom
        if index != self.writer.frames:
            raise RuntimeError('RGB / Parquet frame mismatch')
        robots, hands = {}, {}
        for side in ('left', 'right'):
            asset = self.asset(side)
            names = self.common['robot']['arm_joint_names'] + self.common['robot']['finger_joint_names']
            ids = [asset.joint_names.index(name) for name in names]
            q = self.array(asset.data.joint_pos[0, ids])
            targets = self.array(asset.data.joint_pos_target[0, ids])
            bi = asset.body_names.index(self.common['robot']['tcp_parent_link'])
            hand = self.hand_matrix(asset, bi); hands[side] = hand
            point = hand[:3,3] + hand[:3,:3] @ np.array([0.,0.,self.common['robot']['tcp_offset_m']])
            quat = np.roll(Rotation.from_matrix(hand[:3,:3]).as_quat(),1)
            robots[side] = dict(joint=q[:7], fingers=q[7:], target=targets, ee_pose=np.r_[point,quat])
        stage = self.env.scene_manager.stage
        matrices = {name: np.asarray(UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T for name,path in self.paths.items()}
        for name,(side,mount) in self.mounts.items():
            matrices[name] = hands[side] @ mount
        timestamp = self.step*self.dt
        self.writer.append(timestamp, robots, self.depths, matrices)
        self.depths.clear()
        self.index.write(json.dumps(dict(frame_idx=index, frame=index, step=self.step,
            timestamp=timestamp, time_s=timestamp, depth=depth_metadata))+'\n')

    def close(self, expected_frames):
        if self.closed:
            return
        self.closed = True
        try:
            if self.writer is not None:
                self.validation = self.writer.close(expected_frames, self.camera_videos)
        finally:
            if self.index is not None:
                self.index.close()
        if self.writer is not None:
            self.validation=validate_modalities(self.output,self.common['cameras']['fps'],self.camera_videos,physics_dt_s=self.dt)


def validate_modalities(directory, fps, camera_videos, *, decode_videos=True, physics_dt_s=None):
    """Check the measured timeline and all five streams before reporting success."""
    import subprocess
    import pyarrow.parquet as pq
    directory = Path(directory)
    with (directory/'video_frames.jsonl').open() as stream:
        timeline = [json.loads(line) for line in stream]
    frames = len(timeline)
    indices = list(range(frames))
    times = np.asarray([row['timestamp'] for row in timeline])
    tolerance=(physics_dt_s/2 if physics_dt_s is not None else 0)+1e-8
    if not frames or [row['frame_idx'] for row in timeline] != indices or np.any(np.diff(times)<=0) or np.max(np.abs(times-np.arange(frames)/fps))>tolerance:
        raise ValueError('Invalid synchronized RGB/state timeline')
    tables = {}
    for name in ('joint','ee_pose','ee_delta','action'):
        table = pq.read_table(directory/f'{name}.parquet'); tables[name] = table
        if table['frame_idx'].to_pylist()!=indices or not np.allclose(table['timestamp'].to_numpy(),times,atol=1e-9):
            raise ValueError(name+': invalid frame/time alignment')
        if any(col.null_count or not np.isfinite(col.to_numpy()).all() for col in table.columns):
            raise ValueError(name+': nonfinite state')
    for side in ('left','right'):
        for name,prefix,count in [('joint','arm_joint_states',7),('joint','ee_joint_states',2),('action','joint_target',9)]:
            if any(f'{side}_{prefix}_{i}' not in tables[name].column_names for i in range(count)):
                raise ValueError('Missing Franka joint or finger')
        p = np.column_stack([tables['ee_pose'][f'{side}_arm_joint_state_ee_pose_absolute_{i}'].to_numpy() for i in range(7)])
        d = np.column_stack([tables['ee_delta'][f'{side}_arm_joint_state_ee_delta_cartesian_{i}'].to_numpy() for i in range(3)])
        if not np.allclose(d,np.vstack([np.zeros(3),np.diff(p[:,:3],axis=0)]),atol=2e-6) or not np.allclose(np.linalg.norm(p[:,3:],axis=1),1,atol=1e-3):
            raise ValueError('Invalid measured TCP quaternion or Cartesian increments')
    cameras = {name:[] for name in camera_videos}
    for batch in pq.ParquetFile(directory/'depth.parquet').iter_batches(batch_size=10):
        for row in batch.to_pylist():
            name=row['cam_name']; info=camera_videos[name]
            width,height=info['resolution']
            if row['depth_width']!=width or row['depth_height']!=height or row['depth_dtype']!='uint16_le' or row['depth_scale_m']!=.001 or len(row['depth_data'])!=width*height*2 or not row['aligned_depth_to_color']:
                raise ValueError('Invalid aligned depth encoding')
            cameras[name].append(row['frame_idx'])
    if len(cameras)!=5 or any(rows!=indices for rows in cameras.values()):
        raise ValueError('Five-camera depth timeline incomplete')
    seen={name:[] for name in cameras}
    for batch in pq.ParquetFile(directory/'camera_pose.parquet').iter_batches(batch_size=50):
        for row in batch.to_pylist():
            i=row['frame_idx'];matrix=np.asarray(row['camera_to_world'])
            if not 0<=i<frames or abs(row['timestamp']-times[i])>1e-9 or matrix.shape!=(16,) or not np.isfinite(matrix).all():
                raise ValueError('Invalid camera pose or time')
            seen[row['cam_name']].append(i)
    if any(rows!=indices for rows in seen.values()):
        raise ValueError('Camera pose timeline incomplete')
    if decode_videos:
        import os
        env=dict(os.environ);env.pop('LD_LIBRARY_PATH',None)
        for name,info in camera_videos.items():
            result=subprocess.run(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,avg_frame_rate,nb_read_frames','-of','json',str(directory/info['file'])],capture_output=True,text=True,check=True,env=env)
            stream=json.loads(result.stdout)['streams'][0];a,b=map(int,stream['avg_frame_rate'].split('/'))
            if result.stderr.strip() or int(stream['nb_read_frames'])!=frames or [stream['width'],stream['height']]!=info['resolution'] or a/b!=fps:
                raise ValueError(name+': RGB frame count, optics or decode failure')
    return dict(passed=True,frames=frames,depth_rows=frames*5,arm_dof=7,finger_dof=2,five_videos_decoded=decode_videos)
