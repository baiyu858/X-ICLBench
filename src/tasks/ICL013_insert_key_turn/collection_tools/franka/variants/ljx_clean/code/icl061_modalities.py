"""Bounded five-camera Parquet recorder for the dual-Franka ICL061 expert.

This follows the shared RoboDojo modality names. Franka has seven arm joints,
so the six-joint X5 SynchronizedParquet adapter cannot be used unchanged.
"""
import json
from pathlib import Path

import numpy as np

CAMERAS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist',
           'cam_left_front', 'cam_right_front')
VIDEO_FILES = dict(zip(CAMERAS, ('video.mp4', 'video_left_wrist.mp4',
                                 'video_right_wrist.mp4', 'video_left_front.mp4',
                                 'video_right_front.mp4')))
MODALITIES = ('joint', 'ee_pose', 'ee_delta', 'action', 'depth', 'camera_pose', 'ee_delta_pose6')


class ICL061Modalities:
    def __init__(self, output, env, robots, manager, common, *, fps=30, chunk_frames=4):
        self.output = Path(output)
        self.env = env
        self.robots = robots
        self.manager = manager
        self.common = common
        self.fps = int(fps)
        self.chunk_frames = int(chunk_frames)
        self.frames = 0
        self.armed = False
        self.closed = False
        self.depths = {}
        self.callbacks = set()
        self.rows = {name: [] for name in MODALITIES}
        self.writers = {}
        self.previous_ee = {}
        self.context = None
        self.camera_paths={}
        self.mounts={}
        self.camera_metadata={}
        self.video_index = (self.output / 'video_frames.jsonl').open('w')
        self.camera_videos = {name: {'file': VIDEO_FILES[name], 'frames': 0}
                              for name in CAMERAS}

    def arm_after_warmup(self):
        self.depths.clear()
        self.callbacks.clear()
        self.configure_camera_mounts()
        self.armed = True

    def configure_camera_mounts(self):
        from pxr import Usd,UsdGeom
        manager=self.env.camera_manager
        names=list(manager.camera_names[0])
        stage=self.env.scene_manager.stage
        parent=self.common['robot']['tcp_parent_link']
        for name in CAMERAS:
            path=manager.cameras[0][names.index(name)].prim_path
            self.camera_paths[name]=path
            self.camera_metadata[name]={'file':VIDEO_FILES[name],'prim_path':path,'resolution':[640,480]}
            if name in ('cam_left_wrist','cam_right_wrist'):
                side='left' if name=='cam_left_wrist' else 'right'
                anchor=stage.GetPrimAtPath(path).GetParent()
                while anchor and anchor.GetName()!=parent:anchor=anchor.GetParent()
                if not anchor:raise ValueError(f'{name}: camera not mounted under {parent}')
                def matrix(prim):return np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
                relative=np.linalg.inv(matrix(anchor))@matrix(stage.GetPrimAtPath(path))
                self.mounts[name]=(side,relative)
                self.camera_metadata[name].update(mount_link=parent,hand_to_camera=relative.tolist())

    def set_context(self, *, frame, phase, step, timestamp, targets, gripper_targets, absolute_step=None):
        if frame != self.frames or self.depths or self.callbacks:
            raise ValueError('Previous five-camera frame is incomplete')
        if step<0 or abs(timestamp-step*self.common['physics']['dt_s'])>1e-9:raise ValueError('Physics timestamp mismatch')
        self.context = dict(frame=frame, phase=phase, step=step,timestamp=timestamp,absolute_step=absolute_step,targets=targets,
                            gripper_targets=gripper_targets)

    def record_depth(self, camera_name, depth):
        if not self.armed:
            return {'frame': 0, 'warmup': True}
        if camera_name not in CAMERAS or camera_name in self.depths:
            raise ValueError(f'Duplicate or unknown depth camera: {camera_name}')
        from shared_runtime.lerobot_storage import encode_depth_uint16_mm
        encoded = encode_depth_uint16_mm(depth)
        if encoded.shape != (480, 640) or not encoded.any():
            raise ValueError(f'{camera_name}: empty or invalid 640x480 depth')
        self.depths[camera_name] = encoded.tobytes()
        return {'frame': self.frames, 'width': 640, 'height': 480,
                'dtype': 'uint16_le', 'scale_m': .001}

    def record_frame(self, native_index, depth_metadata=None):
        if not self.armed:
            return
        if native_index != self.frames + 1 or self.context is None:
            raise ValueError('Camera video and state frame indices differ')
        names = set(depth_metadata or {})
        if len(names) != 1 or not names <= set(CAMERAS) or names & self.callbacks:
            raise ValueError(f'Duplicate or invalid video callback: {names}')
        if not names <= set(self.depths):
            raise ValueError('Video callback has no matching depth')
        self.callbacks.update(names)
        if len(self.callbacks) == len(CAMERAS):
            if set(self.depths) != set(CAMERAS):
                raise ValueError('Five-camera depth frame incomplete')
            self._append_complete_frame()
            self.depths.clear()
            self.callbacks.clear()
            self.context = None

    def _append_complete_frame(self):
        from scipy.spatial.transform import Rotation
        from pxr import Usd, UsdGeom

        frame = self.frames
        timestamp = self.context['timestamp']
        stamp = {'frame_idx': frame, 'timestamp': timestamp}
        joint, pose, delta, action = (dict(stamp) for _ in range(4))
        observed = {}
        hand_matrices={}
        from icl061_synchronization import pose_matrix,world_tcp
        for side in ('left', 'right'):
            robot = self.robots[side]
            arm = np.asarray(self.manager.get_joint(robot)[0], dtype=float)
            fingers = np.asarray(self.manager.get_end_effector_real_val(robot)[0], dtype=float)
            hand = np.asarray(self.manager.get_link_pose(robot,link_name=self.common['robot']['tcp_parent_link'],is_relative=False)[0], dtype=float)
            if arm.shape != (7,) or fingers.shape != (2,) or hand.shape != (7,):
                raise ValueError(f'{side}: incomplete Franka observation')
            q_xyzw = hand[[4, 5, 6, 3]]
            rotation = Rotation.from_quat(q_xyzw)
            hand_matrices[side]=pose_matrix(hand)
            tcp = world_tcp(hand,[0.,0.,self.common['robot']['tcp_offset_m']])
            ee = np.r_[tcp, hand[3:]]
            prior = self.previous_ee.get(side)
            ee_delta = np.zeros(6) if prior is None else np.r_[
                tcp - prior[:3],
                (rotation * Rotation.from_quat(prior[[4, 5, 6, 3]]).inv()).as_rotvec()]
            self.previous_ee[side] = ee.copy()
            targets = np.asarray(self.context['targets'][side], dtype=float)
            gripper_targets = np.asarray(self.context['gripper_targets'][side], dtype=float)
            if targets.shape != (7,) or gripper_targets.shape != (2,):
                raise ValueError(f'{side}: incomplete action targets')
            for name, values, table in (
                (f'{side}_arm_joint_states', arm, joint),
                (f'{side}_ee_joint_states', fingers, joint),
                (f'{side}_arm_joint_state_ee_pose_absolute', ee, pose),
                (f'{side}_arm_joint_state_ee_delta_cartesian', ee_delta, delta),
                (f'{side}_joint_target', np.r_[targets, gripper_targets], action)):
                for index, value in enumerate(values):
                    table[f'{name}_{index}'] = float(value)
            observed[side] = {'joints': arm.tolist(), 'fingers': fingers.tolist(),
                              'ee_pose_world_xyz_wxyz': ee.tolist()}
        camera_rows = []
        for name in CAMERAS:
            prim = self.env.scene_manager.stage.GetPrimAtPath(self.camera_paths[name])
            matrix = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
                Usd.TimeCode.Default())).T
            if name in self.mounts:
                side,relative=self.mounts[name]
                matrix=hand_matrices[side]@relative
            if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
                raise ValueError(f'{name}: invalid camera pose')
            camera_rows.append(dict(**stamp, cam_name=name,
                                    camera_to_world=matrix.reshape(-1).tolist()))
        depth_rows = [dict(frame_idx=frame, cam_name=name,
                           depth_data=self.depths[name], depth_width=640, depth_height=480,
                           depth_dtype='uint16_le', depth_nbytes=640 * 480 * 2,
                           depth_scale_m=.001, aligned_depth_to_color=True)
                      for name in CAMERAS]
        for name, row in (('joint', joint), ('ee_pose', pose),
                          ('ee_delta', delta), ('action', action)):
            self.rows[name].append(row)
        self.rows['ee_delta_pose6'].append(dict(delta))
        self.rows['depth'].extend(depth_rows)
        self.rows['camera_pose'].extend(camera_rows)
        self.video_index.write(json.dumps(dict(frame_idx=frame, frame=frame,step=self.context['step'],absolute_step=self.context['absolute_step'],timestamp=timestamp,time_s=timestamp,
                                               phase=self.context['phase'],
                                               cameras=list(CAMERAS))) + '\n')
        self.frames += 1
        if self.frames % self.chunk_frames == 0:
            self.flush()

    def flush(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        for name, rows in self.rows.items():
            if not rows:
                continue
            from icl061_storage_schema import standard_table
            table = standard_table(pa.Table.from_pylist(rows), name)
            if name not in self.writers:
                self.writers[name] = pq.ParquetWriter(
                    self.output / f'{name}.parquet', table.schema, compression='zstd',
                    compression_level=9 if name=='depth' else 3)
            self.writers[name].write_table(table)
            rows.clear()
        self.video_index.flush()

    def close(self, *, expected_frames=None, abort=False):
        if self.closed:
            return None
        self.closed = True
        try:
            if abort:
                self.depths.clear()
                self.callbacks.clear()
                self.context = None
            elif self.depths or self.callbacks:
                raise ValueError('Last five-camera frame is incomplete')
            self.flush()
        finally:
            for writer in self.writers.values():
                writer.close()
            self.video_index.close()
        if abort or expected_frames is None:
            return None
        if self.frames != expected_frames or self.frames < 2:
            raise ValueError(f'Parquet frame count {self.frames} != {expected_frames}')
        import pyarrow.parquet as pq
        counts = {name: pq.ParquetFile(self.output / f'{name}.parquet').metadata.num_rows
                  for name in MODALITIES}
        for name in MODALITIES:
            target = self.frames * (5 if name in ('depth', 'camera_pose') else 1)
            if counts[name] != target:
                raise ValueError(f'{name}: {counts[name]} rows != {target}')
        from icl061_storage_schema import metadata_contract
        metadata = metadata_contract(self.common,self.frames,
            {name:{'file':VIDEO_FILES[name],'resolution':[640,480]} for name in CAMERAS},counts,self.fps)
        metadata['camera_metadata']=self.camera_metadata
        (self.output / 'modalities.json').write_text(json.dumps(metadata, indent=2) + '\n')
        return metadata
