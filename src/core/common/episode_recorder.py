"""Shared five-camera recorder + shared bounded-memory Parquet schema."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from core.common.synchronized_parquet import SynchronizedParquet

TCP=np.array([.151,0.,-.000244])
CAMERAS={'cam_head':'video.mp4','cam_left_wrist':'video_left_wrist.mp4','cam_right_wrist':'video_right_wrist.mp4',
         'cam_left_front':'video_left_front.mp4','cam_right_front':'video_right_front.mp4'}

def arr(v):
    if hasattr(v,'detach'):v=v.detach().cpu().numpy()
    return np.asarray(v)

class EpisodeRecorder:
    def __init__(self,env,cfg,out,dt,arms=None,*,bounded_video_encoder=False):
        from core.common.tiled_video_capture import RGBVideoRecorder
        self.env=env;self.out=Path(out);self.dt=dt;self.frames=0;self.time=0.;self.depths={};self.next_capture=1/30
        self.arms=arms;self.closed=False;self.summary={};self.step=0
        self.writer=SynchronizedParquet(out,{n:(640,480) for n in CAMERAS},
            {n:list(key.joint_names) for n,key in zip(('left','right'),env.robot_manager.robot_key)},fps=30,tcp_offset_m=.151)
        self.writer.metadata.update(tcp_offset_xyz_m=TCP.tolist(),ee_point='link6 pose plus rotated local TCP offset xyz')
        self.timeline=(self.out/'video_frames.jsonl').open('w')
        self.recorder=RGBVideoRecorder(env,self.out/'video.mp4',camera_name='cam_head',fps=30,every_steps=1,
                                      episode_writer=self,all_cameras=True,include_third_person=True)
        self.camera_paths={name:camera.prim_path for name,camera in zip(env.camera_manager.camera_names[0],env.camera_manager.cameras[0])}
        self.camera_paths.update({n:'/World/'+n for n in ('cam_left_front','cam_right_front')})
        from core.common.native_x5 import robot_root
        self.arm_roots=[robot_root(key,env.scene_manager.stage) for key in env.robot_manager.robot_key]
        # warmup() captures frame zero itself; commit its modalities in the
        # callback just like later frames, with the post-warmup origin t=0.
        if bounded_video_encoder:
            from core.common.video_writer import encoder_for
            task_root=Path(__import__('os').environ.get('XICLBENCH_TASK_ROOT',self.out.parents[2]))
            self.recorder._imageio,encoder=encoder_for(task_root/'native')
            self.writer.metadata['video_encoder']=encoder
        self.recorder.warmup(render_frames=10)
        if (self.out/'clutter_distribution_check.json').exists():
            # Preserve the existing initial frame without advancing simulation.
            import cv2
            frame=self.recorder._previous_frame
            if frame is None or not cv2.imwrite(str(self.out/'hard_initial_preview.jpg'),cv2.cvtColor(frame,cv2.COLOR_RGB2BGR)):
                raise RuntimeError('Cannot save Hard initial preview')

    def record_depth(self,name,depth):
        self.depths[name]=np.asarray(depth).copy()
        return {'file':'depth.parquet','frame_idx':self.frames,'dtype':'uint16_le','scale_m':.001}

    def record_frame(self,index,depth_metadata):
        if index!=self.frames or set(depth_metadata)!=set(CAMERAS):raise RuntimeError('Camera/depth frame mismatch')
        self._commit_frame()

    def tick(self,step):
        self.time=step*self.dt;self.step=step
        if self.time+1e-9<self.next_capture:return False
        self.next_capture+=1/30
        self.depths={};self.recorder.capture(force=True)
        return True

    def _commit_frame(self):
        manager=self.env.robot_manager;robots={}
        for i,(side,key,robot) in enumerate(zip(('left','right'),manager.robot_key,manager.robot_list)):
            names=list(key.joint_names);q=arr(key.data.joint_pos[0]);arm_idx=[names.index('joint'+str(j)) for j in range(1,7)];finger_idx=[names.index('joint7'),names.index('joint8')]
            pose=arr(manager.get_link_pose(robot,'link6',env_idx_list=[0],is_relative=False)[0]).reshape(7)
            rotation=Rotation.from_quat(np.roll(pose[3:],-1)).as_matrix();pose[:3]+=rotation@TCP
            # Record the targets actually passed to the native articulation,
            # including gripper mimic and MetaControl's bounded finger ramp.
            targets=arr(key.data.joint_pos_target[0]).copy()
            robots[side]={'joint':q[arm_idx],'fingers':q[finger_idx],'ee_pose':pose,'target':np.r_[targets[arm_idx],targets[finger_idx]]}
        from pxr import Usd,UsdGeom
        stage=self.env.scene_manager.stage;matrices={}
        for name in CAMERAS:
            prim=stage.GetPrimAtPath(self.camera_paths[name])
            if not prim.IsA(UsdGeom.Camera):raise RuntimeError('Missing actual camera path '+name)
            matrices[name]=np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
        # Fabric transports live poses to Hydra without necessarily updating USD.
        # Correct each wrist camera's USD transform by its measured link6 pose.
        for i,name in enumerate(('cam_left_wrist','cam_right_wrist')):
            link=stage.GetPrimAtPath(self.arm_roots[i]+'/link6')
            old=np.asarray(UsdGeom.Xformable(link).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
            pose=arr(manager.get_link_pose(manager.robot_list[i],'link6',env_idx_list=[0],is_relative=False)[0])
            actual=np.eye(4);actual[:3,3]=pose[:3];actual[:3,:3]=Rotation.from_quat(np.roll(pose[3:],-1)).as_matrix()
            matrices[name]=actual@np.linalg.inv(old)@matrices[name]
        self.writer.append(self.time,robots,self.depths,matrices)
        self.timeline.write(json.dumps({'frame_idx':self.frames,'step':self.step,'timestamp':self.time})+'\n')
        self.timeline.flush();self.frames+=1

    def close(self):
        if self.closed:return
        self.closed=True
        try:self.recorder.close()
        finally:self.timeline.close()
        self.summary=self.writer.close(self.frames,self.recorder.camera_videos)
        self.summary.update(camera_videos=self.recorder.camera_videos,frames=self.frames)
        (self.out/'capture_summary.json').write_text(json.dumps(self.summary,indent=2)+'\n')
