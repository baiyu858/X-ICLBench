"""ICL002 adapter for the shared Franka v2 Parquet column contract."""
import pyarrow as pa
import pyarrow.parquet as pq

from native_tasks.icl010_shoebox_aligned_release_v19.icl010_parquet import SynchronizedParquet as Base
from ICL001_pick_place_block.icl001_storage_schema import standard_table


class SynchronizedParquet(Base):
    def __init__(self, output, camera_resolutions, joint_names, *, fps, tcp_offset_m, physics_dt_s, chunk_frames=8):
        super().__init__(output,camera_resolutions,joint_names,fps=fps,tcp_offset_m=tcp_offset_m,chunk_frames=chunk_frames)
        if abs(float(physics_dt_s)-.004)>1e-12 or int(fps)!=30:
            raise ValueError('ICL002 requires 250 Hz control and 30 Hz cameras')
        self.rows['ee_delta_pose6']=[]
        self.metadata['tcp_offset_m']=[0.,0.,float(tcp_offset_m)]
        self.metadata.update(dataset_schema_version='franka_shared_synchronized_v2',robot='franka',
                             arm_dof_per_side=7,finger_dof_per_side=2,action_dof_per_side=9,
                             ee_point='panda_hand world pose + rotation @ [0,0,tcp_offset_m]',
                             state_scalar_dtype='float32',
                             timeline_origin='recording step 0 after warmup',
                             physics_dt_s=float(physics_dt_s),control_hz=250,
                             sampling='nearest physical step to frame_idx/30 at 250 Hz; frame intervals alternate 8 and 9 steps')

    def append(self,timestamp,robots,depths,camera_matrices):
        import numpy as np
        from scipy.spatial.transform import Rotation
        row=dict(frame_idx=self.frames,timestamp=float(timestamp))
        for side in ('left','right'):
            current=np.asarray(robots[side]['ee_pose'],dtype=float)
            if side in self.previous:
                previous=self.previous[side]
                rotation=(Rotation.from_quat(np.roll(current[3:],-1))*Rotation.from_quat(np.roll(previous[3:],-1)).inv()).as_rotvec()
                delta=np.r_[current[:3]-previous[:3],rotation]
            else:delta=np.zeros(6)
            for j,value in enumerate(delta):row[f'{side}_arm_joint_state_ee_delta_cartesian_{j}']=np.float32(value)
        super().append(timestamp,robots,depths,camera_matrices)
        self.rows['ee_delta_pose6'].append(row)

    def flush(self):
        for name,rows in self.rows.items():
            if not rows:continue
            table=standard_table(pa.Table.from_pylist(rows),name)
            if name not in self.writers:
                self.writers[name]=pq.ParquetWriter(self.output/f'{name}.parquet',table.schema,compression='zstd')
            self.writers[name].write_table(table)
            rows.clear()
