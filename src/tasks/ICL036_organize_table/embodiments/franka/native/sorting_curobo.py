"""RoboDojo CuRobo adapter, native table/self collision and sampled q/dq.
Other arm, loose objects and carried meshes are not collision obstacles yet.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

class SortingPlanner:
    def __init__(self,common,table,assets,out,dt,options=None,obstacles=()):
        adapter=Path(__file__).resolve().parents[1]/'native_tasks/icl010'
        sys.path.insert(0,str(adapter))
        from icl010_motion import DualFrankaPlanner
        robot=dict(common['robot']);robot['rest_joints']=robot['initial_joint_pos']
        geometry={'size':[table['width_m'],table['depth_m'],table['thickness_m']], 'center':table['center_m']}
        self.robot=robot;self.dt=dt
        self.native=DualFrankaPlanner(robot,Path(assets),out,table['surface_z_m'],table_geometry=geometry,planner_options=options,physics_dt_s=dt,obstacles=obstacles)

    def plan(self,side,current,tcp,quat,fps,time_scale=2.):
        base=self.robot['arms'][side]
        br=Rotation.from_quat(np.roll(base['base_quat_wxyz'],-1))
        wr=Rotation.from_quat(np.roll(quat,-1))
        hand=np.asarray(tcp)-wr.apply([0,0,self.robot['tcp_offset_m']])
        goal=np.r_[br.inv().apply(hand-np.asarray(base['base_pos'])),np.roll((br.inv()*wr).as_quat(),1)]
        result=self.native.planners[side].plan_path(current,goal.tolist(),[0,0,0,1,0,0,0])
        return self.sample(result,fps,time_scale)

    def plan_home(self,side,current,goal,fps,time_scale=1.):
        result=self.native.planners[side].plan_joint(current,goal)
        return self.sample(result,fps,time_scale)

    def sample(self,result,fps,time_scale):
        if time_scale<1:raise ValueError('Time scale must be at least one')
        if result['status']!='Success':raise RuntimeError('CuRobo planning failed: '+str(result.get('diagnostics')))
        q=np.asarray(result['position'],dtype=float);v=np.asarray(result['velocity'],dtype=float)
        if q.ndim!=2 or q.shape[1]!=7 or v.shape!=q.shape or not np.isfinite(q).all() or not np.isfinite(v).all():raise ValueError('Invalid native 7-axis plan')
        duration=max(1/fps,(len(q)-1)*self.dt*time_scale)
        count=max(1,int(np.ceil(duration*fps)))
        grid=np.linspace(0,len(q)-1,count+1)
        positions=np.column_stack([np.interp(grid,np.arange(len(q)),q[:,j]) for j in range(7)])
        # Account for interval quantization as well as requested slow-down.
        scale=(count/fps)/max(self.dt,(len(q)-1)*self.dt)
        velocities=np.column_stack([np.interp(grid,np.arange(len(v)),v[:,j])/scale for j in range(7)])
        velocities[-1]=0
        return positions,velocities
