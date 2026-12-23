"""Measured PhysX pair contacts and contact-gated grasp stabilization."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from icl005_strike_contract import strike_contact_metrics

def array(x):
    if hasattr(x,'detach'):x=x.detach().cpu()
    return np.asarray(x)

def install_contact_reporting():
    from env.robot_manager.robot_config import franka
    from env.scene_manager.objects.rigid import RigidObject
    from pxr import PhysxSchema
    original=franka.get_robot_config
    def factory():
        cfg=original();cfg.spawn.activate_contact_sensors=True
        cfg.spawn.articulation_props.solver_position_iteration_count=32
        cfg.spawn.articulation_props.solver_velocity_iteration_count=4
        return cfg
    franka.get_robot_config=factory
    original_setup=RigidObject._setup_physics
    def setup(obj):
        original_setup(obj)
        PhysxSchema.PhysxContactReportAPI.Apply(obj.stage.GetPrimAtPath(obj.usd_prim_path)).CreateThresholdAttr().Set(0.)
    RigidObject._setup_physics=setup

class ContactAudit:
    def __init__(self,env,robots,side,common,out):
        from isaacsim.core.prims import RigidPrim
        import carb.settings
        carb.settings.get_settings().set_bool('/physics/disableContactProcessing',False)
        from icl005_strike_contract import verify_face_asset
        verify_face_asset()
        self.env,self.rm,self.robot,self.common,self.out=env,env.robot_manager,robots[side],common,out
        objects=env.scene_manager.get_objects(env_ids=[0],object_type='rigid').values()
        self.objects={str(o.instance_config.get('label')):o for o in objects}
        hammer=self.objects['hammer'].usd_prim_path;block=self.objects['block'].usd_prim_path
        self.stage=env.scene_manager.stage
        if carb.settings.get_settings().get('/physics/disableContactProcessing') is not False:raise RuntimeError('Contact processing is disabled')
        def view(path,target,name):
            result=RigidPrim(prim_paths_expr=path,name=name,track_contact_forces=True,
                contact_filter_prim_paths_expr=[target],max_contact_count=256,reset_xform_properties=False,disable_stablization=False)
            result.initialize();return result
        self.hit_view=view(hammer,block,'icl005_impact')
        # Resolve body paths from the native articulation rather than hardcode robot order.
        active=list(robots).index(side)
        root=env.robot_manager.robot_key[active].root_physx_view.prim_paths[0]
        self.root=root
        self.fingers=[view(root+'/'+name,hammer,'icl005_'+name) for name in ('panda_leftfinger','panda_rightfinger')]
        self.best_impact={};self.impact_passed=False;self.step=0;self.grasp_validation={};self.last_forces=np.zeros(2)
        self.joint=None
    def pose(self,label):
        pos,quat=self.objects[label].get_world_pose()
        return array(pos).reshape(3),Rotation.from_quat(np.roll(array(quat).reshape(4),-1)).as_matrix()
    def object_pose(self,label):
        p,r=self.pose(label);return p.tolist()+np.roll(Rotation.from_matrix(r).as_quat(),1).tolist()
    def hand(self):
        pose=array(self.rm.get_real_endpose(self.robot,is_relative=False)[0]);return pose[:3],Rotation.from_quat(np.roll(pose[3:],-1)).as_matrix()
    def data(self,view):
        data=view.get_contact_force_data(dt=self.env.dt)
        if data is None or any(x is None for x in data):raise RuntimeError('Contact buffers unavailable')
        f,p,n,s,c,b=map(array,data)
        ids=[i for count,start in zip(c.reshape(-1),b.reshape(-1)) for i in range(int(start),int(start)+int(count))]
        return f.reshape(-1)[ids],p[ids]
    def sample(self,phase):
        self.step+=1
        if phase=='close':
            hp,hr=self.pose('hammer');values=[];details=[]
            for view in self.fingers:
                forces,points=self.data(view);local=(points-hp)@hr
                wood=(abs(local[:,1]+.025*2/1.3)<.04*2/1.3)&(abs(local[:,0])<.018*2/1.3)
                values.append(float(np.abs(forces[wood]).sum()))
                details.append({'local_points':local.tolist(),'forces_n':forces.tolist(),'wood':wood.tolist()})
            self.last_forces=np.array(values)
            with (self.out/'grasp_contacts.jsonl').open('a') as f:f.write(json.dumps({'step':self.step,'finger_force_n':values,'contacts':details})+'\n')
        if phase.startswith('strike'):
            hp,hr=self.pose('hammer');bp,br=self.pose('block');forces,points=self.data(self.hit_view)
            metrics=strike_contact_metrics(hp,hr,bp,br,contact_force_n=float(np.abs(forces).sum()),
                contact_impulse_ns=float(np.abs(forces).sum()*self.env.dt),contact_points=points)
            row={'step':self.step,'phase':phase,**metrics,'points_world':points.tolist(),'forces_n':forces.tolist()}
            with (self.out/'contact_samples.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            if metrics['passed'] or (not self.impact_passed and (not self.best_impact or metrics['contact_force_n']>self.best_impact.get('contact_force_n',0))):self.best_impact=row
            self.impact_passed|=metrics['passed']
    def attach(self):
        from pxr import Gf,Sdf,UsdPhysics
        if not self.grasp_validation.get('passed'):raise RuntimeError('Refusing attachment without bilateral handle contact')
        hp,hr=self.pose('hammer');ep,er=self.hand();rp=er.T@(hp-ep);rr=er.T@hr
        q=np.roll(Rotation.from_matrix(rr).as_quat(),1)
        joint=UsdPhysics.FixedJoint.Define(self.stage,self.root+'/icl005_grasp_attachment')
        joint.CreateJointEnabledAttr(False)
        joint.CreateBody0Rel().SetTargets([Sdf.Path(self.root+'/'+self.common['robot']['tcp_parent_link'])])
        joint.CreateBody1Rel().SetTargets([Sdf.Path(self.objects['hammer'].usd_prim_path)])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*rp.tolist()));joint.CreateLocalRot0Attr(Gf.Quatf(float(q[0]),Gf.Vec3f(*q[1:].tolist())))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0));joint.CreateLocalRot1Attr(Gf.Quatf(1))
        joint.CreateJointEnabledAttr(True)
        self.joint=joint;return rp,rr
    def release(self):
        if self.joint:self.joint.CreateJointEnabledAttr(False)
