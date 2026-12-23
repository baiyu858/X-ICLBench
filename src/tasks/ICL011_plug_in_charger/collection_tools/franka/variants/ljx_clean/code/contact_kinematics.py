"""Local, bounded Panda IK for short contact strokes; global paths remain cuRobo's."""
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from planner_boundary import LOWER, UPPER

class ContactKinematics:
    def __init__(self, urdf):
        joints={j.find('child').get('link'):j for j in ET.parse(urdf).getroot().findall('joint')}
        self.joints=list(joints.values())
        chain=[];link='panda_hand'
        while link!='panda_link0':
            j=joints[link];origin=j.find('origin');axis=j.find('axis')
            xyz=np.fromstring(origin.get('xyz','0 0 0'),sep=' ') if origin is not None else np.zeros(3)
            rpy=np.fromstring(origin.get('rpy','0 0 0'),sep=' ') if origin is not None else np.zeros(3)
            tf=np.eye(4);tf[:3,:3]=Rotation.from_euler('xyz',rpy).as_matrix();tf[:3,3]=xyz
            chain.append((j.get('name'),j.get('type'),tf,np.fromstring(axis.get('xyz','1 0 0'),sep=' ') if axis is not None else np.array([1.,0,0])))
            link=j.find('parent').get('link')
        self.chain=chain[::-1]
    def fk(self,q,base):
        tf=np.eye(4);tf[:3,3]=base[:3];tf[:3,:3]=Rotation.from_quat(np.asarray(base[3:])[[1,2,3,0]]).as_matrix()
        for name,kind,origin,axis in self.chain:
            tf=tf@origin
            if kind=='revolute':
                motion=np.eye(4);motion[:3,:3]=Rotation.from_rotvec(axis*q[int(name.removeprefix('panda_joint'))-1]).as_matrix();tf=tf@motion
        return tf[:3,3],tf[:3,:3]
    def link_transforms(self,q,base,finger=.04):
        tf=np.eye(4);tf[:3,3]=base[:3];tf[:3,:3]=Rotation.from_quat(np.asarray(base[3:])[[1,2,3,0]]).as_matrix()
        frames={'panda_link0':tf};remaining=list(self.joints)
        while remaining:
            progress=False
            for joint in list(remaining):
                parent=joint.find('parent').get('link')
                if parent not in frames:continue
                origin=joint.find('origin');offset=np.eye(4)
                if origin is not None:
                    offset[:3,3]=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
                    offset[:3,:3]=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).as_matrix()
                motion=np.eye(4);axis=joint.find('axis');axis=np.fromstring(axis.get('xyz','1 0 0'),sep=' ') if axis is not None else np.array([1.,0,0])
                if joint.get('type')=='revolute':motion[:3,:3]=Rotation.from_rotvec(axis*q[int(joint.get('name').removeprefix('panda_joint'))-1]).as_matrix()
                elif joint.get('type')=='prismatic':
                    values=np.asarray(finger).reshape(-1);index=0 if joint.get('name').endswith('1') else 1
                    motion[:3,3]=axis*float(values[min(index,len(values)-1)])
                frames[joint.find('child').get('link')]=frames[parent]@offset@motion;remaining.remove(joint);progress=True
            if not progress:break
        return frames
    def solve(self,seed,position,rotation,base):
        seed=np.clip(np.asarray(seed,dtype=float),LOWER+1e-6,UPPER-1e-6)
        def residual(q):
            p,r=self.fk(q,base)
            return np.r_[p-position,.2*Rotation.from_matrix(rotation.T@r).as_rotvec(),1e-7*(q-seed)]
        result=least_squares(residual,seed,bounds=(np.maximum(LOWER+1e-6,seed-.45),np.minimum(UPPER-1e-6,seed+.45)),max_nfev=200,ftol=1e-10,xtol=1e-10,gtol=1e-10)
        p,r=self.fk(result.x,base);pe=float(np.linalg.norm(p-position));re=float(Rotation.from_matrix(rotation.T@r).magnitude())
        if pe>.0025 or re>.025:raise RuntimeError(f'No continuous local contact IK: position={pe}, rotation={re}')
        return result.x

def _prepare_push(c,side,goals,rotation,seed,global_approach=False):
    import yaml
    if not hasattr(c,'contact_kinematics'):
        cfg=yaml.safe_load((c.RUNTIME/'franka_curobo.yml').read_text())
        c.contact_kinematics=ContactKinematics(cfg['robot_cfg']['kinematics']['urdf_path'])
    fk=c.contact_kinematics;base=np.asarray(c.robots[side].entity_origin_pose,dtype=float)
    measured=np.asarray(c.rm.get_joint(c.robots[side])[0]);p,r=fk.fk(measured,base);hp,hr=c.hand(side)
    if np.linalg.norm(p-hp)>.002 or Rotation.from_matrix(r@hr.T).magnitude()>.01:
        raise RuntimeError('Contact URDF FK does not match measured Panda hand')
    planner=c.rm.planner[c.robots[side].robot_name];prepared=[]
    for i,goal in enumerate(goals):
        q=fk.solve(seed,goal,rotation,base) if not (i==0 and global_approach) else None
        # A collision-checked joint plan must stay near the local branch too.
        path=planner.plan_joint(measured if i==0 else seed,q) if q is not None else {'status':'Fail'}
        if i==0 and global_approach and path['status']!='Success':
            # The initial approach is free-space motion. A locally redundant
            # IK solution may match the hand pose but violate self collision.
            # Let collision-aware pose planning select that approach branch;
            # all subsequent contact points still use bounded local IK.
            quat=Rotation.from_matrix(rotation).as_quat()
            path=planner.plan_path(measured,np.r_[goal,quat[3],quat[:3]].tolist(),c.robots[side].entity_origin_pose)
            if path['status']=='Success':
                q=np.asarray(path['position'])[-1]
                fp,fr=fk.fk(q,base)
                if np.linalg.norm(fp-goal)>.002 or Rotation.from_matrix(fr@rotation.T).magnitude()>.01:
                    raise RuntimeError('Pose approach failed contact FK validation')
        if path['status']!='Success':
            raise RuntimeError('Local contact joint path rejected by planner: '+str({'waypoint':i,'goal':np.asarray(goal).tolist(),'seed':np.asarray(measured if i==0 else seed).tolist(),'target':None if q is None else q.tolist(),'diagnostics':path.get('diagnostics',getattr(planner,'last_joint_plan_diagnostics',None))}))
        if i and np.max(np.abs(np.asarray(path['position'])-seed))>.55:
            raise RuntimeError('Contact planner left the local joint branch')
        prepared.append((path,goal));seed=q
    return prepared


def prepare_push(c,side,goals,rotation,seed):
    """Choose a branch only after validating the entire contact stroke.

    Pose IK can select different redundant Panda configurations. A valid
    approach alone is insufficient: bounded local continuation may encounter
    a joint limit/collision farther along the push. No physical step occurs
    until every waypoint passes the existing collision-aware planner.
    """
    failures=[]
    for attempt in range(7):
        try:
            prepared=_prepare_push(c,side,goals,rotation,seed,global_approach=attempt>0)
            c.report.setdefault('closure_preflight',[]).append({
                'candidates':attempt+1,'waypoints':len(prepared),
                'rejected_candidates':failures})
            return prepared
        except RuntimeError as exc:
            failures.append(str(exc))
    raise RuntimeError('No fully validated closing branch after 7 candidates: '+str(failures))
