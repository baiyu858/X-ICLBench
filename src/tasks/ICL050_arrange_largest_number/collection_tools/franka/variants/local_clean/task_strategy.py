"""Physical Franka experts. No attachment or post-reset object pose commands."""
import os
from pathlib import Path
import json,os
import numpy as np
from scipy.spatial.transform import Rotation

def array(v):
    if hasattr(v,'detach'):v=v.detach().cpu().numpy()
    return np.asarray(v)

def down(y):
    y=np.asarray(y,dtype=float);y[2]=0;y/=np.linalg.norm(y)
    z=np.array([0.,0.,-1.]);return np.column_stack([np.cross(y,z),y,z])

def hold(c,n,phase):
    for _ in range(n):c.tick(phase)

def nearest(c,p):return min(c.arm_sides,key=lambda s:np.linalg.norm(np.asarray(c.r['arms'][s]['base_pos'][:2])-p[:2]))

def grasp(c,label,point,jaw,depth=0.,fallback_offsets=()):
    point=np.asarray(point).copy();point[2]+=depth
    sides=sorted(c.arm_sides,key=lambda s:np.linalg.norm(np.asarray(c.r['arms'][s]['base_pos'][:2])-point[:2]));choice=None
    jaws=[np.asarray(jaw),-np.asarray(jaw)]
    numeric=c.plan['task'].startswith('ICL050')
    rejects=[]
    if numeric:
        jaws += [np.cross([0,0,1],jaw),-np.cross([0,0,1],jaw)]
        base=list(jaws)
        jaws += [Rotation.from_euler('z',delta,degrees=True).apply(axis)
                 for delta in (20,-20,40,-40) for axis in base]
    if fallback_offsets:
        # Prior trials exhausted both arms at the nominal contact point.
        # Keep the original scene and vary only the gripper contact pose.
        candidates=((side,axis,point+offset,height)
                    for offset,height in fallback_offsets
                    for axis in jaws for side in sides)
    elif numeric:
        candidates=((side,axis,point,.09) for axis in jaws for side in sides)
    else:
        candidates=((side,axis,point,.09) for side in sides for axis in jaws)
    route=None
    for side,candidate,target,height in candidates:
        planner=c.rm.planner[c.robots[side].robot_name];current=c.rm.get_joint(c.robots[side])[0]
        rotation=down(candidate);q=Rotation.from_matrix(rotation).as_quat();last=current;paths=[];excursions=[]
        detail=({'tcp_offset_world_m':(target-point).tolist(),'approach_height_m':height,
                 'jaw_world':candidate.tolist()} if fallback_offsets else {})
        for step,xyz in enumerate([target+[0,0,height],target,target+[0,0,.065]]):
            hp=xyz-rotation@np.array([0,0,c.r['tcp_offset_m']]);path=planner.plan_path(last,hp.tolist()+[q[3],*q[:3]],c.robots[side].entity_origin_pose)
            if path['status']!='Success':
                rejects.append({'arm':side,'step':step,'reason':'planning_failed',**detail})
                break
            positions=np.asarray(path['position'])
            if numeric and step:
                # Reject elbow/IK branch switches on short vertical segments.
                excursion=float(np.max(np.abs(positions-last)))
                if excursion>1.2:
                    rejects.append({'arm':side,'step':step,'reason':'joint_excursion','rad':excursion,**detail})
                    break
                excursions.append(excursion)
            paths.append(path);last=positions[-1]
        if len(paths)==3:
            choice=(side,rotation,paths);route=detail;point=target;approach_height=height;break
    if numeric:
        c.report.setdefault('grasp_route_selection',[]).append(
            {'label':label,'rejected':rejects,'selected_arm':choice[0] if choice else None,
             'vertical_joint_excursion_rad':excursions if choice else [],
             **({'selected_contact':route} if fallback_offsets else {})})
        c.save()
    if choice is None:raise RuntimeError('No complete physical grasp/lift branch for '+label)
    s,rot,paths=choice
    if c.plan['task'].startswith('ICL050'):
        from icl061_motion import plan_joint_with_graph
        for other in c.arm_sides:
            if other!=s and np.max(np.abs(c.rm.get_joint(c.robots[other])[0]-c.home[other]))>.03:
                c.run_path(other,plan_joint_with_graph(c.rm.planner[c.robots[other].robot_name],c.rm.get_joint(c.robots[other])[0],c.home[other]),'clear_idle_arm_before_'+label)
    c.grips[s]=c.r['gripper_open_m']
    c.move(s,point+[0,0,approach_height],rot,'approach_'+label,tcp=True,preplanned=paths[0])
    c.move(s,point,rot,'grasp_'+label,tcp=True,preplanned=paths[1])
    c.grips[s]=.001;hold(c,15,'close_'+label)
    before,br=c.pose(label);hp,hr=c.hand(s);rel=hr.T@(before-hp);rr=hr.T@br
    c.move(s,hp+[0,0,.065],hr,'lift_'+label,preplanned=paths[2])
    after,_=c.pose(label)
    if after[2]-before[2]<.035:raise RuntimeError('Physical lift failed '+label)
    hp,hr=c.hand(s);after,ar=c.pose(label);rel=hr.T@(after-hp);rr=hr.T@ar
    c.report.setdefault('grasp_trials',[]).append({'label':label,'rise_m':float(after[2]-before[2])})
    return s,rel,rr

def place(c,s,label,destination,rotation,rel,rr):
    handrot=rotation@rr.T;destination=np.asarray(destination)
    c.move(s,destination+[0,0,.09]-handrot@rel,handrot,'carry_'+label)
    c.move(s,destination-handrot@rel,handrot,'place_'+label)
    c.grips[s]=c.r['gripper_open_m'];hold(c,9,'release_'+label)
    hp,hr=c.hand(s);c.move(s,hp+[0,0,.07],hr,'retreat_'+label)

def play(c):
    from isaacsim.core.prims import RigidPrim
    from pxr import PhysxSchema
    label='mallet';obj=c.rigid[label]
    PhysxSchema.PhysxContactReportAPI.Apply(c.env.scene_manager.stage.GetPrimAtPath(obj.usd_prim_path)).CreateThresholdAttr().Set(0.)
    sensor=RigidPrim(prim_paths_expr=obj.usd_prim_path,name='franka_mallet_contacts',track_contact_forces=True,contact_filter_prim_paths_expr=[c.geometry['xylophone'].prim_path],max_contact_count=256,reset_xform_properties=False,disable_stablization=False);sensor.initialize()
    metadata=json.loads(Path(c.row['assets']['xylophone']).with_name('metadata.json').read_text())
    item=c.row['layout']['Geometry']['xylophone'][0];xp,xr=c.pose('xylophone');scale=np.asarray(item['scale'])
    keys=[];camera=c.common['cameras']['head'];camr=Rotation.from_quat(np.roll(camera['quat_wxyz'],-1)).as_matrix()
    for i in range(8):
        local=np.array(metadata['passive']['functional']['hit_'+str(i)]['frame'][0][:3]);p=xp+xr@(local*scale)
        v=camr.T@(p-np.array(camera['pos']));keys.append({'key':i,'position':p,'screen':v[0]/-v[2]})
    keys.sort(key=lambda k:k['screen']);order=[k['key'] for k in keys];events=[];state={'phase':'','last_z':None,'armed':True}
    def contacts():
        p,rot=c.pose(label);z=float(p[2]);old=state['last_z'];state['last_z']=z
        if old is None or not state['phase'].startswith('strike_'):return
        data=sensor.get_contact_force_data(dt=c.env.dt)
        if data is None:return
        force,points,normals,separations,counts,starts=map(array,data)
        for n,start in zip(counts.reshape(-1),starts.reshape(-1)):
            for j in range(int(start),int(start+n)):
                pt=points[j];ds=[np.linalg.norm(pt[:2]-k['position'][:2]) for k in keys];idx=int(np.argmin(ds))
                if ds[idx]>.016 or np.linalg.norm(rot.T@(pt-p))>.018*float(c.rigid[label].scale[0]):continue
                if state['armed'] and (z-old)/c.env.dt<-.005 and float(separations.reshape(-1)[j])<=.0005:
                    k=keys[idx]['key'];expected=order[len(events)] if len(events)<8 else None
                    if k!=expected:raise RuntimeError('Out-of-order physical key strike '+str(k))
                    events.append({'key':k,'force_n':abs(float(force.reshape(-1)[j])),'contact_point_m':pt.tolist()});state['armed']=False
    c.callbacks.append(contacts)
    hold(c,6,'initial');p,rot=c.pose(label);initial=p.copy();initialrot=rot.copy();sc=float(obj.scale[0]);point=p+rot@np.array([0,.055*sc,0])
    jaw=np.cross([0,0,-1],rot[:,1]);s,rel,rr=grasp(c,label,point,jaw)
    hrot=c.hand(s)[1]
    c.report['strike_events']=events;c.report['key_order']=order
    for k in keys:
        # Measured sphere center, physical downward impact, then distinct lift.
        target=k['position'].copy();target[2]=xp[2]+.013*sc-.0005
        state['phase']='approach';state['armed']=True
        c.move(s,target+[0,0,.035]-hrot@rel,hrot,'approach_key_'+str(k['key']))
        n=len(events);state['phase']='strike_'+str(k['key'])
        c.move(s,target-hrot@rel,hrot,state['phase'])
        hold(c,2,state['phase']);state['phase']='lift'
        c.move(s,target+[0,0,.035]-hrot@rel,hrot,'lift_after_'+str(k['key']))
        if len(events)!=n+1:raise RuntimeError('No validated physical mallet strike '+str(k['key']))
        c.save()
    state['phase']='release';place(c,s,label,initial+[0,0,.001],initialrot,rel,rr);hold(c,9,'settle_mallet')
    return {'passed':[e['key'] for e in events]==order,'ordered_contacts':events,'physical_grasp':True,'tabletop_released':float(c.pose(label)[0][2])<.81}

def numbers(c):
    hold(c,6,'initial');ordered=sorted(c.rigid,key=lambda n:int(c.rigid[n].instance_config['category_idx'])%10,reverse=True);checks=[]
    profile=int(os.environ.get('FRANKA_GRASP_PROFILE', c.row.get('grasp_profile', 0)))
    # Each exact NAS source below has two archived trials showing which
    # individual grasp directions both lift and seat the affected digits.
    root='/nas/ouziyi/datasets/sim/ICL050_arrange_largest_number/hard/'
    override={
        root+'episode023':{'digit_1':1,'digit_2':0},
        root+'episode025':{'digit_2':0,'digit_0':1},
        root+'episode060':{'digit_1':1,'digit_2':0} if profile==2 else {},
    }.get(c.row['source_episode'],{})
    if override:
        c.report['grasp_profile_overrides']=override
    for i,label in enumerate(ordered):
        obj=c.rigid[label];p,rot=c.pose(label);value=int(obj.instance_config['category_idx'])%10
        off=np.array([0,-.016,0]) if value==2 else np.zeros(3)
        angle=np.deg2rad(90 if override.get(label,profile)%2==0 else 0)
        jaw=rot@np.array([np.cos(angle),np.sin(angle),0])
        offsets=()
        if profile==2 and c.row['source_episode']==root+'episode050' and label=='digit_3':
            offsets=[(rot@np.array(delta),height) for delta,height in (
                ((0,0,0),.07),((.005,0,0),.09),((-.005,0,0),.09),
                ((0,.005,0),.09),((0,-.005,0),.09))]
        s,rel,rr=grasp(c,label,p+rot@off+[0,0,.002],jaw,fallback_offsets=offsets)
        mat='mat_'+str(i);mp,_=c.pose(mat)
        meta=json.loads(Path(c.row['assets'][label]).with_name('metadata.json').read_text());vertices=np.array(meta['geometry']['aligned_bbox']['vertices'])*np.array(obj.scale)
        dest=np.array([mp[0],mp[1],mp[2]+.0025-float(vertices[:,2].min())+.001])
        place(c,s,label,dest,np.eye(3),rel,rr);hold(c,6,'settle_'+label)
        final,fr=c.pose(label);checks.append({'label':label,'digit':value,'xy_error_m':float(np.linalg.norm(final[:2]-mp[:2])),'axis_x_cos':float(fr[0,0]),'axis_y_cos':float(fr[1,1])})
        c.save()
    return {'passed':all(v['xy_error_m']<.018 and v['axis_x_cos']>.85 and v['axis_y_cos']>.85 for v in checks),'digits':checks,'largest_number':''.join(str(x['digit']) for x in checks)}

def align(c):
    hold(c,6,'initial');tool='target';p,rot=c.pose(tool);tangent=rot[:,0].copy();tangent[2]=0;tangent/=np.linalg.norm(tangent);normal=np.cross([0,0,1],tangent)
    cubes=[n for n in c.rigid if n!=tool and not n.startswith('distractor')];initial={n:c.pose(n)[0].copy() for n in cubes}
    # Open fingers push the original ruler; blocks move only by ruler contact.
    s=nearest(c,p);handrot=down(tangent);start=p-tangent*.020-normal*.033;start[2]=.765+.018
    c.grips[s]=c.r['gripper_open_m'];c.move(s,start+[0,0,.08],handrot,'approach_ruler',tcp=True);c.move(s,start,handrot,'engage_ruler',tcp=True)
    src=c.row['source_result'];distance=float(src.get('tool_push_distance_m',.12))+.012
    for i in range(1,13):c.move(s,start+normal*(distance*i/12),handrot,'push_ruler_'+str(i),tcp=True)
    hp,hr=c.hand(s);c.move(s,hp+[0,0,.08],hr,'retreat_ruler');hold(c,12,'settle_blocks')
    positions=np.array([c.pose(n)[0] for n in cubes]);_,_,vh=np.linalg.svd(positions[:,:2]-positions[:,:2].mean(0));line=vh[0];n=np.array([-line[1],line[0]]);err=float(np.abs((positions[:,:2]-positions[:,:2].mean(0))@n).max())
    moved=[float(np.linalg.norm(c.pose(k)[0][:2]-initial[k][:2])) for k in cubes];progress=float((c.pose(tool)[0]-p)@normal)
    return {'passed':err<.008 and min(moved)>.025 and progress>.08,'max_line_error_m':err,'cube_displacement_m':moved,'ruler_progress_m':progress}

def pen(c):
    hold(c,6,'initial');labels=[n for n in c.rigid if n.startswith('target')];checks=[]
    for label in labels:
        p,rot=c.pose(label);axis=rot[:,2];jaw=np.cross([0,0,-1],axis)
        if np.linalg.norm(jaw)<.01:jaw=rot[:,0]
        s,rel,rr=grasp(c,label,p,jaw,depth=.001)
        holder='pen_holder';cp,cr=c.pose(holder)
        geom=c.row['scene_metadata']['geometry'];penmeta=geom['pens'][label];cup=geom.get('holder',{})
        # Native recorded functional metadata defines the cavity and pen tip.
        low=np.array(penmeta['low_m']);high=np.array(penmeta['high_m']);tip=np.array(penmeta['tip_local_m'])
        lowcup,highcup=c.bounds(c.geometry.get(holder,c.rigid.get(holder)))
        desiredrot=np.eye(3);dest=cp.copy();dest[2]=highcup[2]-tip[2]+.025
        hrot=desiredrot@rr.T
        c.move(s,dest-hrot@rel,hrot,'upright_pen')
        dest[2]=lowcup[2]+.018-tip[2]
        c.move(s,dest-hrot@rel,hrot,'insert_pen');c.grips[s]=c.r['gripper_open_m'];hold(c,12,'release_pen')
        hp,hr=c.hand(s);c.move(s,hp+[0,0,.10],hr,'retreat_pen');hold(c,15,'settle_pen')
        pp,pr=c.pose(label);worldtip=pp+pr@tip;inside=bool(np.linalg.norm(worldtip[:2]-cp[:2])<.025 and lowcup[2]-.005<worldtip[2]<highcup[2]-.01)
        checks.append({'label':label,'tip_world':worldtip.tolist(),'inside':inside,'axis_vertical_cos':float(abs(pr[2,2]))})
    return {'passed':all(x['inside'] and x['axis_vertical_cos']>.85 for x in checks),'pens':checks}

def run_task(c):
    return {'057':play,'050':numbers,'049':align,'035':pen}[c.plan['task'][3:6]](c)
