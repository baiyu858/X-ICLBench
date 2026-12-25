"""Physical Franka experts. No attachment or post-reset object pose commands."""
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

def grasp(c,label,point,jaw,depth=0.):
    point=np.asarray(point).copy();point[2]+=depth
    sides=sorted(c.arm_sides,key=lambda s:np.linalg.norm(np.asarray(c.r['arms'][s]['base_pos'][:2])-point[:2]));choice=None
    jaws=[np.asarray(jaw),-np.asarray(jaw)]
    if c.plan['task'].startswith('ICL050'):jaws += [np.cross([0,0,1],jaw),-np.cross([0,0,1],jaw)]
    for side in sides:
        planner=c.rm.planner[c.robots[side].robot_name];current=c.rm.get_joint(c.robots[side])[0]
        for candidate in jaws:
            rotation=down(candidate);q=Rotation.from_matrix(rotation).as_quat();last=current;paths=[]
            for xyz in [point+[0,0,.09],point,point+[0,0,.065]]:
                hp=xyz-rotation@np.array([0,0,c.r['tcp_offset_m']]);path=planner.plan_path(last,hp.tolist()+[q[3],*q[:3]],c.robots[side].entity_origin_pose)
                if path['status']!='Success':break
                paths.append(path);last=np.asarray(path['position'])[-1]
            if len(paths)==3:choice=(side,rotation,paths);break
        if choice:break
    if choice is None:raise RuntimeError('No complete physical grasp/lift branch for '+label)
    s,rot,paths=choice
    if c.plan['task'].startswith('ICL050'):
        from icl061_motion import plan_joint_with_graph
        for other in c.arm_sides:
            if other!=s and np.max(np.abs(c.rm.get_joint(c.robots[other])[0]-c.home[other]))>.03:
                c.run_path(other,plan_joint_with_graph(c.rm.planner[c.robots[other].robot_name],c.rm.get_joint(c.robots[other])[0],c.home[other]),'clear_idle_arm_before_'+label)
    c.grips[s]=c.r['gripper_open_m']
    c.move(s,point+[0,0,.09],rot,'approach_'+label,tcp=True,preplanned=paths[0])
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

def replay_mallet_actions(c, events, order, state, initial, keys):
    import gzip
    import hashlib

    source = Path(__file__).resolve().parent.parent/'configs'/c.row['action_schedule']
    if hashlib.sha256(source.read_bytes()).hexdigest() != c.row['action_schedule_sha256']:
        raise ValueError('Frozen mallet action schedule changed')
    schedule = json.loads(gzip.decompress(source.read_bytes()))
    peak_lift = 0.
    for index, row in enumerate(schedule['rows']):
        phase = row['phase']
        if phase.startswith('strike_'):
            strike = 'strike_' + phase.split('_')[1]
            if state['phase'] != strike:
                state['armed'] = True
            state['phase'] = strike
        else:
            state['phase'] = phase
        for side in c.arm_sides:
            c.targets[side] = np.asarray(row['targets'][side])
            c.grips[side] = row['grips'][side]
            c.velocities[side] = np.asarray(row['velocities'][side])
        c.tick(phase)
        next_phase=schedule['rows'][index+1]['phase'] if index+1<len(schedule['rows']) else ''
        if phase.startswith('strike_') and not next_phase.startswith(state['phase']):
            key=int(state['phase'].split('_')[1])
            if not any(event['key']==key for event in events):
                refine_key_contact(c,key,keys,events)
        if any(value < .02 for value in c.grips.values()):
            peak_lift = max(peak_lift, float(c.pose('mallet')[0][2] - initial[2]))
    released = bool(float(c.pose('mallet')[0][2]) < .81 and
                    np.linalg.norm(c.pose('mallet')[0][:2] - initial[:2]) < .05)
    c.report['action_replay'] = {key: value for key, value in schedule.items() if key != 'rows'}
    c.report['physical_mallet_lift_m'] = peak_lift
    c.report['strike_events'] = events
    c.report['key_order'] = order
    return {'passed': [event['key'] for event in events] == order and peak_lift > .035 and released,
            'ordered_contacts': events, 'physical_grasp': peak_lift > .035,
            'tabletop_released': released}



def refine_key_contact(c,key,keys,events):
    side=next(side for side in c.arm_sides if c.grips[side]<.02)
    planner=c.rm.planner[c.robots[side].robot_name]
    expected=next(item['position'] for item in keys if item['key']==key).copy()
    expected[2]+=.013*float(c.rigid['mallet'].scale[0])-.0005
    initial=c.pose('mallet')[0].copy()
    correction=expected-initial
    entry={'key':key,'initial_head_position_m':initial.tolist(),'target_head_position_m':expected.tolist()}
    c.report.setdefault('contact_refinements',[]).append(entry)
    samples=max(2,int(np.ceil(np.linalg.norm(correction)/.004))+1)
    for fraction in np.linspace(0,1.05,samples)[1:]:
        if any(event['key']==key for event in events):break
        hp,hr=c.hand(side);actual=c.pose('mallet')[0]
        goal_position=hp+(initial+fraction*correction-actual)
        q=Rotation.from_matrix(hr).as_quat()
        current=c.rm.get_joint(c.robots[side])[0]
        result=planner.solve_ik_to_joint(current,goal_position.tolist()+[q[3],*q[:3]],c.robots[side].entity_origin_pose)
        if result['status']!='Success':raise RuntimeError('Contact refinement IK failed for key '+str(key))
        target=np.asarray(result['joint_value'])
        if np.max(np.abs(target-current))>.2:
            raise RuntimeError('Contact refinement changed joint branch')
        c.run_path(side,{'status':'Success','position':np.vstack([current,target])},'strike_'+str(key)+'_refine')
        hold(c,2,'strike_'+str(key)+'_refine')
    entry['observed_contact']=any(event['key']==key for event in events)
    c.save()
    if not entry['observed_contact']:raise RuntimeError('Contact refinement did not reach key '+str(key))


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
    diagnostics={};c.report['strike_diagnostics']=diagnostics
    def contacts():
        p,rot=c.pose(label);z=float(p[2]);old=state['last_z'];state['last_z']=z
        if old is None or not state['phase'].startswith('strike_'):return
        stats=diagnostics.setdefault(state['phase'],dict(samples=0,points=0,near_key=0,near_head=0,descending=0))
        stats['samples']+=1
        stats['minimum_head_z_m']=min(stats.get('minimum_head_z_m',z),z)
        stats['maximum_head_z_m']=max(stats.get('maximum_head_z_m',z),z)
        data=sensor.get_contact_force_data(dt=c.env.dt)
        if data is None:return
        force,points,normals,separations,counts,starts=map(array,data)
        for n,start in zip(counts.reshape(-1),starts.reshape(-1)):
            for j in range(int(start),int(start+n)):
                pt=points[j];ds=[np.linalg.norm(pt[:2]-k['position'][:2]) for k in keys];idx=int(np.argmin(ds))
                stats['points']+=1
                stats['near_key']+=int(ds[idx]<=.016)
                head_distance=float(np.linalg.norm(rot.T@(pt-p)))
                stats['near_head']+=int(head_distance<=.018*float(c.rigid[label].scale[0]))
                stats['descending']+=int((z-old)/c.env.dt<-.005)
                stats['minimum_key_distance_m']=min(stats.get('minimum_key_distance_m',ds[idx]),float(ds[idx]))
                stats['minimum_head_distance_m']=min(stats.get('minimum_head_distance_m',head_distance),head_distance)
                if ds[idx]>.016 or head_distance>.018*float(c.rigid[label].scale[0]):continue
                if state['armed'] and (z-old)/c.env.dt<-.005 and float(separations.reshape(-1)[j])<=.0005:
                    k=keys[idx]['key'];expected=order[len(events)] if len(events)<8 else None
                    if k!=expected:raise RuntimeError('Out-of-order physical key strike '+str(k))
                    events.append({'key':k,'force_n':abs(float(force.reshape(-1)[j])),'contact_point_m':pt.tolist()});state['armed']=False
    c.callbacks.append(contacts)
    if c.row.get('action_schedule'):
        return replay_mallet_actions(c, events, order, state, c.pose(label)[0].copy(), keys)
    hold(c,6,'initial');p,rot=c.pose(label);initial=p.copy();initialrot=rot.copy();sc=float(obj.scale[0]);point=p+rot@np.array([0,.055*sc,0])
    jaw=np.cross([0,0,-1],rot[:,1]);s,rel,rr=grasp(c,label,point,jaw)
    hrot=c.hand(s)[1]
    c.report['strike_events']=events;c.report['key_order']=order
    for k in keys:
        # Measured sphere center, physical downward impact, then distinct lift.
        target=k['position'].copy();target[2]=xp[2]+.013*sc-.0005
        state['phase']='approach';state['armed']=True;planner=c.rm.planner[c.robots[s].robot_name];selected=None
        for tilt,yaw in [(0,0),(0,25),(0,-25),(0,50),(0,-50),(0,90),(0,-90),(20,0),(20,50),(20,-50),(35,0),(35,25),(35,-25)]:
            rz=Rotation.from_euler('z',yaw,degrees=True).as_matrix();shaft=rz@(hrot@rr)[:,1];axis=np.cross(shaft,[0,0,1]);axis/=np.linalg.norm(axis)
            candidate=Rotation.from_rotvec(axis*np.deg2rad(tilt)).as_matrix()@rz@hrot
            q=Rotation.from_matrix(candidate).as_quat();last=c.rm.get_joint(c.robots[s])[0];paths=[]
            for xyz in [target+[0,0,.035]-candidate@rel,target-candidate@rel,target+[0,0,.035]-candidate@rel]:
                path=planner.plan_path(last,xyz.tolist()+[q[3],*q[:3]],c.robots[s].entity_origin_pose)
                if path['status']!='Success':break
                paths.append(path);last=np.asarray(path['position'])[-1]
            if len(paths)==3:selected=(candidate,paths,tilt,yaw);break
        if selected is None:raise RuntimeError('No feasible approach/strike/lift orientation for key '+str(k['key']))
        strike_rot,paths,tilt,yaw=selected;c.report.setdefault('strike_orientations',[]).append({'key':k['key'],'tilt_deg':tilt,'yaw_deg':yaw})
        c.move(s,target+[0,0,.035]-strike_rot@rel,strike_rot,'approach_key_'+str(k['key']),preplanned=paths[0])
        n=len(events);state['phase']='strike_'+str(k['key'])
        c.move(s,target-strike_rot@rel,strike_rot,state['phase'],preplanned=paths[1])
        hold(c,2,state['phase'])
        for extra in range(1,5):
            if len(events)>n:break
            c.move(s,target-[0,0,.0015*extra]-strike_rot@rel,strike_rot,state['phase'])
            hold(c,2,state['phase'])
        state['phase']='lift'
        c.move(s,target+[0,0,.035]-strike_rot@rel,strike_rot,'lift_after_'+str(k['key']),preplanned=paths[2])
        if len(events)!=n+1:raise RuntimeError('No validated physical mallet strike '+str(k['key']))
        c.save()
    state['phase']='release';planner=c.rm.planner[c.robots[s].robot_name];selected=None
    for clearance in [.012,.018,.006]:
        for yaw in [0,15,-15,30,-30,180]:
            rotation=Rotation.from_euler('z',yaw,degrees=True).as_matrix()@initialrot;handrot=rotation@rr.T
            destination=initial+np.asarray(__import__('bounded_layout_repair').final_offset(c.row,'mallet_release'))+[0,0,clearance];q=Rotation.from_matrix(handrot).as_quat();last=c.rm.get_joint(c.robots[s])[0];paths=[]
            goals=[destination+[0,0,.09]-handrot@rel,destination-handrot@rel,destination+[0,0,.07]-handrot@rel]
            for xyz in goals:
                path=planner.plan_path(last,xyz.tolist()+[q[3],*q[:3]],c.robots[s].entity_origin_pose)
                if path['status']!='Success':break
                paths.append(path);last=np.asarray(path['position'])[-1]
            if len(paths)==3:selected=(handrot,goals,paths,yaw,clearance);break
        if selected:break
    if selected is None:raise RuntimeError('No reachable physical tabletop mallet release route')
    handrot,goals,paths,yaw,clearance=selected;c.report['tabletop_release_route']={'yaw_delta_deg':yaw,'drop_clearance_m':clearance}
    c.move(s,goals[0],handrot,'carry_mallet',preplanned=paths[0]);c.move(s,goals[1],handrot,'place_mallet',preplanned=paths[1])
    c.grips[s]=c.r['gripper_open_m'];hold(c,9,'release_mallet');c.move(s,goals[2],handrot,'retreat_mallet',preplanned=paths[2]);hold(c,9,'settle_mallet')
    released=bool(abs(float(c.pose(label)[0][2]-initial[2]))<.025 and np.linalg.norm(c.pose(label)[0][:2]-initial[:2])<.05)
    return {'passed':[e['key'] for e in events]==order and released,'ordered_contacts':events,'physical_grasp':True,'tabletop_released':released}

def numbers(c):
    hold(c,6,'initial');ordered=sorted(c.rigid,key=lambda n:int(c.rigid[n].instance_config['category_idx'])%10,reverse=True);checks=[]
    for i,label in enumerate(ordered):
        obj=c.rigid[label];p,rot=c.pose(label);value=int(obj.instance_config['category_idx'])%10
        off=np.array([0,-.016,0]) if value==2 else np.zeros(3)
        angle=np.deg2rad(90 if int(os.environ.get('FRANKA_GRASP_PROFILE','0'))%2==0 else 0)
        jaw=rot@np.array([np.cos(angle),np.sin(angle),0]);s,rel,rr=grasp(c,label,p+rot@off+[0,0,.002],jaw)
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
        penmeta=c.row['scene_metadata']['geometry']['pens'][label]
        point=p+axis*(penmeta['tip_local_m'][2]+.80*penmeta['length_m'])
        s,rel,rr=grasp(c,label,point,jaw,depth=.001)
        holder='pen_holder';cp,cr=c.pose(holder)
        geom=c.row['scene_metadata']['geometry'];penmeta=geom['pens'][label];cup=geom.get('holder',{})
        # Native recorded functional metadata defines the cavity and pen tip.
        low=np.array(penmeta['low_m']);high=np.array(penmeta['high_m']);tip=np.array(penmeta['tip_local_m'])
        lowcup,highcup=c.bounds(c.geometry.get(holder,c.rigid.get(holder)))
        cavity=c.row['scene_metadata']['holder_collision_geometry'];cupscale=np.asarray(c.rigid[holder].scale)
        center=np.asarray(cavity['center_xy_m']);floor=cp+cr@(np.r_[center,cavity['floor_z_m']]*cupscale);rim=cp+cr@(np.r_[center,cavity['rim_z_m']]*cupscale)
        above_tip=rim+[0,0,.035];insertion_tip=floor+[0,0,.005]
        hp,hr=c.hand(s);c.move(s,hp+[0,0,.10],hr,'raise_before_upright')
        planner=c.rm.planner[c.robots[s].robot_name];selected=None
        for yaw in [0,90,-90,180,45,-45,135,-135]:
            desiredrot=Rotation.from_euler('z',yaw,degrees=True).as_matrix();hrot=desiredrot@rr.T
            above=above_tip-desiredrot@tip;dest=insertion_tip-desiredrot@tip
            q=Rotation.from_matrix(hrot).as_quat();last=c.rm.get_joint(c.robots[s])[0];paths=[]
            for xyz in [above-hrot@rel,dest-hrot@rel]:
                path=planner.plan_path(last,xyz.tolist()+[q[3],*q[:3]],c.robots[s].entity_origin_pose)
                if path['status']!='Success':break
                paths.append(path);last=np.asarray(path['position'])[-1]
            if len(paths)==2:selected=(yaw,hrot,above,dest,paths);break
        if selected is None:raise RuntimeError('No reachable upright pen yaw and insertion route')
        yaw,hrot,above,dest,paths=selected;c.report['pen_upright_yaw_deg']=yaw
        c.move(s,above-hrot@rel,hrot,'upright_pen',preplanned=paths[0])
        axis_errors=[]
        for _ in range(3):
            pp,pr=c.pose(label);hp,hr=c.hand(s);worldtip=pp+pr@tip;axis_errors.append(float(np.degrees(np.arccos(np.clip(pr[2,2],-1,1)))))
            if pr[2,2]>np.cos(np.radians(5)):break
            correction=Rotation.align_vectors(np.array([[0.,0.,1.]]),pr[:,2][None,:])[0].as_matrix();hrot=correction@hr;relative_tip=hr.T@(worldtip-hp)
            c.move(s,above_tip-hrot@relative_tip,hrot,'align_pen_before_insertion')
        c.report['pen_preinsert_axis_errors_deg']=axis_errors
        pp,pr=c.pose(label);hp,hr=c.hand(s);worldtip=pp+pr@tip
        if pr[2,2]<np.cos(np.radians(10)):raise RuntimeError('Pen did not remain upright before insertion')
        relative_tip=hr.T@(worldtip-hp);c.move(s,insertion_tip-hr@relative_tip,hr,'insert_pen')
        for i in range(12):c.grips[s]=.001+(c.r['gripper_open_m']-.001)*(i+1)/12;c.tick('release_pen')
        hp,hr=c.hand(s);c.move(s,hp+[0,0,.10],hr,'retreat_pen');hold(c,15,'settle_pen')
        pp,pr=c.pose(label);worldtip=pp+pr@tip;cp,cr=c.pose(holder);local=cr.T@(worldtip-cp)/cupscale
        radius=min(np.linalg.norm(np.asarray(cavity['inner_ring_xy_m'])-center,axis=1))-penmeta['radius_m']+.001
        inside=bool(np.linalg.norm(local[:2]-center)<radius and cavity['floor_z_m']-.003/cupscale[2]<local[2]<cavity['rim_z_m']-.015/cupscale[2])
        checks.append({'label':label,'tip_world':worldtip.tolist(),'tip_holder_local':local.tolist(),'inside':inside,'axis_vertical_cos':float(pr[:,2]@cr[:,2]),'source_cavity_radius_limit_m':float(radius)})
    return {'passed':all(x['inside'] and x['axis_vertical_cos']>np.cos(np.radians(45)) for x in checks),'pens':checks,'source_axis_limit_deg':45}

def run_task(c):
    return {'057':play,'050':numbers,'049':align,'035':pen}[c.plan['task'][3:6]](c)
