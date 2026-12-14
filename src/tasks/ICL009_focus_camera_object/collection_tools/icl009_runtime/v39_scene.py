"""ICL009 collision geometry and Hard scene checks."""
import hashlib
import json
import os
from pathlib import Path
from . import RESOURCE_ROOT
import numpy as np
from scipy.spatial.transform import Rotation

CATALOG = Path(os.environ["ROBODOJO_CLUTTER_CATALOG"])


def append_clutter_obstacles(backend,model,index,carried=None):
    from core.common.curobo_planning import quaternion
    base=backend.env.arms[index].kine.base
    proxies=backend.env.result.get('native_collision_proxies',{}).get(str(index),{})
    for key,value in list(proxies.items()):
        if value['object']=='toy_camera':model.get('cuboid',{}).pop(key,None);proxies.pop(key,None)
    state=backend.env.states()['toy_camera'];R=Rotation.from_quat(np.roll(state['quaternion_wxyz'],-1)).as_matrix();position=np.asarray(state['position_m'])
    profile=json.loads((RESOURCE_ROOT/'profile.json').read_text())
    for box in profile['collision_boxes']:
        center=position+R@box['center_m'];key='side_camera_'+box['name'];local=base[:3,:3].T@(center-base[:3,3])
        if carried=='toy_camera':local=np.array([100.,100.,100.])
        model.setdefault('cuboid',{})[key]={'dims':box['size_m'],'pose':local.tolist()+quaternion(base[:3,:3].T@R)}
        half=np.abs(R)@(np.asarray(box['size_m'])/2)
        proxies[key]=dict(object='toy_camera/'+box['name'],world_low_m=(center-half).tolist(),world_high_m=(center+half).tolist(),carried=carried=='toy_camera',measurement='actual_four_physics_boxes_current_camera_pose')
    for i,item in enumerate(backend.env.result.get('hard_scene',{}).get('distractors',[])):
        R=Rotation.from_euler('z',item['yaw_deg'],degrees=True).as_matrix()
        center=np.asarray(item['position_xyz_m'])+np.array([0,0,item['size_m'][2]/2])
        model.setdefault('cuboid',{})['v39_clutter_'+str(i)]={'dims':item['size_m'],'pose':(base[:3,:3].T@(center-base[:3,3])).tolist()+quaternion(base[:3,:3].T@R)}
    return model

def _obb_gaps(centers,rotations,halves,other):
    # Batched 15-axis separating tests for conservative physical link boxes.
    a=np.asarray(centers)[:,None,:];ra=np.asarray(rotations)[:,None,:,:];ha=np.asarray(halves)[:,None,:]
    b=np.asarray([r[0] for r in other])[None,:,:];rb=np.asarray([r[1] for r in other])[None,:,:,:];hb=np.asarray([r[2] for r in other])[None,:,:]
    n,m=len(centers),len(other)
    aa=np.broadcast_to(np.swapaxes(ra,-1,-2),(n,m,3,3));bb=np.broadcast_to(np.swapaxes(rb,-1,-2),(n,m,3,3))
    cross=np.cross(aa[:,:,:,None,:],bb[:,:,None,:,:]).reshape(n,m,9,3)
    axes=np.concatenate((aa,bb,cross),axis=2);norm=np.linalg.norm(axes,axis=-1)
    axes=axes/np.maximum(norm[:,:,:,None],1e-12)
    distances=np.abs(np.einsum('nmvc,nmc->nmv',axes,b-a))
    radii_a=np.sum(np.abs(np.einsum('nmvc,nmcj->nmvj',axes,np.broadcast_to(ra,(n,m,3,3))))*ha[:,:,None,:],axis=-1)
    radii_b=np.sum(np.abs(np.einsum('nmvc,nmcj->nmvj',axes,np.broadcast_to(rb,(n,m,3,3))))*hb[:,:,None,:],axis=-1)
    gaps=distances-radii_a-radii_b;gaps[norm<1e-8]=-np.inf
    return gaps.max(axis=2)

class V39SceneMixin:
    def _apply_v39_hard_scene(self):
        from core.common.hard_scene import HardSceneConfig,apply_hard_scene,sample_hard_scene
        from core.common.distractor_assets import load_distractor_catalog,file_sha256,asset_allowed_in_split
        from core.common.hard_scene_usd import world_bounds
        table=self.native_env.scene_manager._tables[0];lo,hi=world_bounds(self.stage,table.prim_path)
        center=(lo[:2]+hi[:2])/2;bounds=[center[0]-.6,center[1]-.45,center[0]+.6,center[1]+.45]
        protected=[[-.10,-.24,.10,.07],[-.05,.185,.05,.27],[-.34,-.34,-.04,-.12],[.04,-.24,.34,-.06],[-.20,-.47,.16,-.29]]
        catalog=load_distractor_catalog(CATALOG);split='train' if self.args.layout_index<50 else 'eval'
        xx,yy=np.meshgrid(np.linspace(bounds[0],bounds[2],101),np.linspace(bounds[1],bounds[3],81));xy=np.c_[xx.ravel(),yy.ravel()]
        free=np.min(np.c_[xy-np.asarray(bounds[:2]),np.asarray(bounds[2:])-xy],axis=1)
        for box in protected:free=np.minimum(free,np.linalg.norm(xy-np.clip(xy,box[:2],box[2:]),axis=1))
        max_radius=float(free.max()-.04)
        eligible=[a['id'] for a in catalog['assets'] if asset_allowed_in_split(a,split) and a['id']!='camera' and 'duck' not in a['id'] and np.linalg.norm(np.asarray(a['size_m'])[:2])/2<=max_radius]
        assert len(eligible)>=20,('Complete appropriate asset pool too small',len(eligible))
        policy=dict(version='icl009_v39_unified_metric_full_fit_pool',catalog=str(CATALOG),catalog_sha256=file_sha256(CATALOG),available_assets=len(catalog['assets']),eligible_ids=eligible,excluded_target_ids=['camera','duck'],maximum_fitting_radius_m=max_radius,scale=[1.,1.],count=12,clearance_m=.04)
        digest=hashlib.sha256(json.dumps(policy,sort_keys=True).encode()).hexdigest()
        config=HardSceneConfig(catalog_path=str(CATALOG),distractor_count=(12,12),distractor_asset_ids=tuple(eligible),clutter_split=split,clutter_pool_sha256=digest,distractor_scale=(1.,1.),clearance_m=.04,max_placement_attempts=3000,table_styles=('beige','purple','blue'))
        from .v42_layout import robot_boxes,repack
        data=json.loads((RESOURCE_ROOT/'robot_collision_geometry.json').read_text())
        initial=robot_boxes(data,self.configs,[np.asarray(robot.get_joint_positions()) for robot in self.robots])
        def motion_sampler(seed,**kwargs):
            sampled=sample_hard_scene(seed,defer_placement=True,**kwargs)
            sampled['distractors'].sort(key=lambda item:np.prod(item['size_m'][:2]),reverse=True)
            context=dict(seed=seed,episode_index=kwargs['episode_index'],batch_seed=kwargs['batch_seed'],table_bounds_xy=kwargs['table_bounds_xy'],tabletop_z=kwargs['tabletop_z'],protected_regions=kwargs['protected_regions'],light_paths=kwargs['light_paths'],config=__import__('dataclasses').asdict(kwargs['config']),initial_boxes=[v.tolist() for v in initial],envelope_sha256=hashlib.sha256((RESOURCE_ROOT/'motion_avoidance.npz').read_bytes()).hexdigest())
            context_hash=hashlib.sha256(json.dumps(context,sort_keys=True).encode()).hexdigest()
            (self.output_dir/'placement_context.json').write_text(json.dumps(context,indent=2))
            frozen=os.environ.get('ICL009_FROZEN_CLUTTER_PLAN')
            if frozen:
                path=Path(frozen).resolve()
                if not path.is_relative_to(Path(os.environ['ICL009_WORK_ROOT']).resolve()):raise ValueError('Frozen plan outside ICL009_WORK_ROOT')
                payload=json.loads(path.read_text())
                if payload['context_sha256']!=context_hash:raise ValueError('Frozen geometry context mismatch; refusing resample')
                plan=payload['plan']
                digest=hashlib.sha256(json.dumps({k:v for k,v in plan.items() if k!='plan_sha256'},sort_keys=True).encode()).hexdigest()
                if digest!=plan['plan_sha256']:raise ValueError('Frozen plan hash mismatch')
                if plan['seed']!=seed:raise ValueError('Frozen plan seed mismatch')
            else:
                plan=repack(sampled,RESOURCE_ROOT/'motion_avoidance.npz',initial_boxes=initial,catalog_path=CATALOG,eligible_ids=eligible)
            (self.output_dir/'frozen_clutter_plan.json').write_text(json.dumps(dict(context_sha256=context_hash,plan=plan),indent=2))
            return plan
        plan=apply_hard_scene(self.native_env,self.output_dir,self.args.seed,episode_index=self.args.layout_index,batch_seed=self.args.hard_batch_seed,table_bounds_xy=bounds,tabletop_z=float(hi[2]),protected_regions=protected,config=config,scene_sampler=motion_sampler)
        plan['metric_policy']=policy;plan['sampler_version']='icl009_v184_joint_metric_selection_4cm'
        self.result.update(hard_scene=plan,hard_episode_index=self.args.layout_index,hard_batch_seed=self.args.hard_batch_seed)
        (self.output_dir/'hard_scene.json').write_text(json.dumps(plan,indent=2))
        (self.output_dir/'clutter_metric_policy.json').write_text(json.dumps(policy,indent=2))

    def _init_v39_geometry_guard(self):
        data=json.loads((RESOURCE_ROOT/'robot_collision_geometry.json').read_text())
        self._v39_robot_geometry=data
        self._v39_clutter_boxes=[(np.asarray(x['position_xyz_m'])+np.array([0,0,x['size_m'][2]/2]),Rotation.from_euler('z',x['yaw_deg'],degrees=True).as_matrix(),np.asarray(x['size_m'])/2) for x in self.result.get('hard_scene',{}).get('distractors',[])]
        self.result['clutter_robot_guard']=dict(method='measured_URDF_link_and_sensor_mesh_bounding_OBBs_vs_metric_clutter_OBBs',padding_m=.002,checks=0,passed=True,minimum_separating_gap_m=None)
        from core.common.hard_scene_usd import world_bounds
        low,high=world_bounds(self.stage,self.native_env.scene_manager._tables[0].prim_path)
        self._side_table_center=(low+high)/2;self._side_table_half=(high-low)/2
        self._side_link_triangles=dict(np.load(RESOURCE_ROOT/'robot_collision_triangles.npz'))
        self.result['table_mesh_guard']=dict(checks=0,passed=True,margin_m=.0005,method='actual_link_collision_and_sensor_triangles_vs_finite_native_table; fixed_base_link1_support_exempt')
        self._check_v39_robot_clearance()

    def _check_v39_robot_clearance(self):
        if not getattr(self,'_v39_clutter_boxes',None):return
        centers=[];rotations=[];halves=[];names=[]
        data=self._v39_robot_geometry
        for arm in self.arms:
            q=np.asarray(arm.robot.get_joint_positions());values=dict(zip(['joint'+str(i) for i in range(1,9)],q))
            frames={'base_link':arm.kine.base.copy()};pending=list(data['joints'])
            while pending:
                ready=[j for j in pending if j['parent'] in frames]
                if not ready:raise ValueError('Unresolved robot geometry tree')
                for j in ready:
                    motion=np.eye(4);axis=np.asarray(j['axis'])
                    if j['kind']=='revolute':motion[:3,:3]=Rotation.from_rotvec(axis*values[j['name']]).as_matrix()
                    elif j['kind']=='prismatic':motion[:3,3]=axis*values[j['name']]
                    frames[j['child']]=frames[j['parent']]@np.asarray(j['origin'])@motion;pending.remove(j)
            for name,(low,high) in data['bounds'].items():
                lo=np.asarray(low);hi=np.asarray(high);f=frames[name]
                centers.append(f[:3,3]+f[:3,:3]@((lo+hi)/2));rotations.append(f[:3,:3]);halves.append((hi-lo)/2);names.append(f'robot{arm.index}/{name}')
                if name not in ('base_link','link1'):
                    self.result['table_mesh_guard']['checks']+=1
                    extent=np.abs(f[:3,:3])@((hi-lo)/2)
                    if np.all(np.abs(centers[-1]-self._side_table_center)<=extent+self._side_table_half+.0005):
                        from core.common.x5_grasp_geometry import triangles_intersect_box
                        world=self._side_link_triangles[name]@f[:3,:3].T+f[:3,3]
                        if np.any(triangles_intersect_box(world-self._side_table_center,self._side_table_half+.0005)):
                            self.result['table_mesh_guard'].update(passed=False,failed_link=names[-1],failed_step=self.step_count)
                            raise ValueError('Actual robot mesh intersects table: '+str(self.result['table_mesh_guard']))
        state=self.states()['toy_camera'];R=Rotation.from_quat(np.roll(state['quaternion_wxyz'],-1)).as_matrix()
        profile=json.loads((RESOURCE_ROOT/'profile.json').read_text()) if not hasattr(self,'_v39_guard_profile') else self._v39_guard_profile
        self._v39_guard_profile=profile
        for box in profile['collision_boxes']:
            centers.append(np.asarray(state['position_m'])+R@box['center_m']);rotations.append(R);halves.append(np.asarray(box['size_m'])/2);names.append('camera/'+box['name'])
        gaps=_obb_gaps(centers,rotations,halves,self._v39_clutter_boxes);index=np.unravel_index(np.argmin(gaps),gaps.shape);minimum=float(gaps[index])
        report=self.result['clutter_robot_guard'];report['checks']+=1
        old=report['minimum_separating_gap_m'];report['minimum_separating_gap_m']=minimum if old is None else min(old,minimum)
        if minimum<.002:
            report.update(passed=False,failed_link=names[index[0]],failed_clutter_index=int(index[1]),failed_step=self.step_count)
            raise ValueError('Robot/clutter clearance rejected: '+str(report))

    def _check_v39_stand_alignment(self):
        from pxr import UsdGeom
        record=json.loads((RESOURCE_ROOT/'camera_stand_alignment.json').read_text())
        candidates=[o for o in self.native_env.scene_manager.get_objects(env_ids=[0],object_type='geometry').values() if 'camera_stand' in o.prim_path]
        if len(candidates)!=1:raise ValueError('Expected one physical camera stand')
        path=candidates[0].prim_path+'/Source'+record['module_path_suffix']
        prim=self.stage.GetPrimAtPath(path)
        if not prim:raise ValueError('Missing visible main-camera stand module '+path)
        m=np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim)).T
        position=(m@np.r_[record['module_front_anchor_local'],1.])[:3]
        error=float(np.linalg.norm(position-np.asarray(record.get('target_module_front_position_m',record['target_main_camera_position_m']))))
        if error>.001:raise ValueError(f'Physical main-camera stand misaligned {error}m')
        self.result['camera_stand_alignment']=dict(record,actual_module_world_m=position.tolist(),actual_position_error_m=error,passed=True)

    def _verify_v39_rendered_clutter(self):
        if not self.args.hard:return
        import omni.replicator.core as rep
        from pxr import Semantics,Usd,UsdGeom
        from core.common.hard_quality import QualityLimits,assess_rendered_layout
        from core.common.hard_scene_usd import exact_visible_bounds
        def label(root,name):
            for prim in Usd.PrimRange(root):
                if prim.IsInstanceProxy():continue
                if prim==root or prim.IsA(UsdGeom.Gprim):
                    api=Semantics.SemanticsAPI.Apply(prim,'V39Quality');api.CreateSemanticTypeAttr().Set('class');api.CreateSemanticDataAttr().Set(name)
        table=self.native_env.scene_manager._tables[0];label(self.stage.GetPrimAtPath(table.prim_path),'v39_table')
        for i,item in enumerate(self.result['hard_scene']['distractors']):label(self.stage.GetPrimAtPath(item['prim_path']),f'v39_item_{i:02d}')
        cameras=[p for p in self.stage.Traverse() if p.IsA(UsdGeom.Camera)]
        desired=np.array([0.,-.34,1.515]);camera=min(cameras,key=lambda p:np.linalg.norm(np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(p).ExtractTranslation())-desired))
        product=rep.create.render_product(str(camera.GetPath()),(640,480),force_new=True,name='ICL009ClutterQuality');annotator=rep.AnnotatorRegistry.get_annotator('semantic_segmentation',init_params={'colorize':False},device='cpu',do_array_copy=True)
        annotator.attach(product)
        try:
            data=None
            for _ in range(12):
                self.recorder._render_with_joint_sync();data=annotator.get_data()
                if isinstance(data,dict) and all(f'v39_item_{i:02d}' in str(data.get('info',{})) for i in range(len(self.result['hard_scene']['distractors']))):break
            if not isinstance(data,dict):raise ValueError('Actual semantic render missing')
            mask=np.asarray(data['data']).squeeze();labels=data['info']['idToLabels']
            if mask.ndim!=2:raise ValueError('Unexpected semantic mask shape '+str(mask.shape))
            def ownership(token):return np.isin(mask,[int(k) for k,v in labels.items() if token in str(v)])
            union=np.zeros(mask.shape,bool);pixels={}
            for i in range(len(self.result['hard_scene']['distractors'])):
                own=ownership(f'v39_item_{i:02d}');pixels[str(i)]=int(own.sum());union|=own
            available=ownership('v39_table')|union
            occupied=0
            for y in range(3):
                for x in range(4):occupied+=int(union[y*mask.shape[0]//3:(y+1)*mask.shape[0]//3,x*mask.shape[1]//4:(x+1)*mask.shape[1]//4].sum()>=40)
            contacts=[dict(asset=x['asset']['id'],minimum_mesh_above_table_m=float(exact_visible_bounds(self.stage,x['prim_path'])[0][2]-self.result['hard_scene']['placement']['tabletop_z'])) for x in self.result['hard_scene']['distractors']]
            evidence=dict(measurement='actual_rendered_semantic_masks',camera_prim=str(camera.GetPath()),object_count=len(self.result['hard_scene']['distractors']),visible_pixels_per_object=pixels,clutter_coverage_of_table=float(union.sum()/max(1,available.sum())),occupied_grid_cells=occupied,mesh_table_contacts=contacts,geometry={'passed':True,'method':'exact axis-aligned metric rectangles with 4cm clearance; live initial robot and motion envelope included'},robot_geometry=dict(self.result['clutter_robot_guard']))
            evidence['assessment']=assess_rendered_layout(evidence,limits=QualityLimits(min_count=9,max_count=18))
            self.result['clutter_render_quality']=evidence
            (self.output_dir/'clutter_render_quality.json').write_text(json.dumps(evidence,indent=2))
            np.savez_compressed(self.output_dir/'clutter_semantic_masks.npz',semantic_ids=mask,table_or_clutter=available,clutter=union)
            (self.output_dir/'clutter_semantic_labels.json').write_text(json.dumps(labels,indent=2))
            if not evidence['assessment']['passed']:raise ValueError('Rendered clutter quality rejected: '+str(evidence['assessment']['issues']))
        finally:
            # Keep the private graph alive until video recording has closed.
            self._clutter_quality_product=product
            self._clutter_quality_annotator=annotator
