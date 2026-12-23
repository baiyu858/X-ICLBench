"""Source ICL062 rubber pads/holding servo, adapted to real Franka finger links.

Only this process is changed. Bowl mass/friction and official effort limits stay intact.
"""
import json
from pathlib import Path


def set_bowl_contact_offsets(prim):
    """Author the qualified bowl offsets before PhysX initializes its shapes."""
    from pxr import Usd, UsdPhysics, PhysxSchema

    colliders = []
    for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if child.HasAPI(UsdPhysics.CollisionAPI):
            contact = PhysxSchema.PhysxCollisionAPI.Apply(child)
            contact.CreateRestOffsetAttr().Set(0.)
            contact.CreateContactOffsetAttr().Set(.001)
            colliders.append(str(child.GetPath()))
    return colliders


def configure_contacts(env,common,motion,out):
    from pxr import Usd,UsdShade,UsdPhysics,PhysxSchema
    stage=env.scene_manager.stage
    cfg=motion['contact_profile']
    mat=UsdShade.Material.Define(stage,'/World/ICL062RubberPads')
    physics=UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    physics.CreateStaticFrictionAttr(float(cfg['pad_static_friction']))
    physics.CreateDynamicFrictionAttr(float(cfg['pad_dynamic_friction']))
    physics.CreateRestitutionAttr(0.)
    PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr('max')
    report={'scope':'task-local finger pad material and holding gains; source ICL062 expert/contacts.py and runtime.py',
            'effort_limits':'official unchanged','bowl_mass_and_friction':'source unchanged','profile':cfg,'fingers':[],'bowls':{},'gain_readback':[]}
    names=set(common['robot']['finger_joint_names'])
    for key in env.robot_manager.robot_key:
        ids=[key.joint_names.index(name) for name in common['robot']['finger_joint_names']]
        key.write_joint_stiffness_to_sim(float(cfg['finger_stiffness_n_m']),joint_ids=ids)
        key.write_joint_damping_to_sim(float(cfg['finger_damping_n_s_m']),joint_ids=ids)
        report['gain_readback'].append({'stiffness_n_m':key.data.joint_stiffness[0,ids].detach().cpu().tolist(),'damping_n_s_m':key.data.joint_damping[0,ids].detach().cpu().tolist()})
    for prim in stage.Traverse():
        if prim.GetName() in ('panda_leftfinger','panda_rightfinger'):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat,bindingStrength=UsdShade.Tokens.strongerThanDescendants,materialPurpose='physics')
            colliders=[str(c.GetPath()) for c in Usd.PrimRange(prim,Usd.TraverseInstanceProxies()) if c.HasAPI(UsdPhysics.CollisionAPI)]
            if not colliders:raise RuntimeError('No finger collider under '+str(prim.GetPath()))
            bound=[]
            for path in colliders:
                actual,_=UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(path)).ComputeBoundMaterial('physics')
                if not actual or actual.GetPath()!=mat.GetPath():raise RuntimeError('Finger physics material binding not inherited: '+path)
                bound.append(str(actual.GetPath()))
            report['fingers'].append({'link':str(prim.GetPath()),'colliders':colliders,'bound_physics_materials':bound})
    if len(report['fingers'])!=4:raise RuntimeError('Expected four real Franka finger links')
    lm=env.scene_manager.layout_manager
    for label in ('bowl0','bowl1','bowl2'):
        name=lm.get_instance_name(label=label,env_idx=0)
        obj=lm.get_scene_object(env_idx=0,inst_name=name)
        prim=stage.GetPrimAtPath(obj.prim_path)
        body=PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        body.CreateSolverPositionIterationCountAttr(32)
        body.CreateSolverVelocityIterationCountAttr(8)
        colliders=set_bowl_contact_offsets(prim)
        if not colliders:raise RuntimeError('No bowl collider: '+label)
        report['bowls'][label]={'colliders':colliders,'contact_offset_m':.001,'rest_offset_m':0.,'solver_position_iterations':32,'solver_velocity_iterations':8}
    (Path(out)/'grasp_contacts_used.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
