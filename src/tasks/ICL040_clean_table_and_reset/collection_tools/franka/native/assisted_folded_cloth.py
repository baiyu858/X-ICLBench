"""Four connected fabric layers for the optional ICL040 assisted-grasp demo.

The cloth remains a particle mesh. Only the contacted patch is constrained to
the gripper while the fingers are closed; there is no rigid visual handle.
"""

from pathlib import Path

import numpy as np


def rag_asset_path(filename):
    """Find the asset in this task package or beside a standalone copy."""
    module_dir = Path(__file__).resolve().parent
    if module_dir.parts[-3:] == ('collection_tools', 'franka', 'native'):
        return module_dir.parents[2] / 'assets' / filename
    return module_dir / 'assets' / filename


def select_contact_indices(points,position,rest_points,layers=4,balanced_layers=False):
    distance=np.linalg.norm(points-position,axis=1)
    nearby=np.flatnonzero(distance<.02)
    layer_ids=np.clip(np.floor(np.asarray(rest_points)[:,2]/.006+1e-4).astype(int),0,layers-1)
    if balanced_layers:
        groups=[]
        for layer in range(layers):
            group=nearby[layer_ids[nearby]==layer]
            if len(group)<32//layers:
                raise RuntimeError('Not enough contacted vertices in folded cloth layer '+str(layer))
            groups.append(group[np.argsort(distance[group])[:32//layers]])
        indices=np.concatenate(groups)
    else:
        indices=nearby[np.argsort(distance[nearby])[:32]]
    return indices,layer_ids


class FoldedCloth:
    is_deformable_cloth = True

    def __init__(self, prim_path, cloth, particle_system, rest_points, create_grasp_frame=True):
        self.prim_path = prim_path
        self.cloth = cloth
        self.particle_system = particle_system
        self.rest_points = np.asarray(rest_points, dtype=np.float32)
        self.assist_active = False
        self.pin_active = False
        self.create_grasp_frame=create_grasp_frame

    def initialize(self):
        self.particle_system.initialize()
        self.cloth.initialize()
        if self.create_grasp_frame:
            from isaacsim.core.prims import SingleRigidPrim
            self.assist_anchor=SingleRigidPrim(self.prim_path+'_GraspAnchor',name='cloth_grasp_anchor')
            self.assist_anchor.initialize()

    def update(self, _dt):
        pass

    def world_positions(self):
        return self.cloth._cloth_prim_view.get_world_positions()[0].detach().cpu().numpy()

    def move_assist_anchor(self, position, teleport=False):
        view=self.assist_anchor._prim_view
        if not view.is_physics_handle_valid():
            raise RuntimeError('Cloth grasp frame has no valid physics handle')
        # GPU tensor kinematic targets are unavailable on Isaac Sim 5.1.
        # Move the initialized, collider-backed physics frame directly.
        self.assist_anchor.set_world_pose(position=np.asarray(position),orientation=np.array([1.,0.,0.,0.]))

    def pin_contact_patch(self, position, quaternion,balanced_layers=False,layers=4):
        import torch
        from scipy.spatial.transform import Rotation
        view=self.cloth._cloth_prim_view
        points=self.world_positions()
        indices,layer_ids=select_contact_indices(points,position,self.rest_points,layers,balanced_layers)
        if len(indices)<12:raise RuntimeError('Cloth pinch patch does not overlap the gripper')
        self.pin_indices=indices
        self.pin_layer_counts={str(layer):int(np.sum(layer_ids[indices]==layer)) for layer in range(layers)}
        rotation=Rotation.from_quat(np.roll(quaternion,-1))
        self.pin_offsets=rotation.inv().apply(points[indices]-position)
        self.pin_previous=points[indices].copy()
        self.pin_saved_masses=view.get_particle_masses().clone()
        self.pin_cloth_indices=torch.zeros(1,dtype=torch.int32,device=self.pin_saved_masses.device)
        masses=self.pin_saved_masses.clone();masses[0,indices]=0.
        view._physics_view.set_masses(masses,self.pin_cloth_indices)
        self.pin_active=True
        return len(indices)

    def move_contact_patch(self, position, quaternion, dt):
        import torch
        from scipy.spatial.transform import Rotation
        view=self.cloth._cloth_prim_view
        target=Rotation.from_quat(np.roll(quaternion,-1)).apply(self.pin_offsets)+position
        points=view.get_world_positions().clone()
        points[0,self.pin_indices]=torch.as_tensor(target,device=points.device,dtype=points.dtype)
        view.set_world_positions(points)
        velocities=view.get_velocities().clone()
        # Positions already prescribe the kinematic patch motion; injecting
        # that displacement again as velocity double-counts the motion.
        velocities[0,self.pin_indices]=0.
        view.set_velocities(velocities)
        self.pin_previous=target

    def release_contact_patch(self):
        if not self.pin_active:return
        view=self.cloth._cloth_prim_view
        view._physics_view.set_masses(self.pin_saved_masses,self.pin_cloth_indices)
        velocities=view.get_velocities().clone();velocities[0,self.pin_indices]=0.
        view.set_velocities(velocities)
        self.pin_active=False


def spawn(stage, prim_path, xy, table_z, *, layers=4, nx=41, ny=81, create_grasp_frame=True):
    from pxr import Gf, Sdf, UsdGeom, UsdShade, UsdPhysics
    import isaaclab.sim as sim_utils
    from isaacsim.core.prims import SingleClothPrim, SingleParticleSystem
    from isaacsim.core.api.materials.particle_material import ParticleMaterial

    if layers not in (2, 4) or nx < 3 or ny < 3:
        raise ValueError('Expected a 2 or 4 layer cloth grid')
    xs = np.linspace(-.09, .09, nx)
    ys = np.linspace(0, layers * .10, ny)
    points = []
    for u in ys:
        layer = min(layers - 1, int(u / .10))
        fraction = (u - layer * .10) / .10
        y = -.05 + (fraction if layer % 2 == 0 else 1 - fraction) * .10
        z = layer * .006 + .004 * np.sin(np.pi * fraction) ** 8
        points.extend((float(x), float(y), float(z)) for x in xs)
    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            faces.extend((a, a + 1, a + nx + 1, a, a + nx + 1, a + nx))
    mesh = UsdGeom.Mesh.Define(stage, prim_path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([3] * (len(faces) // 3))
    mesh.CreateFaceVertexIndicesAttr(faces)
    mesh.CreateSubdivisionSchemeAttr('none')
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateDisplayColorAttr([Gf.Vec3f(.02, .08, .65)])
    uv=UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.vertex)
    uv.Set([Gf.Vec2f(float(i/(nx-1)),float(j/(ny-1))) for j in range(ny) for i in range(nx)])
    material=UsdShade.Material.Define(stage,prim_path+'_Looks/BlueFabric')
    surface=UsdShade.Shader.Define(stage,prim_path+'_Looks/BlueFabric/Surface')
    surface.CreateIdAttr('UsdPreviewSurface')
    surface.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.98)
    texture=UsdShade.Shader.Define(stage,prim_path+'_Looks/BlueFabric/Texture')
    texture.CreateIdAttr('UsdUVTexture')
    texture_path = rag_asset_path('rolled_blue_rag_diffuse.png')
    if not texture_path.is_file():
        raise FileNotFoundError(texture_path)
    texture.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(str(texture_path))
    reader=UsdShade.Shader.Define(stage,prim_path+'_Looks/BlueFabric/UV')
    reader.CreateIdAttr('UsdPrimvarReader_float2')
    reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
    texture.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(),'result')
    surface.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(),'rgb')
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(),'surface')
    UsdShade.MaterialBindingAPI(mesh).Bind(material)
    UsdGeom.Xformable(mesh).AddTranslateOp().Set(Gf.Vec3d(float(xy[0]), float(xy[1]), table_z + .022))
    system = SingleParticleSystem(
        prim_path + '_Particles', simulation_owner='/physicsScene',
        contact_offset=.004, rest_offset=.002, particle_contact_offset=.003,
        solid_rest_offset=.0015, fluid_rest_offset=.0015,
        solver_position_iteration_count=32, enable_ccd=True,
        global_self_collision_enabled=True, non_particle_collision_enabled=True)
    material = ParticleMaterial(
        prim_path + '_Material', adhesion=.1, particle_adhesion_scale=.2,
        particle_friction_scale=.6, friction=1., damping=.05, gravity_scale=1.)
    cloth = SingleClothPrim(
        prim_path, particle_system=system, particle_material=material,
        particle_mass=.05 / len(points), self_collision=True,
        stretch_stiffness=100000., bend_stiffness=500.,
        shear_stiffness=500., spring_damping=1.)
    # A separate kinematic physics frame supports particle attachments without
    # depending on an articulation link's local reference frame. No visual or
    # visible geometry participates in the scene for this grasp frame.
    if create_grasp_frame:
        anchor_path=prim_path+'_GraspAnchor'
        cfg=sim_utils.CuboidCfg(size=(.006,.006,.006),collision_props=sim_utils.CollisionPropertiesCfg())
        cfg.func(anchor_path,cfg,translation=(float(xy[0]),float(xy[1]),table_z+.2))
        anchor=stage.GetPrimAtPath(anchor_path)
        UsdPhysics.RigidBodyAPI.Apply(anchor).CreateKinematicEnabledAttr(True)
        UsdPhysics.MassAPI.Apply(anchor).CreateMassAttr(.01)
        UsdGeom.Imageable(anchor).MakeInvisible()
    return FoldedCloth(prim_path, cloth, system, points, create_grasp_frame)
