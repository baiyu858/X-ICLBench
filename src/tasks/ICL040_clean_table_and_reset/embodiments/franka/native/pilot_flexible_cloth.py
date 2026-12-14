"""Small Isaac Sim 5.1 particle-cloth pilot; no task-success claim."""
import argparse
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--grip-test', action='store_true')
    parser.add_argument('--folded-hem', action='store_true')
    parser.add_argument('--edge-grip', action='store_true',
                        help='Pinch the physical folded edge instead of compressing the cloth centre')
    parser.add_argument('--assisted-grip', action='store_true',
                        help='Attach contacting cloth to both fingers after closing; detach on release')
    parser.add_argument('--explicit-anchors', action='store_true')
    parser.add_argument('--pin-patch', action='store_true')
    parser.add_argument('--fold-layers', type=int, choices=(0, 2, 4), default=0,
                        help='Physical accordion fold with 2 or 4 connected cloth layers')
    parser.add_argument('--grid-x', type=int, default=17)
    parser.add_argument('--grid-y', type=int, default=13)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for variable, folder in [('TMPDIR', 'tmp'), ('XDG_CACHE_HOME', 'cache'), ('XDG_CONFIG_HOME', 'config')]:
        path = args.out / folder
        path.mkdir()
        os.environ[variable] = str(path)
    tempfile.tempdir = None
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    from isaaclab.app import AppLauncher
    app = AppLauncher(dict(
        headless=True, device='cuda:0', enable_cameras=False, active_gpu=args.gpu,
        physics_gpu=0, multi_gpu=False, distributed=False, fast_shutdown=True,
        kit_args=f'--enable isaacsim.core.prims --/log/file={args.out / "kit.log"} '
                 f'--/renderer/activeGpu={args.gpu} --/physics/cudaDevice=0',
        experience='/data0/ouziyi/workspace/RoboDojo/third_party/IsaacLab/apps/isaaclab.python.headless.kit',
    )).app
    print('[CLOTH PILOT] launched', flush=True)
    try:
        import numpy as np
        import omni.usd
        import isaaclab.sim as sim_utils
        from pxr import Gf, Sdf, UsdGeom, UsdPhysics, PhysxSchema
        from isaacsim.core.prims import SingleClothPrim, SingleParticleSystem, SingleRigidPrim
        from isaacsim.core.api.materials.particle_material import ParticleMaterial

        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1 / 240, device='cuda:0'))
        print('[CLOTH PILOT] simulation context ready', flush=True)
        stage = omni.usd.get_context().get_stage()
        top = 0.74
        table = sim_utils.CuboidCfg(size=(1.8, 1.4, .05), collision_props=sim_utils.CollisionPropertiesCfg())
        table.func('/World/Table', table, translation=(0, 0, top - .025))
        fingers = []
        folded = args.fold_layers in (2, 4)
        grip_x = .38 if folded else .285
        grip_y = -.25 if args.edge_grip else -.20
        finger_z = .753 if args.edge_grip else .759 if folded else .765
        start_gap = .018 if args.edge_grip else .065 if folded else .035
        close_gap = .007 if args.edge_grip else .008 if folded else .007
        if args.grip_test:
            for side in (-1, 1):
                finger_cfg = sim_utils.CuboidCfg(
                    size=(.045, .012, .028), collision_props=sim_utils.CollisionPropertiesCfg()
                )
                path = '/World/Finger_' + ('A' if side < 0 else 'B')
                finger_cfg.func(path, finger_cfg, translation=(grip_x, grip_y + side * start_gap, finger_z))
                prim = stage.GetPrimAtPath(path)
                UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(True)
                fingers.append((side, path))

        # Fold a connected cloth sheet into parallel layers with no rigid tab.
        nx, ny = args.grid_x, args.grid_y
        if nx < 3 or ny < 3 or nx * ny > 20000:
            raise ValueError('Cloth grid must contain 9 to 20000 particles')
        if folded:
            xs = np.linspace(-.09, .09, nx)
            ys = np.linspace(0, args.fold_layers * .10, ny)
            points = []
            for u in ys:
                layer = min(args.fold_layers - 1, int(u / .10))
                fraction = (u - layer * .10) / .10
                y = -.05 + (fraction if layer % 2 == 0 else 1 - fraction) * .10
                # 6 mm interlayer spacing leaves a real folded edge for contact.
                z = layer * .006 + .004 * np.sin(np.pi * fraction) ** 8
                points.extend((float(x), float(y), float(z)) for x in xs)
        else:
            xs = np.linspace(-.16, .16, nx)
            ys = np.linspace(-.12, .12, ny)
            points = [
                (float(x), float(y), (.025 if i == 0 else .012 if i == 1 else 0.) if args.folded_hem else 0.)
                for y in ys for i, x in enumerate(xs)
            ]
        faces = []
        for j in range(ny - 1):
            for i in range(nx - 1):
                a = j * nx + i
                faces.extend((a, a + 1, a + nx + 1, a, a + nx + 1, a + nx))
        mesh = UsdGeom.Mesh.Define(stage, '/World/Cloth')
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr([3] * (len(faces) // 3))
        mesh.CreateFaceVertexIndicesAttr(faces)
        mesh.CreateSubdivisionSchemeAttr('none')
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateDisplayColorAttr([Gf.Vec3f(.02, .08, .65)])
        UsdGeom.Xformable(mesh).AddTranslateOp().Set(Gf.Vec3d(.43, -.20, .762 if folded else .78))

        spacing = min(.18 / (nx - 1), (args.fold_layers * .10 if folded else .24) / (ny - 1))
        if nx * ny > 1000:
            contact_offset, rest_offset, particle_contact_offset, solid_rest_offset = .004, .002, .003, .0015
        else:
            contact_offset, rest_offset, particle_contact_offset, solid_rest_offset = .008, .004, .005, .0025
        particle_system = SingleParticleSystem(
            '/World/ClothParticles', simulation_owner='/physicsScene',
            contact_offset=contact_offset, rest_offset=rest_offset,
            particle_contact_offset=particle_contact_offset,
            solid_rest_offset=solid_rest_offset, fluid_rest_offset=solid_rest_offset,
            solver_position_iteration_count=32,
            enable_ccd=True, global_self_collision_enabled=True,
            non_particle_collision_enabled=True,
        )
        particle_material = ParticleMaterial('/World/ClothParticleMaterial',
            adhesion=.1, particle_adhesion_scale=.2, particle_friction_scale=.6,
            friction=1., damping=.05, gravity_scale=1.)
        cloth = SingleClothPrim(
            '/World/Cloth', particle_system=particle_system, particle_material=particle_material,
            particle_mass=.05 / len(points), self_collision=True,
            stretch_stiffness=100000., bend_stiffness=500., shear_stiffness=500.,
            spring_damping=1.,
        )
        print('[CLOTH PILOT] cloth authored', flush=True)
        sim.reset()
        print('[CLOTH PILOT] sim reset', flush=True)
        particle_system.initialize()
        cloth.initialize()
        # Physics is already initialized: changing a USD xform op here would
        # not necessarily move the PhysX kinematic actor. Use its rigid view.
        fingers = [(side, SingleRigidPrim(path, name='finger_'+str(side))) for side, path in fingers]
        for _, finger in fingers:
            finger.initialize()
        start = np.asarray(cloth._cloth_prim_view.get_world_positions()[0].cpu())
        for _ in range(240):
            sim.step(render=False)
        end = np.asarray(cloth._cloth_prim_view.get_world_positions()[0].cpu())
        result = dict(fold_layers=args.fold_layers, edge_grip=args.edge_grip,
                      assisted_grip=args.assisted_grip,
                      start_mean_z=float(start[:, 2].mean()), end_mean_z=float(end[:, 2].mean()),
                      end_min_z=float(end[:, 2].min()), end_max_z=float(end[:, 2].max()),
                      particle_count=len(end), grid=[nx,ny], particle_spacing_m=spacing,
                      moved_m=float(np.linalg.norm(end - start, axis=1).mean()),
                      table_z_m=top)
        if args.grip_test:
            for step in range(90):
                fraction = (step + 1) / 90
                for side, finger in fingers:
                    finger.set_world_pose(position=np.array([grip_x, grip_y + side * (start_gap - (start_gap - close_gap) * fraction), finger_z]))
                sim.step(render=False)
            clamped = np.asarray(cloth._cloth_prim_view.get_world_positions()[0].cpu())
            attachments = []
            pin_indices=None
            if args.pin_patch:
                import torch
                view=cloth._cloth_prim_view
                saved_masses=view.get_particle_masses().clone()
                cloth_indices=torch.zeros(1,dtype=torch.int32,device=saved_masses.device)
                pin_indices=np.argsort(np.linalg.norm(clamped-np.array([grip_x,grip_y,finger_z]),axis=1))[:32]
                pinned_masses=saved_masses.clone();pinned_masses[0,pin_indices]=0.
                view._physics_view.set_masses(pinned_masses,cloth_indices)
                result['grasp_mode']='local_kinematic_particle_patch'
            if args.assisted_grip:
                contact_counts = {}
                for side, finger in fingers:
                    center = np.array([grip_x, grip_y + side * close_gap, finger_z])
                    # Require actual cloth particles in the finger's contact
                    # envelope before creating any attachment.
                    contact = np.all(np.abs(clamped - center) < [.025, .009, .018], axis=1)
                    contact_counts[str(side)] = int(contact.sum())
                result['finger_contact_particle_counts'] = contact_counts
                if min(contact_counts.values()) < 20:
                    raise RuntimeError('Assisted grasp rejected: both fingers must contact cloth')
                for side, finger in ([] if args.pin_patch else fingers):
                    path = '/World/Cloth/Assist_' + ('A' if side < 0 else 'B')
                    attachment = PhysxSchema.PhysxPhysicsAttachment.Define(stage, Sdf.Path(path))
                    attachment.CreateActor0Rel().SetTargets([Sdf.Path('/World/Cloth')])
                    attachment.CreateActor1Rel().SetTargets([Sdf.Path(finger.prim_path)])
                    if args.explicit_anchors:
                        center=np.array([grip_x,grip_y+side*close_gap,finger_z])
                        distance=np.linalg.norm(clamped-center,axis=1)
                        indices=np.argsort(distance)[:32]
                        rest=np.asarray(points)[indices]
                        local=clamped[indices]-center
                        attachment.CreatePoints0Attr().Set([Gf.Vec3f(*map(float,p)) for p in rest])
                        attachment.CreatePoints1Attr().Set([Gf.Vec3f(*map(float,p)) for p in local])
                        attachment.CreateFilterType0Attr().Set('Vertices')
                        attachment.CreateCollisionFilterIndices0Attr().Set(indices.astype(int).tolist())
                    else:
                        PhysxSchema.PhysxAutoAttachmentAPI.Apply(attachment.GetPrim())
                    attachment.CreateAttachmentEnabledAttr(True)
                    attachments.append(attachment)
                for _ in range(8):
                    sim.step(render=False)
            for step in range(120):
                height = finger_z + .12 * (step + 1) / 120
                for side, finger in fingers:
                    finger.set_world_pose(position=np.array([grip_x, grip_y + side * close_gap, height]))
                if pin_indices is not None:
                    positions=view.get_world_positions().clone()
                    delta=np.array([.12,0.,.12])*(step+1)/120
                    positions[0,pin_indices]=torch.as_tensor(clamped[pin_indices]+delta,device=positions.device,dtype=positions.dtype)
                    view.set_world_positions(positions)
                sim.step(render=False)
            lifted = np.asarray(cloth._cloth_prim_view.get_world_positions()[0].cpu())
            if attachments or pin_indices is not None:
                if pin_indices is not None:view._physics_view.set_masses(saved_masses,cloth_indices)
                for attachment in attachments:
                    attachment.GetAttachmentEnabledAttr().Set(False)
                    stage.RemovePrim(attachment.GetPath())
                for step in range(480):
                    for side, finger in fingers:
                        finger.set_world_pose(position=np.array([grip_x - .18, grip_y + side * .12, finger_z + .18]))
                    sim.step(render=False)
                released = np.asarray(cloth._cloth_prim_view.get_world_positions()[0].cpu())
                result.update(released_mean_z=float(released[:, 2].mean()),
                              released_min_z=float(released[:, 2].min()),
                              released_max_z=float(released[:, 2].max()))
            np.savez(args.out / 'particle_positions.npz', start=start, settled=end,
                     clamped=clamped, lifted=lifted,
                     **({'released': released} if attachments or pin_indices is not None else {}))
            result.update(grip_test=True, clamped_mean_z=float(clamped[:, 2].mean()),
                          lifted_mean_z=float(lifted[:, 2].mean()),
                          lifted_min_z=float(lifted[:, 2].min()),
                          lifted_max_z=float(lifted[:, 2].max()),
                          lifted_mean_xy=lifted[:, :2].mean(axis=0).tolist(),
                          lift_rise_m=float(lifted[:, 2].mean()-clamped[:, 2].mean()))
        (args.out / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result), flush=True)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == '__main__':
    main()
