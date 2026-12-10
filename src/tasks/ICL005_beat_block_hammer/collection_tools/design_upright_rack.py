"""Build an offline T05 rack prototype; does not change the active collector.

Run as a module with the RoboDojo Python and USD libraries available. Only CPU
USD, mesh geometry and URDF endpoint IK are used. No simulation app is started.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from pathlib import Path
import json
import hashlib
import numpy as np
from scipy.spatial.transform import Rotation
from .manipulation_geometry import TABLE_Z, GRASP_LOCAL_M, TCP_LINK6_M, LayoutReachabilityScreen, attachment_from_grasp, strike_targets, tool_vertices, clearance_at_pose
ROOT = Path(__file__).resolve().parents[1]
FLOOR_M = 0.008
WALL_HEIGHT_M = 0.035
EXTRACT_M = 0.09
SOCKET_GAP_M = 0.002
UPRIGHT = np.column_stack(([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]))

def side_grasp(hp, hr, roll_deg=15.0):
    """Pinch across the handle, with the wrist above the final striking face.

    Tool +X approaches approximately along hammer +X. The closing direction
    stays perpendicular to the wooden handle (+Y), unlike the flat diagonal
    pinch. A small roll avoids requiring an exactly vertical final tool axis.
    """
    b = np.deg2rad(roll_deg)
    local = np.column_stack(([np.cos(b), 0.0, np.sin(b)], [-np.sin(b), 0.0, np.cos(b)], [0.0, -1.0, 0.0]))
    er = hr @ local
    return (hp + hr @ GRASP_LOCAL_M - er @ TCP_LINK6_M, er)

def rack_parts(vertices):
    """Five independent solid colliders; the socket is genuinely hollow."""
    lower = vertices[vertices[:, 1] < vertices[:, 1].min() + WALL_HEIGHT_M + 0.001]
    low = lower.min(0)
    high = lower.max(0)
    (x0, x1) = (low[2] - SOCKET_GAP_M, high[2] + SOCKET_GAP_M)
    (y0, y1) = (low[0] - SOCKET_GAP_M, high[0] + SOCKET_GAP_M)
    t = 0.006
    z = FLOOR_M + WALL_HEIGHT_M / 2
    parts = [dict(name='base', center=[0.0, 0.0, FLOOR_M / 2], size=[0.08, 0.08, FLOOR_M])]
    for (name, x) in [('left', x0 - t / 2), ('right', x1 + t / 2)]:
        parts.append(dict(name=name, center=[x, (y0 + y1) / 2, z], size=[t, y1 - y0 + 2 * t, WALL_HEIGHT_M]))
    for (name, y) in [('front', y0 - t / 2), ('back', y1 + t / 2)]:
        parts.append(dict(name=name, center=[(x0 + x1) / 2, y, z], size=[x1 - x0, t, WALL_HEIGHT_M]))
    return (parts, dict(inner_x_m=[float(x0), float(x1)], inner_y_m=[float(y0), float(y1)], per_side_mesh_clearance_m=SOCKET_GAP_M))

def make_poses(hp, hr, bp, heading):
    (ep, er) = side_grasp(hp, hr)
    relative = attachment_from_grasp(hp, hr, ep, er)
    targets = strike_targets(bp, np.eye(3), relative, heading)
    lifted = hp + [0.0, 0.0, EXTRACT_M]
    poses = [('approach_side', ep - er[:, 0] * 0.07, er), ('grasp_handle', ep, er), ('extract_vertically', lifted - er @ relative[0], er), ('reorient_above_rack', lifted - targets['approach'][1] @ relative[0], targets['approach'][1])]
    poses += [(name, *targets[key]) for (name, key) in [('approach_block', 'approach'), ('strike_block', 'contact'), ('retreat_block', 'retreat')]]
    return (poses, relative)

def validate_candidate(screen, vertices, parts, xy=(0.21, -0.2), yaw=0.0):
    rz = Rotation.from_euler('z', yaw, degrees=True).as_matrix()
    hr = rz @ UPRIGHT
    hp = np.r_[xy, TABLE_Z + FLOOR_M - vertices[:, 1].min()]
    bp = np.r_[np.asarray(xy) + (rz @ np.array([0.0, 0.22, 0.0]))[:2], TABLE_Z + 0.007]
    (poses, relative) = make_poses(hp, hr, bp, 90.0 + yaw)
    q = np.zeros(6)
    checks = []
    for (index, (phase, p, r)) in enumerate(poses):
        tool = tool_vertices(str(screen.assets), 0.044 if index < 2 else 0.024)
        (bottom, hammer_bottom) = clearance_at_pose(p, r, tool, relative if index >= 2 else None)
        if bottom < TABLE_Z + 0.001 or (hammer_bottom is not None and hammer_bottom < TABLE_Z - 0.001):
            raise ValueError(phase + ': table clearance')
        local_tool = (tool @ r.T + p - np.r_[xy, TABLE_Z]) @ rz
        (lo, hi) = (local_tool.min(0), local_tool.max(0))
        gaps = []
        for part in parts:
            (c, half) = (np.array(part['center']), np.array(part['size']) / 2)
            gap = float(np.max(np.maximum(c - half - hi, lo - (c + half))))
            if gap < 0.001:
                raise ValueError(phase + ': conservative tool/rack bounds overlap')
            gaps.append(gap)
        q = screen.kines[1].solve(p, r, q)
        actual = screen.kines[1].fk(q)
        pe = float(np.linalg.norm(actual[:3, 3] - p))
        ae = float(Rotation.from_matrix(r @ actual[:3, :3].T).magnitude())
        if pe > 0.0005 or ae > 0.0035:
            raise ValueError(phase + ': endpoint IK accuracy')
        checks.append(dict(phase=phase, position_m=p.tolist(), rotation_matrix=r.tolist(), joints_rad=q.tolist(), position_error_m=pe, angle_error_rad=ae, tool_table_gap_m=bottom - TABLE_Z, tool_rack_separating_gap_m=min(gaps)))
    return dict(hammer_position_m=hp.tolist(), hammer_rotation_matrix=hr.tolist(), block_position_m=bp.tolist(), yaw_deg=yaw, endpoints=checks)

def build_usd(parts, target):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, PhysxSchema, Gf
    stage = Usd.Stage.CreateNew(str(target))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, '/Rack')
    stage.SetDefaultPrim(root.GetPrim())
    material = UsdShade.Material.Define(stage, '/Rack/PhysicsMaterial')
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr(0.6)
    physics.CreateDynamicFrictionAttr(0.5)
    physics.CreateRestitutionAttr(0.0)
    for part in parts:
        cube = UsdGeom.Cube.Define(stage, '/Rack/' + part['name'])
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*part['center']))
        cube.AddScaleOp().Set(Gf.Vec3f(*part['size']))
        cube.CreateDisplayColorAttr([Gf.Vec3f(0.12, 0.18, 0.24)])
        prim = cube.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        physx_collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        physx_collision.CreateRestOffsetAttr(-0.001).Set(-0.001)
        physx_collision.CreateContactOffsetAttr(0.002).Set(0.002)
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material, materialPurpose='physics')
    stage.GetRootLayer().Save()

def preview(vertices, parts, candidate, target):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    (fig, ax) = plt.subplots(figsize=(6, 7))
    hp = np.array(candidate['hammer_position_m'])
    hr = np.array(candidate['hammer_rotation_matrix'])
    world = vertices @ hr.T + hp
    ax.scatter((world[:, 1] - hp[1]) * 1000, (world[:, 2] - TABLE_Z) * 1000, s=0.4, color='#9b7045', rasterized=True)
    head = vertices[:, 1] > 0.075
    ax.scatter((world[head, 1] - hp[1]) * 1000, (world[head, 2] - TABLE_Z) * 1000, s=0.6, color='#b82020', rasterized=True)
    for part in parts:
        (c, size) = (np.array(part['center']) * 1000, np.array(part['size']) * 1000)
        ax.add_patch(Rectangle((c[1] - size[1] / 2, c[2] - size[2] / 2), size[1], size[2], facecolor='#344b60', alpha=0.45, edgecolor='#122737'))
    grasp = hp + hr @ GRASP_LOCAL_M
    gz = (grasp[2] - TABLE_Z) * 1000
    ax.annotate('Side pinch at exposed wood', xy=(0, gz), xytext=(-125, gz + 35), arrowprops=dict(arrowstyle='->'))
    ax.annotate('Extract 90 mm before rotating', xy=(0, gz + 90), xytext=(0, gz), arrowprops=dict(arrowstyle='->'), rotation=90, ha='left')
    ax.axhline(0, color='#503625')
    ax.set(xlabel='Side view offset (mm)', ylabel='Height above official table (mm)', title='T05 upright hammer rack — offline prototype', xlim=(-150, 115), ylim=(-5, 240))
    ax.set_aspect('equal')
    fig.tight_layout()
    fig.savefig(target, dpi=170)
    plt.close(fig)

def main():
    from pxr import Usd, UsdGeom
    source = ROOT / 'assets/variants/hammer_red_head_130/00000/object.usdz'
    stage = Usd.Stage.Open(str(source))
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath('/World/collision'))
    matrix = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim()))
    raw = np.asarray(mesh.GetPointsAttr().Get())
    vertices = (np.c_[raw, np.ones(len(raw))] @ matrix)[:, :3]
    (parts, socket) = rack_parts(vertices)
    screen = LayoutReachabilityScreen(_public_path('${ROBODOJO_ROOT}'))
    candidates = [validate_candidate(screen, vertices, parts)]
    for (x, y, yaw) in [(0.2, -0.21, -5.0), (0.22, -0.21, 5.0), (0.2, -0.19, 5.0), (0.22, -0.19, -5.0)]:
        candidates.append(validate_candidate(screen, vertices, parts, (x, y), yaw))
    out = ROOT / 'assets/variants/hammer_upright_rack'
    out.mkdir(parents=True, exist_ok=True)
    build_usd(parts, out / 'rack.usda')
    preview(vertices, parts, candidates[0], out / 'design.png')
    report = dict(status='offline_prototype_only', active_collector_changed=False, source_hammer_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), arm_index=1, table_z_m=TABLE_Z, rack_origin_m=[0.21, -0.2, TABLE_Z], rack_parts=parts, socket=socket, extract_before_rotation_m=EXTRACT_M, grasp_local_m=GRASP_LOCAL_M.tolist(), side_grasp_roll_deg=15.0, candidates=candidates, limitations=['Endpoint IK and conservative tool/rack bounds only; no native cuRobo route validation.', 'Socket mesh clearance is not PhysX cooked-convex or settling-stability validation.', 'No initial fixed joint: physical floor and four rails must support the handle.', 'Not connected to flat-layout collector: loading, side approach, measured settled pose, rack swept-collision checks and full route preflight are required before collection.'])
    (out / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(output=str(out), candidates=len(candidates), endpoints=sum((len(c['endpoints']) for c in candidates))), indent=2))
if __name__ == '__main__':
    main()
