"""Pre-execution checks against the unchanged, concave native dustbin mesh.

The primary planner's straight-wall proxies cannot represent the tapered cavity.
This independent filter retains that cavity and checks robot and held payloads.
"""

from pathlib import Path
from functools import lru_cache
import hashlib
import numpy as np

MESH_SHA256 = "ffb17b4b64a589ad7e3e5bf5be372320dcd727f03de62f6d7b1c8fe4cdf399c4"
MARGIN_M = 0.003


@lru_cache(maxsize=1)
def mesh_arrays():
    path = Path(__file__).resolve().parents[2] / "assets/collision/dustbin_native.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != MESH_SHA256:
        raise RuntimeError("Native dustbin collision mesh integrity failure")
    with np.load(path, allow_pickle=False) as data:
        return data["vertices"].copy(), data["faces"].copy()


class NativeBin:
    def __init__(self, center, rotation, scale):
        import fcl

        self.fcl = fcl
        vertices, faces = mesh_arrays()
        vertices = vertices * np.asarray(scale)
        mesh = fcl.BVHModel()
        mesh.beginModel(len(vertices), len(faces))
        mesh.addSubModel(vertices, faces)
        mesh.endModel()
        self.obj = fcl.CollisionObject(
            mesh, fcl.Transform(np.asarray(rotation), np.asarray(center))
        )
        world = vertices @ np.asarray(rotation).T + center
        self.low = world.min(0)
        self.high = world.max(0)
        self.request = fcl.CollisionRequest(num_max_contacts=1, enable_contact=False)
        self.distance_request = fcl.DistanceRequest()

    def broad(self, center, rotation, half):
        extent = np.abs(rotation) @ np.asarray(half) + MARGIN_M
        return bool(
            np.all(center + extent >= self.low) and np.all(center - extent <= self.high)
        )

    def blocked(self, obj):
        fcl = self.fcl
        if fcl.collide(obj, self.obj, self.request, fcl.CollisionResult()):
            return True
        return (
            fcl.distance(obj, self.obj, self.distance_request, fcl.DistanceResult())
            <= MARGIN_M
        )

    def cylinder_blocked(self, center, rotation, radius, length):
        if not self.broad(np.asarray(center), rotation, [radius, radius, length / 2]):
            return False
        fcl = self.fcl
        return self.blocked(
            fcl.CollisionObject(
                fcl.Cylinder(radius, length), fcl.Transform(rotation, center)
            )
        )


def native_bin(ep):
    signature = tuple(
        np.r_[ep.bin_center, np.asarray(ep.bin_rotation).ravel(), ep.bin_scale]
    )
    if getattr(ep, "_native_bin_signature", None) != signature:
        ep._native_bin_mesh = NativeBin(ep.bin_center, ep.bin_rotation, ep.bin_scale)
        ep._native_bin_signature = signature
    ep.result["native_bin_mesh_clearance"] = dict(
        mesh_sha256=MESH_SHA256,
        geometry="native_concave_collision_triangles_including_taper_and_floor",
        scene_scale=np.asarray(ep.bin_scale).tolist(),
        query_clearance_m=MARGIN_M,
        max_sample_displacement_m=MARGIN_M / 2,
    )
    return ep._native_bin_mesh


def correction(arm):
    q = arm.robot.get_joint_positions()[arm.arm]
    p, r = arm.pose()
    actual = np.eye(4)
    actual[:3, 3] = p
    actual[:3, :3] = r
    return actual @ np.linalg.inv(arm.kine.fk(q))


def samples(path, reach, check_budget):
    rows = np.asarray(path, float)
    if rows.ndim != 2 or not len(rows) or not np.isfinite(rows).all():
        raise RuntimeError("Invalid native-bin clearance route")
    stride = MARGIN_M / (2 * max(float(reach), 1.0))
    previous = rows[0]
    count = 0
    for current in rows:
        ticks = max(1, int(np.ceil(np.abs(current - previous).sum() / stride)))
        for f in np.arange(1, ticks + 1) / ticks:
            if count % 32 == 0:
                check_budget()
            count += 1
            yield previous + f * (current - previous)
        previous = current


def verify_robot(ep, arm, path, phase):
    from .hard_clutter_clearance import complete_robot_model

    world = native_bin(ep)
    fcl = world.fcl
    model = complete_robot_model(ep)
    mesh = ep.self_mesh_clearance
    fix = correction(arm)
    count = 0
    # Open-jaw geometry and native visible camera housings remain conservative.
    indices = {}
    parts = []
    for name, center, rotation, half in model.boxes:
        index = indices.get(name, 0)
        indices[name] = index + 1
        key = (name, index)
        if key in mesh.objects:
            parts.append(
                (name, center, rotation, half, mesh.objects[key], mesh.local[key])
            )
        else:
            local = np.eye(4)
            local[:3, 3] = center
            local[:3, :3] = rotation
            parts.append(
                (
                    name,
                    center,
                    rotation,
                    half,
                    fcl.CollisionObject(fcl.Box(*(2 * half))),
                    local,
                )
            )
    for q in samples(path, model.reach, ep.check_time_budget):
        frames = model.frames(q, arm.kine.base)
        count += 1
        for name, center, rotation, half, obj, local in parts:
            frame = fix @ frames[name]
            c = frame[:3, :3] @ center + frame[:3, 3]
            r = frame[:3, :3] @ rotation
            if not world.broad(c, r, half):
                continue
            pose = frame @ local
            obj.setTransform(fcl.Transform(pose[:3, :3], pose[:3, 3]))
            if world.blocked(obj):
                raise RuntimeError(
                    f"{phase}: native tapered dustbin intersects robot {name} (3 mm clearance)"
                )
    ep.result.setdefault("native_bin_robot_checks", []).append(
        dict(arm=arm.index, phase=phase, samples=count, passed=True)
    )


def verify_payload(ep, arm, label, path, offset, relative, phase):
    world = native_bin(ep)
    fix = correction(arm)
    shape = ep.target_collision_envelopes[label]
    radius = shape["radius_m"]
    length = shape["z_high_m"] - shape["z_low_m"]
    local = np.array([0.0, 0.0, (shape["z_high_m"] + shape["z_low_m"]) / 2])
    count = 0
    reach = (
        ep.open_hand_clearance.reach
        + np.linalg.norm(offset)
        + np.linalg.norm(local)
        + length / 2
        + radius
    )
    for q in samples(path, reach, ep.check_time_budget):
        tool = fix @ arm.kine.fk(q)
        rotation = tool[:3, :3] @ relative
        center = tool[:3, 3] + tool[:3, :3] @ offset + rotation @ local
        count += 1
        if world.cylinder_blocked(center, rotation, radius, length):
            raise RuntimeError(
                f"{phase}: carried {label} intersects native tapered dustbin (3 mm clearance)"
            )
    ep.result.setdefault("native_bin_payload_checks", []).append(
        dict(label=label, phase=phase, samples=count, passed=True)
    )


def verify_tool_pose(ep, tool, phase):
    """Reject impossible palm/jaw/camera endpoints before spending native IK time.

    The goal is the native link6 frame. Distal links have fixed transforms or
    the same conservative fully-open jaw position used by the full path check.
    The accepted endpoint still requires the complete arm/payload route checks.
    """
    from .hard_clutter_clearance import complete_robot_model

    world = native_bin(ep)
    fcl = world.fcl
    model = complete_robot_model(ep)
    frames = model.frames(np.zeros(6), np.eye(4))
    inverse = np.linalg.inv(frames["link6"])
    mesh = ep.self_mesh_clearance
    indices = {}
    for name, center, rotation, half in model.boxes:
        index = indices.get(name, 0)
        indices[name] = index + 1
        if name not in ("link6", "link7", "link8", "camera_base", "camera"):
            continue
        frame = tool @ inverse @ frames[name]
        c = frame[:3, :3] @ center + frame[:3, 3]
        r = frame[:3, :3] @ rotation
        if not world.broad(c, r, half):
            continue
        key = (name, index)
        if key in mesh.objects:
            obj = mesh.objects[key]
            pose = frame @ mesh.local[key]
        else:
            obj = fcl.CollisionObject(fcl.Box(*(2 * half)))
            pose = np.eye(4)
            pose[:3, 3] = c
            pose[:3, :3] = r
        obj.setTransform(fcl.Transform(pose[:3, :3], pose[:3, 3]))
        if world.blocked(obj):
            raise RuntimeError(
                f"{phase}: native tapered dustbin blocks {name} endpoint (3 mm clearance)"
            )
