"""Shared Hard application, with target-surrounding placements for ICL034."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from shapely.geometry import MultiPoint, Point

from shared_runtime.clutter_selection import CURATED_CATALOG, build_task_clutter_pool, clutter_config_for_episode
from shared_runtime.hard_lighting import build_hard_lighting_schedule
from shared_runtime.hard_scene import apply_hard_scene, sample_hard_scene
from shared_runtime.hard_scene_usd import exact_visible_bounds, world_bounds
from shared_runtime.hard_workspace import link_points
from shared_runtime.official_scene import DEFAULT_SCENE_PROFILE
from shared_runtime.x5_kinematics import X5Kinematics
from spec import ROOT, TABLE_Z, TARGETS, TASK, digest, save

TASK_ROOT = ROOT.parents[1]
CLEAN = TASK_ROOT / "datasets/clean"
HARD = TASK_ROOT / "datasets/hard"
BATCH_SEED = 340412
POOL = ROOT / "reports/clutter_pool.json"
SCHEDULE = ROOT / "reports/hard_batch_plan.json"
TRAIN = ("key", "coaster", "earbud_case", "remote_control", "comb", "notebook", "wood_block",
         "eraser", "button_green", "socket", "mandarin", "peach", "onion", "potato", "lemon")
EVAL = ("key", "coaster", "earbud_case", "notebook", "wood_block", "socket", "mandarin",
        "calculator", "toy_car", "alarm_clock", "stapler", "rubiks_cube", "mouse", "gamepad", "scissors")
EXCLUSIONS = ("screwdriver", "tape_roll", "screw", "nut")
POLICY = "icl034_surround_pickups_native_table_final"
LINK_RADIUS = .055
TABLE_MARGIN = .010
ROBOT_MARGIN = .008
OBJECT_MARGIN = .009
MIN_NEAR = .27


def freeze_batch():
    pool = build_task_clutter_pool(TASK, train_ids=TRAIN, eval_ids=EVAL, exclude_ids=EXCLUSIONS,
                                   seed=BATCH_SEED, catalog_path=CURATED_CATALOG)
    schedule = build_hard_lighting_schedule(BATCH_SEED)
    sources = []
    index = [json.loads(line) for line in (CLEAN.parent / "clean_index.jsonl").read_text().splitlines()]
    for slot, row in enumerate(index):
        sources.append({"slot": slot, "episode": row["episode"], "seed": row["seed"],
                        "layout_sha256": row["layout_sha256"]})
    assert len(sources) == 75
    schedule.update(clean_sources=sources, task=TASK, placement_policy=POLICY)
    schedule["batch_plan_sha256"] = digest(schedule)
    for path, value in ((POOL, pool), (SCHEDULE, schedule)):
        if path.exists() and json.loads(path.read_text()) != value:
            raise ValueError(f"Frozen batch changed: {path}")
        if not path.exists():
            save(path, value)


def source_for(slot):
    alternate = ROOT / f"reports/alternate_sources/slot{slot:03}"
    if alternate.is_dir():
        return alternate
    row = json.loads(SCHEDULE.read_text())["clean_sources"][slot]
    return CLEAN / row["episode"]


def trajectory_points(config, directory):
    """Densify measured link chains at approximately 15 mm spatial resolution."""
    import pyarrow.parquet as pq

    urdf = ROOT / "runtime/official_assets/Robots/x5/X5A.urdf"
    samples = []
    columns = [[f"{side}_arm_joint_states_{j}" for j in range(6)] for side in ("left", "right")]
    table = pq.read_table(directory / "joint.parquet", columns=sum(columns, []))
    for ids, robot in zip(columns, config.robot.robots):
        kine = X5Kinematics(urdf, list(robot.default_root_pos), list(robot.default_root_rot))
        joints = np.column_stack([table[name].to_numpy() for name in ids])
        points = link_points(kine, joints)
        for j in range(points.shape[1] - 1):
            a, b = points[:, j], points[:, j + 1]
            n = max(2, int(np.ceil(np.linalg.norm(b - a, axis=1).max() / .014)) + 1)
            t = np.linspace(0., 1., n)[None, :, None]
            samples.append((a[:, None] + t * (b - a)[:, None]).reshape(-1, 3))
    trace = [json.loads(line) for line in (directory / "physics_trace.jsonl").read_text().splitlines()]
    payload = {name: np.asarray([frame["props"][name] for frame in trace]) for name in TARGETS}
    return np.vstack(samples), payload


def geometry_context(layout, config, source):
    targets = {name: np.asarray(layout["Rigid"][name][0]["default_pos"][:2]) for name in TARGETS}
    box = np.asarray(layout["Articulation"]["toolbox"][0]["default_pos"][:2])
    zones = [[*(box - [.171, .102]), *(box + [.171, .13])]]
    for name, center in targets.items():
        radius = np.linalg.norm(TARGETS[name]["size"][:2]) / 2 + .008
        zones.append([*(center - radius), *(center + radius)])
    zones.append([-.070, .14, .070, .40])  # native camera stand base
    links, payload = trajectory_points(config, source)
    return targets, zones, links, payload


def shape_measure(points, targets):
    centers = np.asarray(list(targets.values()))
    delta = points[:, None] - centers[None]
    distances = np.linalg.norm(delta, axis=2)
    center = centers.mean(0)
    quadrants = ((points[:, 0] >= center[0]).astype(int) + 2 * (points[:, 1] >= center[1]).astype(int))
    hull = MultiPoint(points).convex_hull.buffer(.012)
    covered = sum(hull.covers(Point(xy)) for xy in centers)
    near = int((distances.min(1) <= MIN_NEAR).sum())
    per_target = (distances <= MIN_NEAR).sum(0)
    angular_spans = []
    for i in range(len(centers)):
        vectors = delta[distances[:, i] <= MIN_NEAR, i]
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        span = np.degrees(np.arccos(np.clip(vectors @ vectors.T, -1., 1.))).max() if len(vectors) else 0.
        angular_spans.append(float(span))
    return {"target_centers_world_m": {k: np.asarray(v).tolist() for k, v in targets.items()},
            "quadrant_counts": np.bincount(quadrants, minlength=4).tolist(),
            "near_count": near, "targets_inside_clutter_hull": covered,
            "neighbors_per_target": per_target.tolist(), "local_angular_spread_deg": angular_spans,
            "nearest_clutter_per_target_m": distances.min(0).tolist(),
            "passed": bool(len(set(quadrants)) == 4 and covered >= 3 and
                           near >= np.ceil(.60 * len(points)) and min(angular_spans) >= 38.
                           and np.max(distances.min(0)) <= .21)}


def project_in_head(xy, radius, height):
    cam = DEFAULT_SCENE_PROFILE.camera
    rot = Rotation.from_quat(np.roll(cam.quaternion_wxyz, -1)).as_matrix()
    offsets = np.asarray([[x, y, z] for x in (-radius, radius) for y in (-radius, radius)
                          for z in (TABLE_Z, TABLE_Z + height)])
    points = np.column_stack([xy, np.zeros(len(xy))])[:, None] + offsets[None]
    local = (points - cam.position) @ rot
    depth = -local[:, :, 2]
    u = .5 + local[:, :, 0] / depth * cam.focal_length_mm / cam.horizontal_aperture_mm
    v = .5 - local[:, :, 1] / depth * cam.focal_length_mm / cam.vertical_aperture_mm
    return ((u > .018) & (u < .982) & (v > .018) & (v < .982) & (depth > .03)).all(axis=1)


def make_sampler(targets, zones, links, payload, *, anchor_targets=False):
    zone = np.asarray(zones)
    trees = {}

    def nearest(points, name, cutoff, xy):
        level = int(np.ceil(cutoff / .008))
        key = (name, level)
        if key not in trees:
            low = points[points[:, 2] <= level * .008]
            trees[key] = cKDTree(low[:, :2]) if len(low) else None
        tree = trees[key]
        return tree.query(xy)[0] if tree is not None else np.full(len(xy), np.inf)

    def sample(seed, **kwargs):
        # Shared sampler owns asset selection, poses, size, appearance and fixed light quota.
        plan = sample_hard_scene(seed, **kwargs)
        table = plan["table"]
        table.update(kind="solid", texture_file=None, roughness=.78,
                     applied_policy="shared_palette_native_table_color")
        table.pop("pattern_palette_rgb", None)
        table.pop("pattern_scale_version", None)
        objects = plan["distractors"]
        rng = np.random.default_rng(np.random.SeedSequence([seed, 3404]))
        x = np.arange(-.59, .591, .012)
        y = np.arange(-.51, .481, .012)
        xy = np.column_stack([v.ravel() for v in np.meshgrid(x, y)])
        xy += rng.uniform(-.003, .003, xy.shape)
        centers = np.asarray(list(targets.values()))
        task_center = centers.mean(0)
        masks = []
        for item in objects:
            radius = item["footprint_radius_m"]
            top = TABLE_Z + item["size_m"][2]
            margin = radius + OBJECT_MARGIN
            valid = project_in_head(xy, radius, item["size_m"][2])
            from_edge = xy - np.clip(xy, kwargs["table_bounds_xy"][:2], kwargs["table_bounds_xy"][2:])
            valid &= (np.linalg.norm(from_edge, axis=1) < 1e-8)
            dist = np.linalg.norm(xy[:, None] - np.clip(xy[:, None], zone[None, :, :2], zone[None, :, 2:]), axis=2)
            valid &= (dist > margin).all(1)
            valid &= nearest(links, "links", top + LINK_RADIUS + ROBOT_MARGIN, xy) > radius + LINK_RADIUS + ROBOT_MARGIN
            for label, points in payload.items():
                payload_radius = np.linalg.norm(TARGETS[label]["size"][:2]) / 2
                threshold = top + TARGETS[label]["size"][2] / 2 + .012
                valid &= nearest(points, label, threshold, xy) > radius + payload_radius + .009
            masks.append(valid)
        quadrant = (xy[:, 0] >= task_center[0]).astype(int) + 2 * (xy[:, 1] >= task_center[1]).astype(int)
        target_dist = np.linalg.norm(xy[:, None] - centers[None], axis=2)
        near_pairs = target_dist <= MIN_NEAR
        target_nearness = target_dist.min(1)
        radii = np.asarray([item["footprint_radius_m"] for item in objects])
        order = np.argsort([mask.sum() for mask in masks])
        for attempt in range(120):
            selected = {}
            seen = set()
            if anchor_targets:
                anchor_pairs = target_dist <= .21
                scarcity = np.sum(np.asarray(masks).astype(int) @ anchor_pairs.astype(int), axis=0)
                for target in np.argsort(scarcity):
                    if selected and min(np.linalg.norm(p - centers[target]) for p in selected.values()) <= .21:
                        continue
                    choices = []
                    for index in np.argsort(radii):
                        if index in selected:
                            continue
                        valid = masks[index] & anchor_pairs[:, target]
                        for other, center in selected.items():
                            valid &= np.linalg.norm(xy - center, axis=1) > radii[index] + radii[other] + .014
                        if np.any(valid):
                            choices.append((index, np.flatnonzero(valid)))
                    if not choices:
                        break
                    index, candidates = choices[rng.integers(0, min(3, len(choices)))]
                    pos = int(rng.choice(candidates))
                    selected[index] = xy[pos]
                    seen.add(quadrant[pos])
                else:
                    choices = True
                if not choices:
                    continue
            for index in order:
                if index in selected:
                    continue
                valid = masks[index].copy()
                for other, center in selected.items():
                    valid &= np.linalg.norm(xy - center, axis=1) > radii[index] + radii[other] + .014
                loc = np.flatnonzero(valid)
                if not len(loc):
                    break
                weight = (1 + 3 * (target_nearness[loc] < MIN_NEAR)).astype(float)
                weight *= np.where(np.isin(quadrant[loc], list(seen)), 1., 3.)
                if selected:
                    used_points = np.asarray(list(selected.values()))
                    used_dist = np.linalg.norm(used_points[:, None] - centers[None], axis=2)
                    needs = np.maximum(2 - (used_dist <= MIN_NEAR).sum(0), 0)
                    weight *= 1 + near_pairs[loc] @ needs
                pos = int(rng.choice(loc, p=weight / weight.sum()))
                selected[index] = xy[pos]
                seen.add(quadrant[pos])
            else:
                points = np.asarray([selected[i] for i in range(len(objects))])
                distribution = shape_measure(points, targets)
                if not distribution["passed"]:
                    continue
                for item, center in zip(objects, points):
                    item["position_xyz_m"] = [*center.tolist(), TABLE_Z]
                plan["placement"].update(policy=POLICY, distribution=distribution,
                                         geometry_clearance_verified=True, attempts=attempt + 1)
                if anchor_targets:
                    plan["placement"]["target_anchored_sampling"] = True
                plan["plan_sha256"] = digest({k: v for k, v in plan.items() if k != "plan_sha256"})
                return plan
        raise ValueError("Could not surround all pickups with non-overlapping, reachable, visible clutter")
    return sample


def apply(env, out, seed, slot, layout, config, source):
    table = env.scene_manager._tables[0].prim_path
    stage = env.scene_manager.stage
    before = world_bounds(stage, table)
    targets, zones, links, payload = geometry_context(layout, config, source)
    options = clutter_config_for_episode(POOL, slot, catalog_path=CURATED_CATALOG,
        clearance_m=TABLE_MARGIN, max_placement_attempts=3000)
    low, high = before
    bounds = [*(low[:2] + .012), *(high[:2] - .012)]
    plan = apply_hard_scene(env, out, seed, episode_index=slot, batch_seed=BATCH_SEED,
        tabletop_z=TABLE_Z, table_bounds_xy=bounds, protected_regions=zones, config=options,
        scene_sampler=make_sampler(targets, zones, links, payload,
                                   anchor_targets=source.parent.name == "alternate_sources"),
        preserve_failed_layer=True)
    after = world_bounds(stage, table)
    if not np.allclose(before, after, atol=1e-7) or abs(after[1][2] - TABLE_Z) > .002:
        raise ValueError("Native tabletop height or geometry changed")
    save(out / "table_height_check.json", {"top_z_m": float(after[1][2]),
         "bounds_before_m": [v.tolist() for v in before], "bounds_after_m": [v.tolist() for v in after],
         "added_tablecloth_geometry": False, "texture_file": None})
    return plan
