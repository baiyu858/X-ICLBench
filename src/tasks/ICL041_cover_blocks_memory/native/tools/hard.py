"""Shared Hard appearance with task-specific placement around the cup cluster."""
from dataclasses import asdict, replace
from itertools import product
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

from shared_runtime.clutter_selection import build_task_clutter_pool, clutter_config_for_episode, episode_split
from shared_runtime.distractor_assets import load_distractor_catalog
from shared_runtime.hard_lighting import hard_lighting_assignment
from shared_runtime.hard_quality import QualityLimits, assess_rendered_layout

ROOT = Path(__file__).resolve().parents[1]
CATALOG = Path(__import__("shared_runtime").__file__).parent / "assets/distractors/unified/catalog.json"
BATCH_SEED = 41041
TASK = "ICL041_cover_blocks_memory"
TRAIN = ("notebook","phone","coaster","banana","red_food_tongs","mango","potato","eggplant",
         "green_long_pepper","plate_pale_green","remote_control","comb","tissue_box","glasses","carrot")
EVAL = ("notebook","banana","red_food_tongs","eggplant","remote_control","glasses",
        "calculator","toy_car","plate_pale_green","stapler","screwdriver","mouse","gamepad","scissors","pencil_case")
LIMITS = QualityLimits(max_count=11, min_table_coverage=.10, contact_tolerance_m=.001)
TABLETOP_Z = .765
CLEARANCE = .013


def pool():
    return build_task_clutter_pool(TASK, train_ids=TRAIN, eval_ids=EVAL, seed=BATCH_SEED, catalog_path=CATALOG)


def project(points, camera):
    r = Rotation.from_quat(np.roll(camera.quaternion_wxyz, -1)).as_matrix()
    rays = (points - np.asarray(camera.position)) @ r
    depth = -rays[..., 2]
    safe = np.maximum(depth, .001)
    u = .5 + rays[..., 0] / safe * camera.focal_length_mm / camera.horizontal_aperture_mm
    v = .5 - rays[..., 1] / safe * camera.focal_length_mm / camera.vertical_aperture_mm
    return np.stack((u, v), axis=-1), depth


def clean_motion(slot):
    import pyarrow.parquet as pq
    ep = ROOT / "datasets/clean" / f"episode_{slot:03d}"
    paths = []
    for side in ("left", "right"):
        keys = [f"{side}_arm_joint_state_ee_pose_absolute_{i}" for i in range(3)]
        table = pq.read_table(ep / "ee_pose.parquet", columns=keys)
        paths.append(np.column_stack([table[k].to_numpy() for k in keys]))
    trajectory = [json.loads(line)["positions"] for line in (ep / "trajectory.jsonl").open()]
    cups = np.array([[row[f"cup{i}"] for i in range(3)] for row in trajectory]).reshape(-1, 3)
    return np.concatenate(paths), cups


def ring_record(centers, cups, origin):
    delta = centers - origin
    quadrants = np.bincount((delta[:, 0] >= 0).astype(int) + 2*(delta[:, 1] >= 0), minlength=4)
    hull = ConvexHull(centers)
    enclosure = np.max(cups @ hull.equations[:, :2].T + hull.equations[:, 2],axis=1)
    inside = np.all(enclosure <= .022)
    center_inside = np.all(origin @ hull.equations[:, :2].T + hull.equations[:, 2] <= 0)
    by_cup = centers[None] - cups[:,None]
    cup_angles = np.sort(np.arctan2(by_cup[...,1],by_cup[...,0]),axis=1)
    bearing_spreads = 2*np.pi-np.max(np.diff(np.c_[cup_angles,cup_angles[:,0]+2*np.pi],axis=1),axis=1)
    angles = np.sort(np.arctan2(delta[:, 1], delta[:, 0]))
    gap = np.max(np.diff(np.r_[angles, angles[0] + 2*np.pi]))
    closest = np.min(np.linalg.norm(cups[:,None] - centers[None], axis=2), axis=1)
    return dict(passed=bool(min(quadrants) >= 1 and center_inside and gap < np.pi and
                            max(closest) <= .34 and min(bearing_spreads) >= np.deg2rad(100)),
                objects_per_quadrant=quadrants.tolist(), staging_cups_in_clutter_hull=bool(inside),
                max_angular_gap_deg=float(np.degrees(gap)), closest_to_each_cup_m=closest.tolist(),
                cup_hull_margin_m=enclosure.tolist(),
                task_center_in_clutter_hull=bool(center_inside),
                bearing_spread_per_cup_deg=np.degrees(bearing_spreads).tolist())


def pack(seed, assets, bounds, table_z, task_points, camera, motion, *, prioritize_sparse_regions=False):
    rng = np.random.default_rng(seed)
    cups = task_points[:3]
    origin = task_points.mean(axis=0)
    low, high = np.asarray(bounds[:2]), np.asarray(bounds[2:])
    sample_count = 15000 if prioritize_sparse_regions else 5500
    uniform = rng.uniform(low, high, (sample_count, 2))
    delta = uniform - origin
    cup_distances = np.linalg.norm(uniform[:, None] - cups, axis=2)
    near = cup_distances.min(axis=1)
    sector = np.mod(np.floor((np.arctan2(delta[:,1],delta[:,0]) + np.pi)*4/np.pi),8).astype(int)
    quadrant = (delta[:,0]>=0).astype(int)+2*(delta[:,1]>=0)
    prepared = []
    for asset in assets:
        scale = float(rng.uniform(.99, 1.19))
        size = np.asarray(asset["size_m"]) * scale
        radius = float(np.linalg.norm(size[:2])/2)
        margin = radius + CLEARANCE
        # Axis-aligned drawing checks use actual rotated footprint corners.
        yaw = float(rng.uniform(-180,180))
        footprint = np.array(list(product((-size[0]/2,size[0]/2),(-size[1]/2,size[1]/2),(0,size[2]))))
        footprint = Rotation.from_euler("z",yaw,degrees=True).apply(footprint)
        ok = np.all((uniform >= low + margin) & (uniform <= high - margin),axis=1)
        ok &= np.min(np.linalg.norm(uniform[:,None] - task_points,axis=2),axis=1) > margin+.038
        # Keep the base and initial forearm regions out of the clutter field.
        for x in (-.30, .30):
            ok &= np.linalg.norm(uniform-[x,-.45],axis=1) > radius+.10
        for trace, clearance, below in ((motion[0],.055,table_z+size[2]+.033),
                                       (motion[1],.036,table_z+size[2]+.038)):
            trace = trace[trace[:,2] < below,:2]
            if len(trace):
                ok &= cKDTree(trace).query(uniform)[0] > margin+clearance
        indices = np.flatnonzero(ok)
        points = np.column_stack((uniform[indices],np.full(len(indices),table_z)))
        uv,depth = project(points[:,None]+footprint, camera)
        image_low,image_high=uv.min(axis=1),uv.max(axis=1)
        retained=np.maximum(0,np.minimum(image_high,.994)-np.maximum(image_low,.006))
        fraction=retained/np.maximum(image_high-image_low,1e-5)
        # The renderer still checks every asset's visible pixels and total table coverage.
        projected_fraction = .38 if prioritize_sparse_regions else .64
        visible = (np.prod(fraction, axis=1) >= projected_fraction) & np.all(depth > .035, axis=1)
        frame_area = np.zeros(sample_count)
        frame_area[indices] = retained.prod(axis=1)
        indices = indices[visible]
        if not len(indices):
            raise ValueError(f"No supported visible location for {asset['id']}")
        prepared.append((asset,scale,size,radius,yaw,indices,frame_area))
    prepared.sort(key=lambda item: len(item[-2]))
    for retry in range(120):
        chosen, counts = [], np.zeros(8,int)
        quadrants = np.zeros(4,int)
        cups_reached = np.zeros(len(cups), dtype=bool)
        projected_area = 0.
        for asset,scale,size,radius,yaw,indices,frame_area in prepared:
            allowed = indices.copy()
            for item in chosen:
                distance = np.linalg.norm(uniform[allowed]-item["position_xyz_m"][:2],axis=1)
                allowed = allowed[distance > radius+item["footprint_radius_m"]+CLEARANCE]
            if not len(allowed):
                break
            angles=sector[allowed]
            regions=quadrant[allowed]
            south_bonus=np.minimum(delta[allowed,1],0)*rng.uniform(.02,.9)
            preferred_distance = .29 if prioritize_sparse_regions else .18
            cost=(.13*counts[angles] + .09*quadrants[regions] + .48*abs(near[allowed]-preferred_distance) +
                  south_bonus + rng.uniform(0,.13 if retry<40 else .24,len(allowed)))
            if prioritize_sparse_regions:
                # Reserve positions on the camera-side edge before the densely sampled far side.
                region_weight = np.where(regions < 2, 2., 1.)
                uncovered_cups = (cup_distances[allowed] <= .34) & ~cups_reached
                cost -= .90 * ((quadrants[regions] == 0) * region_weight + uncovered_cups.sum(axis=1))
                cost += 2.0 * np.maximum(0., .24 - near[allowed])
            k = allowed[np.argmin(cost)]
            cups_reached |= cup_distances[k] <= .34
            projected_area += frame_area[k]
            counts[sector[k]] += 1
            quadrants[quadrant[k]] += 1
            chosen.append(dict(asset=asset,scale=scale,size_m=size.tolist(),yaw_deg=yaw,
                               footprint_radius_m=radius,position_xyz_m=[*uniform[k],table_z]))
        if len(chosen) == len(prepared):
            ring = ring_record(np.array([p["position_xyz_m"][:2] for p in chosen]),cups,origin)
            if ring["passed"]:
                if prioritize_sparse_regions:
                    ring["projected_clutter_bbox_area_sum"] = float(projected_area)
                return chosen, ring
    raise ValueError("Could not surround the cup cluster with visible clutter and protected motion corridors")


def apply(env, objects, source, args, output):
    from shared_runtime.hard_scene import apply_hard_scene, sample_hard_scene
    from shared_runtime.hard_scene_usd import world_bounds
    from shared_runtime.table_appearance import sample_table_appearance
    from expert import pose

    slot = source["slot"]
    config = clutter_config_for_episode(pool(),slot,catalog_path=CATALOG,clearance_m=CLEARANCE)
    catalog = load_distractor_catalog(CATALOG)
    options = {item["id"]:item for item in catalog["assets"]}
    low,high=world_bounds(env.scene_manager.stage,env.scene_manager._tables[0].prim_path)
    bounds = np.r_[low[:2],high[:2]].tolist()
    if abs(float(high[2])-TABLETOP_Z) > .002:
        raise RuntimeError(f"Unexpected native table height {high[2]}")
    if args.hard_replay:
        replay = json.loads(args.hard_replay.read_text())
        assignment = hard_lighting_assignment(slot,BATCH_SEED)
        if (replay["catalog"]["sha256"] != catalog["sha256"] or
                replay["lighting_generalization"] != assignment or
                replay["config"]["clutter_pool_sha256"] != config.clutter_pool_sha256):
            raise ValueError("Saved Hard replay does not match the approved pool or slot")
        for item in replay["distractors"]:
            asset = options[item["asset"]["id"]]
            if item["asset"]["sha256"] != asset["sha256"]:
                raise ValueError("Saved Hard asset hash differs from the approved release")
            item["asset"] = asset
        # Older ICL041 Hard runs saved a patterned style name but forced its
        # appearance to a solid native-table color. Rebuild the style from its
        # frozen seed so cloth texture is restored while all scene seeds and
        # distractor placements stay fixed.
        table = replay["table"]
        replay["table"] = sample_table_appearance(
            table["seed"], {"styles": [table["style"]]})
        if replay["table"].get("texture_file"):
            # The shared Hard layer exporter currently rebases this texture
            # under its documented legacy filename.
            replay["table"]["texture_file"] = "tablecloth.png"
        replay.pop("applied_table", None)
        replay.pop("overrides_sha256", None)
        replay.pop("status", None)
        replay["plan_sha256"] = hashlib.sha256(json.dumps(
            {key: value for key, value in replay.items() if key != "plan_sha256"},
            sort_keys=True).encode()).hexdigest()
        return apply_hard_scene(env,output,replay["seed"],episode_index=slot,batch_seed=BATCH_SEED,
            table_bounds_xy=bounds,tabletop_z=float(high[2]),protected_regions=[],config=config,
            scene_sampler=lambda seed, **kwargs: replay,preserve_failed_layer=True)
    points = np.array([pose(objects[name])[0][:2] for name in ("cup0","cup1","cup2","red","green","blue")])
    motion = clean_motion(slot)
    first = args.attempt * 20
    def search(prioritize_sparse_regions):
        placements = []
        for candidate in range(first, first + 20):
            seed = int(np.random.SeedSequence([source["seed"], BATCH_SEED, candidate]).generate_state(1)[0])
            rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
            ids = rng.choice(config.distractor_asset_ids, int(rng.integers(9, 12)), replace=False)
            try:
                clutter, surround = pack(seed, [options[k] for k in ids], bounds, float(high[2]),
                    points, env._official_scene_profile.camera, motion,
                    prioritize_sparse_regions=prioritize_sparse_regions)
            except ValueError as error:
                print(f"Hard CPU placement rejected {candidate} (sparse-region search "
                      f"{prioritize_sparse_regions}): {error}", flush=True)
                continue
            placement = candidate, seed, clutter, surround
            if not prioritize_sparse_regions:
                return placement
            placements.append(placement)
            if len(placements) == 4:
                break
        return max(placements, key=lambda item: item[3]["projected_clutter_bbox_area_sum"], default=None)
    placement = search(False)
    policy = "cup_surround_clearance_v1"
    if placement is None:
        placement = search(True)
        policy = "cup_surround_sparse_regions_v1"
    if placement is None:
        raise ValueError("No feasible Hard placement in the deterministic candidate group")
    candidate, seed, clutter, surround = placement
    def sample(scene_seed, **kwargs):
        kwargs.pop("config")
        plan = sample_hard_scene(scene_seed,config=replace(config,distractor_count=(0,0)),**kwargs)
        plan["config"] = asdict(config)
        plan["catalog"] = {key:catalog[key] for key in ("path","sha256","schema_version")}
        plan["distractors"],plan["surround"] = clutter,surround
        if plan["table"].get("texture_file"):
            plan["table"]["texture_file"] = "tablecloth.png"
        plan["placement_policy"] = policy
        plan["placement_candidate"] = candidate
        plan["plan_sha256"] = hashlib.sha256(json.dumps({k:v for k,v in plan.items() if k!="plan_sha256"},sort_keys=True).encode()).hexdigest()
        return plan
    return apply_hard_scene(env,output,seed,episode_index=slot,batch_seed=BATCH_SEED,
        table_bounds_xy=bounds,tabletop_z=float(high[2]),protected_regions=[],config=config,
        scene_sampler=sample,preserve_failed_layer=True)


class HeadEvidence:
    """Capture the real head semantic masks at the task's three stationary states."""
    def __init__(self, ep, plan, output):
        import omni.replicator.core as rep
        from isaacsim.core.utils.semantics import add_update_semantics
        from pxr import Usd
        from shared_runtime.hard_scene_usd import exact_visible_bounds, world_bounds
        self.plan = plan
        self.output = output
        self.ep = ep
        self.masks = {}
        self.evidence = {}
        stage = ep.stage
        table_path = ep.native_env.scene_manager._tables[0].prim_path
        self.labels = [f"distractor_{i:02d}" for i in range(len(plan["distractors"]))]
        contacts = []
        layer = ep.native_env._shared_hard_layer[1]
        with Usd.EditContext(stage, layer):
            def tag(path, label):
                add_update_semantics(stage.GetPrimAtPath(path), label, type_label="class")
            tag(table_path, "icl041_table")
            for name,obj in ep.native_objects.items():
                tag(obj.prim_path, "icl041_" + name)
            for label,item in zip(self.labels, plan["distractors"]):
                tag(item["prim_path"], label)
                try:
                    low,high = exact_visible_bounds(stage,item["prim_path"])
                except ValueError:
                    # The shared validated asset loader checks USD transforms and
                    # bounds even for assets with analytic primitives.
                    low,high = world_bounds(stage,item["prim_path"])
                contacts.append(dict(name=label, minimum_mesh_above_table_m=float(low[2]-TABLETOP_Z)))
        stage_bounds = [np.array(item["actual_bounds_world_m"]) for item in plan["distractors"]]
        for arm in ep.arms:
            for link in ("base_link","link1","link2","link3","link4","link5","link6","link7","link8","camera"):
                path = arm.root_path + "/" + link
                try:
                    robot_low,robot_high = world_bounds(stage,path)
                except ValueError:
                    continue
                for bounds in stage_bounds:
                    overlap = np.minimum(robot_high,bounds[1])-np.maximum(robot_low,bounds[0])
                    if np.all(overlap > .002):
                        raise ValueError(f"Initial robot/clutter overlap at {path}")
        self.contacts = contacts
        manager=ep.native_env.camera_manager
        head=manager.cameras[0][list(manager.camera_names[0]).index("cam_head")]
        self.product = rep.create.render_product(head.prim_path,tuple(head.get_resolution()))
        self.seg = rep.AnnotatorRegistry.get_annotator("semantic_segmentation",init_params={"colorize":False})
        self.seg.attach([self.product])

    def capture(self, name):
        if name in self.evidence:
            return
        payload=self.seg.get_data()
        data=np.asarray(payload["data"]).squeeze()
        if data.shape != (480,640):
            raise RuntimeError(f"Head semantic segmentation shape {data.shape}")
        labels=payload["info"]["idToLabels"]
        requested=[*self.labels,"icl041_table","icl041_red","icl041_green","icl041_blue",
                   "icl041_cup0","icl041_cup1","icl041_cup2"]
        masks={label:np.zeros(data.shape,bool) for label in requested}
        for value,entry in labels.items():
            for label in entry.get("class","").split(","):
                label=label.strip()
                if label in masks:
                    masks[label] |= data==int(value)
        self.masks.update({name+"_"+label:mask for label,mask in masks.items()})
        self.evidence[name]={label:int(mask.sum()) for label,mask in masks.items()}
        if name == "initial":
            clutter=np.logical_or.reduce([masks[label] for label in self.labels])
            usable=clutter|masks["icl041_table"]
            grid=[int(tile.sum()) for band in np.array_split(clutter,3,axis=0)
                  for tile in np.array_split(band,4,axis=1)]
            if usable.sum()<1000:
                raise ValueError("Visible table segmentation missing")
            record=dict(measurement="actual_rendered_semantic_masks",object_count=len(self.labels),
                visible_pixels_per_object={label:self.evidence[name][label] for label in self.labels},
                clutter_coverage_of_table=float(clutter.sum()/usable.sum()),
                occupied_grid_cells=sum(pixels>=50 for pixels in grid),grid_clutter_pixels=grid,
                mesh_table_contacts=self.contacts,geometry={"passed":True},
                robot_geometry={"passed":True,"method":"static link AABB clearance; live cuRobo proxies"},
                surround=self.plan["surround"])
            record["shared_quality"]=assess_rendered_layout(record,limits=LIMITS)
            (self.output/"hard_quality.json").write_text(json.dumps(record,indent=2)+"\n")
            if not record["shared_quality"]["passed"]:
                raise ValueError(f"Hard visible layout quality failed: {record['shared_quality']['issues']}")

    def observe(self, phase):
        if self.ep.frame_count == 0:
            self.capture("initial")
        elif phase == "memory_hold":
            self.capture("covered")
        elif phase == "final":
            self.capture("final")

    def finish(self):
        (self.output/"hard_head_evidence.json").write_text(json.dumps(self.evidence,indent=2)+"\n")
        np.savez_compressed(self.output/"hard_head_masks.npz",**self.masks)
        return check_task_visibility(self.evidence)

    def close(self):
        self.seg.detach([self.product.path])
        self.product.destroy()


def check_task_visibility(evidence):
    counts={}
    for color in ("red","green","blue"):
        values=[evidence[phase]["icl041_"+color] for phase in ("initial","covered","final")]
        if min(values[0],values[2])<25 or values[1]>.20*values[0]:
            raise ValueError(f"Hard head visibility sequence failed for {color}: {values}")
        counts[color]=values
    if min(evidence["initial"][f"icl041_cup{i}"] for i in range(3))<100:
        raise ValueError("Staging cups are insufficiently visible")
    return counts


def check_rgb_identity(directory):
    """Check memory colors in the actual recorded head frame inside the rendered masks."""
    from video_writer import load_pyav
    av=load_pyav(ROOT)
    with av.open(str(directory/"video.mp4")) as video:
        stream=video.streams.video[0]
        stream.codec_context.thread_count=1
        frame=next(video.decode(stream)).to_ndarray(format="rgb24").astype(np.int16)
    counts={}
    with np.load(directory/"hard_head_masks.npz") as masks:
        for i,color in enumerate(("red","green","blue")):
            pixels=frame[masks["initial_icl041_"+color]]
            dominant=pixels[:,i]-np.max(np.delete(pixels,i,axis=1),axis=1)
            counts[color]=int(np.count_nonzero(dominant>12))
    if min(counts.values())<20:
        raise ValueError(f"Initial RGB does not preserve the three memory colors: {counts}")
    return counts


def validate_episode(directory, result, slot):
    from shared_runtime.distractor_assets import file_sha256
    from shared_runtime.table_appearance import HARD_TABLE_STYLES, DENSE_CLOTH_STYLES, sample_table_appearance
    def read_local(name):
        return json.loads((directory / name).read_text())
    plan=read_local("hard_scene.json")
    quality=read_local("hard_quality.json")
    evidence=read_local("hard_head_evidence.json")
    assignment=hard_lighting_assignment(slot,BATCH_SEED)
    task_pool=pool()
    table=plan["table"]
    expected_table=sample_table_appearance(table["seed"], {"styles": [table["style"]]})
    expected_texture = "tablecloth.png" if expected_table.get("texture_file") else None
    table_ok=(table["style"] in HARD_TABLE_STYLES and
              table.get("kind")==expected_table["kind"] and
              table.get("texture_file")==expected_texture and
              table.get("base_color_rgb")==expected_table["base_color_rgb"])
    texture=table.get("texture_file")
    applied=plan.get("applied_table", {})
    if table["style"] in DENSE_CLOTH_STYLES:
        table_ok = table_ok and bool(texture) and applied.get("mapped_meshes", 0)>0 and \
            applied.get("texture_sha256")==file_sha256(directory/texture)
    else:
        table_ok = table_ok and texture is None and applied.get("mapped_meshes")==0
    if (plan["status"] != "applied" or plan["plan_sha256"] != result["hard_scene"]["plan_sha256"] or
            any(plan["lighting_generalization"][k] != v for k,v in assignment.items()) or
            not table_ok or
            abs(plan["placement"]["tabletop_z"]-TABLETOP_Z)>.002):
        raise ValueError("Hard shared lighting, tablecloth appearance or provenance mismatch")
    ids=[item["asset"]["id"] for item in plan["distractors"]]
    split=episode_split(slot)
    if (not 9<=len(ids)<=11 or len(set(ids))!=len(ids) or
            not set(ids)<=set(task_pool["pools"][split]) or
            plan["config"]["clutter_pool_sha256"]!=task_pool["pool_sha256"] or
            not plan["surround"]["passed"]):
        raise ValueError("Hard clutter policy or surrounding layout failed")
    if (file_sha256(directory/plan["overrides_file"]) != plan["overrides_sha256"] or
            file_sha256(directory/plan["catalog"]["snapshot_file"]) != task_pool["catalog_sha256"]):
        raise ValueError("Hard layer or catalog snapshot changed")
    if not assess_rendered_layout(quality,limits=LIMITS)["passed"]:
        raise ValueError("Hard semantic-mask layout acceptance failed")
    if check_task_visibility(evidence) != result["hard_head_visibility"]:
        raise ValueError("Hard scene visibility differs from capture report")
    return dict(dataset_split=split, lighting_color=assignment["color_name"], table_color=plan["table"]["style"],
                clutter_ids=ids, clutter_coverage=quality["clutter_coverage_of_table"],
                surround=plan["surround"], hard_attempt=result.get("hard_attempt",0),
                hard_seed=plan["seed"], head_object_pixels=result["hard_head_visibility"],
                initial_rgb_color_pixels=check_rgb_identity(directory))
