"""Apply shared Hard visuals while preserving ICL024's measured human layout."""
from dataclasses import asdict, replace
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from collection_config import ROOT

DATA = ROOT/"inputs/hard"
BATCH_SEED = 24024
TRAIN = ("starfruit","mandarin","peach","mango","pumpkin","green_long_pepper",
         "button_green","button_yellow","lemon","xylophone","strawberry","green_pepper",
         "potato","carrot","coaster")
EVAL = ("starfruit","mandarin","peach","mango","pumpkin","green_long_pepper",
        "button_green","xylophone","strawberry","toy_car","rubiks_cube","mouse",
        "scissors","gamepad","stapler")
PALETTE = {
    "starfruit":[.86,.71,.23],"mandarin":[.89,.39,.17],"peach":[.87,.45,.56],
    "mango":[.91,.50,.22],"pumpkin":[.92,.34,.15],"green_long_pepper":[.18,.48,.23],
    "button_green":[.21,.53,.30],"button_yellow":[.73,.54,.17],"lemon":[.91,.74,.18],
    "xylophone":[.55,.48,.48],"strawberry":[.72,.19,.18],"green_pepper":[.21,.47,.24],
    "potato":[.68,.50,.35],"carrot":[.91,.47,.19],
}


def digest(value):
    return sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def freeze_pool():
    from shared_runtime.clutter_selection import build_task_clutter_pool
    return build_task_clutter_pool("ICL024",train_ids=TRAIN,eval_ids=EVAL,seed=BATCH_SEED)


@lru_cache(maxsize=2)
def clutter_context(eval_split):
    from shared_runtime.clutter_selection import clutter_config_for_episode
    from shared_runtime.distractor_assets import load_distractor_catalog
    pool=json.loads((DATA/"clutter_pool.json").read_text())
    catalog_path=DATA/"clutter_assets/catalog.json"
    config=clutter_config_for_episode(pool,50 if eval_split else 0,catalog_path=catalog_path,
                                       clearance_m=.012,max_placement_attempts=700)
    return config,load_distractor_catalog(config.catalog_path)


def sweep_regions(episode, layout):
    cloth = layout["Rigid"][next(iter(layout["Rigid"]))][0]
    p=np.asarray(cloth["default_pos"][:2])
    span=max(cloth["physics"]["size"][:2])*.70 + .040
    protected=[np.r_[p-span,p+span]]
    for poly in layout["_icl024"]["mark_polygons_world_m"]:
        points=np.asarray(poly)
        protected.append(np.r_[points.min(0)-.13,points.max(0)+.13])
    # Use the physically executed dry-run pose track to reserve low arm and cloth transit.
    import pyarrow.parquet as pq
    ref=json.loads((episode/"result.json").read_text())
    name=("left","right")[ref["grasp_arm"]]
    cols=[f"{name}_{i}" for i in range(7)]
    poses=pq.read_table(episode/"ee_pose.parquet",columns=cols).to_pandas().to_numpy()
    for row in poses[::3]:
        if row[2] < 1.025:
            xyz=row[:3]+Rotation.from_quat(np.roll(row[3:],-1)).apply([.14,0.,0.])
            if xyz[2]<.93:
                p=xyz[:2]
                # Reserve the flexible rag's footprint around every low tool
                # waypoint. Hard props are visual-only, so spatial clearance
                # in the sampler is the barrier against rendered interpenetration.
                protected.append(np.r_[p-.13,p+.13])
    for x in (-.30,.30):
        protected.append([x-.13,-.51,x+.13,-.255])
    return np.asarray(protected).tolist()


def assign_anchors(assets, observation, offset, scale):
    if not observation:
        raise ValueError("Hard source has no reviewed clutter anchors")
    slots=np.asarray([x["xy_m"] for x in observation])*scale+offset
    colors=np.asarray([x["rgb"] for x in observation])/255.
    desired=np.asarray([PALETTE.get(a["id"],[.48,.5,.49]) for a in assets])
    rows,cols=linear_sum_assignment(np.linalg.norm(desired[:,None]-colors[None,:],axis=2))
    return {int(a):(slots[b],int(b)) for a,b in zip(rows,cols)}


def projected_candidate_mask(xy,rad,height,z,camera):
    origin=np.asarray(camera.position)
    inverse=Rotation.from_quat(np.roll(np.asarray(camera.quaternion_wxyz),-1)).as_matrix()
    hx,hy=np.broadcast_to(rad,(2,))
    corners=np.asarray(list(product((-hx,hx),(-hy,hy),(z,z+height))))
    xyz=np.column_stack([xy,np.zeros(len(xy))])[:,None]+corners
    rays=(xyz-origin)@inverse
    depth=-rays[...,2]
    safe=np.maximum(depth,1e-5)
    u=.5+rays[...,0]/safe*camera.focal_length_mm/camera.horizontal_aperture_mm
    v=.5-rays[...,1]/safe*camera.focal_length_mm/camera.vertical_aperture_mm
    return np.all((depth>.035)&(u>.008)&(u<.992)&(v>.008)&(v<.992),axis=1)


def packing(seed, assets, anchors, bounds, z, protected, camera, *, previous=None, extra_regions=None):
    # Try the largest policy first. Use the oriented model bounds so a long
    # pepper or tool can occupy a narrow part of the free table.
    for target in (.225,.205,.185,.170,.155,.140,.125,.110,.095):
        try:
            return pack_at_size(seed,assets,anchors,bounds,z,protected,camera,target,previous,extra_regions)
        except ValueError as error:
            last_error = error
    raise last_error


def pack_at_size(seed, assets, anchors, bounds, z, protected, camera, target, previous, extra_regions=None):
    rng=np.random.default_rng(np.random.SeedSequence([seed,BATCH_SEED]))
    bounds=np.asarray(bounds)
    guard=np.asarray(protected)
    random_points=rng.uniform(bounds[:2],bounds[2:],size=(2400,2))
    candidates=[]
    for index, asset in enumerate(assets):
        preferred,source_index=anchors.get(index,(None,None))
        prior=(previous or {}).get(asset["id"])
        xy=random_points
        if preferred is not None:
            xy=np.vstack([preferred,preferred+rng.normal(0.,.035,size=(160,2)),
                          preferred+rng.normal(0.,.098,size=(250,2)),xy])
        old_xy=np.asarray(prior["position_xyz_m"][:2]) if prior else None
        if old_xy is not None:
            xy=np.vstack([old_xy,old_xy+rng.normal(0.,.042,size=(180,2)),xy])
        # Keep every distractor close to its catalog size.  The previous
        # target-based expansion made several props visibly oversized beside
        # the stain and rag.  Hard collection policy requires this coefficient
        # to stay within the requested 0.9--1.1 band.
        desired=float(rng.uniform(.90,1.10))
        # Preserve source prop scale while the target can accommodate it.
        # The compact fallback may trim oversized items after the stain-size
        # band is exhausted so every selected object still fits the worktop.
        previous_scale=float(prior.get("scale",0.)) if prior else 0.
        preserve_scale=target>=.155
        scale=float(np.clip(previous_scale if preserve_scale and previous_scale else desired,
                            .90,1.10))
        dims=np.asarray(asset["size_m"])*scale
        radius=float(np.linalg.norm(dims[:2])/2)
        yaw=float(prior["yaw_deg"] if prior else rng.uniform(-180.,180.))
        half=np.abs(Rotation.from_euler("z",yaw,degrees=True).as_matrix()[:2,:2])@dims[:2]/2+.003
        inside=np.all((xy>=bounds[:2]+half+.012)&(xy<=bounds[2:]-half-.012),axis=1)
        xy=xy[inside]
        extra = (extra_regions or {}).get(asset["id"], [])
        regions = np.vstack([guard,extra]) if extra else guard
        delta=xy[:,None]-np.clip(xy[:,None],regions[:,:2],regions[:,2:])
        # Reserve the full world-space bounding box checked by the final audit.
        xy=xy[np.all(np.any(np.abs(delta)>half+.010,axis=2),axis=1)]
        if len(xy):
            xy=xy[projected_candidate_mask(xy,half,dims[2],z,camera)]
        if not len(xy):
            raise ValueError(f"No protected placement for Hard object {asset['id']}")
        cost=(np.linalg.norm(xy-preferred,axis=1) if preferred is not None else
              .15-np.minimum(np.abs(xy[:,0]),.55)*.1)
        if old_xy is not None:
            cost=.25*cost+.75*np.linalg.norm(xy-old_xy,axis=1)
        candidates.append((asset,xy,cost,scale,dims,radius,source_index,preferred,yaw,half))
    candidates.sort(key=lambda row:len(row[1])/(.01+row[5]))
    for attempt in range(48):
        placed=[]
        footprints=[]
        for asset,xy,cost,scale,dims,radius,index,anchor,yaw,half in candidates:
            valid=np.ones(len(xy),bool)
            for other_xy,other_half in footprints:
                valid &= np.any(np.abs(xy-other_xy)>other_half+half+.013,axis=1)
            choices=np.flatnonzero(valid)
            if not len(choices):
                break
            rank=cost[choices]+rng.random(len(choices))*(.005+attempt*.005)
            k=choices[np.argmin(rank)]
            footprints.append((xy[k],half))
            placed.append(dict(asset=asset,scale=scale,size_m=dims.tolist(),
                 position_xyz_m=[*xy[k].tolist(),float(z)],yaw_deg=yaw,footprint_radius_m=radius,
                 source_anchor_index=index,source_anchor_xy_m=None if anchor is None else anchor.tolist(),
                 source_anchor_displacement_m=None if anchor is None else float(np.linalg.norm(xy[k]-anchor))))
        if len(placed)==len(assets):
            return placed
    raise ValueError("Hard clutter cannot be packed outside the measured wiping workspace")


def failed_cloth_regions(output, source_id, layout):
    """Keep placement retries outside actual cloth overlap from the same layout."""
    expected = ROOT/"reports/flexible_cloth/recollect/hard"
    if output.parent.parent != expected:
        return {}
    fields = ("mark_polygons_world_m","cloth_yaw_offset_deg","cloth_translation_m")
    regions = {}
    # Read only completed failures from this episode. The canonical queue owns
    # the attempt directories and uses separate paths for in-progress captures.
    for report in output.parent.glob("try_*/result.json"):
        outcome = json.loads(report.read_text())
        fault = outcome.get("cloth_clutter_failure")
        if not fault or outcome["source_id"] != source_id:
            continue
        previous = json.loads(report.with_name("source_layout.json").read_text())
        if any(previous["_icl024"].get(key) != layout["_icl024"].get(key) for key in fields):
            continue
        bounds = fault["cloth_bounds_xy_m"]
        regions.setdefault(fault["asset_id"], []).append(bounds)
    return regions


def apply_human_hard(env,args,layout,tabletop_z):
    from shared_runtime.hard_scene import apply_hard_scene, sample_hard_scene
    from shared_runtime.hard_scene_usd import world_bounds

    human=layout["_icl024"]["source_layout"]
    metadata=layout["_icl024"]
    lighting=json.loads((DATA/"lighting_reference.json").read_text())
    config,catalog=clutter_context(args.session>=50)
    from shared_runtime.table_appearance import HARD_TABLE_STYLES, sample_table_appearance
    stage=env.scene_manager.stage
    low,high=world_bounds(stage,env.scene_manager._tables[0].prim_path)
    bounds=np.r_[low[:2],high[:2]].tolist()
    protected=sweep_regions(args.replay,layout)
    eligible={a["id"]:a for a in catalog["assets"]}
    camera=env._official_scene_profile.camera

    def sampler(seed,**kw):
        kw.pop("config")
        plan=sample_hard_scene(seed,config=replace(config,distractor_count=(0,0)),**kw)
        repair_file=args.clearance_repair
        if repair_file:
            baseline_dir=ROOT/"datasets/hard_tablecloth"/f"session_{args.session:03d}"
            baseline=json.loads((baseline_dir/"hard_scene.json").read_text())
            repair=json.loads(repair_file.read_text())
            if repair["episode"]!=args.session or baseline["source_id"]!=human["source_id"]:
                raise ValueError("Clearance repair source does not match the replay")
            distractors=baseline["distractors"]
            for move in repair["moves"]:
                item=distractors[move["item"]]
                if (item["asset"]["id"]!=move["asset"] or
                        item["position_xyz_m"]!=move["old_position"]):
                    raise ValueError("Clearance repair asset or pose differs from the delivered scene")
                item["position_xyz_m"]=move["new_position"]
                item["actual_bounds_world_m"]=move["new_bounds"]
                anchor=item["source_anchor_xy_m"]
                if anchor is not None:
                    item["source_anchor_displacement_m"]=float(np.linalg.norm(
                        np.asarray(move["new_position"][:2])-anchor))
            plan.update(table=baseline["table"], lighting_generalization=baseline["lighting_generalization"],
                        distractors=distractors,placement=baseline["placement"],
                        clearance_repair=repair["moves"])
        else:
            rng=np.random.default_rng(np.random.SeedSequence([seed,BATCH_SEED,1]))
            count=int(rng.integers(9,12))
            ids=rng.choice(config.distractor_asset_ids,count,replace=False)
            previous={}
            if args.flexible_cloth:
                baseline_dir=ROOT/"datasets/hard_tablecloth"/f"session_{args.session:03d}"
                for source in (args.replay,baseline_dir):
                    scene=source/"hard_scene.json"
                    if not scene.is_file():
                        continue
                    baseline=json.loads(scene.read_text())
                    if baseline.get("source_id")!=human["source_id"]:
                        continue
                    old_items=baseline["distractors"]
                    old_ids=[item["asset"]["id"] for item in old_items]
                    if 9<=len(old_ids)<=11 and set(old_ids)<=set(config.distractor_asset_ids):
                        ids=old_ids
                        previous={item["asset"]["id"]:item for item in old_items}
                    style=baseline["table"]["style"]
                    if style in HARD_TABLE_STYLES:
                        plan["table"]=sample_table_appearance(seed,{"styles":[style]})
                    else:
                        from shared_runtime.table_appearance import DENSE_CLOTH_STYLES
                        patterns=[style for style in HARD_TABLE_STYLES if style in DENSE_CLOTH_STYLES]
                        plan["table"]=sample_table_appearance(seed,{"styles":patterns})
                    if previous:
                        break
            assets=[dict(eligible[str(k)]) for k in ids]
            offset=np.asarray(metadata["table_anchor_xy_m"])+metadata["layout_translation_m"]
            anchors=assign_anchors(assets,human["observed_clutter"],offset,metadata["layout_scale"])
            if args.flexible_cloth:
                additional=failed_cloth_regions(args.output,human["source_id"],layout)
                # Every prop must clear the previously measured sweep. Reserving
                # only the named colliding asset can let its neighbour move
                # into the vacated space on the following trial.
                measured = [box for boxes in additional.values() for box in boxes]
                expanded = None
                if measured:
                    expanded = {item["id"]:measured for item in assets}
                    try:
                        plan["distractors"]=packing(seed,assets,anchors,bounds,tabletop_z,protected,camera,
                                                    previous=previous,extra_regions=expanded)
                        additional = expanded
                    except ValueError:
                        # Keep the original per-object exclusions if the full
                        # union cannot be packed. Every physics step is checked.
                        pass
                if not measured or additional is not expanded:
                    plan["distractors"]=packing(seed,assets,anchors,bounds,tabletop_z,protected,camera,
                                                previous=previous,extra_regions=additional)
                if additional:
                    plan["clutter_retry_regions_xy_m"]=additional
            else:
                plan["distractors"]=packing(seed,assets,anchors,bounds,tabletop_z,protected,camera)
        plan["config"]=asdict(config)
        plan["catalog"]={k:catalog[k] for k in ("path","sha256","schema_version")}
        plan["source_id"]=human["source_id"]
        plan["source_lighting_reference"]=lighting["episodes"][args.session]
        plan["observed_clutter_count"]=len(human["observed_clutter"])
        plan["placement_policy"]=("reuse_delivered_objects_except_cloth_sweep_overlaps_v1" if repair_file else
                                  "human_anchor_nearest_outside_measured_arm_and_task_v1")
        plan.pop("plan_sha256")
        plan["plan_sha256"]=digest(plan)
        return plan

    plan=apply_hard_scene(env,args.output,human["seed"],episode_index=args.session,
                          batch_seed=lighting["batch_seed"],table_bounds_xy=bounds,tabletop_z=tabletop_z,
                          protected_regions=protected,config=config,scene_sampler=sampler,
                          preserve_failed_layer=True)
    return plan


def validate_hard_manifest(directory,result):
    from shared_runtime.clutter_selection import episode_split
    path=Path(directory)
    plan=json.loads((path/"hard_scene.json").read_text())
    source=json.loads((path/"source_layout.json").read_text())["_icl024"]["source_layout"]
    expected="train" if result["session"]<50 else "eval"
    assets=plan["distractors"]
    pool=json.loads((DATA/"clutter_pool.json").read_text())
    lighting=json.loads((DATA/"lighting_reference.json").read_text())
    from shared_runtime.table_appearance import HARD_TABLE_STYLES, sample_table_appearance
    table_style=plan.get("table",{}).get("style")
    expected_table=(sample_table_appearance(plan["seed"],{"styles":[table_style]})
                    if table_style in HARD_TABLE_STYLES else None)
    if plan.get("clearance_repair"):
        base=ROOT/"datasets/hard_tablecloth"/f"session_{result['session']:03d}"
        delivered=json.loads((base/"hard_scene.json").read_text())
        expected_table=delivered["table"]
    expected_mapped_meshes=int(plan["table"]["kind"]=="pattern")
    light=plan["lighting_generalization"]
    if any(not .90 <= float(item.get("scale", -1.)) <= 1.10 for item in assets):
        raise ValueError("Hard distractor scale is outside the 0.9--1.1 policy")
    if (result.get("hard_scene",{}).get("plan_sha256")!=plan["plan_sha256"]
            or plan["status"]!="applied" or plan["source_id"]!=result["source_id"]
            or expected_table is None or plan["table"]!=expected_table
            or plan["applied_table"]["mapped_meshes"]!=expected_mapped_meshes or not 9<=len(assets)<=11
            or plan.get("source_lighting_reference")!=lighting["episodes"][result["session"]]
            or light["schedule_sha256"]!=lighting["schedule_sha256"]
            or plan["config"]["clutter_split"]!=episode_split(result["session"]) or
            plan["config"]["clutter_pool_sha256"]!=pool["pool_sha256"]
            or len({x["asset"]["id"] for x in assets})!=len(assets)
            or {x["asset"]["id"] for x in assets}-set(pool["pools"][expected])):
        raise ValueError("Invalid ICL024 Hard scene or frozen clutter pool")
    height=plan["placement"]["tabletop_z"]
    if abs(height-.765)>.001 or any(abs(x["actual_bounds_world_m"][0][2]-height)>.003 for x in assets):
        raise ValueError("A clutter asset does not rest on the common table height")
    reserved=np.asarray(plan["placement"]["protected_regions"])
    for item in assets:
        low,high=np.asarray(item["actual_bounds_world_m"])[:,:2]
        extra=plan.get("clutter_retry_regions_xy_m", {}).get(item["asset"]["id"], [])
        regions=np.vstack([reserved,extra]) if extra else reserved
        if np.any(np.all((low<regions[:,2:])&(high>regions[:,:2]),axis=1)):
            raise ValueError(f"Hard asset overlaps the reserved region: {item['asset']['id']}")
    if sha256((path/plan["overrides_file"]).read_bytes()).hexdigest()!=plan["overrides_sha256"]:
        raise ValueError("Hard USD layer digest changed")
    if sha256((path/plan["catalog"]["snapshot_file"]).read_bytes()).hexdigest()!=plan["catalog"]["sha256"]:
        raise ValueError("Hard clutter catalog digest changed")
    return plan
