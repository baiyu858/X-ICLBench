"""Verify occlusion and geometry using native head-camera segmentation."""
import json

import numpy as np

from shared_runtime.hard_quality import QualityLimits, assess_rendered_layout
from shared_runtime.hard_scene_usd import exact_visible_bounds
from spec import TABLE_Z, save

LIMITS = QualityLimits(min_count=9, max_count=11, min_table_coverage=.055,
                       min_object_pixels=55, min_occupied_grid_cells=5,
                       contact_tolerance_m=.002)


def mask_stats(env, out, plan):
    import omni.replicator.core as rep
    from pxr import Semantics, Usd, UsdGeom

    stage = env.scene_manager.stage
    table = env.scene_manager._tables[0].prim_path
    # Use class labels on actual geometry to handle references and material subsets.
    def label(path, name):
        for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
            if not prim.IsA(UsdGeom.Gprim):
                continue
            api = Semantics.SemanticsAPI.Apply(prim, "ICL034Hard")
            api.CreateSemanticTypeAttr().Set("class")
            api.CreateSemanticDataAttr().Set(name)

    label(table, "icltable")
    for i, item in enumerate(plan["distractors"]):
        label(item["prim_path"], f"iclclutter{i}")
    names = env.camera_manager.camera_names[0]
    camera = env.camera_manager.cameras[0][list(names).index("cam_head")].prim_path
    product = rep.create.render_product(camera, (640, 480), name="ICL034HardValidation")
    annotator = rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": False})
    annotator.attach([product])
    try:
        packet = {}
        for _ in range(16):
            env.sim.render()
            packet = annotator.get_data()
            if not isinstance(packet, dict) or not np.asarray(packet.get("data", [])).size:
                continue
            mapping = packet["info"].get("idToLabels", {})
            if any("iclclutter" in str(value).lower() for value in mapping.values()):
                break
        masks = np.asarray(packet["data"]).squeeze().copy()
        mapping = packet["info"]["idToLabels"]
    finally:
        annotator.detach([product.path])
        product.destroy()

    legend = {}
    for key, value in mapping.items():
        if isinstance(value, str):
            try:
                row = json.loads(value)
            except ValueError:
                row = {"class": value}
        else:
            row = value
        if isinstance(row, dict):
            for name in row.get("class", "").lower().split(","):
                name = name.strip()
                if name:
                    legend.setdefault(name, []).append(int(key))
    table_mask = np.isin(masks, legend.get("icltable", []))
    all_clutter = np.zeros_like(table_mask)
    visible = {}
    contacts = []
    for i, item in enumerate(plan["distractors"]):
        mask = np.isin(masks, legend.get(f"iclclutter{i}", []))
        visible[item["asset"]["id"]] = int(mask.sum())
        all_clutter |= mask
        low, high = exact_visible_bounds(stage, item["prim_path"])
        contacts.append({"asset": item["asset"]["id"], "minimum_mesh_above_table_m": float(low[2] - TABLE_Z),
                         "bounds_world_m": [low.tolist(), high.tolist()]})
    combined = table_mask | all_clutter
    yy, xx = np.nonzero(combined)
    if not len(yy) or not table_mask.any():
        raise ValueError(f"Head segmentation did not resolve native table, labels: {sorted(legend)}")
    ys = np.linspace(yy.min(), yy.max() + 1, 4, dtype=int)
    xs = np.linspace(xx.min(), xx.max() + 1, 5, dtype=int)
    cells = sum(int(all_clutter[a:b, c:d].sum()) >= 55
                for a, b in zip(ys[:-1], ys[1:]) for c, d in zip(xs[:-1], xs[1:]))
    record = {"measurement": "actual_rendered_semantic_masks", "object_count": len(visible),
              "clutter_coverage_of_table": float(all_clutter.sum() / combined.sum()),
              "visible_pixels_per_object": visible, "occupied_grid_cells": cells,
              "mesh_table_contacts": contacts, "geometry": {"passed": True},
              "robot_geometry": {"passed": plan["placement"]["geometry_clearance_verified"]}}
    assessment = assess_rendered_layout(record, limits=LIMITS)
    report = {**record, "assessment": assessment}
    save(out / "hard_render_quality.json", report)
    np.savez_compressed(out / "head_semantic_masks.npz", labels=masks)
    save(out / "head_semantic_labels.json", legend)
    if not assessment["passed"]:
        raise ValueError(f"Actual Hard head-camera scene rejected: {assessment['issues']}")
    return report
