"""Paths and provenance rules for the collection with the original cloth appearance."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILE = os.getenv("ICL024_PROFILE","clean")
if PROFILE not in ("clean","hard"):
    raise ValueError("ICL024_PROFILE must be clean or hard")
CLEAN = ROOT / ("datasets/hard" if PROFILE=="hard" else "datasets/clean_v3")
REPORTS = ROOT / ("reports/collection_hard" if PROFILE=="hard" else "reports/collection_v3")
CATALOG = ROOT / ("inputs/hard/catalog.json" if PROFILE=="hard" else "inputs/catalog.json")
LAYOUTS = ROOT / ("inputs/hard/layouts" if PROFILE=="hard" else "layouts")
REFERENCE_INDEX = ROOT / "inputs/validated_motion_references_v3.json"
EDITION = "single_gripper_original_cloth_hard_v1" if PROFILE=="hard" else "single_gripper_original_cloth_v3"
REFERENCE_EDITION = "single_gripper_compliant_v2"
CLOTH_CATEGORY = "clean_cloth_original_visual"
CLOTH_USD = ROOT / "assets/objects/Rigid" / CLOTH_CATEGORY / "00000/object.usd"


def motion_reference(session):
    return ROOT / json.loads(REFERENCE_INDEX.read_text())[f"{session:03d}"]


def restore_cloth_layout(layout):
    if layout["_icl024"]["edition"] == REFERENCE_EDITION:
        cloth, = layout["Rigid"].pop("clean_cloth_soft")
        cloth["category"] = CLOTH_CATEGORY
        layout["Rigid"][CLOTH_CATEGORY] = [cloth]
        layout["_icl024"]["edition"] = EDITION
    return layout
