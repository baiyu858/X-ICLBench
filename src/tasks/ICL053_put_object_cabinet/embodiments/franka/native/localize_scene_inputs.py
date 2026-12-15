#!/usr/bin/env python3
"""Resolve source X5 asset references into this task's shared local bundle."""
import hashlib
import json
from pathlib import Path


TASK_ROOT = Path('/root/autodl-fs/ljx-f/official/ICL053_put_object_cabinet')
BUNDLE = TASK_ROOT / "assets/shared"
MANIFEST = TASK_ROOT / "inputs/franka/manifest.json"


def main():
    bundle_manifest = json.loads((BUNDLE / "manifest.json").read_text())
    effective_manifest = json.loads(MANIFEST.read_text())
    bindings = {
        row["source"]: str(BUNDLE / row["runtime_path"])
        for row in bundle_manifest["root_assets"]
    }
    paths_by_sha = {
        row["local_sha256"]: str(BUNDLE / row["runtime_path"])
        for row in bundle_manifest["root_assets"]
        if row.get("local_sha256")
    }
    records = []
    unresolved = []

    def resolve_scene(scene, case):
        randomization = scene.get("hard_randomization", {})
        hard_assets = {}
        for item in randomization.get("objects", []):
            local_path = paths_by_sha.get(item.get("asset_sha256"))
            if local_path:
                hard_assets[item.get("category")] = local_path
                hard_assets[item.get("name")] = local_path

        def walk(value, context=None, key=None):
            if key == "before":
                return value
            if isinstance(value, dict):
                return {name: walk(item, value, name) for name, item in value.items()}
            if isinstance(value, list):
                return [walk(item, context, key) for item in value]
            if not isinstance(value, str):
                return value
            if key in {"usd", "usd_path"}:
                local_path = bindings.get(value)
                if local_path is None and context:
                    local_path = paths_by_sha.get(context.get("asset_sha256"))
                    if local_path is None:
                        local_path = hard_assets.get(context.get("category"))
                if local_path is not None:
                    return local_path
                if value.startswith("/"):
                    unresolved.append({"case": case, "source": value})
                return value
            if key == "texture" and value in bindings:
                return bindings[value]
            return value

        return walk(scene)

    for profile in ("clean", "hard"):
        for path in sorted((TASK_ROOT / "inputs/franka" / profile).glob("*/effective_scene.json")):
            row = json.loads(path.read_text())
            case = row["case"]
            episode_bindings = [
                {
                    "source": asset["source"],
                    "source_sha256": asset["local_sha256"],
                    "runtime_path": str(BUNDLE / asset["runtime_path"]),
                    "roles": asset["roles"],
                }
                for asset in bundle_manifest["root_assets"]
                if case in asset["episodes"] or "shared_hardware" in asset["episodes"]
            ]
            runtime_scene = resolve_scene(row["source_scene_config"], case)
            runtime_cabinet = {
                key: value for key, value in row["cabinet"].items()
                if key != "source_usd"
            }
            runtime_scene.setdefault("objects", {})["cabinet"] = runtime_cabinet
            for obj in runtime_scene.get("objects", {}).values():
                if isinstance(obj, dict) and isinstance(obj.get("usd"), str):
                    if not Path(obj["usd"]).is_file():
                        unresolved.append({"case": case, "source": obj["usd"]})
            for obj in runtime_scene.get("hard_randomization", {}).get("objects", []):
                if isinstance(obj, dict) and isinstance(obj.get("usd"), str):
                    if not Path(obj["usd"]).is_file():
                        unresolved.append({"case": case, "source": obj["usd"]})
            row["runtime_source_scene_config"] = runtime_scene
            row["runtime_asset_bindings"] = episode_bindings
            row["status"] = "source_asset_paths_localized; runtime_scene_and_render_validation_pending"
            path.write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n")
            records.append({
                "case": case,
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            })

    effective_manifest["records"] = records
    effective_manifest["runtime_asset_paths_localized"] = not unresolved
    effective_manifest["unresolved_runtime_asset_paths"] = unresolved
    MANIFEST.write_text(json.dumps(effective_manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({
        "records": len(records),
        "profile_counts": effective_manifest["profile_counts"],
        "runtime_asset_paths_localized": not unresolved,
        "unresolved_runtime_asset_paths": unresolved,
    }, ensure_ascii=False, indent=2))
    if unresolved:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
