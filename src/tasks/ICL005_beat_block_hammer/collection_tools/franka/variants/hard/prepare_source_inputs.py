"""Prepare all verified source inputs without changing the live sample plan."""
import copy
import hashlib
import json
import time
from pathlib import Path

from sample_admission import T, save


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    for name in ("current_nas_metadata_sha256", "current_source_binding", "local_asset_verification"):
        assert json.loads((T / f"reports/{name}.json").read_text())["passed"]
    mapping = json.loads((T / "reports/source_output_mapping.json").read_text())
    manifest = json.loads((T / "assets/shared/manifest.json").read_text())
    live_plan = T / "configs/plan.json"
    live_plan_sha = sha(live_plan)
    hardware = Path("/autodl-fs/data/kangning/franka_config/franka.yml")
    hardware_sha = sha(hardware)
    assert hardware_sha == json.loads(live_plan.read_text())["franka_config_sha256"]
    assets_by_sha = {item["sha256"]: item["path"] for item in manifest["files"]}
    jobs = {}
    for row in mapping["rows"]:
        source = T / "source/x5" / row["source_episode"]
        if not (source / "hard_scene.json").exists():
            continue
        hard = json.loads((source / "hard_scene.json").read_text())
        if not hard["table"].get("texture_file"):
            continue
        digest = hard["applied_table"]["texture_sha256"]
        candidate = T / "assets/shared/table_textures" / (digest + ".png")
        if candidate.is_file() or digest in assets_by_sha:
            continue
        filename = hard["table"]["texture_file"]
        size = next(item["size"] for item in json.loads((source / "listing.json").read_text())["entries"]
                    if item["name"] == filename)
        jobs[digest] = dict(remote=row["source_path"] + "/" + filename, local=candidate,
                            size=size, expected=digest)
    receipts = []
    if jobs:
        from nas_read import NASRead
        from nas_batch import fetch_many
        with NASRead("/") as nas:
            receipts = fetch_many(nas, list(jobs.values()))
        save(T / "reports/all_source_texture_download_receipts.json", receipts)
    entries = []
    created = 0
    for row in mapping["rows"]:
        source = T / "source/x5" / row["source_episode"]
        original_path = source / "official_layout.json"
        assert sha(original_path) == row["source_layout_sha256"]
        original = json.loads(original_path.read_text())
        layout = copy.deepcopy(original)
        asset_mapping = []
        if row["source_episode"].startswith("hard/"):
            hard_path = source / "hard_scene.json"
            hard = json.loads(hard_path.read_text())
            catalog = source / "distractor_catalog.json"
            assert sha(catalog) == hard["catalog"]["sha256"]
            records = copy.deepcopy(hard["distractors"])
            for item in records:
                asset = item["asset"]
                old = asset["resolved_path"]
                path = Path(old)
                if not path.is_file():
                    path = Path(manifest["recovered_assets"][asset["id"]]["path"])
                assert sha(path) == asset["sha256"]
                for relative, digest in asset.get("dependencies", {}).items():
                    assert sha(Path(asset["catalog_directory"]) / relative) == digest
                asset["resolved_path"] = str(path)
                asset_mapping.append(dict(id=asset["id"], original=old, effective=str(path), sha256=asset["sha256"]))
            texture = None
            if hard["table"].get("texture_file"):
                digest = hard["applied_table"]["texture_sha256"]
                candidate = T / "assets/shared/table_textures" / (digest + ".png")
                texture = candidate if candidate.is_file() else Path(assets_by_sha[digest])
                assert sha(texture) == digest
            extra = dict(seed=hard["seed"], source_hard_scene=str(hard_path),
                         source_hard_scene_sha256=sha(hard_path), shared_clutter=records,
                         source_catalog=str(catalog), source_catalog_sha256=sha(catalog),
                         appearance=dict(seed=hard["seed"], table_style=hard["table"]["style"],
                                         light_color="native", table_appearance=hard["table"],
                                         table_texture_path=str(texture) if texture else None,
                                         dome_light=hard["lighting"][0]))
        else:
            result = json.loads((source / "result.json").read_text())
            seed = int(result["seed"])
            extra = dict(seed=seed, appearance=dict(table_style="clean", light_color="native", seed=seed))
        layout["icl005_layout"] = dict(coordinate_frame="world", source_episode=row["source_episode"], **extra)
        directory = T / "inputs/franka" / row["source_episode"]
        layout_path = directory / "layout.json"
        if layout_path.exists():
            existing = json.loads(layout_path.read_text())
            assert all(existing[key] == value for key, value in original.items()), row["source_episode"]
            assert existing["icl005_layout"] == layout["icl005_layout"], row["source_episode"]
        else:
            save(layout_path, layout)
            created += 1
        binding = directory / "source_binding.json"
        if not binding.exists():
            save(binding, dict(**row, asset_mapping=asset_mapping))
        entries.append(dict(source_episode=row["source_episode"], source_number=row["source_number"],
                            source_layout=str(original_path), source_layout_sha256=sha(original_path),
                            layout=str(layout_path), layout_sha256=sha(layout_path),
                            source_binding=str(binding), source_binding_sha256=sha(binding),
                            output_episode=row["output_episode"], action=row["action"],
                            franka_limit_s=row["franka_limit_s"]))
    assert len(entries) == 150
    assert sha(live_plan) == live_plan_sha, "Do not modify the sole controller's frozen sample plan"
    report = dict(passed=True, entries=entries, source_count=150, newly_prepared=created,
                  franka_config=str(hardware), franka_config_sha256=hardware_sha,
                  downloaded_bytes=sum(item["bytes"] for item in receipts),
                  live_sample_plan_unchanged=True, live_sample_plan_sha256=live_plan_sha,
                  dispatch_authorized=False, prepared_unix=time.time())
    save(T / "reports/all_source_input_preparation.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "entries"}))


if __name__ == "__main__":
    main()
