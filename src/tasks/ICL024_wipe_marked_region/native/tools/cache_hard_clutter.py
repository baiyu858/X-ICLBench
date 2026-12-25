"""Freeze just ICL024-selected shared assets and their unchanged dependencies."""
import json
from pathlib import Path
import shutil

from shared_runtime.clutter_selection import CURATED_CATALOG, build_task_clutter_pool
from shared_runtime.distractor_assets import load_distractor_catalog

from hard_wipe_scene import BATCH_SEED, DATA, EVAL, TRAIN


def main():
    source=CURATED_CATALOG.resolve()
    manifest=json.loads(source.read_text())
    wanted=set(TRAIN)|set(EVAL)
    assets=[a for a in manifest["assets"] if a["id"] in wanted]
    if {a["id"] for a in assets}!=wanted:
        raise ValueError("Frozen pool contains unregistered assets")
    target=DATA/"clutter_assets"
    target.mkdir(exist_ok=True)
    paths=set()
    for item in assets:
        paths.add(item["path"])
        paths.update(item.get("dependencies",{}))
    for name in sorted(paths):
        original=(source.parent/name).resolve()
        output=(target/name).resolve()
        if not original.is_relative_to(source.parent) or not output.is_relative_to(target):
            raise ValueError(f"Out-of-scope clutter path {name}")
        output.parent.mkdir(parents=True,exist_ok=True)
        if not output.is_file() or output.stat().st_size!=original.stat().st_size:
            temp=output.with_name(output.name+".tmp")
            shutil.copyfile(original,temp)
            temp.replace(output)
    catalog=target/"catalog.json"
    slim=dict(manifest,assets=assets,aliases={},
              original_shared_catalog=str(source))
    catalog.write_text(json.dumps(slim,indent=2)+"\n")
    load_distractor_catalog(catalog)
    pool=build_task_clutter_pool("ICL024",train_ids=TRAIN,eval_ids=EVAL,seed=BATCH_SEED,catalog_path=catalog)
    p=DATA/"clutter_pool.json"
    temp=p.with_suffix(".tmp")
    temp.write_text(json.dumps(pool,indent=2)+"\n")
    temp.replace(p)
    print(f"{len(assets)} approved assets and {len(paths)} unchanged dependency paths cached.",flush=True)


if __name__=="__main__":
    main()
