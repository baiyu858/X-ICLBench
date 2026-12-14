"""CPU-only feasibility screen for the same staged layout and clutter sampler."""
import argparse
from pathlib import Path
import json
import numpy as np
from hard import BATCH_SEED,CATALOG,ROOT,clean_motion,episode_split,pack,pool
from shared_runtime.official_scene import DEFAULT_SCENE_PROFILE
from shared_runtime.distractor_assets import load_distractor_catalog

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("slots",nargs="*",type=int)
    args=p.parse_args()
    assets={a["id"]:a for a in load_distractor_catalog(CATALOG)["assets"]}
    pools=pool()["pools"]
    records=[]
    for slot in args.slots or range(75):
        d=json.loads((ROOT/f"datasets/clean/episode_{slot:03d}/layout.json").read_text())
        pts=np.array([d["actual"][n]["position"][:2] for n in ("cup0","cup1","cup2","red","green","blue")])
        motion=clean_motion(slot)
        for attempt in range(15):
            seed=int(np.random.SeedSequence([d["source"]["seed"],BATCH_SEED,attempt]).generate_state(1)[0])
            rng=np.random.default_rng(np.random.SeedSequence([seed,2]))
            ids=rng.choice(pools[episode_split(slot)],int(rng.integers(9,12)),replace=False)
            try:
                _,ring=pack(seed,[assets[i] for i in ids],[-.7,-.6,.7,.5],.765,pts,DEFAULT_SCENE_PROFILE.camera,motion)
                records.append(dict(slot=slot,attempt=attempt,ring=ring))
                break
            except ValueError:
                continue
        else:
            records.append(dict(slot=slot,attempt=None))
        print(records[-1]["slot"],records[-1]["attempt"],flush=True)
    path=ROOT/"reports/hard"/("offline_placement_subset.json" if args.slots else "offline_placement.json")
    path.write_text(json.dumps(records,indent=2)+"\n")
if __name__=="__main__":
    main()
