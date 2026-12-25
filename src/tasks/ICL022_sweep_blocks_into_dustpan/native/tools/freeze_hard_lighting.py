"""Choose a shared light schedule using color shifts observed within each source tabletop family."""
import json
from pathlib import Path

import numpy as np

from shared_runtime.hard_lighting import build_hard_lighting_schedule

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"inputs/hard"
TABLE_GROUPS = [("red_diamond",0,10),("sage_woven",11,24),("yellow_woven",25,37),
                ("warm_solid",38,51),("blue_solid",52,62),("purple_solid",63,74)]


def main():
    layouts=[json.loads((ROOT/"layouts/hard/source"/f"{i:03}.json").read_text()) for i in range(75)]
    colors=np.asarray([row["table_rgb_srgb"] for row in layouts])
    chroma=np.log(np.maximum(colors,.03))
    chroma-=chroma.mean(axis=1,keepdims=True)
    residual=np.zeros_like(chroma)
    families=[]
    for label,lo,hi in TABLE_GROUPS:
        values=chroma[lo:hi+1]
        residual[lo:hi+1]=values-np.median(values,axis=0)
        families.extend([label]*(hi-lo+1))
    residual/=max(.055,float(np.quantile(np.linalg.norm(residual,axis=1),.80)))
    residual=np.clip(residual,-1.5,1.5)
    confidence=np.linalg.norm(residual,axis=1)
    scores=np.column_stack([.27-np.minimum(confidence,1.)*.27,residual])
    code={"native":0,"red":1,"green":2,"blue":3}
    best=None
    for seed in range(22022,22022+4096):
        schedule=build_hard_lighting_schedule(seed)
        indices=[code[row["color_name"]] for row in schedule["assignments"]]
        objective=float(scores[np.arange(75),indices].sum())
        if best is None or objective>best[0]:
            best=(objective,schedule)
    objective,schedule=best
    assignments=schedule["assignments"]
    evidence=[dict(session=layouts[i]["session"],source_id=layouts[i]["source_id"],
                   tabletop_family=families[i],measured_table_rgb_srgb=colors[i].tolist(),
                   relative_chromatic_shift=residual[i].tolist(),
                   shared_light=assignments[i]["color_name"]) for i in range(75)]
    out=dict(method="shared_schedule_maximizing_within_tabletop_family_rgb_affinity",
             score=objective,batch_seed=schedule["batch_seed"],schedule_sha256=schedule["schedule_sha256"],
             shared_color_counts=schedule["color_counts"],episodes=evidence)
    (DATA/"lighting_reference.json").write_text(json.dumps(out,indent=2)+"\n")
    print(schedule["batch_seed"],schedule["color_counts"],round(objective,3))


if __name__=="__main__":
    main()
