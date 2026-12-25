"""Measure tong-tip movement relative to the Franka hand from a recorded Isaac Sim run."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def norm(v):
    return math.sqrt(sum(x*x for x in v))


def subtract(a,b):
    return [x-y for x,y in zip(a,b)]


def mean(vectors):
    return [sum(v[i] for v in vectors)/len(vectors) for i in range(3)]


def quantile(values,p):
    values=sorted(values)
    return values[min(len(values)-1,int(p*(len(values)-1)))]


def static_metrics(rows):
    side=next(iter(rows[0]["arms"]))
    rows=rows[-min(12,len(rows)):]
    result={"frames":len(rows),"time_range_s":[rows[0]["time_s"],rows[-1]["time_s"]],"tips":{}}
    for part in ("LeftRail","RightRail"):
        vectors=[r["arms"][side]["tips_in_hand_m"][part] for r in rows]
        center=mean(vectors)
        distances=[norm(subtract(v,center)) for v in vectors]
        result["tips"][part]={"rms_m":math.sqrt(sum(x*x for x in distances)/len(distances)),"max_deviation_m":max(distances)}
    gaps=[r["arms"][side]["tip_gap_m"] for r in rows]
    result["gap_range_m"]=[min(gaps),max(gaps)]
    result["max_tip_rms_m"]=max(v["rms_m"] for v in result["tips"].values())
    result["max_tip_deviation_m"]=max(v["max_deviation_m"] for v in result["tips"].values())
    return result


def moving_metrics(rows):
    side=next(iter(rows[0]["arms"]))
    result={"frames":len(rows),"tips":{}}
    if len(rows)<7:return result
    for part in ("LeftRail","RightRail"):
        vectors=[r["arms"][side]["tips_in_hand_m"][part] for r in rows]
        residuals=[norm(subtract(vectors[i],mean(vectors[i-2:i+3]))) for i in range(2,len(vectors)-2)]
        result["tips"][part]={"high_frequency_p95_m":quantile(residuals,.95),"high_frequency_max_m":max(residuals)}
    result["max_high_frequency_p95_m"]=max(v["high_frequency_p95_m"] for v in result["tips"].values())
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace',type=Path)
    args=parser.parse_args()
    grouped=defaultdict(list)
    for line in args.trace.open():
        row=json.loads(line)
        grouped[row['phase']].append(row)
    result={"source":str(args.trace.resolve()),"static":{},"moving":{}}
    for phase in ('tool_hold_after_lift','tool_hold_open'):
        if grouped[phase]:result['static'][phase]=static_metrics(grouped[phase])
    for phase in ('raise_wide_tongs_clear_table','carry_tongs_to_targets','lift_objects_with_tongs','carry_with_spring_tongs','retreat_with_tongs'):
        if grouped[phase]:result['moving'][phase]=moving_metrics(grouped[phase])
    out=args.trace.with_name('tool_stability.json')
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
