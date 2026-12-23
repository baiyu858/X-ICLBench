"""Run one frozen ICL002 slot as a guarded physical pilot or collection retry."""
import argparse
import csv
import json

from collect_layout50 import OUT, PLAN, run_case


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--split',choices=['clean','hard'],required=True)
    parser.add_argument('--episode-id',type=int,required=True)
    parser.add_argument('--gpu',type=int,required=True)
    args = parser.parse_args()
    rows = list(csv.DictReader((PLAN/'layout50.csv').open()))
    match = [row for row in rows if row['split']==args.split and int(row['episode_id'])==args.episode_id]
    if len(match)!=1:
        raise RuntimeError('Frozen plan does not contain exactly one requested slot')
    result = run_case(match[0],args.gpu)
    print(json.dumps({'split':args.split,'episode_id':args.episode_id,'state':result,
                      'output':str(OUT/args.split/f'episode_{args.episode_id:03d}')},indent=2),flush=True)
    return 0 if result=='accepted' else 2


if __name__=='__main__':raise SystemExit(main())
