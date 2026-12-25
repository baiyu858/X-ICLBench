"""Retry recording a physics episode whose deterministic dry replay passed."""
import argparse
import json
from pathlib import Path
from threading import Event
import time

from collect_clean import (
    DATA, REPORT, ROOT, admit, read, remove_rejected_media, run_child, warm_worker_cache, write,
)
from validate_clean import check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('physics',type=Path)
    parser.add_argument('dry_replay',type=Path)
    parser.add_argument('--gpu',type=int,required=True)
    parser.add_argument('--slot',type=int,default=1)
    a=parser.parse_args()
    for p in (a.physics,a.dry_replay):
        p.resolve().relative_to(ROOT)
    physics=read(a.physics/'result.json')
    replay=read(a.dry_replay/'result.json')
    if (not physics.get('success') or not replay.get('success') or not replay.get('strict_success')
            or replay['source_id']!=physics['source_id'] or replay['layout_sha256']!=physics['layout_sha256']):
        raise ValueError('a passing same-layout physics episode and dry replay are required')
    row=next(row for row in read(ROOT/'layouts/source_index.json')['episodes']
             if row['index']==physics['layout_id'])
    destination=DATA/f"episode_{row['index']:03d}"
    stop=Event()
    for attempt_number in range(3):
        if destination.exists():
            print('Already accepted',destination,flush=True)
            return
        admit(a.gpu,a.slot,stop,29000 if a.slot else 18500,42)
        warm_worker_cache(a.gpu,a.slot)
        attempt=REPORT/'recording_retries'/f"{row['index']:03d}_{time.time_ns()}_gpu{a.gpu}_s{a.slot}"
        attempt.mkdir(parents=True)
        output=attempt/'capture'
        try:
            run_child(a.gpu,a.slot,row,output,attempt/'capture.log',replay=a.physics.resolve(),record=True)
            acceptance=check(output,row)
        except Exception as exc:
            write(attempt/'failure.json',dict(error=str(exc),attempt=attempt_number+1))
            remove_rejected_media(output)
            print(attempt,exc,flush=True)
            stop.wait(30)
            continue
        acceptance.update(exit_code=0,gpu=a.gpu,slot=a.slot,
                          physics_result=str((a.physics.resolve()/'result.json').relative_to(ROOT)))
        write(output/'acceptance.json',acceptance)
        try:
            output.rename(destination)
        except OSError:
            if not (destination/'acceptance.json').exists():
                raise
        print(json.dumps(acceptance),flush=True)
        return
    raise RuntimeError('three recording retries exhausted; dry replay evidence preserved')


if __name__=='__main__':
    main()
