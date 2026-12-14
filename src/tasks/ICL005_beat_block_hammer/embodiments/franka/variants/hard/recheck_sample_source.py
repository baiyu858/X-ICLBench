"""Reread this pilot's exact current NAS source before a new physical run."""
import hashlib
import json
import re
import time
from pathlib import Path

from nas_read import NASRead
from nas_batch import fetch_many
from refresh_inventory import clock
from sample_admission import T, save


def main():
    source = 'hard/episode007'
    row = next(r for r in json.loads((T/'reports/source_output_mapping.json').read_text())['rows'] if r['source_episode'] == source)
    directory = T/'reports/retry_source_check'/time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())
    counts = {}
    with NASRead('/') as nas:
        for kind in ('sim','sim_franka'):
            for split in ('clean','hard'):
                root=f'/nas/ouziyi/datasets/{kind}/ICL005_beat_block_hammer/{split}'
                listing=nas.list(root,1000)
                counts[kind+'/'+split]=sum(e.get('directory',False) and re.fullmatch(r'(?:ep_|episode_|episode|epiosde)\d{3}',e['name']) is not None for e in listing['entries'])
                if kind=='sim_franka' and split=='hard':
                    assert not any(e['name']=='episode_007' for e in listing['entries']),'New output already exists; do not overwrite it'
        listing=nas.list(row['source_path'],1000)
        files={e['name']:e for e in listing['entries']}
        jobs=[]
        for name in ('official_layout.json','hard_scene.json','distractor_catalog.json','result.json'):
            local=T/'source/x5'/source/name
            expected=hashlib.sha256(local.read_bytes()).hexdigest()
            jobs.append(dict(remote=row['source_path']+'/'+name,local=directory/name,size=files[name]['size'],expected=expected))
        receipts=fetch_many(nas,jobs)
        measured=clock(nas,row['source_video']['path'],files['video.mp4']['size'])
    assert measured['moov_sha256']==row['source_video']['moov_sha256'] and measured['duration_s']==row['source_video']['duration_s']
    report=dict(passed=True,source=source,source_path=row['source_path'],counts=counts,source_video=measured,
                franka_limit_s=measured['duration_s']+4,metadata_receipts=receipts,verified_unix=time.time())
    save(T/'reports/retry_source_current.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='metadata_receipts'},ensure_ascii=False))


if __name__=='__main__':main()
