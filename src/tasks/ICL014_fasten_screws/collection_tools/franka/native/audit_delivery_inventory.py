"""Audit current NAS deliveries; only write final audit when all150 exist."""
from pathlib import Path
import argparse
import hashlib
import json
import shlex
import statistics
import time
from publish_episode import SSH, HOST, ROOT, run_transport

B = Path(__file__).resolve().parents[1]

REMOTE = r'''
import pathlib,sys,json,hashlib,concurrent.futures
x=json.load(sys.stdin);root=pathlib.Path('/nas/ouziyi/datasets/sim_franka/ICL014_fasten_screws')
def audit(item):
 rel,expected=item;directory=root/rel;assert directory.is_dir() and not directory.is_symlink()
 actual={}
 for p in directory.rglob('*'):
  assert not p.is_symlink(),str(p)
  if p.is_file():actual[str(p.relative_to(directory))]=p.stat().st_size
 assert actual=={k:v['size'] for k,v in expected['manifest'].items()},rel
 for name in ('result.json','validation.json','effective_scene.json','layout.json','modalities.json','storage_validation.json'):
  if name in expected['manifest']:assert hashlib.sha256((directory/name).read_bytes()).hexdigest()==expected['manifest'][name]['sha256'],rel+'/'+name
 result=json.loads((directory/'result.json').read_text());validation=json.loads((directory/'validation.json').read_text())
 assert result.get('accepted') and result['status']=='completed' and validation['passed'],rel
 assert result['delivery_relative']==rel and result['source_episode']==expected['source_episode']
 assert 60<=validation['frames']<=2400 and validation['duration_s']<=80
 return {'delivery':rel,'source':result['source_episode'],'files':len(actual),'bytes':sum(actual.values()),'frames':validation['frames'],'duration_s':validation['duration_s'],'current_all_file_names_sizes_verified':True,'critical_JSON_SHA256_verified':True,'prior_all_file_SHA256_verified':True}
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:rows=list(executor.map(audit,x['episodes'].items()))
present={s+'/'+p.name for s in ('clean','hard') for p in (root/s).glob('episode[0-9][0-9][0-9]') if p.is_dir()}
assert present==set(x['episodes']),{'unexpected':list(present-set(x['episodes'])),'missing':list(set(x['episodes'])-present)}
print(json.dumps({'rows':rows,'present_count':len(present),'unexpected_formal_deliveries':[]}))
'''


def main(require_complete=False):
    mapping = json.loads((B / 'reports/source_delivery_mapping.json').read_text())
    assert mapping['count'] == 150
    by_delivery = {row['delivery']: row for row in mapping['episodes']}
    assert len(by_delivery) == 150
    episodes = {}
    receipt_sha = {}
    for path in (B / 'reports/nas_uploads').glob('*.json'):
        receipt = json.loads(path.read_text())
        if not (receipt.get('status') == 'verified' and receipt.get('post_publish_full_sha256') and
                receipt.get('local_cleanup', {}).get('completed')):
            continue
        rel = receipt['split'] + '/' + receipt['episode']
        assert rel not in episodes and rel in by_delivery
        assert receipt['source_episode'] == by_delivery[rel]['source']
        assert receipt['nas_path'] == ROOT + '/' + rel
        assert hashlib.sha256(json.dumps(receipt['manifest'], sort_keys=True).encode()).hexdigest() == receipt['manifest_id']
        episodes[rel] = {'manifest': receipt['manifest'], 'source_episode': receipt['source_episode']}
        receipt_sha[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    if require_complete:
        assert len(episodes) == 150, 'Final audit requires all150verified cleaned receipts'
    response = run_transport(SSH + [HOST, 'python3 -c ' + shlex.quote(REMOTE)],
                             input=json.dumps({'episodes': episodes}), timeout=1200)
    assert response.returncode == 0, response.stderr[-3000:]
    proof = json.loads(response.stdout)
    rows = proof['rows']
    durations = [row['duration_s'] for row in rows]
    output = {'time': time.time(), 'task': 'ICL014_fasten_screws', 'target': 150,
              'delivered': len(rows), 'complete': len(rows) == 150,
              'split_counts': {split: sum(row['delivery'].startswith(split + '/') for row in rows)
                               for split in ('clean', 'hard')},
              'duration_s': {'min': min(durations), 'max': max(durations), 'mean': statistics.mean(durations)},
              'source_output_mapping_verified': True, 'receipt_sha256': receipt_sha,
              'NAS_current_manifest_and_critical_JSON_hashes_verified': True,
              'each_receipt_prior_full_NAS_SHA256_before_cleanup_verified': True,
              'rows': rows, 'remaining': sorted(set(by_delivery) - set(episodes))}
    destination = B / 'reports' / ('final_delivery_audit.json' if output['complete'] else 'current_delivery_audit.json')
    temporary = destination.with_suffix('.tmp')
    temporary.write_text(json.dumps(output, indent=2))
    temporary.replace(destination)
    print(json.dumps({k: v for k, v in output.items() if k not in ('receipt_sha256', 'rows')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--require-complete', action='store_true')
    main(parser.parse_args().require_complete)
