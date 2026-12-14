"""Audit all 150 published episodes and the source-to-delivery mapping."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time

from publish_episode import SSH, HOST, ROOT

B = Path(__file__).resolve().parents[1]

REMOTE = r'''
import hashlib,json,os,pathlib,sys,time
x=json.load(sys.stdin);root=pathlib.Path(x['root']);counts={'clean':0,'hard':0};durations=[];total_bytes=0;total_files=0
assert root==pathlib.Path('/nas/ouziyi/datasets/sim_franka/ICL030_classify_objects_bins') and not root.is_symlink()
for row in x['rows']:
 p=root/row['output'];assert p.is_dir() and not p.is_symlink(),str(p)
 actual={}
 for base,dirs,names in os.walk(p,followlinks=False):
  assert not any((pathlib.Path(base)/n).is_symlink() for n in dirs+names),base
  for name in names:
   f=pathlib.Path(base)/name;actual[str(f.relative_to(p))]=f.stat().st_size
 expected=row['files'];assert set(actual)==set(expected),(row['output'],'file set')
 for name,meta in expected.items():assert actual[name]==meta['size'],(row['output'],name,'size')
 docs={}
 for name in ('result.json','validation.json'):
  raw=(p/name).read_bytes();assert hashlib.sha256(raw).hexdigest()==expected[name]['sha256'],(row['output'],name,'SHA256');docs[name]=json.loads(raw)
 result=docs['result.json'];validation=docs['validation.json']
 assert result['accepted'] and result['robot_task_success'] and validation['passed'],row['output']
 assert result['source_episode']==row['source'] and result['delivery_relative']==row['output'],row['output']
 assert result['source_layout_sha256']==row['source_layout_sha256'],row['output']
 assert result.get('posthoc_speedup_used') is False and result.get('object_pose_commands_after_recording_start')==0 and result.get('grasp_attachment_constraints')==0,row['output']
 duration=result['frames']/30;assert 0<duration<60 and abs(validation['duration_s']-duration)<1e-6,row['output']
 durations.append(duration);counts[row['output'].split('/')[0]]+=1;total_bytes+=sum(actual.values());total_files+=len(actual)
assert counts=={'clean':75,'hard':75},counts
for split in counts:
 assert {p.name for p in (root/split).iterdir() if p.name.startswith('episode')}=={f'episode{i:03d}' for i in range(75)},split
print(json.dumps({'passed':True,'counts':counts,'total_bytes':total_bytes,'total_files':total_files,'duration_min_s':min(durations),'duration_max_s':max(durations),'duration_mean_s':sum(durations)/len(durations),'checked_at':time.time(),'checks':'Final exact file sets/sizes, source identity/layout hash, accepted result/validation SHA256, <60s, no posthoc speedup/recording pose commands/attachments; prior per-episode full NAS SHA256 receipts checked locally.'}))
'''


def audit():
    index = json.loads((B / 'reports/delivered_index.json').read_text())
    mappings = json.loads((B / 'reports/source_delivery_mapping.json').read_text())['episodes']
    expected = {f'{s}/episode{i:03d}' for s in ('clean', 'hard') for i in range(75)}
    episodes = index['episodes']
    assert index['delivered'] == len(episodes) == 150
    assert {e['delivery_relative'] for e in episodes} == expected
    assert len(mappings) == 150
    mapping_by_case = {m['split'] + '/' + m['output_episode']: m for m in mappings}
    assert set(mapping_by_case) == expected
    rows = []
    receipt_hashes = {}
    for entry in episodes:
        case = entry['delivery_relative']
        assert entry['verified']
        mapping = mapping_by_case[case]
        assert entry['source_episode'] == mapping['split'] + '/' + mapping['source_episode']
        path = Path(entry['receipt'])
        assert path.parent == B / 'reports/nas_uploads'
        receipt = json.loads(path.read_text())
        assert receipt['status'] == 'verified' and receipt['post_publish_full_sha256']
        assert receipt['local_cleanup']['completed']
        assert not Path(receipt['local_cleanup']['attempt_removed']).exists()
        assert receipt['source_episode'] == entry['source_episode']
        assert receipt['nas_path'] == ROOT + '/' + case
        assert hashlib.sha256(json.dumps(receipt['manifest'], sort_keys=True).encode()).hexdigest() == receipt['manifest_id']
        rows.append({'output': case, 'source': entry['source_episode'],
                     'source_layout_sha256': mapping['source_layout_sha256'], 'files': receipt['manifest']})
        receipt_hashes[case] = hashlib.sha256(path.read_bytes()).hexdigest()
    began = time.monotonic()
    result = subprocess.run(SSH + [HOST, 'python3 -c ' + shlex.quote(REMOTE)],
                            input=json.dumps({'root': ROOT, 'rows': rows}), text=True,
                            capture_output=True, timeout=900)
    if result.returncode:
        raise RuntimeError('Final audit failed: ' + result.stderr[-4000:])
    report = json.loads(result.stdout)
    assert report['passed'] and report['counts'] == {'clean': 75, 'hard': 75}
    report.update(prior_full_sha256_receipts=150, local_episode_media_cleaned=True,
                  source_mapping_complete=True, receipt_sha256=receipt_hashes,
                  wall_s=time.monotonic() - began)
    (B / 'reports/final_delivery_audit.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'receipt_sha256'}), flush=True)


if __name__ == '__main__':
    audit()
