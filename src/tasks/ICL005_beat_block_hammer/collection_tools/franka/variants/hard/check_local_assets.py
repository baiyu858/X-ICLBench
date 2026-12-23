import hashlib,json,time
from pathlib import Path
T=Path(__file__).resolve().parents[1]
old=Path('/root/ljx-f/sim_migration_20261123/handoff_originals/extracted/root/autodl-tmp/ljx-f/fs_mirror/official/ICL005_beat_block_hammer/reports/asset_closure.json')
began=time.monotonic();d=json.loads(old.read_text());rows=[]
for r in d['files']:
 p=Path(r['resolved']);exists=p.is_file();h=hashlib.sha256(p.read_bytes()).hexdigest() if exists else None
 rows.append(dict(**r,current_exists=exists,current_sha256=h,passed=h==r['sha256']))
out=dict(passed=all(r['passed'] for r in rows),files=rows,elapsed_s=time.monotonic()-began,unique_bytes=d['unique_bytes'],downloaded_bytes=0,legacy_manifest=str(old),note='Local bytes checked against historical closure; current NAS scene dependency binding still required')
(T/'reports/local_asset_verification.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='files'}));print('bad',[(r['resolved'],r['current_exists']) for r in rows if not r['passed']])
