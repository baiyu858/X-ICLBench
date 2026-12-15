from pathlib import Path
import gzip,json,hashlib,time,os
B=Path(__file__).resolve().parents[1];assert (B/'runtime/STORAGE_RELAYOUT').exists();assert not (B/'reports/resource_reservation.json').exists();rows=[]
expected={x['path']:x for n in ['SHA256SUMS.jsonl','HARD_SHA256SUMS.jsonl'] for x in map(json.loads,(B/'source/x5'/n).read_text().splitlines())}
for p in sorted((B/'source/x5').glob('*/*/layout_manifest.json')):
 if p.parent==B/'source/x5/clean/episode_000':continue
 raw=p.read_bytes();h=hashlib.sha256(raw).hexdigest();assert h==expected[str(p.relative_to(B/'source/x5'))]['sha256'];assert p.stat().st_nlink==1
 dest=p.with_suffix('.json.gz');assert not dest.exists();data=gzip.compress(raw,compresslevel=6,mtime=0);dest.write_bytes(data);assert gzip.decompress(dest.read_bytes())==raw
 rows.append({'source_path':str(p),'stored_path':str(dest),'source_bytes':len(raw),'source_sha256':h,'stored_bytes':len(data),'stored_sha256':hashlib.sha256(data).hexdigest(),'storage':'lossless gzip, original bytes reproduced exactly'});p.unlink()
for inp in (B/'inputs/franka').glob('*/*/effective_scene.json'):
 d=json.loads(inp.read_text());p=Path(d['original_manifest']);gz=p.with_suffix('.json.gz')
 if gz.exists():d['original_manifest']=str(gz);d['original_manifest_storage']='gzip_lossless';inp.write_text(json.dumps(d,indent=2))
report={'time':time.time(),'files':rows,'original_bytes':sum(r['source_bytes'] for r in rows),'stored_bytes':sum(r['stored_bytes'] for r in rows),'all_original_bytes_preserved':True};(B/'reports/source_manifest_compression.json').write_text(json.dumps(report,indent=2));print('source manifest compressed',len(rows),report['original_bytes']-report['stored_bytes'],'bytes saved')
summary_path=B/'reports/source_inventory_summary.json';summary=json.loads(summary_path.read_text());mapping={r['source_path']:r for r in rows}
for r in summary['verified_files']:
 if r['local'] in mapping:
  x=mapping[r['local']];r.update(local=x['stored_path'],local_storage='gzip_lossless',stored_sha256=x['stored_sha256'],stored_bytes=x['stored_bytes'])
summary_path.write_text(json.dumps(summary,indent=2))
