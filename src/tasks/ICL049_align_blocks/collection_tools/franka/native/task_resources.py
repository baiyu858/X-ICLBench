"""Task-owned inactive texture-cache cleanup with live-scene and FD exclusions."""
from pathlib import Path
import json,os,re,time
T=Path(__file__).resolve().parents[1]
def prune_inactive():
 w=json.loads((T/'runtime/worker.json').read_text());assert w['status']=='ready';pid=w['pid']
 index=json.loads((T/'reports/delivered_index.json').read_text());last=sorted(index['episodes'],key=lambda a:a['delivery_episode'])[-1]['delivery_episode'];path=T/'reports/episodes'/last/'hardware_dependency_readback.json'
 if not path.exists():path=T/'reports/sample_audit/hardware_dependency_readback.json'
 audit=json.loads(path.read_text());live={Path(x['path']).name[:64] for x in audit['active_layers_and_bound_material_assets'] if re.match(r'[0-9a-f]{64}',Path(x['path']).name)}
 live_stems={Path(x['path']).stem for x in audit['active_layers_and_bound_material_assets']}
 refs=set()
 for fd in Path(f'/proc/{pid}/fd').iterdir():
  try:refs.add(os.readlink(fd).removesuffix(' (deleted)'))
  except OSError:pass
 for line in Path(f'/proc/{pid}/maps').read_text().splitlines():
  parts=line.split(maxsplit=5)
  if len(parts)==6 and parts[5].startswith('/'):refs.add(parts[5])
 removed=[];root=T/'runtime/cache/ov/texturecache'
 for f in root.iterdir():
  if not f.is_file() or f.is_symlink():continue
  prefix=f.name[:64]
  hashed_inactive=re.fullmatch('[0-9a-f]{64}',prefix) and prefix not in live
  # The source table's original wood shader is overridden by the hard
  # appearance. Its generated maps are dispensable when absent from the
  # connected live material dependency readback.
  old_table_map=f.name.startswith(('brickbond_','fineline_','tiles_wood_','woodstrip_','versailles_','Mahogany_')) and not any(f.name.startswith(stem+'_') for stem in live_stems)
  if (hashed_inactive or old_table_map) and str(f) not in refs and f.stat().st_nlink==1:
   removed.append({'file':f.name,'bytes':f.stat().st_size});f.unlink()
 report={'time':time.time(),'last_live_scene':last,'released_bytes':sum(x['bytes'] for x in removed),'files':removed,'reason':'Inactive generated texture cache only; original assets, live prefixes, open/mapped files preserved.'}
 with (T/'reports/cache_cleanup_events.jsonl').open('a') as out:out.write(json.dumps(report)+'\n')
 return report
