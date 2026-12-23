from pathlib import Path
import json,hashlib,time
T=Path(__file__).resolve().parents[1];start=time.monotonic();root=Path('/autodl-fs/data/ouziyi/workspace/robodojo/shared_runtime/assets/distractors');rows=[]
for p in root.rglob('*'):
 if not p.is_file():continue
 rows.append({'path':str(p),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
(T/'reports/local_clutter_content_index.json').write_text(json.dumps(rows,indent=2));print('indexed',len(rows),'elapsed',time.monotonic()-start)
