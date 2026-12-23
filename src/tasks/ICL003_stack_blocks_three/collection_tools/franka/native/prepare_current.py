import json,hashlib,time
from pathlib import Path
T=Path(__file__).resolve().parents[1]
H=Path('/root/ljx-f/sim_migration_20261123/handoff_originals/extracted/root/autodl-tmp/ljx-f/fs_mirror/official/ICL003_stack_blocks_three')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
checks=[]
for p in (T/'source/x5').glob('*/*/*'):
 if p.name=='listing.json':continue
 q=H/p.relative_to(T)
 checks.append(dict(path=str(p),historical_exists=q.is_file(),matches=q.is_file() and sha(p)==sha(q)))
report=dict(time=time.time(),files=len(checks),matched=sum(c['matches'] for c in checks),changed=[c for c in checks if not c['matches']])
(T/'reports/current_source_historical_comparison.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='changed'}));print('changed',len(report['changed']))
