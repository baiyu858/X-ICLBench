import time,subprocess,json,sys
from pathlib import Path
B=Path(__file__).resolve().parents[1];deadline=time.monotonic()+600
while not (B/'reports/source_inventory_summary.json').exists():
 if time.monotonic()>deadline:raise TimeoutError('Source freeze did not finish; inspect transfer status')
 time.sleep(10)
for name in ['resolve_hard_assets.py','resolve_overrides.py']:
 subprocess.run([sys.executable,'-u',str(B/'code'/name)],check=True)
subprocess.run(['bash',str(B/'code/cpu.sh'),str(B/'code/finalize_assets.py')],check=True)
subprocess.run([sys.executable,str(B/'code/build_inputs.py')],check=True)
(B/'reports/preparation_complete.json').write_text(json.dumps({'status':'prepared','source_episodes':150,'assets_verified':True,'inputs_frozen':True,'time':time.time(),'physical_success_claimed':False},indent=2));print('PREPARATION_COMPLETE',flush=True)
