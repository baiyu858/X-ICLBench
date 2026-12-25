import json,os,re,hashlib,time,zipfile
from pathlib import Path
from pxr import Usd,UsdUtils
R=Path(__file__).resolve().parent.parent;A=R/'assets/shared';m=json.loads((A/'manifest.json').read_text());errors=[];known=[];stages=[];checked=[]
for row in m['files']:
 p=A/row['runtime_path'];sha=hashlib.sha256(p.read_bytes()).hexdigest()
 if sha!=row['runtime_sha256']:errors.append({'file':str(p),'error':'runtime hash changed'})
 refs=[]
 if p.suffix in ['.usd','.usda','.usdc','.usdz']:
  a,b,c=UsdUtils.ExtractExternalReferences(str(p));refs=set(a+b+c)
 elif p.suffix=='.mdl':refs=set(re.findall(r'texture_\w+\s*\(\s*"([^"\n]+)"',p.read_text()))
 for ref in refs:
  if ref in ['OmniPBR.mdl','OmniGlass.mdl','gltf/pbr.mdl']:continue
  if ref=='/home/kaslensu/Desktop/textures/Image_0.png':known.append({'file':str(p),'missing_source':ref});continue
  if '://' in ref or not (p.parent/ref).is_file():errors.append({'file':str(p),'unresolved_reference':ref})
 if p.suffix=='.usdz':
  with zipfile.ZipFile(p) as z:
   if z.testzip() is not None:errors.append({'file':str(p),'error':'USDZ CRC error'})
 checked.append({'path':str(p),'sha256':sha})
for row in m['root_assets']:
 if 'runtime_path' not in row:continue
 p=A/row['runtime_path']
 if p.suffix not in ['.usd','.usda','.usdc','.usdz']:continue
 try:
  stage=Usd.Stage.Open(str(p),Usd.Stage.LoadAll)
  if stage is None or not list(stage.GetPseudoRoot().GetChildren()):raise RuntimeError('Empty stage')
  stages.append({'source':row['source'],'runtime':str(p),'composed':True})
 except BaseException as e:errors.append({'file':str(p),'error':repr(e)})
report={'passed_except_reported_source_texture':not errors,'unresolved_runtime_references':errors,'known_missing_common_source_texture':known,'checked_runtime_files':len(checked),'composed_roots':len(stages),'stages':stages,'time':time.time(),'models_downloaded':False}
(R/'reports/asset_closure_validation.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='stages'},indent=2))
if errors:raise SystemExit(1)
