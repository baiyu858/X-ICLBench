import requests,json,re,hashlib,time,threading
thread_sessions=threading.local()
from pathlib import Path
from urllib.parse import urlsplit,urljoin
from concurrent.futures import ThreadPoolExecutor
r=Path(__file__).resolve().parent.parent;target=r/'assets/shared/stand_materials';target.mkdir(exist_ok=True)
urls=json.loads((r/'reports/remote_material_dependencies.json').read_text());records={};began=time.monotonic()
def fetch(url):
 path=target/Path(urlsplit(url).path).relative_to('/')
 path.parent.mkdir(parents=True,exist_ok=True)
 if not path.exists():
  if not hasattr(thread_sessions,'session'):
   thread_sessions.session=requests.Session();thread_sessions.session.trust_env=False;thread_sessions.session.proxies={'http':'http://127.0.0.1:7781','https':'http://127.0.0.1:7781'}
  response=thread_sessions.session.get(url,timeout=(15,120));response.raise_for_status();path.write_bytes(response.content)
 return url,path,hashlib.sha256(path.read_bytes()).hexdigest()
for url,path,sha in map(fetch,urls):
 records[url]={'path':str(path),'sha256':sha,'bytes':path.stat().st_size}
 textures=re.findall(r'texture_2d\("([^"\n]+)"',path.read_text())
 with ThreadPoolExecutor(max_workers=3) as pool:
  for u,p,h in pool.map(fetch,[urljoin(url,x) for x in textures]):records[u]={'path':str(p),'sha256':h,'bytes':p.stat().st_size}
 print(url,len(textures),'textures ready',flush=True)
(r/'reports/stand_materials_localized.json').write_text(json.dumps({'complete':True,'files':records,'elapsed_s':time.monotonic()-began,'original_mdl_bytes_preserved':True},indent=2));print('all ready',len(records),flush=True)
