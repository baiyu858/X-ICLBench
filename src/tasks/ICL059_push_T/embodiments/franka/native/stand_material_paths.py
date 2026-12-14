"""Localize byte-identical MDL sources in the owned stage; no shared edits."""
import json,hashlib,os
from pathlib import Path

def apply(stage,out):
 from pxr import Sdf,Gf
 T=Path(__file__).resolve().parents[1];changes=[]
 for prim in stage.Traverse():
  if not str(prim.GetPath()).startswith('/World/CameraStand'):continue
  for attr in prim.GetAttributes():
   value=attr.Get()
   if not isinstance(value,Sdf.AssetPath):continue
   text=value.path
   if 'Materials/2023_1/Base/' in text:
    rel=text.split('Materials/2023_1/Base/',1)[1];local=T/'assets/mdl'/rel
    if not local.is_file():raise FileNotFoundError(str(local))
    attr.Set(Sdf.AssetPath(str(local)));changes.append(dict(attribute=str(attr.GetPath()),source=text,local=str(local),sha256=hashlib.sha256(local.read_bytes()).hexdigest()))
   elif text=='/home/kaslensu/Desktop/textures/Image_0.png':
    candidate=T/'assets/stand/Image_0.png'
    if candidate.is_file():
     attr.Set(Sdf.AssetPath(str(candidate)));changes.append(dict(attribute=str(attr.GetPath()),source=text,local=str(candidate),sha256=hashlib.sha256(candidate.read_bytes()).hexdigest()))
    elif (T/'reports/user_exceptions.json').is_file():
     authorization=json.loads((T/'reports/user_exceptions.json').read_text())
     assert any(e['asset']==text for e in authorization['exceptions'])
     disconnected=[]
     for consumer in stage.Traverse():
      if not str(consumer.GetPath()).startswith('/World/CameraStand'):continue
      for input_attr in consumer.GetAttributes():
       connections=input_attr.GetConnections()
       if input_attr.GetName()=='inputs:normal' and any(str(c).startswith(str(prim.GetPath())+'.') for c in connections):
        input_attr.ClearConnections();input_attr.Set(Gf.Vec3f(0,0,1));disconnected.append(str(input_attr.GetPath()))
     attr.Set(Sdf.AssetPath(''))
     changes.append(dict(attribute=str(attr.GetPath()),source=text,action='authorized missing normal map ignored',disconnected_normal_inputs=disconnected,authorization=authorization['authorization']))
    else:raise FileNotFoundError('Unresolved original stand normal texture '+text)
 (out/'stand_material_path_mapping.json').write_text(json.dumps(changes,indent=2));return changes
