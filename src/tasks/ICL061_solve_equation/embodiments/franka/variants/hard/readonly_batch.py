"""Bounded small-file pipelining through the approved read-only SFTP gate.

All packets use ReadOnlySFTP.send/receive. Both requested and canonical paths
are checked; only canonical absolute paths within the authorized root open.
"""
import sys,posixpath,struct
sys.path.insert(0,'/root/autodl-tmp/ljx-f')
from nas_sim_readonly import ReadOnlySFTP,string,u32
def roundtrip(c,requests):
 ids=[]
 for kind,payload in requests:
  c.sequence+=1;ids.append(c.sequence);c.send(kind,payload)
 result={}
 for _ in ids:
  kind,p=c.receive();i=p.number()
  if i not in ids or i in result:raise ValueError('Unexpected or duplicate SFTP response')
  if kind==101:
   code=p.number();result[i]=(kind,code,p.string().decode(errors='replace') if code>1 else '')
  else:result[i]=(kind,p)
 return [result[i] for i in ids]
def read_many(c,paths,limit=1048576):
 if c.root!='/':raise PermissionError('Batch reader requires explicit server-readonly root')
 if len(paths)>8 or limit>1048576:raise ValueError('Bounded metadata reader exceeded')
 for p in paths:
  if not p.startswith('/') or any(x in p for x in '\0\r\n') or '..' in p.split('/'):raise PermissionError('Invalid path')
 real=roundtrip(c,[(16,string(p)) for p in paths]);resolved=[];output={};errors={}
 for path,r in zip(paths,real):
  if r[0]==101:errors[path]=r[2];continue
  if r[0]!=104 or r[1].number()!=1:raise ValueError('Expected canonical path')
  canonical=r[1].string().decode()
  if posixpath.commonpath([c.canonical_root,canonical])!=c.canonical_root:raise PermissionError('Canonical path escaped')
  resolved.append((path,canonical))
 opened=roundtrip(c,[(3,string(p)+u32(1)+u32(0)) for _,p in resolved]);handles={}
 for (path,_),r in zip(resolved,opened):
  if r[0]==101:errors[path]=r[2];continue
  if r[0]!=102:raise ValueError('Expected read-only file handle')
  handles[path]=r[1].string();output[path]=bytearray()
 active=dict(handles)
 try:
  while active:
   names=list(active);responses=roundtrip(c,[(5,string(active[p])+struct.pack('>Q',len(output[p]))+u32(min(131072,limit-len(output[p])))) for p in names])
   for path,r in zip(names,responses):
    if r[0]==101:
     if r[1]==1:del active[path];continue
     errors[path]=r[2];del active[path];continue
    if r[0]!=103:raise ValueError('Expected file data')
    chunk=r[1].string()
    if not chunk or len(chunk)>min(131072,limit-len(output[path])):raise ValueError('Invalid data length')
    output[path].extend(chunk)
    if len(output[path])==limit:raise ValueError('Small-file bound reached')
 finally:
  closed=roundtrip(c,[(4,string(h)) for h in handles.values()])
  if any(r[0]!=101 or r[1]!=0 for r in closed):raise ValueError('Close failed')
 return {p:bytes(raw) for p,raw in output.items() if p not in errors},errors
