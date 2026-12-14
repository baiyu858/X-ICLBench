"""Read actual MP4 time tables over the approved read-only SFTP protocol."""
import json,struct,sys,time,hashlib,os
from pathlib import Path
sys.path.insert(0,'/root/autodl-tmp/ljx-f')
from nas_sim_readonly import ReadOnlySFTP,string,u32
from nas_batch import batch,checked_paths
T=Path(__file__).resolve().parents[1]
def boxes(data,start=0,end=None):
 end=len(data) if end is None else end
 while start+8<=end:
  n,k=struct.unpack_from('>I4s',data,start);h=8
  if n==1:n=struct.unpack_from('>Q',data,start+8)[0];h=16
  if n==0:n=end-start
  if n<h or start+n>end:raise ValueError('Incomplete MP4 atom '+str((k,n,start,end)))
  yield k,data[start+h:start+n]
  start+=n

def parse(moov):
 movie=None;tracks=[]
 for k,d in boxes(moov):
  if k==b'mvhd':
   off=20 if d[0]==1 else 12;scale=struct.unpack_from('>I',d,off)[0];ticks=struct.unpack_from('>Q' if d[0]==1 else '>I',d,off+4)[0];movie=dict(timescale=scale,duration_ticks=ticks,duration_s=ticks/scale)
  if k==b'trak':
   tr={}
   for a,b in boxes(d):
    if a==b'mdia':
     for c,e in boxes(b):
      if c==b'mdhd':
       off=20 if e[0]==1 else 12;scale=struct.unpack_from('>I',e,off)[0];ticks=struct.unpack_from('>Q' if e[0]==1 else '>I',e,off+4)[0];tr.update(timescale=scale,duration_ticks=ticks,duration_s=ticks/scale)
      if c==b'hdlr':tr['handler']=e[8:12].decode()
      if c==b'minf':
       for f,g in boxes(e):
        if f==b'stbl':
         for h,i in boxes(g):
          if h==b'stts':
           count=struct.unpack_from('>I',i,4)[0];rows=[struct.unpack_from('>II',i,8+8*j) for j in range(count)];tr['sample_count']=sum(x for x,y in rows);tr['sample_duration_ticks']=sum(x*y for x,y in rows);tr['stts']=rows
   if tr:tracks.append(tr)
 videos=[x for x in tracks if x.get('handler')=='vide'];assert len(videos)==1
 v=videos[0];assert abs(v['duration_s']-v['sample_duration_ticks']/v['timescale'])<1e-6
 return dict(movie=movie,video=v,actual_duration_s=movie['duration_s'],video_media_duration_s=v['duration_s'],moov_sha256=hashlib.sha256(moov).hexdigest())

def measure(c,jobs):
 paths=checked_paths(c,[j['path'] for j in jobs]);hs=[]
 for kind,p in batch(c,[(3,string(x)+u32(1)+u32(0)) for x in paths]):
  assert kind==102;hs.append(p.string())
 offsets=[0]*len(jobs);active=list(range(len(jobs)));moovs={}
 while active:
  more=[]
  for i,(kind,p) in zip(active,batch(c,[(5,string(hs[i])+struct.pack('>Q',offsets[i])+u32(16)) for i in active])):
   assert kind==103;d=p.string();size,k=struct.unpack_from('>I4s',d);header=8
   if size==1:size=struct.unpack_from('>Q',d,8)[0];header=16
   assert size>=header
   if k==b'moov':moovs[i]=(offsets[i]+header,size-header)
   else:
    offsets[i]+=size;assert offsets[i]+8<jobs[i]['size'];more.append(i)
  active=more
 content={i:bytearray(n) for i,(o,n) in moovs.items()};ranges=[]
 for i,(off,n) in moovs.items():
  assert n<4*2**20
  for j in range(0,n,131072):ranges.append((i,off+j,j,min(131072,n-j)))
 for (i,off,j,n),(kind,p) in zip(ranges,batch(c,[(5,string(hs[i])+struct.pack('>Q',off)+u32(n)) for i,off,j,n in ranges])):
  assert kind==103;d=p.string();assert len(d)==n;content[i][j:j+n]=d
 for kind,p in batch(c,[(4,string(h)) for h in hs]):assert kind==101 and p.number()==0
 return [{**j,**parse(content[i]),'measured_unix':time.time(),'method':'read_only_actual_MP4_mvhd_mdhd_stts'} for i,j in enumerate(jobs)]
if __name__=='__main__':
 inv=json.loads((T/'reports/current_nas_inventory.json').read_text());jobs=[]
 for kind,splits in inv.items():
  for split,eps in splits.items():
   for ep in eps:
    fs=[x for x in ep['files'] if x['name'].endswith('.mp4')]
    if kind=='sim':fs=[x for x in fs if x['name']=='video.mp4' or 'd435i_collect' in x['name']]
    for f in fs:jobs.append(dict(kind=kind,split=split,source_name=ep['name'],path=ep['path']+'/'+f['name'],size=f['size']))
 out=T/'reports/measured_video_durations.json';rows=json.loads(out.read_text()) if out.exists() else [];done={x['path'] for x in rows};jobs=[x for x in jobs if x['path'] not in done]
 with ReadOnlySFTP(root='/') as c:
  for i in range(0,len(jobs),24):
   rows+=measure(c,jobs[i:i+24]);q=out.with_suffix('.tmp');q.write_text(json.dumps(rows,indent=2));os.replace(q,out);print(json.dumps(dict(event='measured',count=len(rows),remaining=max(0,len(jobs)-i-24))),flush=True)
