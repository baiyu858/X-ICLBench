"""Controller-independent data compatibility and visible initial-layout diversity.

Uses ICL030's initial-pose coverage approach; thresholds reflect ICL028 scale.
"""
from pathlib import Path
import hashlib,json,math
from launch import ROOT,task_hashes,acceptance,request_metadata

# Explicitly reviewed changes: planning, private read-only byte-identical caches,
# and official Kit GPU ordinal override. Scene/physics/sensors/contracts stay fixed.
COMPATIBLE_DIFFERENCES={
    'src/expert.py','src/packing.py','src/release_poses.py',
    'configs/readonly_asset_mirrors.json','runtime/shared_runtime/gpu_identity.py'}
LABELS=('pack_box','blue_arch','green_long','green_small','red_small','cyan_small')

def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return {}

def data_hashes(hashes=None):
    return {k:v for k,v in task_hashes(hashes).items() if k not in COMPATIBLE_DIFFERENCES}

def compatible(hashes,current=None):
    target=task_hashes() if current is None else task_hashes(current)
    source=task_hashes(hashes)
    if source.get('src/layout.py')!=target.get('src/layout.py'):
        registered={row['source_sha256'] for row in read(ROOT/'configs/layout_compatibility.json').get('generators',[])}
        if not source.get('src/layout.py') or not target.get('src/layout.py') or not {source['src/layout.py'],target['src/layout.py']}<=registered:return False
    reference=data_hashes(target);candidate=data_hashes(source)
    reference.pop('src/layout.py',None);candidate.pop('src/layout.py',None)
    return bool(reference) and candidate==reference

def compatible_layout(hashes,manifest,current=None):
    if not compatible(hashes,current):return False
    registered=read(ROOT/'configs/layout_compatibility.json').get('generators',[])
    if not registered:return manifest.get('layout_version')==read(ROOT/'configs/collection_policy.json').get('layout_version')
    return any(row['source_sha256']==hashes.get('src/layout.py') and row['layout_version']==manifest.get('layout_version') for row in registered)

def descriptor(manifest):
    if manifest.get('profile') not in ('clean','hard'):raise ValueError('Unknown layout profile')
    objects={o['label']:o for o in manifest['objects']}
    if set(objects)!=set(LABELS):raise ValueError('Unexpected layout inventory')
    rows=[]
    for label in LABELS:
        obj=objects[label];p=obj['position_m'];q=obj['quaternion_wxyz']
        if len(p)!=3 or len(q)!=4 or not all(math.isfinite(float(x)) for x in p+q):raise ValueError('Invalid initial pose')
        if abs(sum(x*x for x in q)-1.)>.01:raise ValueError('Invalid initial quaternion')
        w,x,y,z=q;yaw=math.degrees(math.atan2(2*(w*z+x*y),1-2*(y*y+z*z)))
        rows.append((float(p[0]),float(p[1]),yaw))
    return rows

def difference(first,second):
    a,b=descriptor(first),descriptor(second)
    xy=math.sqrt(sum((x-u)**2+(y-v)**2 for (x,y,_),(u,v,_) in zip(a,b))/len(LABELS))
    angles=[]
    for label,(_,_,yaw),(_,_,other) in zip(LABELS[1:],a[1:],b[1:]):
        period=360. if label=='blue_arch' else (180. if label=='green_long' else 90.)
        angles.append(((yaw-other+period/2)%period-period/2)**2)
    def relative(rows):
        bx,by,yaw=rows[0];theta=math.radians(yaw);c,s=math.cos(theta),math.sin(theta)
        return [(c*(x-bx)+s*(y-by),-s*(x-bx)+c*(y-by)) for x,y,_ in rows[1:]]
    ra,rb=relative(a),relative(b)
    relative_xy=math.sqrt(sum((x-u)**2+(y-v)**2 for (x,y),(u,v) in zip(ra,rb))/5)
    return {'rms_xy_m':xy,'rms_yaw_deg':math.sqrt(sum(angles)/len(angles)),'relative_rms_xy_m':relative_xy}

def near_duplicate(first,second,config):
    delta=difference(first,second)
    if config.get('mode')=='box_relative_position':return delta['relative_rms_xy_m']<config['minimum_rms_relative_xy_m']
    return delta['rms_xy_m']<config['minimum_rms_xy_m'] and delta['rms_yaw_deg']<config['minimum_rms_yaw_deg']

def fingerprint(manifest):
    # Pairwise similarity, rather than this exact signature alone, is authoritative.
    values=[[round(x,4),round(y,4),round(yaw,2)] for x,y,yaw in descriptor(manifest)]
    return hashlib.sha256(json.dumps(values).encode()).hexdigest()

def qualified_episodes():
    current=task_hashes();paths=list((ROOT/'reports').glob('expert_*'))+list((ROOT/'reports/attempts').glob('*'))
    for revision in (ROOT/'revisions').iterdir():
        if revision.is_dir():paths.extend((revision/'reports').glob('expert_*'))
    seen=set();rows=[]
    for path in paths:
        out=path.resolve()
        if out in seen:continue
        seen.add(out);out.relative_to(ROOT)
        result=read(out/'result.json');exit_info=read(out/'exit_code.json');request=request_metadata(read(out/'launch.json'))
        if request['mode']!='expert' or request['max_objects']!=5 or request['object_order'] or not acceptance(result,exit_info):continue
        hashes=read(out/'executed_source_sha256.json');manifest=read(out/'layout_manifest.json')
        if not compatible_layout(hashes,manifest,current) or manifest.get('profile')!='clean':continue
        if result.get('physics_attachments_used') is not False or result.get('object_teleport_used') is not False:continue
        try:descriptor(manifest)
        except (KeyError,TypeError,ValueError):continue
        rows.append({'output':str(out),'seed':manifest['seed'],'style':manifest['layout_style'],
            'accepted':True,'current_controller':task_hashes(hashes)==current,'started_at':read(out/'launch.json').get('at','')})
    return sorted(rows,key=lambda row:(not row['current_controller'],row['started_at']))
