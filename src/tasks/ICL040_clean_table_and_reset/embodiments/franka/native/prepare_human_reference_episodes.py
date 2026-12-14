"""CPU preparation only: session-linked visual proxies and safe seeded layouts.

The human recordings contain videos and sensor tables, not CAD model files.
No scanned-asset identity, calibrated layout replay or GPU success is asserted.
"""
from pathlib import Path
import copy,hashlib,json,math,random
import numpy as np
import trimesh

TASK=Path(__file__).resolve().parent
OUT=TASK/'human_reference'
ASSETS=TASK/'assets'/'human_reference'
SOURCE=Path('/nas/ouziyi/datasets/ICL040_clean_table_and_reset_clean/clean/clean')
NATIVE=Path('/data0/ouziyi/workspace/RoboDojo/Assets/Object/RoboDojo/Rigid')

def dump(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')

def mesh_usda(path,parts):
    text=['#usda 1.0','(defaultPrim = "Asset"; metersPerUnit = 1; upAxis = "Z")','def Xform "Asset" {']
    for name,mesh,color,roughness in parts:
        vertices=mesh.vertices;faces=mesh.faces
        points=', '.join('('+', '.join(f'{v:.8f}' for v in row)+')' for row in vertices)
        indices=', '.join(str(int(i)) for i in faces.reshape(-1))
        counts=', '.join(['3']*len(faces))
        rgb=', '.join(map(str,color))
        text.extend([f'def Mesh "{name}" {{',f'point3f[] points = [{points}]',f'int[] faceVertexCounts = [{counts}]',f'int[] faceVertexIndices = [{indices}]','uniform token subdivisionScheme = "none"','bool doubleSided = true',f'color3f[] primvars:displayColor = [({rgb})] (interpolation = "constant")',f'rel material:binding = </Asset/Materials/{name}>','}',f'def Scope "Materials_{name}" {{}}'])
    text.append('def Scope "Materials" {')
    for name,mesh,color,roughness in parts:
        rgb=', '.join(map(str,color))
        text.extend([f'def Material "{name}" {{',f'token outputs:surface.connect = </Asset/Materials/{name}/Surface.outputs:surface>', 'def Shader "Surface" {','uniform token info:id = "UsdPreviewSurface"',f'color3f inputs:diffuseColor = ({rgb})',f'float inputs:roughness = {roughness}','float inputs:clearcoat = 0.15','token outputs:surface','}','}'])
    text.extend(['}','}']);path.write_text('\n'.join(text)+'\n')
    return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bounds_m=np.array([np.min([m.bounds[0] for _,m,_,_ in parts],0),np.max([m.bounds[1] for _,m,_,_ in parts],0)]).tolist(),triangles=sum(len(m.faces) for _,m,_,_ in parts))

def produce_assets():
    ASSETS.mkdir(parents=True,exist_ok=True);records={}
    for name,color in [('call_button_blue',(.025,.23,.55)),('call_button_green',(.09,.48,.08))]:
        base=trimesh.creation.revolve(np.array([[0,0],[.041,0],[.045,.004],[.045,.009],[.041,.013],[0,.013]]),sections=80)
        theta=np.linspace(0,math.pi/2,28)
        profile=np.column_stack([.038*np.cos(theta),.013+.025*np.sin(theta)])
        lens=trimesh.creation.revolve(np.vstack([[0,.013],profile,[0,.038]]),sections=96)
        records[name]=mesh_usda(ASSETS/(name+'.usda'),[('BlackBase',base,(.018,.018,.022),.48),('ColoredLens',lens,color,.23)])
    for name,size,color in [('red_cube',(.035,.035,.035),(.65,.035,.16)),('green_oblong',(.065,.03,.025),(.16,.45,.18))]:
        mesh=trimesh.creation.box(size);mesh.apply_translation((0,0,size[2]/2))
        records[name]=mesh_usda(ASSETS/(name+'.usda'),[('Wood',mesh,color,.74)])
    # Extruded concave outline preserves the visible semicircular opening.
    from shapely.geometry import Polygon
    from shapely.ops import triangulate
    radius=.016;width=.067;height=.039;depth=.025
    outline=[(-width/2,0),(-radius,0)]+[(radius*math.cos(t),radius*math.sin(t)) for t in np.linspace(math.pi,0,33)[1:]]+[(width/2,0),(width/2,height),(-width/2,height)]
    poly=Polygon(outline);verts=[];faces=[]
    for tri in triangulate(poly):
        if not poly.covers(tri):continue
        xy=list(tri.exterior.coords)[:3]
        j=len(verts);verts.extend([(x,y-height/2,z) for z in [0,depth] for x,y in xy]);faces.extend([[j,j+2,j+1],[j+3,j+4,j+5]])
    for a,b in zip(outline,outline[1:]+outline[:1]):
        j=len(verts);verts.extend([(a[0],a[1]-height/2,0),(b[0],b[1]-height/2,0),(b[0],b[1]-height/2,depth),(a[0],a[1]-height/2,depth)]);faces.extend([[j,j+1,j+2],[j,j+2,j+3]])
    arch=trimesh.Trimesh(vertices=verts,faces=faces,process=True);arch.fix_normals()
    records['blue_arch']=mesh_usda(ASSETS/'blue_arch.usda',[('PaintedWood',arch,(.025,.38,.75),.66)])
    # Visual proxy for the yellow ribbed produce toy: longitudinal lobes.
    verts=[];faces=[];rings=33;segments=80
    for i in range(rings):
        t=math.pi*(i+.01)/(rings-1+.02)
        for j in range(segments):
            phi=2*math.pi*j/segments;r=.027*math.sin(t)*(1+.25*math.cos(5*phi))
            verts.append((.052*math.cos(t),r*math.cos(phi),.034+r*math.sin(phi)))
    for i in range(rings-1):
        for j in range(segments):
            a=i*segments+j;b=i*segments+(j+1)%segments;c=b+segments;d=a+segments;faces.extend([[a,b,c],[a,c,d]])
    faces.extend([[0,j+1,j] for j in range(1,segments-1)])
    k=(rings-1)*segments;faces.extend([[k,k+j,k+j+1] for j in range(1,segments-1)])
    yellow=trimesh.Trimesh(vertices=verts,faces=faces,process=True);yellow.fix_normals()
    records['yellow_ribbed_produce']=mesh_usda(ASSETS/'yellow_ribbed_produce.usda',[('RibbedSkin',yellow,(.93,.66,.025),.38)])
    return records

def main():
    records=produce_assets();sessions=json.loads((OUT/'sessions_inventory.json').read_text())
    template=json.loads((TASK/'configs/scene_025_parallel_folded_wipe.json').read_text())
    plate=NATIVE/'plate/00002/object.usdz';pepper=NATIVE/'pepper/00001/object.usdz'
    specs=[
      ('produce_green','produce','right',(.44,.31),(.28,-.36),pepper,[1.45]*3,None,.058),
      ('produce_yellow','produce','right',(.44,-.25),(.45,-.36),ASSETS/'yellow_ribbed_produce.usda',[1]*3,None,.062),
      ('plate_bottom','plates','right',(.22,.30),(.35,.28),plate,[1.54]*3,[.65,.82,.61],.102),
      ('plate_top','plates','right',(.42,.02),(.35,.28),plate,[1.54]*3,[.49,.73,.85],.102),
      ('round_blue','round','left',(-.36,.27),(-.39,.28),ASSETS/'call_button_blue.usda',[1]*3,None,.046),
      ('round_green','round','left',(-.14,.22),(-.22,.28),ASSETS/'call_button_green.usda',[1]*3,None,.046),
      ('block_red_1','blocks','left',(-.38,.03),(-.40,.00),ASSETS/'red_cube.usda',[1]*3,None,.026),
      ('block_red_2','blocks','left',(-.16,-.02),(-.28,.00),ASSETS/'red_cube.usda',[1]*3,None,.026),
      ('block_green','blocks','left',(-.36,-.19),(-.40,-.12),ASSETS/'green_oblong.usda',[1]*3,None,.037),
      ('block_blue','blocks','left',(-.15,-.23),(-.28,-.12),ASSETS/'blue_arch.usda',[1]*3,None,.040)]
    models=[]
    for name,category,arm,xy,goal,asset,scale,color,radius in specs:
        if not asset.is_file():raise FileNotFoundError(asset)
        models.append(dict(object_name=name,category=category,asset=str(asset),sha256=hashlib.sha256(asset.read_bytes()).hexdigest(),source_kind='native visually similar asset' if asset in (plate,pepper) else 'procedural video appearance proxy',exact_human_object_cad=False))
    dump(OUT/'model_mapping.json',dict(source_dataset=str(SOURCE),cad_files_supplied_by_dataset=False,models=models,cloth=dict(implementation='existing simulated four-layer blue fabric with contact-gated assisted grasp',exact_human_object_cad=False),status='CPU_prepared_pending_rendered_appearance_and_physics_validation'))
    entries=[]
    for index,session in enumerate(sessions):
        rng=random.Random(40000+index);scene=copy.deepcopy(template);scene['seed']=40000+index
        scene['objects']=[];radii=[]
        for name,category,arm,xy,goal,asset,scale,color,radius in specs:
            item=dict(name=name,category=category,arm=arm,initial=[xy[0]+rng.uniform(-.012,.012),xy[1]+rng.uniform(-.012,.012),.8],goal_xy=list(goal),usd=str(asset),scale=scale,mass_kg=.08)
            if color is not None:item['color_rgb']=color
            scene['objects'].append(item);radii.append(radius)
        cloth=copy.deepcopy(template['objects'][-1]);cloth.update(initial=[.18,-.12,.8],goal_xy=[.18,-.12]);scene['objects'].append(cloth);radii.append(.104)
        minimum=float('inf')
        for i,a in enumerate(scene['objects']):
            for j,b in enumerate(scene['objects'][:i]):
                gap=math.dist(a['initial'][:2],b['initial'][:2])-radii[i]-radii[j];minimum=min(minimum,gap)
                if gap<.02:raise ValueError(f'{session["session"]}: unsafe initial footprint gap {a["name"]}/{b["name"]}={gap}')
        scene.update(instruction='Group the two colored call buttons at upper left, the four wooden blocks at middle left, the green pepper and yellow ribbed produce at lower right, and stack the pale blue and green dishes at upper right. Grasp the flexible blue cloth, wipe the cleared center for three complete back-and-forth cycles, return the cloth, and return both arms home.',classification_groups={'plates':['plate_bottom','plate_top'],'call_buttons':['round_blue','round_green'],'blocks':['block_red_1','block_red_2','block_green','block_blue'],'produce':['produce_green','produce_yellow']},stack_goal={'bottom':'plate_bottom','top':'plate_top','measured_plate_height_m':.0357*1.54,'same_xy_tolerance_m':.025},plate_command_x_offset_m={'plate_bottom':0.,'plate_top':0.},reference=session['video'],source_scene='scene_025_parallel_folded_wipe.json',size_revision='human_reference_full_10_rigid_plus_folded_cloth',size_policy={'note':'Native proxy dishes about 20 cm diameter; other proxies about human-object scale; dimensions require pilot review'},layout_revision='safe_seeded_layout_not_calibrated_human_pose_replay',visual_revision='human_reference_assets_cpu_candidate_v1',diagnostic_note='New object combination; no GPU appearance, reachability, stacking or sorting success claimed.',preview_only=False)
        scene.pop('demo_target_duration_s',None)
        scene['human_reference']=dict(session=session['session'],dataset=str(SOURCE),video=session['video'],meta_sha256=hashlib.sha256((Path(session['path'])/'meta.json').read_bytes()).hexdigest(),object_models='../../human_reference/model_mapping.json',observed_human_table_color='yellow' if int(session['session'].split('_')[1])<58 else 'purple',table_color_status='recorded as reference; simulation appearance not yet matched',layout_source='seeded constrained positions; not recovered 3D human layout')
        path=TASK/'configs'/'human_reference'/f'episode_{index:03d}_{session["session"]}.json';dump(path,scene)
        entries.append(dict(episode_id=index,reference_session=session['session'],seed=scene['seed'],scene=str(path),scene_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rigid_objects=10,flexible_cloths=1,initial_minimum_footprint_gap_m=minimum,phase='awaiting_rendered_pilot',formal_dataset_accepted=False))
    dump(OUT/'episode_plan.json',dict(status='prepared_not_launched',formal_collection_paused=True,entries=entries,reference_sessions=len(entries),reason='User requested human-reference models before collection; appearance, stack physics, reachability and common hardware snapshots require pilot validation',quota_plan=False))
    print(json.dumps(dict(episodes=len(entries),proxy_assets=len(records),minimum_gap_m=min(e['initial_minimum_footprint_gap_m'] for e in entries),path=str(OUT/'episode_plan.json')),indent=2))

if __name__=='__main__':main()
