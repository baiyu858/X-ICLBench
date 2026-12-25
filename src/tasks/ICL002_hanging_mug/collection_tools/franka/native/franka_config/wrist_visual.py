"""Compose visual camera hardware into the robot asset from common camera settings."""
import hashlib,json,math,os,re
from pathlib import Path

def rotation(q):
    w,x,y,z=q
    return [[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
            [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
            [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]]

def triple(values):return '('+', '.join(f'{float(v):.12g}' for v in values)+')'

def compose_robot_visual(source,camera,cache_root):
    spec=camera['visual'];asset=Path(spec['usd_path']);source=Path(source)
    if not re.fullmatch('[A-Za-z_][A-Za-z0-9_]*',camera['mount_link']):raise ValueError('Camera visual mount_link must be one robot link')
    identity={'builder_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
              'visual_asset':str(asset),'visual_sha256':hashlib.sha256(asset.read_bytes()).hexdigest(),
              'position':camera['pos'],'quaternion_wxyz':camera['quat_wxyz'],'settings':spec}
    digest=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    folder=Path(cache_root)/digest;folder.mkdir(parents=True,exist_ok=True);output=folder/'franka_with_wrist_camera.usda'
    r=rotation(camera['quat_wxyz']);body_back=[-.0325,0,.015]
    end=[camera['pos'][i]+sum(r[i][j]*body_back[j] for j in range(3)) for i in range(3)]
    start=spec['mount_anchor_m'];delta=[b-a for a,b in zip(start,end)];length=math.sqrt(sum(v*v for v in delta))
    if length<.005:raise ValueError('Camera bracket length is degenerate')
    direction=[v/length for v in delta];qw=math.sqrt((1+direction[2])/2)
    quat=[qw,-direction[1]/(2*qw),direction[0]/(2*qw),0]
    midpoint=[(a+b)/2 for a,b in zip(start,end)]
    text=f'''#usda 1.0
(
    defaultPrim = "panda"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "panda" (prepend references = @{source}@) {{
    over "{camera['mount_link']}" {{
        def Material "CameraMountMaterial" {{
            token outputs:surface.connect = </panda/{camera['mount_link']}/CameraMountMaterial/Surface.outputs:surface>
            def Shader "Surface" {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.025, 0.028, 0.032)
                float inputs:metallic = 0.25
                float inputs:roughness = 0.65
                token outputs:surface
            }}
        }}
        def Xform "WristCameraVisual" (prepend references = @{asset}@) {{
            double3 xformOp:translate = {triple(camera['pos'])}
            quatd xformOp:orient = {triple(camera['quat_wxyz'])}
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]
        }}
        def Cube "CameraMountPlate" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
            double size = 1
            double3 xformOp:translate = {triple(start)}
            double3 xformOp:scale = (0.035, 0.035, 0.005)
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
            rel material:binding = </panda/{camera['mount_link']}/CameraMountMaterial>
        }}
        def Cube "CameraMountBridge" (prepend apiSchemas = ["MaterialBindingAPI"]) {{
            double size = 1
            double3 xformOp:translate = {triple(midpoint)}
            quatd xformOp:orient = {triple(quat)}
            double3 xformOp:scale = ({spec['bracket_width_m']}, {spec['bracket_thickness_m']}, {length:.12g})
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient", "xformOp:scale"]
            rel material:binding = </panda/{camera['mount_link']}/CameraMountMaterial>
        }}
    }}
}}
'''
    if not spec.get('bracket_enabled',True):
        # Robot-specific reference assets include their own mounting geometry.
        text=text[:text.index('        def Cube "CameraMountPlate"')]+'    }\n}\n'
    if not output.exists() or output.read_text()!=text:
        temp=output.with_name(output.name+f'.{os.getpid()}.tmp');temp.write_text(text);temp.replace(output)
    record={**identity,'output':str(output),'mount_bridge_end_m':end,'mount_bridge_length_m':length,
            'physics_modified':False,'sensor_pose_modified':False,'model':spec['model']}
    (folder/'manifest.json').write_text(json.dumps(record,indent=2)+'\n')
    return str(output),record
