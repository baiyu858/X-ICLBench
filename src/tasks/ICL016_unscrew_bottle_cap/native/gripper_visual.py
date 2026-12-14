"""Verify the original ICL028 X5 appearance and configure physical transparency."""
from xiclbench.paths import expand_path
import hashlib
from pathlib import Path
PROFILE = 'icl028_native_x5_pathtracing_final'
REFERENCE = Path(expand_path('${XICLBENCH_WORKSPACE}/ICL028_pack_objects_into_box/runtime/RoboDojo/Assets/Robots/x5/ARX.usd'))
OFFICIAL_X5_SHA256 = '5723a835bf5627a935a8dabb3a44447725bd1465243ce791e221b3e990121d63'
WRIST_LINKS = ('link4', 'link5', 'link6', 'link7', 'link8', 'camera_base', 'camera')
RENDER_SETTINGS = {'rendermode': 'PathTracing', 'pathtracing/spp': 8, 'pathtracing/totalSpp': 8, 'pathtracing/clampSpp': 8, 'pathtracing/maxBounces': 6, 'pathtracing/maxSpecularAndTransmissionBounces': 8, 'pathtracing/optixDenoiser/enabled': True}

def configure_camera_render():
    import carb
    settings = carb.settings.get_settings()
    for key, value in RENDER_SETTINGS.items():
        settings.set('/rtx/' + key, value)
    actual = {key: settings.get('/rtx/' + key) for key in RENDER_SETTINGS}
    if actual != RENDER_SETTINGS:
        raise ValueError('Native RTX settings differ from the measured occlusion configuration')
    return actual

def inspect_native_grippers(stage):
    from pxr import Usd, UsdGeom, UsdShade
    from scene import ASSETS
    reference = REFERENCE.resolve(strict=True)
    asset = (ASSETS / 'Robots/x5/ARX.usd').resolve(strict=True)
    with asset.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if asset != reference or digest != OFFICIAL_X5_SHA256:
        raise ValueError('The loaded robot asset differs from the ICL028 reference')
    for path in ('/World/ICL016GripperHousing', '/World/ICL016WristCameraEnclosure'):
        if stage.GetPrimAtPath(path):
            raise ValueError(f'Unexpected task-specific arm shader: {path}')
    surfaces = {}
    for i in (0, 1):
        root = f'/World/envs/env_0/robot{i}'
        for part in WRIST_LINKS:
            prim = stage.GetPrimAtPath(f'{root}/{part}/visuals')
            meshes = [p for p in Usd.PrimRange(prim) if p.IsA(UsdGeom.Mesh)]
            if len(meshes) != 1:
                raise ValueError(f'Unexpected ICL028 visual topology on {root}/{part}')
            mesh, = meshes
            binding = UsdShade.MaterialBindingAPI(mesh)
            relationship = mesh.GetRelationship('material:binding')
            layers = [s.layer.realPath for s in relationship.GetPropertyStack()] if relationship else []
            if any((not layer or Path(layer).resolve() != reference for layer in layers)):
                raise ValueError(f'Material binding authored outside the official robot on {mesh.GetPath()}')
            material = binding.ComputeBoundMaterial()[0]
            surfaces[str(mesh.GetPath())] = str(material.GetPath()) if material else None
    return {'profile': PROFILE, 'asset': str(asset), 'asset_sha256': digest, 'surfaces': surfaces, 'material_overrides': [], 'reference': str(REFERENCE)}

def validate_housing_metadata(episode):
    visuals = episode.get('visuals', {})
    appearance = visuals.get('gripper_housing', {})
    if appearance.get('profile') != PROFILE or appearance.get('asset_sha256') != OFFICIAL_X5_SHA256 or appearance.get('reference') != str(REFERENCE) or (appearance.get('material_overrides') != []) or (visuals.get('pathtracing') != RENDER_SETTINGS):
        raise ValueError('Episode lacks verified ICL028 native gripper appearance')
    meshes = appearance.get('surfaces', {})
    if len(meshes) != 2 * len(WRIST_LINKS):
        raise ValueError('Incomplete bilateral native wrist-material evidence')
    for index in (0, 1):
        for name in WRIST_LINKS:
            prefix = f'/World/envs/env_0/robot{index}/{name}/visuals/'
            surfaces = [v for p, v in meshes.items() if p.startswith(prefix)]
            expected = None if name == 'camera' else f'/World/envs/env_0/robot{index}/Looks/defaultmaterial'
            if surfaces != [expected]:
                raise ValueError(f'Missing native mesh in {prefix}')

def has_current_appearance(episode):
    try:
        validate_housing_metadata(episode)
    except ValueError:
        return False
    return True
