"""Compare RGB renders of exactly the same PhysX state and five cameras."""
from contextlib import contextmanager

import numpy as np
from PIL import Image

from scene import SHELL_OPACITY, VESSELS, SEGMENTS, radial, write_json


@contextmanager
def invisible(prims):
    from pxr import UsdGeom
    saved = []
    for prim in prims:
        if prim and prim.IsValid():
            attr = UsdGeom.Imageable(prim).GetVisibilityAttr()
            saved.append((attr, attr.Get(), attr.HasAuthoredValueOpinion()))
            attr.Set('invisible')
    try:
        yield
    finally:
        for attr, value, authored in saved:
            if authored:
                attr.Set(value)
            else:
                attr.Clear()


def flat_shell(stage, root, role):
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    path = root.GetPath().AppendChild('DiagnosticFlatShell')
    material_path = root.GetPath().AppendChild('DiagnosticClearMaterial')
    surface = UsdShade.Material.Define(stage, material_path)
    shader = UsdShade.Shader.Define(stage, material_path.AppendChild('Shader'))
    shader.CreateImplementationSourceAttr('sourceAsset')
    shader.SetSourceAsset(Sdf.AssetPath('OmniPBR.mdl'), 'mdl')
    shader.SetSourceAssetSubIdentifier('OmniPBR', 'mdl')
    shader.CreateInput('diffuse_color_constant', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.92, .93, .96))
    shader.CreateInput('enable_opacity', Sdf.ValueTypeNames.Bool).Set(True)
    shader.CreateInput('opacity_constant', Sdf.ValueTypeNames.Float).Set(SHELL_OPACITY)
    shader.CreateInput('opacity_threshold', Sdf.ValueTypeNames.Float).Set(0.)
    shader.CreateInput('specular_level', Sdf.ValueTypeNames.Float).Set(0.)
    shader.CreateInput('reflection_roughness_constant', Sdf.ValueTypeNames.Float).Set(.22)
    surface.CreateSurfaceOutput('mdl').ConnectToSource(shader.CreateOutput('out', Sdf.ValueTypeNames.Token))
    mesh = UsdGeom.Mesh.Define(stage, path)
    rings = VESSELS[role]['rings']
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*radial(radius, z, i))
                                       for z, radius in rings for i in range(SEGMENTS)]))
    faces = []
    for ring in range(len(rings)-1):
        for i in range(SEGMENTS):
            j = (i+1) % SEGMENTS
            a, b = ring*SEGMENTS, (ring+1)*SEGMENTS
            faces.extend((a+i, a+j, b+j, b+i))
    mesh.CreateFaceVertexCountsAttr([4] * (len(faces)//4))
    mesh.CreateFaceVertexIndicesAttr(faces)
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateSubdivisionSchemeAttr('none')
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(surface)
    return mesh.GetPrim(), surface.GetPrim()


def snapshot(env, episode, output, liquid, step, *, sweep=False):
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdShade
    import carb
    from shared_runtime.tiled_video_capture import RGBVideoRecorder

    stage = env.scene_manager.stage
    robots = []
    for index in (0, 1):
        for link in ('link6', 'link7', 'link8'):
            scope = stage.GetPrimAtPath(f'/World/envs/env_0/robot{index}/{link}/visuals')
            robots.extend(p for p in Usd.PrimRange(scope) if p.IsA(UsdGeom.Mesh))
    roots = {name: stage.GetPrimAtPath(obj.prim_path) for name, obj in episode.native_objects.items()}
    shells = [p for root in roots.values() for p in Usd.PrimRange(root)
              if p.GetName() in ('ShellMesh','BottomVisual','LevelMark')]
    fluid = [stage.GetPrimAtPath(liquid.fluid.prim_path), liquid.fluid.particle_system.GetPrim()]
    capture = RGBVideoRecorder(env, output / 'diagnostic.mp4', camera_name='cam_head', fps=30,
                               every_steps=1, include_third_person=True, all_cameras=True)

    def still(tag):
        for _ in range(6):
            env.render()
        native = capture._capture_manager.step(env_ids=[0], cam_ids=capture._camera_ids)
        images = {key: native[index]['rgb'][0]['data'] for index,key in enumerate(capture._native_camera_names)}
        images.update({key: rec['rgb'].get_data() for key,rec in capture._third_person.items()})
        frames = {}
        for key, value in images.items():
            data = np.asarray(value)[..., :3]
            if data.dtype != np.uint8:
                data = np.clip(data*255., 0, 255).astype(np.uint8)
            frames[key] = data.copy()
            Image.fromarray(data).save(output / f'{tag}_{key}.png')
        return frames

    if sweep:
        shaders = {}
        for role, root in roots.items():
            for name in ('ShellMesh', 'RimVisual'):
                material, _ = UsdShade.MaterialBindingAPI(root.GetChild(name)).ComputeBoundMaterial()
                shaders[role, name] = material.GetPrim().GetChild('Surface')
        candidates = {
            '01_current': (.012, .14, 0., (.89, .91, .94)),
            '02_subtle_contour': (.064, .29, .10, (.62, .70, .77)),
            '03_visible_contour': (.098, .37, .12, (.58, .65, .71)),
            '04_strong_contour': (.14, .45, .16, (.52, .58, .65)),
        }
        try:
            for tag, (wall, rim, specular, edge_tint) in candidates.items():
                for (_, name), shader in shaders.items():
                    opacity = wall if name == 'ShellMesh' else rim
                    shader.GetAttribute('inputs:opacity_constant').Set(opacity)
                    shader.GetAttribute('inputs:specular_level').Set(specular)
                    if name == 'RimVisual':
                        shader.GetAttribute('inputs:diffuse_color_constant').Set(Gf.Vec3f(*edge_tint))
                still(tag)
        finally:
            capture.close()
        write_json(output / 'visibility_comparison.json', {'step': step, 'optical_candidates': candidates})
        return

    try:
        old = still('01_original')
        with invisible(robots):
            old_empty = still('02_original_without_jaws')
        with invisible(shells):
            bare = still('03_without_cup_walls')
            with invisible(robots):
                bare_empty = still('04_without_walls_or_jaws')
            carb.settings.get_settings().set_bool('/rtx/raytracing/fractionalCutoutOpacity', True)
            solutions = [p for name, root in roots.items() for p in flat_shell(stage, root, name)]
            try:
                corrected = still('07_flat_shell')
                with invisible(robots):
                    corrected_empty = still('08_flat_shell_without_jaws')
            finally:
                for prim in solutions:
                    stage.RemovePrim(prim.GetPath())
            surface_toggle = PhysxSchema.PhysxParticleIsosurfaceAPI(fluid[-1]).GetIsosurfaceEnabledAttr()
            was_enabled = surface_toggle.Get()
            surface_toggle.Set(False)
            try:
                with invisible(fluid):
                    unoccluded = still('05_without_walls_or_liquid')
                    with invisible(robots):
                        unoccluded_empty = still('06_without_walls_liquid_or_jaws')
            finally:
                surface_toggle.Set(was_enabled)
    finally:
        capture.close()
    result = {}
    for name in old:
        def mask(a,b):
            return (np.max(np.abs(a[name].astype(float)-b[name].astype(float)), axis=2)>38
                    ) & (np.median(a[name], axis=2)<100)
        original = mask(old,old_empty)
        without_wall = mask(bare,bare_empty)
        without_liquid = mask(unoccluded,unoccluded_empty)
        flat = mask(corrected,corrected_empty)
        def saturated_red(frame):
            r, g, b = np.moveaxis(frame[name].astype(float), -1, 0)
            return int(((r > 115) & (r > 1.5*g + 20) & (r > 1.5*b + 20)).sum())

        result[name] = {'red_pixels_no_wall': saturated_red(bare),
                        'red_pixels_no_liquid': saturated_red(unoccluded),
                        'red_pixels_clear_wall': saturated_red(corrected),
                        'dark_jaw_pixels_no_wall': int(without_wall.sum()),
                        'original_jaw_pixels_on_no_wall_silhouette': int((original&without_wall).sum()),
                        'corrected_jaw_pixels_on_no_wall_silhouette': int((flat&without_wall).sum()),
                        'jaw_pixels_occluded_by_liquid': int((without_liquid&~without_wall).sum())}
    write_json(output / 'visibility_comparison.json', {'step': step, 'cameras': result})
