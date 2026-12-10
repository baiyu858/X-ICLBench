"""Install T1 native task, five fruit assets and cuRobo compatibility configuration."""
from __future__ import annotations
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import sys as _shared_sys
from pathlib import Path as _SharedPath
_shared_sys.path.insert(0, str(_SharedPath(__file__).resolve().parents[3]))
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import yaml
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene_helpers.fruit_assets import FRUITS, robodojo_metadata
from typing import Any
HERE = Path(__file__).resolve().parents[1]
TASK_NAME = 'pick_place_object_twin'
DEFAULT_PROFILE = 'support_20'
DEFAULT_SEED = 0
CONFIG_NAME = 'arx_x5'
ROBOT_CONFIG = 'dual_x5'
ASSETS_PATH_TOKEN = '${ASSETS_PATH}'
X5_ASSET_DIR = Path('Assets') / 'Robots' / 'x5'
X5_CUROBO_TEMPLATE = 'curobo_tmp.yml'
X5_CUROBO_CONFIG = 'curobo.yml'
X5_URDF = 'X5A.urdf'
GEOMETRY_OBJECT_PATH = Path('env') / 'scene_manager' / 'objects' / 'geometry.py'
GEOMETRY_COLOR_INIT = '        self.color_material_path = None\n'
RIGID_OBJECT_PATH = Path('env') / 'scene_manager' / 'objects' / 'rigid.py'
RIGID_COLOR_MARKER = '    def _apply_ego2sim_visual_color(self):\n'
UPSTREAM_INFO_PATH = HERE.parents[1] / 'core/robodojo_patches/ROBODOJO_UPSTREAM.json'
TASK_SOURCE = HERE / 'collection_tools' / 'scene_helpers' / f'{TASK_NAME}.py'
CONFIG_SOURCE = HERE / f'{TASK_NAME}.yml'
SCENE_HELPER_SOURCE = HERE / 'collection_tools' / 'scene_helpers' / 'pick_place_t12_scene.py'
LAYOUTS_ROOT = HERE / 'configs' / 'seed_template'
CUSTOM_ASSET_DIRECTORIES = {('Rigid', info['category']): HERE / 'assets/sources/grapes' if name == 'grapes' else HERE / 'assets/usd_bundle/assets' / name for (name, info) in FRUITS.items()}
CUSTOM_ASSET_SOURCES = {key: tuple(sorted((path for path in directory.rglob('*') if path.is_file()))) for (key, directory) in CUSTOM_ASSET_DIRECTORIES.items()}

class InstallError(RuntimeError):
    """Raised when the target checkout or local overlay is invalid."""

def _load_json(path: Path) -> dict[str, Any]:
    try:
        return _public_loads(path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        raise InstallError(f'Cannot read JSON file {path}: {exc}') from exc

def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()

def _git_head(repository: Path) -> str:
    candidates = []
    configured = os.environ.get('ROBODOJO_GIT_ROOT')
    if configured:
        candidates.append(Path(configured).expanduser())
    candidates.append(repository)
    candidates.append(Path(_public_path('${ROBODOJO_ROOT}')))
    errors = []
    seen = set()
    for git_root in candidates:
        git_root = git_root.resolve()
        if git_root in seen:
            continue
        seen.add(git_root)
        result = subprocess.run(['git', '-c', f'safe.directory={git_root}', '-C', str(git_root), 'rev-parse', 'HEAD'], check=False, capture_output=True, text=True)
        if result.returncode == 0:
            return result.stdout.strip()
        detail = result.stderr.strip() or result.stdout.strip()
        errors.append(f'{git_root}: {detail}')
    raise InstallError('Target is not a readable Git checkout: ' + ' | '.join(errors))

def _require_target_checkout(root: Path) -> None:
    required = [root / 'task' / 'RoboDojo' / 'tasks', root / 'task' / 'RoboDojo' / 'config', root / 'env_cfg' / f'{CONFIG_NAME}.yml', root / 'env_cfg' / 'robot' / f'{ROBOT_CONFIG}.yml', root / GEOMETRY_OBJECT_PATH, root / RIGID_OBJECT_PATH, root / 'env' / 'robot_manager' / 'robot_manager.py']
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise InstallError('Target does not match the expected RoboDojo structure; missing: ' + ', '.join(missing))

def _profile_manifest(profile: str) -> tuple[Path, dict[str, Any]]:
    profile_dir = LAYOUTS_ROOT / profile
    manifest_path = profile_dir / 'manifest.json'
    if not profile_dir.is_dir() or not manifest_path.is_file():
        available = sorted((path.name for path in LAYOUTS_ROOT.iterdir() if path.is_dir() and (path / 'manifest.json').is_file()))
        raise InstallError(f'Unknown layout profile {profile!r}; available profiles: {available}')
    manifest = _load_json(manifest_path)
    if manifest.get('task_name') != TASK_NAME:
        raise InstallError(f'Unexpected task name in {manifest_path}')
    if manifest.get('profile') != profile:
        raise InstallError(f'Profile mismatch in {manifest_path}')
    if manifest.get('robodojo_config_name') != CONFIG_NAME:
        raise InstallError(f'RoboDojo config mismatch in {manifest_path}')
    if manifest.get('robodojo_robot_config') != ROBOT_CONFIG:
        raise InstallError(f'RoboDojo robot config mismatch in {manifest_path}')
    return (profile_dir, manifest)

def _verified_layout_sources(profile_dir: Path, manifest: dict[str, Any]) -> list[Path]:
    entries = manifest.get('entries')
    expected_count = manifest.get('episode_count')
    if not isinstance(entries, list) or len(entries) != expected_count:
        raise InstallError('Layout manifest count does not match its entries')
    sources = []
    for (expected_index, entry) in enumerate(entries):
        if entry.get('episode_index') != expected_index:
            raise InstallError('Layout episode indices must be contiguous from zero')
        expected_name = f'{TASK_NAME}_{expected_index}.json'
        if entry.get('file') != expected_name:
            raise InstallError(f"Unexpected layout filename at episode {expected_index}: {entry.get('file')!r}")
        source = profile_dir / expected_name
        if not source.is_file():
            raise InstallError(f'Missing generated layout: {source}')
        payload = source.read_bytes()
        if _sha256(payload) != entry.get('sha256'):
            raise InstallError(f'Generated layout hash mismatch: {source}')
        sources.append(source)
    return sources

def _write_if_changed(source: Path, destination: Path, dry_run: bool) -> str:
    return _write_payload_if_changed(source.read_bytes(), destination, dry_run)

def _write_payload_if_changed(payload: bytes, destination: Path, dry_run: bool) -> str:
    if destination.is_file() and destination.read_bytes() == payload:
        return 'unchanged'
    if destination.exists() and (not destination.is_file()):
        raise InstallError(f'Install destination is not a file: {destination}')
    if not dry_run:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
    return 'installed'

def _configure_x5_curobo(root: Path, dry_run: bool) -> tuple[Path, Path, str]:
    """Render the official X5 cuRobo template for this checkout.

    cuRobo treats an unexpanded ``${ASSETS_PATH}`` as a relative path below
    its own content directory.  Rendering an absolute path here avoids that
    behavior while remaining relocatable: rerunning the installer in a new
    checkout regenerates the file for the new root.
    """
    asset_dir = root / X5_ASSET_DIR
    template = asset_dir / X5_CUROBO_TEMPLATE
    destination = asset_dir / X5_CUROBO_CONFIG
    urdf = asset_dir / X5_URDF
    missing = [str(path) for path in (template, urdf) if not path.is_file()]
    if missing:
        raise InstallError('Official X5 assets are incomplete; run RoboDojo asset setup first. Missing: ' + ', '.join(missing))
    try:
        template_text = template.read_text(encoding='utf-8')
    except OSError as exc:
        raise InstallError(f'Cannot read X5 cuRobo template {template}: {exc}') from exc
    if ASSETS_PATH_TOKEN not in template_text:
        raise InstallError(f'X5 cuRobo template does not contain {ASSETS_PATH_TOKEN!r}: {template}')
    rendered = template_text.replace(ASSETS_PATH_TOKEN, root.as_posix())
    if ASSETS_PATH_TOKEN in rendered:
        raise InstallError(f'Unresolved {ASSETS_PATH_TOKEN!r} in rendered X5 config')
    if urdf.as_posix() not in rendered:
        raise InstallError(f'Rendered X5 cuRobo config does not reference the installed URDF: {urdf}')
    status = _write_payload_if_changed(rendered.encode('utf-8'), destination, dry_run)
    return (destination, urdf, status)

def _configure_t1_curobo(root, dry_run):
    """Install a T1 planner model with single-turn X5 arm limits."""
    source = (root / X5_ASSET_DIR / X5_CUROBO_TEMPLATE).read_text().replace(ASSETS_PATH_TOKEN, root.as_posix())
    data = yaml.safe_load(source)
    kinematics = data['robot_cfg']['kinematics']
    source_urdf = root / X5_ASSET_DIR / X5_URDF
    planning_urdf = root / 'task' / 'RoboDojo' / 'tasks' / 't1_x5_planning.urdf'
    urdf_text = source_urdf.read_text()
    for joint_index in range(1, 6):
        pattern = f'(<joint name="joint{joint_index}" type="revolute">.*?<limit lower=")[^"]+(" upper=")[^"]+(" )'
        (urdf_text, replacements) = re.subn(pattern, f'\\g<1>-3.141592653589793\\g<2>3.141592653589793\\g<3>', urdf_text, count=1, flags=re.DOTALL)
        if replacements != 1:
            raise InstallError(f'Cannot apply T1 single-turn planning limit to joint{joint_index}')
    urdf_status = _write_payload_if_changed(urdf_text.encode(), planning_urdf, dry_run)
    kinematics['urdf_path'] = planning_urdf.as_posix()
    fixed = kinematics.get('base_link', 'base_link')
    kinematics['collision_link_names'] = [name for name in kinematics.get('collision_link_names', []) if name != fixed]
    kinematics.get('collision_spheres', {}).pop(fixed, None)
    kinematics.get('self_collision_buffer', {}).pop(fixed, None)
    ignored = kinematics.get('self_collision_ignore', {})
    ignored.pop(fixed, None)
    for name in ignored:
        ignored[name] = [value for value in ignored[name] if value != fixed]
    destination = root / 'task/RoboDojo/tasks/t1_curobo.yml'
    payload = yaml.safe_dump(data, sort_keys=False).encode()
    return (destination, _write_payload_if_changed(payload, destination, dry_run), planning_urdf, urdf_status)

def _patch_geometry_color_material(root: Path, dry_run: bool) -> tuple[Path, str]:
    """Initialize the color-material path before RoboDojo first reads it."""
    path = root / GEOMETRY_OBJECT_PATH
    try:
        source = path.read_text(encoding='utf-8')
    except OSError as exc:
        raise InstallError(f'Cannot read RoboDojo GeometryObject {path}: {exc}') from exc
    anchor = '        self._current_color = self.visual_config.get("color", None)\n'
    patched = GEOMETRY_COLOR_INIT + anchor
    if patched in source:
        return (path, 'unchanged')
    if source.count(anchor) != 1:
        raise InstallError(f'Pinned RoboDojo GeometryObject color initialization changed; cannot apply compatibility fix safely: {path}')
    payload = source.replace(anchor, patched, 1).encode('utf-8')
    return (path, _write_payload_if_changed(payload, path, dry_run))

def _patch_rigid_visual_color(root: Path, dry_run: bool) -> tuple[Path, str]:
    """Make pinned RigidObject honor a layout ``visual.color`` RGB value."""
    path = root / RIGID_OBJECT_PATH
    try:
        source = path.read_text(encoding='utf-8')
    except OSError as exc:
        raise InstallError(f'Cannot read RoboDojo RigidObject {path}: {exc}') from exc
    if RIGID_COLOR_MARKER in source:
        return (path, 'unchanged')
    import_anchor = 'from pxr import Gf, Sdf, Usd, UsdGeom\n'
    setup_anchor = '        self._setup_physics()\n'
    method_anchor = '    def _get_object_transform(self, device=None):\n'
    for anchor in (import_anchor, setup_anchor, method_anchor):
        if source.count(anchor) != 1:
            raise InstallError(f'Pinned RoboDojo RigidObject structure changed; cannot apply visual-color compatibility fix safely: {path}')
    source = source.replace(import_anchor, 'from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade\n', 1)
    source = source.replace(setup_anchor, setup_anchor + '        self._apply_ego2sim_visual_color()\n', 1)
    color_method = '    def _apply_ego2sim_visual_color(self):\n        """Bind a strong USD Preview Surface material from layout RGB."""\n        color = self.visual_config.get("color")\n        if color is None:\n            return\n        color = [float(value) for value in color]\n        if len(color) != 3:\n            raise ValueError(f"RigidObject visual.color must contain 3 values: {color!r}")\n\n        material_path = f"{self._prim_path}/Looks/ego2sim_color"\n        material = UsdShade.Material.Define(self.stage, material_path)\n        shader = UsdShade.Shader.Define(self.stage, f"{material_path}/Shader")\n        shader.CreateIdAttr("UsdPreviewSurface")\n        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(\n            Gf.Vec3f(*color)\n        )\n        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)\n        material.CreateSurfaceOutput().ConnectToSource(\n            shader.ConnectableAPI(), "surface"\n        )\n        root_prim = self.stage.GetPrimAtPath(self._prim_path)\n        UsdShade.MaterialBindingAPI.Apply(root_prim).Bind(\n            material,\n            bindingStrength=UsdShade.Tokens.strongerThanDescendants,\n        )\n\n'
    source = source.replace(method_anchor, color_method + method_anchor, 1)
    return (path, _write_payload_if_changed(source.encode('utf-8'), path, dry_run))

def _patch_planner_support_height(root: Path, dry_run: bool) -> tuple[Path, str]:
    """Expose a task-specific support height; other tasks retain 0.74 m."""
    path = root / 'env' / 'robot_manager' / 'robot_manager.py'
    source = path.read_text()
    init_anchor = '        self.robots_cfg = config.get("robots", [])\n'
    init_line = '        self.support_surface_z_m = float(config.get("support_surface_z_m", 0.74))\n'
    old = 'table_height=0.74 - root_pose[2],'
    new = 'table_height=self.support_surface_z_m - root_pose[2],'
    if init_line not in source:
        if source.count(init_anchor) != 1 or source.count(old) != 1:
            raise InstallError(f'Cannot safely patch task-specific planner support height: {path}')
        source = source.replace(init_anchor, init_anchor + init_line, 1).replace(old, new, 1)
    override_line = '        self.planner_override_path = config.get("planner_override_path", None)\n'
    if override_line not in source:
        source = source.replace(init_line, init_line + override_line, 1)
    original = 'yml_path=robot.curobo_yml_path,'
    replacement = 'yml_path=self.planner_override_path or robot.curobo_yml_path,'
    if replacement not in source:
        if source.count(original) != 1:
            raise InstallError(f'Cannot safely patch task planner configuration path: {path}')
        source = source.replace(original, replacement, 1)
    device_line = '        self.planner_device = config.get("planner_device", None)\n'
    if device_line not in source:
        source = source.replace(override_line, override_line + device_line, 1)
    device_pattern = 'compute_device\\s*=\\s*self\\.planner_device\\s*,'
    source = re.sub('(' + device_pattern + ')' + '(?:\\s*' + device_pattern + ')+', '\\1', source)
    device_arg = 'compute_device=self.planner_device,'
    if re.search(device_pattern, source) is None:
        source = source.replace(replacement, replacement + ' ' + device_arg, 1)
    try:
        compile(source, str(path), 'exec')
    except SyntaxError as exc:
        raise InstallError(f'Planner support patch produced invalid Python: {path}: {exc}') from exc
    return (path, _write_payload_if_changed(source.encode(), path, dry_run))

def _patch_gpu_devices(root, dry_run):
    paths = []
    planner = root / 'env/planner_manager/curobo_planner.py'
    source = planner.read_text()
    signature = '        table_height=0.74,\n'
    if '        compute_device=None,\n' not in source:
        if source.count(signature) != 1:
            raise InstallError('cuRobo constructor has changed; cannot patch compute device')
        source = source.replace(signature, signature + '        compute_device=None,\n', 1)
    original = '        self.device_cfg = DeviceCfg()\n'
    replacement = '        self.device_cfg = DeviceCfg(device=compute_device) if compute_device is not None else DeviceCfg()\n'
    if replacement not in source:
        if source.count(original) != 1:
            raise InstallError('cuRobo device initialization has changed')
        source = source.replace(original, replacement, 1)
    paths.append((planner, _write_payload_if_changed(source.encode(), planner, dry_run)))
    capture = root / 'env/camera_manager/capture/tiled_capture_manager.py'
    source = capture.read_text()
    original = 'device="cuda:0")'
    replacement = 'device=self.config.annotator.get("capture_device", "cuda:0"))'
    if replacement not in source:
        if source.count(original) != 1:
            raise InstallError('Tiled camera buffer allocation has changed')
        source = source.replace(original, replacement, 1)
    paths.append((capture, _write_payload_if_changed(source.encode(), capture, dry_run)))
    return paths

def _remove_stale_layouts(target_dir: Path, expected_names: set[str], dry_run: bool) -> list[str]:
    if not target_dir.exists():
        return []
    return []
    pattern = re.compile(f'{re.escape(TASK_NAME)}_\\d+\\.json')
    stale = sorted((path for path in target_dir.iterdir() if path.is_file() and pattern.fullmatch(path.name) and (path.name not in expected_names)))
    if not dry_run:
        for path in stale:
            path.unlink()
    return [path.name for path in stale]

def _remove_legacy_scene_templates(root: Path, dry_run: bool) -> list[str]:
    directory = root / 'task/RoboDojo/tasks/pick_place_tabletop'
    removed = []
    for name in ('profile.json', 'robot_layout.json', 'tabletop.usda', 't1_curobo.yml'):
        path = directory / name
        if path.is_file() or path.is_symlink():
            removed.append(str(path))
            if not dry_run:
                path.unlink()
    if not dry_run and directory.is_dir() and (not any(directory.iterdir())):
        directory.rmdir()
    return removed

def _custom_asset_requirements(layout_sources: list[Path]) -> set[tuple[str, str]]:
    requirements: set[tuple[str, str]] = set()
    for source in layout_sources:
        layout = _load_json(source)
        for object_type in ('Rigid', 'Geometry'):
            for category in layout.get(object_type, {}):
                if category.startswith('ego2sim_') and category != 'ego2sim_tablecloth':
                    requirements.add((object_type, category))
    return requirements

def _missing_custom_assets(root: Path, requirements: set[tuple[str, str]], bundled_requirements: set[tuple[str, str]] | None=None) -> list[str]:
    object_root = root / 'Assets' / 'Object' / 'RoboDojo'
    missing = []
    bundled_requirements = bundled_requirements or set()
    for (object_type, category) in sorted(requirements - bundled_requirements):
        instance_dir = object_root / object_type / category / '00000'
        if not any(((instance_dir / filename).is_file() for filename in ('object.usdz', 'object.usd'))):
            missing.append(str(instance_dir / 'object.usd[z]'))
    return missing

def install(robodojo_root: Path | str, *, profile: str=DEFAULT_PROFILE, seed: int=DEFAULT_SEED, dry_run: bool=False) -> dict[str, Any]:
    """Install one profile and return a machine-readable operation summary."""
    root = Path(robodojo_root).expanduser().resolve()
    if seed < 0:
        raise InstallError('seed must be a non-negative integer')
    if not root.is_dir():
        raise InstallError(f'RoboDojo root does not exist: {root}')
    upstream = _load_json(UPSTREAM_INFO_PATH)
    expected_commit = str(upstream['commit'])
    actual_commit = _git_head(root)
    if actual_commit != expected_commit:
        raise InstallError(f'RoboDojo commit mismatch: expected {expected_commit}, found {actual_commit}')
    _require_target_checkout(root)
    (profile_dir, manifest) = _profile_manifest(profile)
    layout_sources = _verified_layout_sources(profile_dir, manifest)
    if not TASK_SOURCE.is_file() or not CONFIG_SOURCE.is_file() or (not SCENE_HELPER_SOURCE.is_file()):
        raise InstallError('Local task Python or YAML source is missing')
    for (key, directory) in CUSTOM_ASSET_DIRECTORIES.items():
        if not all(((directory / name).is_file() for name in ('object.usd', 'metadata.json'))):
            raise InstallError(f'Incomplete bundled fruit: {key[1]}')
    task_destination = root / 'task' / 'RoboDojo' / 'tasks' / TASK_SOURCE.name
    config_destination = root / 'task' / 'RoboDojo' / 'config' / CONFIG_SOURCE.name
    layout_destination = root / 'Assets' / 'Eval_Layout' / 'RoboDojo' / CONFIG_NAME / str(seed)
    (x5_curobo_config, x5_urdf, x5_curobo_status) = _configure_x5_curobo(root, dry_run)
    (geometry_object, geometry_object_status) = _patch_geometry_color_material(root, dry_run)
    (rigid_object, rigid_object_status) = _patch_rigid_visual_color(root, dry_run)
    (planner_manager, planner_manager_status) = _patch_planner_support_height(root, dry_run)
    (t1_curobo_path, t1_curobo_status, t1_planning_urdf, t1_planning_urdf_status) = _configure_t1_curobo(root, dry_run)
    _remove_legacy_scene_templates(root, dry_run)
    gpu_files = _patch_gpu_devices(root, dry_run)
    file_results = {**{str(path): status for (path, status) in gpu_files}, str(t1_curobo_path): t1_curobo_status, str(t1_planning_urdf): t1_planning_urdf_status, str(task_destination): _write_if_changed(TASK_SOURCE, task_destination, dry_run), str(config_destination): _write_if_changed(CONFIG_SOURCE, config_destination, dry_run), str(x5_curobo_config): x5_curobo_status, str(geometry_object): geometry_object_status, str(rigid_object): rigid_object_status, str(planner_manager): planner_manager_status, str(task_destination.parent / SCENE_HELPER_SOURCE.name): _write_if_changed(SCENE_HELPER_SOURCE, task_destination.parent / SCENE_HELPER_SOURCE.name, dry_run)}
    fruit_helper = HERE / 'collection_tools/scene_helpers/fruit_assets.py'
    file_results[str(task_destination.parent / fruit_helper.name)] = _write_if_changed(fruit_helper, task_destination.parent / fruit_helper.name, dry_run)
    for (key, directory) in CUSTOM_ASSET_DIRECTORIES.items():
        if not all(((directory / name).is_file() for name in ('object.usd', 'metadata.json'))):
            raise InstallError(f'Incomplete bundled fruit: {key[1]}')
    expected_layout_names = {source.name for source in layout_sources}
    stale_removed = _remove_stale_layouts(layout_destination, expected_layout_names, dry_run)
    for source in layout_sources:
        destination = layout_destination / source.name
        file_results[str(destination)] = _write_if_changed(source, destination, dry_run)
    requirements = _custom_asset_requirements(layout_sources)
    bundled_requirements = set(CUSTOM_ASSET_SOURCES)
    for (object_type, category) in sorted(bundled_requirements):
        destination_dir = root / 'Assets' / 'Object' / 'RoboDojo' / object_type / category / '00000'
        for source in CUSTOM_ASSET_SOURCES[object_type, category]:
            if not source.is_file():
                raise InstallError(f'Missing bundled custom asset: {source}')
            destination = destination_dir / source.relative_to(CUSTOM_ASSET_DIRECTORIES[object_type, category])
            if source.name == 'metadata.json':
                payload = (json.dumps(robodojo_metadata(category, _load_json(source)), indent=2) + '\n').encode()
                file_results[str(destination)] = _write_payload_if_changed(payload, destination, dry_run)
            else:
                file_results[str(destination)] = _write_if_changed(source, destination, dry_run)
    missing_assets = _missing_custom_assets(root, requirements, bundled_requirements)
    return {'dry_run': dry_run, 'robodojo_root': str(root), 'upstream_commit': actual_commit, 'task_name': TASK_NAME, 'profile': profile, 'seed': seed, 'config_name': CONFIG_NAME, 'robot_config': ROBOT_CONFIG, 'scene_interface': 'shared_runtime.official_scene', 'support_surface_z_m': 0.765, 'x5_curobo_config': str(x5_curobo_config), 't1_curobo_config': str(t1_curobo_path), 'x5_urdf': str(x5_urdf), 'geometry_object': str(geometry_object), 'rigid_object': str(rigid_object), 'layout_destination': str(layout_destination), 'layout_count': len(layout_sources), 'installed_count': sum((status == 'installed' for status in file_results.values())), 'unchanged_count': sum((status == 'unchanged' for status in file_results.values())), 'stale_layouts_removed': stale_removed, 'missing_custom_assets': missing_assets}

def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Install the Ego2Sim P00 task into a pinned RoboDojo checkout.')
    parser.add_argument('robodojo_root', type=Path, help='Path to the RoboDojo checkout')
    parser.add_argument('--profile', default=DEFAULT_PROFILE, help=f'Generated layout profile (default: {DEFAULT_PROFILE})')
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED, help=f'RoboDojo Eval_Layout seed directory (default: {DEFAULT_SEED})')
    parser.add_argument('--dry-run', action='store_true', help='Validate and report operations without writing files')
    return parser

def main() -> int:
    args = _parser().parse_args()
    try:
        summary = install(args.robodojo_root, profile=args.profile, seed=args.seed, dry_run=args.dry_run)
    except InstallError as exc:
        print(f'ERROR: {exc}')
        return 1
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary['missing_custom_assets']:
        print('WARNING: custom assets are not complete; install/convert them on the SSH Isaac Sim host before launching this task.')
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
