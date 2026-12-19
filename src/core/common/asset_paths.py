"""Resolve RoboDojo assets independently of the code checkout and symlinks."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import hashlib
import os
from pathlib import Path
import tempfile
NAS_ASSET_ROOT = Path(_public_path('${ROBODOJO_ASSET_ROOT}'))

def asset_root(repo):
    override = os.environ.get('ROBODOJO_ASSET_ROOT')
    if override:
        return Path(override).expanduser().resolve()
    if NAS_ASSET_ROOT.is_dir():
        return NAS_ASSET_ROOT
    repo = Path(repo)
    cached = repo / '.cache/robodojo_assets_repo/Assets'
    if (cached / 'Robots/x5/ARX.usd').is_file():
        return cached.resolve()
    return (repo / 'Assets').resolve()

def configure_native_asset_paths(repo):
    """Set RoboDojo paths before native loaders import them."""
    import env.global_configs as paths

    root = asset_root(repo)
    paths.ASSETS_PATH = str(root)
    paths.OBJECTS_PATH = str(root / 'Object' / paths.BENCHMARK)
    paths.ROBOTS_PATH = str(root / 'Robots')

def curobo_config_path(repo):
    """Keep native planning parameters; relocate embedded asset filenames only."""
    import yaml
    root = asset_root(repo)
    source = root / 'Robots/x5/curobo.yml'
    original = source.read_text()
    config = yaml.safe_load(original)
    kinematics = config['robot_cfg']['kinematics']
    robot = root / 'Robots/x5'
    kinematics['asset_root_path'] = str(robot)
    for key in ('urdf_path', 'usd_path', 'collision_spheres'):
        value = kinematics.get(key)
        if not isinstance(value, str):
            continue
        marker = '/Assets/Robots/x5/'
        if marker in value:
            kinematics[key] = str(robot / value.split(marker, 1)[1])
        elif key in ('urdf_path', 'usd_path') and (not Path(value).is_absolute()):
            kinematics[key] = str(robot / value)
    content = yaml.safe_dump(config, sort_keys=False)
    digest = hashlib.sha256(content.encode()).hexdigest()
    cache = Path(tempfile.gettempdir()) / ('ego2sim_curobo_' + str(os.getuid()))
    cache.mkdir(exist_ok=True, mode=448)
    destination = cache / (digest + '.yml')
    if not destination.is_file():
        with tempfile.NamedTemporaryFile(mode='w', dir=cache, delete=False) as stream:
            stream.write(content)
            temporary = Path(stream.name)
        temporary.replace(destination)
    return destination

def robot_asset_paths(repo, robot_name='x5'):
    """Resolve shared official robot files without copying them into task packages."""
    if robot_name != 'x5':
        raise ValueError('Only the shared X5 embodiment is currently supported')
    root = asset_root(repo) / 'Robots' / robot_name
    paths = {'usd': root / 'ARX.usd', 'urdf': root / 'X5A.urdf', 'curobo_source': root / 'curobo.yml', 'robot_config': root / 'robot_config.yml'}
    for (name, path) in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f'Missing official robot asset {name}: {path}')
    return paths

def official_object_paths(repo, category, model_index=0, *, object_type='Rigid'):
    """Resolve one model from the same official library used by LayoutManager."""
    import re
    if not re.fullmatch('[A-Za-z_][A-Za-z0-9_]*', category):
        raise ValueError('Invalid official object category')
    if object_type not in ('Rigid', 'Geometry', 'Dynamic', 'Articulation', 'Garment', 'Fluid'):
        raise ValueError('Unsupported official object type')
    if isinstance(model_index, bool) or not isinstance(model_index, int) or model_index < 0:
        raise ValueError('Model index must be a nonnegative integer')
    directory = asset_root(repo) / 'Object/RoboDojo' / object_type / category / f'{model_index:05d}'
    usd = directory / 'object.usdz'
    if not usd.is_file():
        usd = directory / 'object.usd'
    paths = {'usd': usd, 'metadata': directory / 'metadata.json'}
    for (name, path) in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f'Missing official object asset {name}: {path}')
    description = directory / 'description.json'
    if description.is_file():
        paths['description'] = description
    return paths
