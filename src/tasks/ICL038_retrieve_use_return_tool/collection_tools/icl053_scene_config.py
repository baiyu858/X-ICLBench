"""读取共用场景配置 configs/scene_common.yml（kn）。不导入仿真器，可单独运行。

任务脚本里的用法：
    from scene_config import add_config_args, load_from_args
    add_config_args(parser)          # 增加 --config / --set / --head-camera / --light / --list-appearance
    a = parser.parse_args()
    SC = load_from_args(a)           # 得到合并了 --set 覆盖的配置字典
    head = head_camera(SC); wrist = SC['cameras']['wrist']; light = light_preset(SC)
    table = resolve_table(SC, '2', seed=3); cabinet = resolve_cabinet(SC, 'original')

命令行：
    python scene_config.py --show                 打印当前生效的全部配置
    python scene_config.py --list-appearance      列出桌面样式和柜子颜色
    python scene_config.py --show --set cameras.wrist.rotate_xyz_deg=[0,-80,0]   查看覆盖后的结果
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import argparse
import copy
import sys
from pathlib import Path
import numpy as np
import yaml
HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / 'configs/scene_common.yml'

def _apply_set(cfg, item):
    """item 形如 a.b.c=值；值按 YAML 解析（数字、列表、字符串都行）；列表元素用数字下标。"""
    if '=' not in item:
        raise ValueError(f'--set 需要写成 路径=值：{item}')
    (key, raw) = item.split('=', 1)
    value = yaml.safe_load(raw)
    node = cfg
    parts = key.strip().split('.')
    for part in parts[:-1]:
        node = node[int(part)] if isinstance(node, list) else node.setdefault(part, {})
    last = parts[-1]
    if isinstance(node, list):
        node[int(last)] = value
    else:
        if last not in node:
            raise KeyError(f'--set 的路径在配置里不存在：{key}（新加项请直接写进配置文件）')
        node[last] = value

def load_scene_config(path=None, sets=()):
    path = Path(path) if path else DEFAULT_CONFIG
    cfg = yaml.safe_load(path.read_text())
    for item in sets or ():
        _apply_set(cfg, item)
    cfg['_source'] = {'file': str(path.resolve()), 'overrides': list(sets or ())}
    validate(cfg)
    return cfg

def validate(cfg):
    r = cfg['robots']
    if r['type'] != 'x5':
        raise ValueError(f"robots.type 目前只支持 x5：{r['type']}")
    for side in ('left', 'right'):
        arm = r['arms'][side]
        if len(arm['base_pos']) != 3 or len(arm['base_quat_wxyz']) != 4:
            raise ValueError(f'robots.arms.{side} 的 base_pos 要 3 个数、base_quat_wxyz 要 4 个数')
    if r['init_joint_pos'] is not None and len(r['init_joint_pos']) != 6:
        raise ValueError('robots.init_joint_pos 要么 null，要么 6 个数（joint1~6）')
    w = cfg['cameras']['wrist']
    if len(w['pos']) != 3 or len(w['rotate_xyz_deg']) != 3:
        raise ValueError('cameras.wrist 的 pos、rotate_xyz_deg 都要 3 个数')
    for kind in ('head', 'lights'):
        node = cfg['cameras']['head'] if kind == 'head' else cfg['lights']
        if not 0 <= int(node['active']) < len(node['presets']):
            raise ValueError(f"{kind}.active={node['active']} 超出 presets 范围 0~{len(node['presets']) - 1}")
    names = [s['name'] for s in cfg['appearance']['table_styles']]
    if len(set(names)) != len(names):
        raise ValueError('appearance.table_styles 里有重名')
    for s in cfg['appearance']['table_styles']:
        if s['kind'] not in ('clean', 'solid', 'wood', 'pattern'):
            raise ValueError(f"桌面样式 {s['name']} 的 kind 只能是 clean/solid/wood/pattern")
    return cfg

def add_config_args(parser):
    g = parser.add_argument_group('共用场景配置（configs/scene_common.yml）')
    g.add_argument('--config', type=Path, default=None, help='配置文件路径，默认 configs/scene_common.yml')
    g.add_argument('--set', action='append', default=[], metavar='路径=值', help='临时覆盖一项配置，可写多次，例 --set cameras.wrist.rotate_xyz_deg=[0,-80,0]')
    g.add_argument('--head-camera', type=int, default=None, help='头部相机档位编号（cameras.head.presets）')
    g.add_argument('--light', type=int, default=None, help='灯光档位编号（lights.presets）')
    g.add_argument('--list-appearance', action='store_true', help='列出桌面样式和柜子颜色后退出')
    return parser

def load_from_args(a):
    sets = list(a.set)
    if a.head_camera is not None:
        sets.append(f'cameras.head.active={a.head_camera}')
    if a.light is not None:
        sets.append(f'lights.active={a.light}')
    cfg = load_scene_config(a.config, sets)
    if a.list_appearance:
        print_appearance(cfg)
        raise SystemExit(0)
    return cfg

def save_used(cfg, out_dir):
    """把本次实际使用的配置（含覆盖）存到输出目录，便于复现。"""
    (Path(out_dir) / 'scene_config_used.yml').write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))

def head_camera(cfg):
    h = cfg['cameras']['head']
    return copy.deepcopy(h['presets'][int(h['active'])])

def light_preset(cfg):
    l = cfg['lights']
    return copy.deepcopy(l['presets'][int(l['active'])])

def arm_names(cfg):
    return list(cfg['robots']['arms'])

def base_pos(cfg, side):
    return np.asarray(cfg['robots']['arms'][side]['base_pos'], float)

def table_top_z(cfg):
    t = cfg['table']
    return float(t['center'][2] + t['size'][2] / 2)

def parse_rgb(text):
    parts = [float(v) for v in str(text).split(',')]
    if len(parts) != 3 or not all((0.0 <= v <= 1.0 for v in parts)):
        raise ValueError(f'颜色须为 r,g,b 三个 0~1 的数：{text}')
    return parts

def _find_style(cfg, text):
    styles = cfg['appearance']['table_styles']
    text = str(text).strip()
    if text.isdigit():
        i = int(text)
        if i >= len(styles):
            raise ValueError(f'样式编号 {i} 不存在，可选 0~{len(styles) - 1}')
        return styles[i]
    for s in styles:
        if s['name'] == text:
            return s
    return None

def resolve_table(cfg, text=None, seed=None):
    """桌面外观。返回值格式与她的 table_appearance.sample_table_appearance 相同，
    木纹 texture_seed / grain_direction 的生成方式也相同（同样式同种子得到同样纹理）。"""
    d = cfg['appearance']['defaults']
    text = d['table_style'] if text is None else text
    seed = int(d['table_seed'] if seed is None else seed)
    s = _find_style(cfg, text)
    if s is not None and s['kind'] == 'clean':
        return {'style': s['name'], 'kind': 'clean', 'base_color_rgb': list(s['rgb'])}
    if s is None:
        return {'policy': 'custom_rgb', 'seed': None, 'style': 'custom', 'kind': 'solid', 'base_color_rgb': parse_rgb(text), 'texture_seed': None, 'grain_direction': 0, 'roughness': 0.78, 'texture_file': None, 'physics_modified': False}
    if seed < 0:
        raise ValueError('table_seed 须为非负整数')
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7319]))
    return {'policy': 'kn_scene_common_v1', 'seed': seed, 'style': s['name'], 'kind': s['kind'], 'base_color_rgb': list(s['rgb']), 'texture_seed': int(rng.integers(0, 2 ** 31)), 'grain_direction': int(rng.integers(0, 2)), 'roughness': 0.78 if s['kind'] == 'solid' else 0.64 if s['kind'] == 'wood' else 0.82, 'texture_file': 'table_texture.png' if s['kind'] in ('wood', 'pattern') else None, 'physics_modified': False, **({'pattern_scale_version': 'dense_28x22_v2'} if s['name'] in ('red_white_diamond', 'sage_white_woven', 'yellow_white_woven') else {})}

def resolve_cabinet(cfg, text=None):
    """柜子颜色：original 返回 None（保持资产原样）；其余只用纯色（取样式底色）。"""
    text = str(cfg['appearance']['defaults']['cabinet_color'] if text is None else text).strip()
    if text == 'original':
        return None
    if text in ('coffee_white', 'coffee_white_contrast'):
        contrast = text == 'coffee_white_contrast'
        return {'policy': 'cabinet_two_tone', 'seed': None, 'style': text, 'kind': 'two_tone', 'base_color_rgb': [0.7, 0.65, 0.56] if contrast else [0.94, 0.92, 0.87], 'drawer_color_rgb': [0.81, 0.78, 0.71] if contrast else [0.94, 0.92, 0.87], 'top_border_color_rgb': [0.94, 0.92, 0.87], 'top_inset_color_rgb': [0.35, 0.18, 0.09], 'handle_color_rgb': [0.12, 0.055, 0.025], 'texture_seed': None, 'grain_direction': 0, 'roughness': 0.6, 'texture_file': None, 'physics_modified': False}
    s = _find_style(cfg, text)
    rgb = list(s['rgb']) if s is not None else parse_rgb(text)
    return {'policy': 'cabinet_solid', 'seed': None, 'style': s['name'] if s else text, 'kind': 'solid', 'base_color_rgb': rgb, 'texture_seed': None, 'grain_direction': 0, 'roughness': 0.6, 'texture_file': None, 'physics_modified': False}

def print_appearance(cfg):
    print('桌面样式 --table-style（填编号、名称或 r,g,b）：')
    for (i, s) in enumerate(cfg['appearance']['table_styles']):
        print(f"  {i:2d}  {s['name']:15s} {s['kind']:5s} {tuple(s['rgb'])}")
    print('柜子颜色 --cabinet-color：original、coffee_white、coffee_white_contrast（暖白柜体/抽屉＋白色顶框＋咖色内区/把手）、上表编号/名称（纯色）、或 r,g,b')
    print('默认值：', cfg['appearance']['defaults'])
if __name__ == '__main__':
    p = argparse.ArgumentParser(description='查看共用场景配置')
    add_config_args(p)
    p.add_argument('--show', action='store_true', help='打印当前生效的全部配置')
    a = p.parse_args()
    c = load_from_args(a)
    if a.show or len(sys.argv) == 1:
        print(yaml.safe_dump(c, allow_unicode=True, sort_keys=False))
        print('当前头部相机：', head_camera(c)['name'], '｜当前灯光：', light_preset(c)['name'])
