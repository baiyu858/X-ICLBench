"""Readonly namespace aliases to verified, byte-identical native asset cache."""
from xiclbench.paths import expand_path
from pathlib import Path
import json

def cache_binds(root):
    report = json.loads((root / 'configs/native_asset_cache.json').read_text())
    if not report.get('verified'):
        raise RuntimeError('Native asset cache not verified')
    source = Path(report['source_root'])
    cache = Path(report['cache_root'])
    if str(source) != expand_path('${ROBODOJO_ASSET_ROOT}'):
        raise ValueError('Unexpected native asset source')
    cache.resolve().relative_to(root.resolve())
    for row in report['files']:
        p = cache / row['path']
        stat = p.stat()
        if stat.st_size != row['bytes'] or stat.st_mtime_ns != row['cache_mtime_ns']:
            raise RuntimeError('Native cache changed: ' + str(p))
    args = []
    for prefix in report['prefixes']:
        args += ['--ro-bind', str(cache / prefix), str(source / prefix)]
    return args
