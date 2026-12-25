"""Resolve actual files rather than assuming a visible Assets directory is populated."""
import os
from pathlib import Path

def resolve_assets(config, repo, override=None, franka_override=None):
    repo=Path(repo)
    light=config['lights']['presets'][int(config['lights']['active'])]
    relative=[config['environment']['room']['usd']]
    if light.get('texture'):relative.append(light['texture'])
    material='Material/'+config['environment']['ground']['materials']['default']
    requested=override or os.environ.get('ROBODOJO_ASSET_ROOT')
    candidates=[Path(requested).expanduser()] if requested else [
        Path('/nas/ouziyi/RoboDojo/.cache/robodojo_assets_repo/Assets'),
        repo/'.cache/robodojo_assets_repo/Assets',repo/'Assets',
        Path('/nas/ouziyi/RoboDojo/Assets')]
    def inspect(root):
        robot=Path(franka_override).expanduser() if franka_override else root/'Robots/franka/Franka.usd'
        missing=[str(root/r) for r in relative if not (root/r).is_file()]
        if not robot.is_file():missing.append(str(robot))
        if not list((root/material).glob('*.mdl')):missing.append(str(root/material/'*.mdl'))
        return robot,missing
    evaluated=[(root,*inspect(root)) for root in candidates]
    root,robot,missing=min(evaluated,key=lambda item:len(item[2]))
    return root,robot,missing,[{'root':str(r),'missing':m} for r,_,m in evaluated]
