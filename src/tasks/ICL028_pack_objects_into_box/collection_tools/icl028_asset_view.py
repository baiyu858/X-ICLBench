"""Add the exact ICL028 object families to an isolated RoboDojo asset view."""
from pathlib import Path

from collection_pipeline.asset_overlay import reference_overlay


def task_asset_view(asset_root, destination):
    overlay = reference_overlay(asset_root, destination)
    package = Path(__file__).resolve().parents[1]
    models = package / 'assets/objects/icl028'
    target = overlay / 'Object/RoboDojo/Rigid/icl028'
    if target.is_symlink():
        target.unlink()
    target.symlink_to(models, target_is_directory=True)
    return overlay
