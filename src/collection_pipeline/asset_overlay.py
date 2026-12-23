"""Writable asset overlays for native-generated reference object wrappers."""
import os
from pathlib import Path


def reference_overlay(source, destination, *, writable_dirs=()):
    source, destination = Path(source), Path(destination)
    mutable = {'Object', 'Object/RoboDojo', 'Object/RoboDojo/Rigid', 'Object/RoboDojo/Geometry',
               'Object/RoboDojo/Rigid/block', 'Object/RoboDojo/Geometry/reference_clutter'}
    mutable.update(writable_dirs)
    def link_tree(base, target, relative=''):
        target.mkdir(parents=True, exist_ok=True)
        for entry in base.iterdir():
            rel = relative + '/' + entry.name if relative else entry.name
            out = target / entry.name
            if rel in mutable and entry.is_dir():
                link_tree(entry, out, rel)
            elif not out.exists() and not out.is_symlink():
                out.symlink_to(entry.absolute(), target_is_directory=entry.is_dir())
    link_tree(source, destination)
    for relative in mutable:
        (destination / relative).mkdir(parents=True, exist_ok=True)
    return destination
