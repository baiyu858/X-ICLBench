"""Allocate each demo attempt atomically, preserving existing recordings."""
from pathlib import Path

def create_output_directory(requested):
    requested=Path(requested).resolve()
    candidate=requested
    attempt=0
    while True:
        try:
            candidate.mkdir(parents=True,exist_ok=False)
            return candidate
        except FileExistsError:
            attempt+=1
            candidate=requested.with_name(f'{requested.name}_retry_{attempt:03d}')
