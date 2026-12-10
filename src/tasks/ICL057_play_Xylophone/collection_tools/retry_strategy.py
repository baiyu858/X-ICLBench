"""Bounded search profiles selected from the completed batch's failure records.

Only search order/time changes. Physical acceptance and task time remain unchanged.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import json
import shlex
import subprocess
import time

def classify(reasons):
    text = '\n'.join(reasons).lower()
    categories = []
    for (name, terms) in (('search_budget', ('preflight budget exhausted', 'complete collision-checked key route')), ('grip', ('physical mallet grip', 'jaw convergence', 'two-finger contact', 'trial lift')), ('tracking', ('motor tracking error',)), ('pinch_geometry', ('no table-clear mallet pinch geometry',)), ('placement', ('tabletop release', 'tabletop placement')), ('scene_quality', ('clutter enters', 'outside tabletop', 'not supported', 'not completely inside', 'clearance rejected'))):
        if any((term in text for term in terms)):
            categories.append(name)
    return categories or ['other']

def make_profile(reasons, slot):
    categories = classify(reasons)
    distances = (0.055, 0.05, 0.06, 0.045, 0.04, 0.035, 0.03, 0.065) if slot >= 50 else (0.055, 0.035, 0.045, 0.05, 0.04, 0.06, 0.03, 0.065)
    if 'grip' in categories or 'tracking' in categories:
        distances = (0.045, 0.04, 0.035, 0.05, 0.055, 0.06, 0.03, 0.065)
    tilts = (0.0, 15.0, -15.0, 25.0, -25.0, 40.0, -40.0, 50.0, -50.0, 60.0, -60.0, 75.0, -75.0)
    return dict(categories=categories, distances=distances, tilts=tilts, global_seconds=1500.0, route_seconds=480.0, max_calls=960, pick_seconds=45.0)

def strategy_for(slot):
    from .failed_layout_profiles import PROFILES
    return PROFILES.get(str(slot), dict(candidate_distances=(0.035, 0.04, 0.03, 0.045, 0.05, 0.055, 0.06, 0.065), distances=(0.055, 0.035, 0.045, 0.05, 0.04, 0.06, 0.03, 0.065), tilts=(0.0, 25.0, -25.0, 40.0, -40.0, 60.0, -60.0, 75.0, -75.0), global_seconds=600.0, route_seconds=240.0, max_calls=480, pick_seconds=25.0))

def retry_slots(requested, accepted, present):
    return sorted(set(requested) - set(accepted) - set(present))
