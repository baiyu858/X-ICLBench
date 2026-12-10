"""One wall-clock budget and infeasible-goal cache per unchanged pickup scene."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import time
import numpy as np

class PreflightBudgetExceeded(RuntimeError):
    pass

class CandidateBudgetExceeded(RuntimeError):
    pass

class PreflightBudget:

    def __init__(self, seconds=300.0, max_calls=240):
        self.deadline = time.monotonic() + seconds
        self.max_calls = max_calls
        self.calls = 0
        self.cache_hits = 0
        self.failures = {}
        self.successes = {}
        self.namespace = None
        self.candidate_deadline = None

    def begin_candidate(self, seconds=25.0):
        self.check()
        self.candidate_deadline = min(self.deadline, time.monotonic() + seconds)

    def check(self):
        if time.monotonic() >= self.deadline or self.calls >= self.max_calls:
            raise PreflightBudgetExceeded('Global pickup preflight budget exhausted')
        if self.candidate_deadline is not None and time.monotonic() >= self.candidate_deadline:
            raise CandidateBudgetExceeded('Pickup candidate time budget exhausted')

    def plan(self, backend, index, current, position, rotation, phase, carried=None):
        self.check()
        goal = (self.namespace, index, carried, phase, tuple(np.asarray(position).round(8)), tuple(np.asarray(rotation).round(8).ravel()))
        exact = goal + (tuple(np.asarray(current).round(8)), phase)
        if exact in self.successes:
            self.cache_hits += 1
            return self.successes[exact].copy()
        if exact in self.failures:
            self.cache_hits += 1
            raise RuntimeError('Cached preflight rejection: ' + self.failures.get(exact, ''))
        self.calls += 1
        try:
            path = backend.plan_pose(index, current, position, rotation, phase, carried)
            self.successes[exact] = np.asarray(path).copy()
            return path
        except RuntimeError as exc:
            text = str(exc)
            if any((t in text.lower() for t in ('out of memory', 'cuda error', 'illegal memory'))):
                raise
            self.failures[exact] = text
            raise
