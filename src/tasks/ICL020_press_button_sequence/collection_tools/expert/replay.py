"""Retiming of recorded cuRobo motor targets; never teleport measured states."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import hashlib
import json
import math
from pathlib import Path
import numpy as np

class Replay:

    def __init__(self, source, scale, target_duration):
        self.source = Path(source)
        self.result = _public_loads((self.source / 'result.json').read_text())
        if self.result.get('success') is not True:
            raise ValueError('Only successful source episodes may be replayed')
        self.layout = _public_loads((self.source / 'source_layout.json').read_text())
        rows = [_public_loads(line) for line in (self.source / 'trajectory.jsonl').open()]
        self.times = np.asarray([r['time_s'] for r in rows], float)
        self.commands = np.asarray([[robot['joint_position_command'] for robot in r['robots']] for r in rows], float)
        self.initial = np.asarray([r['positions'] for r in rows[0]['robots']], float)
        if len(rows) < 2 or self.commands.shape != (len(rows), 2, 8) or (not np.isfinite(self.commands).all()) or (not np.isfinite(self.times).all()) or (self.times[0] != 0) or np.any(np.diff(self.times) <= 0):
            raise ValueError('Source motor trajectory is incomplete or nonfinite')
        self.phases = [[robot['phase'] for robot in r['robots']] for r in rows]
        self.assignment = self.result['arm_assignment']
        self.continuous_pairs = []
        events = self.result['events']
        for i in range(3):
            (left, right) = (f'button{i}', f'button{i + 1}')
            if self.assignment[left] != self.assignment[right]:
                continue
            start = next((e['step'] for e in events if e['phase'] == f'retreat_{left}'))
            end = next((e['step'] for e in events if e['phase'] == f'press_{right}'))
            if any((start <= e['step'] < end and e['phase'].startswith(('return_to_origin', 'open_gripper')) for e in events)):
                raise ValueError(f'Source contains an intermediate reset between {left} and {right}')
            self.continuous_pairs.append([left, right])
        self.scale = min(float(scale), (float(target_duration) - 0.4) / self.times[-1])
        if not 0 < self.scale <= 1:
            raise ValueError('Invalid replay time scale')
        self.duration = float(self.times[-1] * self.scale)
        self.hashes = {name: hashlib.sha256((self.source / name).read_bytes()).hexdigest() for name in ('result.json', 'source_layout.json', 'trajectory.jsonl')}

    def command(self, timestamp):
        source_time = min(float(timestamp) / self.scale, self.times[-1])
        index = min(int(np.searchsorted(self.times, source_time, side='right') - 1), len(self.times) - 2)
        fraction = (source_time - self.times[index]) / (self.times[index + 1] - self.times[index])
        targets = self.commands[index] * (1 - fraction) + self.commands[index + 1] * fraction
        return (targets, self.phases[index])

    def run(self, episode):
        current = np.asarray([a.robot.get_joint_positions()[a.arm + a.grip] for a in episode.arms])
        if np.max(np.abs(current - self.initial)) > 0.025:
            raise RuntimeError('Native initial joints differ from the recorded successful source')
        episode.result.update(replay_source=str(self.source), replay_source_sha256=self.hashes, source_duration_s=float(self.times[-1]), replay_time_scale=self.scale, replay_control='interpolated original cuRobo joint position targets; native physics and reward', continuous_same_arm_pairs=self.continuous_pairs, source_arm_assignment=self.assignment, planner_backend='recorded_curobo', target_duration_s=episode.args.target_duration)
        previous = [None, None]
        count = math.ceil(self.duration / episode.physics_dt)
        for tick in range(1, count + 1):
            (targets, phases) = self.command(tick * episode.physics_dt)
            for (index, arm) in enumerate(episode.arms):
                if previous[index] != phases[index]:
                    episode.mark(arm, phases[index])
                    previous[index] = phases[index]
                arm.command(targets[index, :6], grip=float(targets[index, 6]))
            episode.step()
        for _ in range(math.ceil(0.25 / episode.physics_dt)):
            for (index, arm) in enumerate(episode.arms):
                arm.command(self.commands[-1, index, :6], grip=float(self.commands[-1, index, 6]))
            episode.step()
