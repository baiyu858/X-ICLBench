"""Detached, restartable collection and independent Hard scene replay."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import os
from queue import Empty, Queue
import shutil
import threading
import time

from collect import ROOT, accept, admission, copy_replay_inputs, digest, finish_capture, read, render_plan, save, worker
from hard_toast import BATCH_SEED, CATALOG, POLICY, pool, slot_count
from layout import RACK_OFFSETS_XY_M
from shared_runtime.clutter_selection import episode_split
from shared_runtime.hard_lighting import hard_lighting_assignment

REPORTS = ROOT / 'reports/hard_collection'
DATASET = ROOT / 'datasets/hard'
CLEAN = ROOT / 'datasets/clean'
LEGACY_POLICIES = {'icl037_solid_native_table_surround_v2'}
HARD_FILES = ('hard_scene.json', 'hard_scene_overrides.usda', 'distractor_catalog.json',
              'hard_layout_quality.json', 'hard_head_rgb.png', 'hard_head_masks.npz')
TABLECLOTH = 'table_texture.png'


def frozen_plan():
    clean = read(CLEAN / 'manifest.json')
    families = [[row for row in clean['episodes'] if row['family'] == family] for family in range(5)]
    if clean['validated'] != 75 or [len(rows) for rows in families] != [15]*5:
        raise ValueError('Exactly 75 accepted, balanced source layouts are required')
    slots = []
    for slot in range(75):
        source = families[slot % 5][slot // 5]
        slots.append(dict(slot=slot, split=episode_split(slot), family=source['family'],
                          source_seed=source['seed'], layout_sha256=source['layout_sha256'],
                          hard_seed=BATCH_SEED+slot, count=slot_count(slot, BATCH_SEED),
                          lighting=hard_lighting_assignment(slot, BATCH_SEED)))
    return dict(policy=POLICY, seed=BATCH_SEED, clean_manifest_sha256=digest(CLEAN/'manifest.json'),
                catalog=str(CATALOG), pool=pool(), slots=slots)


def accepted_rows():
    rows = []
    for path in sorted(DATASET.glob('*/episode_*/acceptance.json')):
        row = read(path)
        if not (row['accepted'] and row['hard_policy'] in (LEGACY_POLICIES | {POLICY})
                and row['split'] == episode_split(row['slot'])
                and row['split'] == path.parent.parent.name):
            raise ValueError(f'Invalid acceptance at {path}')
        rows.append(row)
    if len({row['slot'] for row in rows}) != len(rows):
        raise ValueError('Duplicate Hard slots')
    return rows


def validate_reproduction(result, reproduced, item, capture, expected_layout):
    if not all(proof.get('success') and proof.get('complete_task')
               and proof.get('replayed_start_confirmed')
               and proof.get('hard_slot') == item['slot']
               and proof.get('hard_split') == item['split']
               and proof.get('hard_clutter_count') == item['count']
               and proof.get('layout_sha256') == expected_layout for proof in (result, reproduced)):
        return False
    plan = read(capture/'hard_scene.json')
    style = plan['table'].get('palette_source', plan['table']['style'])
    patterned = style in ('red_white_diamond', 'sage_white_woven', 'yellow_white_woven')
    appearance_valid = (style in ('red_white_diamond', 'sage_white_woven', 'yellow_white_woven',
                                  'beige', 'purple', 'blue')
                        and plan['table']['kind'] == ('pattern' if patterned else 'solid')
                        and bool(plan['table']['texture_file']) == patterned
                        and ((capture / TABLECLOTH).is_file() == patterned))
    return (reproduced.get('hard_quality_passed')
            and reproduced.get('hard_recorded_motion_clearance', {}).get('minimum_m', 0) >= .052
            and result['hard_plan_sha256'] == reproduced['hard_plan_sha256']
            and reproduced['replay_deviation_m'] <= .025
            and plan['lighting_generalization'] == item['lighting'] and appearance_valid)


def choose_motion(gpu, item, source, use_recentered, rack_variant):
    if not use_recentered:
        return source, None
    planned = REPORTS/'recentered_plans'/f"slot_{item['slot']:03d}_rack{rack_variant}"
    if (planned/'result.json').is_file() and read(planned/'result.json').get('success'):
        return planned, None
    planned.parent.mkdir(parents=True, exist_ok=True)
    if planned.exists():
        planned.rename(planned.with_name(f'{planned.name}_previous_{time.time_ns()}'))
    with admission(gpu, REPORTS) as granted:
        if not granted:
            return None, dict(stage='planning', error='STOP present')
        if rack_variant < len(RACK_OFFSETS_XY_M):
            code, result = worker(gpu, item['family'], item['source_seed'], planned,
                                  extra=('--recenter-rack', str(source), '--rack-variant', str(rack_variant)))
        else:
            # Use a fresh seed in the already qualified, more open layouts
            # when neither the original task layout nor rack variants fit.
            family = (0, 3, 4)[(rack_variant+item['slot']) % 3]
            seed = 380000 + 100*item['slot'] + rack_variant
            code, result = worker(gpu, family, seed, planned)
    if code or not result.get('success') or not result.get('complete_task'):
        return None, dict(stage='planning', code=code, error=result.get('error'))
    return planned, None


def saved_recording(item, expected_layout, current):
    attempts = REPORTS/'attempts'/f"slot_{item['slot']:03d}"
    for record in sorted(attempts.glob('*/capture/result.json'), reverse=True):
        if record.parent.parent == current or (record.parent/'acceptance.json').exists():
            continue
        result = read(record)
        if not (result.get('success') and result.get('complete_task')
                and (result.get('dataset_validation', {}).get('passed') or result.get('capture_pending_encoding'))
                and result.get('hard_policy') == POLICY and result.get('layout_sha256') == expected_layout):
            continue
        outcome = record.parent.parent/'outcome.json'
        if not outcome.is_file():
            return record.parent
        failure = read(outcome).get('error')
        if failure and (failure.get('code') in (124, 137, 143, -9, -15)
                        or failure.get('error') == 'STOP present'
                        or 'Object of type bool_' in str(failure.get('error'))
                        or str(failure.get('error')).startswith('Offline encoding exited')):
            return record.parent
    return None


def attempt(gpu, item, trial, attempt_number, use_recentered, rack_variant, encoders):
    clean = CLEAN / f"episode_{item['source_seed']:06d}"
    if read(clean/'acceptance.json')['layout_sha256'] != item['layout_sha256']:
        raise ValueError(f'Clean source layout changed: {clean}')
    source, error = choose_motion(gpu, item, clean, use_recentered, rack_variant)
    if error:
        return None, error
    source_layout = read(source/'result.json')['layout_sha256']
    seed = item['hard_seed'] + 10000*attempt_number
    capture = trial / 'capture'
    reuse = saved_recording(item, source_layout, trial)
    previous_replay = None
    if reuse is not None:
        for prior in sorted(reuse.parent.glob('reproduce*/result.json'), reverse=True):
            if validate_reproduction(read(reuse/'result.json'), read(prior), item, reuse, source_layout):
                previous_replay = prior.parent
                break
        reuse.rename(capture)
        code, result = 0, read(capture/'result.json')
        copy_replay_inputs(source, capture)
        seed = result['hard_seed']
    else:
        args = ('--hard-slot', str(item['slot']), '--hard-seed', str(seed))
        for repeat in range(3):
            preflight = trial / ('preflight' if not repeat else f'preflight_retry_{repeat}')
            with admission(gpu, REPORTS) as granted:
                if not granted:
                    return None, dict(stage='preflight', error='STOP present')
                probe_code, probe = worker(gpu, item['family'], item['source_seed'], preflight,
                                           replay=source, extra=(*args, '--smoke'))
            if probe or probe_code not in (124, 137, 143, -9, -15):
                break
        if not (probe_code == 0 and probe.get('scene_smoke_passed') and probe.get('hard_quality_passed')):
            return None, dict(stage='preflight', code=probe_code, error=probe.get('error'))
        args = (*args, '--hard-preflight', str(preflight))
        code, result = render_plan(gpu, item['family'], item['source_seed'], source, capture,
                                   reports=REPORTS, extra=args, encode=False)
    if not (code == 0 and result.get('success') and result.get('hard_plan_sha256')):
        return None, dict(stage='capture', error=result.get('error'), code=code)
    encoding = encoders.submit(finish_capture, source, capture)
    try:
        if previous_replay is not None:
            reproduce = previous_replay
            replay_code, reproduced = 0, read(reproduce/'result.json')
        else:
            for repeat in range(3):
                reproduce = trial / ('reproduce' if repeat == 0 else f'reproduce_retry_{repeat}')
                with admission(gpu, REPORTS) as granted:
                    if not granted:
                        return None, dict(stage='replay', error='STOP present')
                    replay_code, reproduced = worker(gpu, item['family'], item['source_seed'], reproduce, replay=capture)
                if reproduced or replay_code not in (124, 137, 143, -9, -15):
                    break
    finally:
        code, result = encoding.result()
    if code:
        return None, dict(stage='capture', error=result.get('error'), code=code)
    if replay_code or not validate_reproduction(result, reproduced, item, capture, source_layout):
        return None, dict(stage='replay', error=reproduced.get('error'), code=replay_code)
    for file in ('hard_layout_quality.json', 'hard_head_rgb.png', 'hard_head_masks.npz'):
        if not (capture/file).exists():
            shutil.copy2(reproduce/file, capture/file)
    result['hard_quality_passed'] = reproduced['hard_quality_passed']
    result['hard_coverage'] = reproduced['hard_coverage']
    save(capture/'result.json', result)
    row = accept(gpu, result['family'], result['seed'], capture, reproduce, code, result,
                 replay_code, reproduced)
    if not row['accepted']:
        return None, dict(stage='dataset_acceptance', error=row)
    hard_files = (*HARD_FILES, *((TABLECLOTH,) if (capture/TABLECLOTH).is_file() else ()))
    row['sha256'].update({file: digest(capture/file) for file in hard_files})
    rack_adjusted = use_recentered and rack_variant < len(RACK_OFFSETS_XY_M)
    row.update(slot=item['slot'], split=item['split'], hard_policy=POLICY, hard_seed=seed,
               clean_layout_sha256=item['layout_sha256'], reference_clean_seed=item['source_seed'],
               rack_recentered=rack_adjusted, rack_variant=rack_variant if rack_adjusted else None,
               independently_sampled_layout=use_recentered and not rack_adjusted,
               count=result['hard_clutter_count'], hard_plan_sha256=result['hard_plan_sha256'],
               lighting=result['hard_lighting'], table_palette=result['hard_table_palette'],
               tabletop_z_m=result['tabletop_z_m'], coverage=result['hard_coverage'])
    name = DATASET / item['split'] / f"episode_{item['slot']:03d}"
    row['directory'] = str(name.relative_to(DATASET))
    save(capture/'acceptance.json', row)
    name.parent.mkdir(parents=True, exist_ok=True)
    capture.rename(name)
    return row, None


def supervise(gpus, pilot):
    plan = frozen_plan()
    plan_file = REPORTS / 'batch_plan.json'
    if plan_file.exists() and read(plan_file) != plan:
        raise ValueError('Batch plan differs from the frozen plan')
    save(plan_file, plan)
    rows = accepted_rows()
    completed = {row['slot'] for row in rows}
    eligible = {0, 50} if pilot else set(range(75))
    pending = Queue()
    paused = REPORTS/'pause_checkpoint.json'
    resume_first = ({row['slot'] for row in read(paused)['pending_trials']
                     if row['media'] != 'incomplete'} if paused.is_file() else set())
    # Recover full recordings first, then run training and evaluation throughout the batch.
    for item in sorted(plan['slots'], key=lambda row: (row['slot'] not in resume_first,
                       row['slot'] if row['split'] == 'train' else 2*(row['slot']-50)+1.5)):
        if item['slot'] in eligible - completed:
            pending.put(item)
    lock = threading.Lock()
    active, failures = {}, Counter()

    def status(phase):
        counts = Counter(row['split'] for row in rows)
        result = dict(task='ICL037', profile='hard', policy=POLICY, phase=phase,
                      validated=len(rows), target=75, train=counts['train'], eval=counts['eval'],
                      active=active, failures=dict(failures))
        save(REPORTS/'status.json', result)
        save(DATASET/'manifest.json', dict(**result, episodes=sorted(rows, key=lambda row: row['slot'])))
        print(f"{phase}: {len(rows)}/75 ({counts['train']} train + {counts['eval']} eval); {active}", flush=True)

    def consume(gpu, encoders):
        while not (REPORTS/'STOP').exists():
            try:
                item = pending.get_nowait()
            except Empty:
                return
            prior_plans = sorted((REPORTS/'recentered_plans').glob(f"slot_{item['slot']:03d}_rack*/result.json"))
            viable = []
            for path in prior_plans:
                prior = read(path)
                if not prior.get('success'):
                    continue
                candidate = saved_recording(item, prior['layout_sha256'], None)
                variant = int(path.parent.name.rsplit('rack', 1)[1])
                viable.append((candidate is not None, candidate.parent.name if candidate else '', -variant))
            use_recentered = item['family'] == 1 or bool(viable)
            rack_variant = -max(viable)[2] if viable else 0
            for retry in range(16):
                trial = REPORTS/'attempts'/f"slot_{item['slot']:03d}"/str(time.time_ns())
                trial.mkdir(parents=True)
                with lock:
                    active[gpu] = dict(slot=item['slot'], trial=str(trial.relative_to(ROOT)), retry=retry)
                    status('collecting')
                try:
                    row, error = attempt(gpu, item, trial, retry, use_recentered, rack_variant, encoders)
                except Exception as exc:
                    row, error = None, dict(stage='worker', error=f'{type(exc).__name__}: {exc}')
                save(trial/'outcome.json', dict(accepted=bool(row), error=error, rack_recentered=use_recentered))
                if error:
                    reason = str(error.get('error'))
                    placement_rejected = 'Hard slot ' in reason
                    ring_rejected = 'clutter_does_not_surround_pickup' in reason
                    if use_recentered and (placement_rejected or error['stage'] == 'planning'
                                           or (ring_rejected and retry % 3 == 2)):
                        rack_variant += 1
                    use_recentered |= placement_rejected or (ring_rejected and retry % 3 == 2)
                with lock:
                    active.pop(gpu)
                    if row:
                        rows.append(row)
                    else:
                        failures[str(item['slot'])] += 1
                        print(f"slot {item['slot']} retry {retry}: {error}", flush=True)
                    status('collecting')
                if row or (REPORTS/'STOP').exists():
                    break

    with (ThreadPoolExecutor(max_workers=2) as encoders,
          ThreadPoolExecutor(max_workers=len(gpus)) as executor):
        jobs = [executor.submit(consume, gpu, encoders) for gpu in gpus]
        for job in as_completed(jobs):
            job.result()
    phase = ('complete' if len(rows) == 75 else
             'pilot_passed' if pilot and eligible <= {row['slot'] for row in rows} else 'incomplete')
    status(phase)
    return phase


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, nargs='+', required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--pilot', action='store_true')
    mode.add_argument('--qualify-and-collect', action='store_true')
    args = parser.parse_args()
    if not 1 <= len(set(args.gpu)) == len(args.gpu) <= 4 or min(args.gpu) < 0:
        parser.error('Supply 1–4 distinct physical GPU indices')
    REPORTS.mkdir(parents=True, exist_ok=True)
    DATASET.mkdir(parents=True, exist_ok=True)
    with (REPORTS/'supervisor.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save(REPORTS/'supervisor.json', dict(pid=os.getpid(), gpus=args.gpu, pilot=args.pilot))
        if args.qualify_and_collect:
            phase = supervise(args.gpu, pilot=True)
            if phase == 'pilot_passed':
                save(REPORTS/'pilot_gate.json', dict(passed=True, qualified_slots=[0, 50], policy=POLICY))
                supervise(args.gpu, pilot=False)
        else:
            supervise(args.gpu, args.pilot)

        if read(REPORTS/'status.json')['phase'] == 'complete':
            from audit_hard import verify
            verify(require_complete=True)


if __name__ == '__main__':
    main()
