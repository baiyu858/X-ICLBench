"""Freeze source-number-preserving collection targets after explicit sample acceptance."""
import hashlib
import json
import re
import time
from pathlib import Path

from sample_admission import T, save

NAS_ROOT = '/nas/ouziyi/datasets/sim_franka/ICL005_beat_block_hammer'
REPRODUCTION = 'source_matched_reproduction_v1'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    authorization = json.loads((T/'reports/full_batch_authorization.json').read_text())
    assert authorization['accepted']
    live = json.loads((T/'reports/full_batch_startup_listing.json').read_text())
    inputs = json.loads((T/'reports/all_source_input_preparation.json').read_text())
    assert inputs['passed'] and inputs['source_count'] == 150
    metadata = json.loads((T/'reports/current_nas_metadata_sha256.json').read_text())
    assert metadata['passed'] and metadata['checked_unix'] >= authorization['authorized_unix']
    old_mapping = json.loads((T/'reports/source_output_mapping.json').read_text())
    audit = {r['source_episode']: r for r in json.loads((T/'reports/current_delivery_audit.json').read_text())['rows']}
    by_source = {r['source_episode']: r for r in old_mapping['rows']}
    prepared = {r['source_episode']: r for r in inputs['entries']}
    shared = Path('/autodl-fs/data/kangning/franka_config/franka.yml')
    assert sha(shared) == inputs['franka_config_sha256']
    rows, entries = [], []
    for split in ('clean', 'hard'):
        src_names = {e['name'] for e in live['roots']['sim/'+split]['entries']
                     if e.get('directory') and re.fullmatch(r'(?:ep_|episode_|episode|epiosde)\d{3}', e['name'])}
        assert len(src_names) == 75
        existing = {int(re.search(r'\d+$', e['name'])[0]): e['name']
                    for e in live['roots']['sim_franka/'+split]['entries']
                    if e.get('directory') and re.fullmatch(r'(?:ep_|episode_|episode|epiosde)\d{3}', e['name'])}
        assert {s.split('/')[1] for s in by_source if s.startswith(split+'/')} == src_names
        for source_name in sorted(src_names, key=lambda n: int(re.search(r'\d+$', n)[0])):
            source = split+'/'+source_name
            row = dict(by_source[source])
            number = row['source_number']
            item = prepared[source]
            assert sha(item['layout']) == item['layout_sha256']
            assert sha(item['source_layout']) == row['source_layout_sha256']
            canonical = NAS_ROOT+'/'+split+'/'+existing[number] if number in existing else None
            row.update(canonical_existing_path=canonical, canonical_existing_audit=audit.get(source),
                       output_episode=split+f'/episode_{number:03d}', full_batch_authorized=True)
            rec_path = T/'reports/nas_uploads'/(split+f'_episode_{number:03d}.json')
            rec = json.loads(rec_path.read_text()) if rec_path.exists() else {}
            if rec.get('status') == 'remote_verified' and rec.get('source_episode') == source:
                row.update(action='reuse_verified_current_run', status='remote_verified',
                           existing_path=rec['proof']['destination'], delivery_namespace=None,
                           publication_receipt=str(rec_path))
            elif canonical and audit.get(source, {}).get('passed'):
                row.update(action='audit_existing_candidate', status='raw_revalidation_pending',
                           existing_path=canonical, delivery_namespace=None)
            else:
                namespace = REPRODUCTION if canonical else None
                # Missing-only describes the DISTINCT delivery destination, not
                # availability of the historical source's canonical output.
                row.update(action='collect_missing', status='pending', existing_path=None,
                           delivery_namespace=namespace,
                           collection_reason='noncompliant_existing_distinct_reproduction' if canonical else 'missing_source_output',
                           target_path=NAS_ROOT+('/'+namespace if namespace else '')+'/'+row['output_episode'])
            rows.append(row)
            entries.append(dict(split=split, episode_id=number, source_episode=source,
                                output_episode=row['output_episode'], layout=item['layout'],
                                layout_sha256=item['layout_sha256'], action=row['action']))
    assert len(rows) == 150 and len({r['source_episode'] for r in rows}) == 150
    save(T/'configs/plan.json', dict(task='ICL005', franka_config_sha256=sha(shared), entries=entries))
    save(T/'configs/execution_policy.json', dict(
        policy='full_batch_source_exact_no_overwrite_v1', missing_only=True,
        missing_only_scope='fresh distinct delivery destination; original canonical path retained separately',
        existing_repair_allowed=False, existing_repair_scope='in_place_modification_forbidden',
        noncompliant_reproduction_allowed=True, existing_overwrite_allowed=False,
        sample_only=False, sample_accepted=True, full_batch_authorization=authorization,
        reproduction_namespace=REPRODUCTION, legacy_batch_disabled=True))
    save(T/'reports/source_output_mapping.json', dict(
        policy='full_batch_source_exact_no_overwrite_v1', rows=rows,
        source_count=150, prepared_unix=time.time()))
    summary = dict(total=150, verified=sum(r['status']=='remote_verified' for r in rows),
                   missing=sum(r['action']=='collect_missing' and not r['canonical_existing_path'] for r in rows),
                   reproduce_distinct=sum(r['action']=='collect_missing' and bool(r['canonical_existing_path']) for r in rows),
                   existing_raw_review=sum(r['action']=='audit_existing_candidate' for r in rows),
                   reproduction_namespace=REPRODUCTION, prepared_unix=time.time())
    save(T/'reports/full_batch_plan.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
