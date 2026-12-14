"""Reduce depth storage while verifying exact Parquet rows before replacement."""
import argparse
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import time

import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[2]
BATCH_ROWS=50


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def repack(directory,*,archived=False,diagnostic=False):
    directory=directory.resolve()
    approved = ((ROOT/'reports/initial_frame/before_fix',
                 ROOT/'reports/action_review/side_sweep_archive',
                 ROOT/'reports/action_review/previous_technique',
                 ROOT/'reports/motion_quality/before_fix') if archived else (ROOT/'datasets/clean',))
    if diagnostic:
        result=directory/'result.json'
        if (not directory.is_relative_to(ROOT/'reports') or not result.is_file()
                or time.time()-result.stat().st_mtime<1800
                or not json.loads(result.read_text()).get('result_complete')):
            raise ValueError('diagnostic depth requires a settled attempt under reports')
    elif directory.parent not in approved:
        raise ValueError('depth path must be an episode in a documented collection or archive')
    if not diagnostic and not (directory/'acceptance.json').is_file():
        raise ValueError('only accepted clean episode depth is eligible')
    original=directory/'depth.parquet'
    output=directory/'depth.repack.tmp'
    record=directory/'depth_storage.json'
    if record.exists():
        return
    modalities=directory/'modalities.json'
    if modalities.is_file() and json.loads(modalities.read_text()).get(
            'depth',{}).get('parquet_encoding')=='zstd12':
        return
    source=pq.ParquetFile(original)
    original_bytes=original.stat().st_size
    dictionary_columns=[name for name in source.schema_arrow.names if name!='depth_data']
    try:
        with pq.ParquetWriter(output,source.schema_arrow,compression='zstd',compression_level=12,
                              use_dictionary=dictionary_columns) as writer:
            for batch in source.iter_batches(batch_size=BATCH_ROWS,use_threads=False):
                writer.write_batch(batch)
        reencoded=pq.ParquetFile(output)
        if (not source.schema_arrow.equals(reencoded.schema_arrow,check_metadata=True)
                or source.metadata.num_rows!=reencoded.metadata.num_rows):
            raise ValueError('depth Parquet schema or row count changed')
        for index,pair in enumerate(zip_longest(source.iter_batches(batch_size=BATCH_ROWS,use_threads=False),
                                               reencoded.iter_batches(batch_size=BATCH_ROWS,use_threads=False))):
            a,b=pair
            if a is None or b is None or not a.equals(b,check_metadata=True):
                raise ValueError(f'depth rows changed in batch {index}')
        if output.stat().st_size >= original_bytes:
            return
        details=dict(encoding='parquet_zstd12',original_bytes=original_bytes,
                     compacted_bytes=output.stat().st_size,rows=source.metadata.num_rows,
                     sha256=sha(output),all_rows_bitwise_equal=True)
        output.replace(original)
        record.write_text(json.dumps(details,indent=2)+'\n')
        print(directory.name,json.dumps(details),flush=True)
    finally:
        output.unlink(missing_ok=True)


def host_has_repack_capacity():
    memory = next(line for line in Path('/proc/meminfo').read_text().splitlines()
                  if line.startswith('MemAvailable:'))
    io_pressure = Path('/proc/pressure/io').read_text().splitlines()[0].split()[1]
    return int(memory.split()[1]) >= 24*1024**2 and float(io_pressure.split('=')[1]) < 50.


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path,nargs='?')
    p.add_argument('--watch',action='store_true')
    p.add_argument('--archived',action='store_true')
    p.add_argument('--diagnostic',action='store_true')
    a=p.parse_args()
    if a.watch == bool(a.directory):
        p.error('choose one accepted episode directory or --watch')
    if a.watch and (a.archived or a.diagnostic) or a.archived and a.diagnostic:
        p.error('choose one explicit archive or diagnostic directory')
    if a.directory:
        repack(a.directory,archived=a.archived,diagnostic=a.diagnostic)
        return
    produced=set()
    while True:
        current=set()
        for directory in sorted((ROOT/'datasets/clean').glob('episode_*')):
            try:
                evidence=(directory/'acceptance.json').stat()
            except FileNotFoundError:
                continue
            generation=(directory,evidence.st_ino,evidence.st_mtime_ns)
            current.add(generation)
            if generation in produced:
                continue
            if not host_has_repack_capacity():
                break
            try:
                repack(directory)
            except (OSError,ValueError) as exc:
                print(f'{directory.name}: {exc}',flush=True)
            else:
                produced.add(generation)
        if len(current)==75 and current.issubset(produced):
            break
        time.sleep(30)


if __name__=='__main__':
    main()
