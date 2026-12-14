"""Repack depth in superseded local collections, verifying every decoded row."""
import argparse
import hashlib
from itertools import zip_longest
import json
import os
from pathlib import Path

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / 'prior_collection'
ROWS_PER_BATCH = 10


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def repack(directory):
    directory = directory.resolve()
    relative = directory.relative_to(ARCHIVE)
    if (len(relative.parts) != 3 or relative.parts[1] != 'episodes'
            or relative.parts[0] == 'pre_native_overhead_outline_20261201'):
        raise ValueError(f'Only depth in older archived episodes can be repacked: {directory}')
    if json.loads((directory / 'episode.json').read_text())['status'] != 'validated':
        raise ValueError(f'Archived episode was never accepted: {directory}')
    original = directory / 'depth.parquet'
    temporary = directory / 'depth.repack.tmp'
    report = directory / 'archive_depth_storage.json'
    if report.exists():
        return 0
    source = pq.ParquetFile(original)
    original_size = original.stat().st_size
    dictionary = [name for name in source.schema_arrow.names if name != 'depth_data']
    try:
        with pq.ParquetWriter(temporary, source.schema_arrow, compression='zstd',
                              compression_level=9, use_dictionary=dictionary) as writer:
            for batch in source.iter_batches(batch_size=ROWS_PER_BATCH, use_threads=False):
                writer.write_batch(batch)
        repacked = pq.ParquetFile(temporary)
        if (not source.schema_arrow.equals(repacked.schema_arrow, check_metadata=True)
                or source.metadata.num_rows != repacked.metadata.num_rows):
            raise ValueError(f'Depth schema or row count changed: {directory}')
        for old, new in zip_longest(source.iter_batches(batch_size=ROWS_PER_BATCH, use_threads=False),
                                    repacked.iter_batches(batch_size=ROWS_PER_BATCH, use_threads=False)):
            if old is None or new is None or not old.equals(new, check_metadata=True):
                raise ValueError(f'Decoded depth rows changed: {directory}')
        saved = original_size - temporary.stat().st_size
        if saved > 0:
            evidence = {'original_sha256': sha256(original), 'repacked_sha256': sha256(temporary),
                        'rows': source.metadata.num_rows, 'decoded_rows_exact': True, 'bytes_saved': saved}
            temporary.replace(original)
            report.write_text(json.dumps(evidence, indent=2) + '\n')
            return saved
        return 0
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episodes', type=Path, nargs='+')
    args = parser.parse_args()
    os.nice(14)
    total = 0
    for episode in args.episodes:
        saved = repack(episode)
        total += saved
        print(f'{episode}: {saved / 2**20:.1f} MiB saved', flush=True)
    print(f'Saved {total / 2**20:.1f} MiB total.', flush=True)
