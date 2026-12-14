"""Read GPU memory without importing CUDA before device isolation."""
import subprocess

MIN_FREE_MIB = 12288


def select_gpu(requested='auto', min_free_mib=MIN_FREE_MIB, query=None):
    if requested != 'auto':
        try:
            requested = int(requested)
        except (ValueError, TypeError):
            raise ValueError('GPU must be auto or a nonnegative index')
        if requested < 0:
            raise ValueError('GPU must be auto or a nonnegative index')
    if query is None:
        query = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
            '--format=csv,noheader,nounits'], text=True)
    available = []
    for line in query.splitlines():
        fields = [x.strip() for x in line.split(',')]
        if len(fields) != 2:
            continue
        try:
            index, free = int(fields[0]), int(fields[1])
        except ValueError:
            continue
        if requested == 'auto' or index == requested:
            available.append((index, free))
    eligible = [row for row in available if row[1] >= min_free_mib]
    if not eligible:
        summary = ', '.join(f'GPU {i}: {m} MiB' for i,m in available) or 'no readable devices'
        raise RuntimeError(f'No eligible GPU (requires {min_free_mib} MiB free): {summary}')
    # Prefer the lowest index when free memory is equal.
    index, free = max(eligible, key=lambda row: (row[1], -row[0]))
    return {'index': index, 'free_mib': free, 'min_free_mib':min_free_mib,
            'mode': 'auto' if requested == 'auto' else 'manual'}
