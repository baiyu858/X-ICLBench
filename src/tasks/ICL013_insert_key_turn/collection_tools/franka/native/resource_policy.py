"""Current ICL013 disk policy, including atomic shared peak reservations."""
GIB = 1024 ** 3
DATA_ADMISSION_BYTES = 7 * GIB // 2
DATA_RESUME_BYTES = DATA_ADMISSION_BYTES
DATA_RUNTIME_FLOOR_BYTES = 5 * GIB // 2
EPISODE_PENDING_BYTES = 896 * 1024 ** 2
ADMISSION_RECHECK_SECONDS = 45

def data_admission_failures(available_bytes, other_reserved_bytes, pending_bytes=EPISODE_PENDING_BYTES):
    assert available_bytes >= 0 and other_reserved_bytes >= 0 and pending_bytes >= 0
    effective = available_bytes - other_reserved_bytes
    failures = []
    if effective < DATA_ADMISSION_BYTES:
        failures.append('data <3.5 GiB admission/resume headroom after other reservations')
    if effective - pending_bytes < DATA_RUNTIME_FLOOR_BYTES:
        failures.append('data pending peak breaches 2.5 GiB runtime protection floor')
    return failures

def evidence():
    return dict(data_admission_bytes=DATA_ADMISSION_BYTES, data_resume_bytes=DATA_RESUME_BYTES,
                data_runtime_floor_bytes=DATA_RUNTIME_FLOOR_BYTES,
                episode_pending_bytes=EPISODE_PENDING_BYTES,
                recheck_seconds=ADMISSION_RECHECK_SECONDS)
