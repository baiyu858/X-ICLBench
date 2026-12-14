"""Detect unrecoverable SDK log failures while the crash reporter is still alive."""
import time

FATAL_MARKERS=(
    'vkresult: error_device_lost',
    'a gpu crash occurred.',
    'corrupted size vs. prev_size',
    'double free or corruption',
    'malloc(): ',
    "terminate called after throwing an instance of 'std::system_error'",
    '[fatal] [carb.crashreporter',
    '[crash] a crash has occurred.',
    'cuda error: an illegal memory access was encountered',
)

def monitor_process(child,log_path,timeout,poll_interval=2.):
    start=time.monotonic();offset=0;carry=''
    while child.poll() is None:
        with log_path.open('r',errors='replace') as log:
            log.seek(offset);chunk=log.read();offset=log.tell()
        text=carry+chunk;lower=text.lower()
        marker=next((marker for marker in FATAL_MARKERS if marker in lower),None)
        if marker:raise RuntimeError('Unrecoverable SDK failure detected: '+marker)
        carry=text[-2048:]
        if time.monotonic()-start>timeout:raise TimeoutError('Simulation exceeded timeout')
        time.sleep(poll_interval)
