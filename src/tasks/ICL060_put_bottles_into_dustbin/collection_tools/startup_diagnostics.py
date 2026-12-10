"""Keep fatal signals and close callers visible instead of clean-looking Kit exits."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from datetime import datetime
import faulthandler, json, os, signal, traceback
from pathlib import Path

def record(directory, event, **extra):
    path = Path(directory) / 'startup_diagnostics.jsonl'
    with path.open('a') as stream:
        stream.write(json.dumps(dict(event=event, pid=os.getpid(), at=datetime.now().astimezone().isoformat(), **extra)) + '\n')
        stream.flush()
        os.fsync(stream.fileno())

def install(app, directory):
    directory = Path(directory)
    record(directory, 'app_started', previous_handlers={signal.Signals(s).name: str(signal.getsignal(s)) for s in (signal.SIGTERM, signal.SIGABRT, signal.SIGSEGV)})
    original_close = app.close

    def close(*args, **kwargs):
        record(directory, 'app_close_requested', stack=traceback.format_stack())
        return original_close(*args, **kwargs)
    app.close = close

    def terminate(signum, frame):
        record(directory, 'termination_signal', signal=signal.Signals(signum).name, stack=traceback.format_stack(frame))
        raise KeyboardInterrupt('termination signal ' + signal.Signals(signum).name)
    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    faulthandler.disable()
    signal.signal(signal.SIGABRT, signal.SIG_DFL)
    signal.signal(signal.SIGSEGV, signal.SIG_DFL)
    app._icl060_fatal_log = (directory / 'native_failure.log').open('a', buffering=1)
    faulthandler.enable(file=app._icl060_fatal_log, all_threads=True)
    faulthandler.cancel_dump_traceback_later()
    record(directory, 'fatal_diagnostics_installed', periodic_thread_dump=False)
