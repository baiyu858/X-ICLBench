"""Record normal Python exits and SIGTERM without changing signal semantics."""
import atexit,json,os,signal,time,traceback
from pathlib import Path

def install(runtime):
    import builtins
    if getattr(builtins,'_icl053_exit_diagnostics',False):return
    builtins._icl053_exit_diagnostics=True
    journal=Path(runtime)/'worker_exit_events.jsonl'
    def record(event,**extra):
        try:
            with journal.open('a') as stream:
                stream.write(json.dumps({'time':time.time(),'pid':os.getpid(),'event':event,**extra})+'\n');stream.flush();os.fsync(stream.fileno())
        except OSError:pass
    atexit.register(lambda:record('python_atexit'))
    previous=signal.getsignal(signal.SIGTERM)
    def terminated(number,frame):
        record('SIGTERM',stack=traceback.format_stack(frame))
        if callable(previous):return previous(number,frame)
        signal.signal(number,previous)
        if previous==signal.SIG_DFL:os.kill(os.getpid(),number)
    signal.signal(signal.SIGTERM,terminated)
    record('diagnostics_installed')
