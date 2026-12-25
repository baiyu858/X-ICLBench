"""Bounded NVML probes: an uninterruptible nvidia-smi must not hang scheduling."""
from pathlib import Path
import json,os,signal,subprocess,time,fcntl

ROOT=Path(__file__).resolve().parents[2]

class ResourceUnavailable(RuntimeError):pass

def gpu_probe(gpu,*,maximum_age=12.,deadline=8.):
    cache=ROOT/'cache/gpu_probes';cache.mkdir(parents=True,exist_ok=True)
    record=cache/f'gpu{gpu}.json'
    with (cache/f'gpu{gpu}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:previous=json.loads(record.read_text())
        except (OSError,ValueError):previous={}
        if previous.get('valid') and time.time()-previous.get('finished_at',0)<maximum_age:return previous
        pid=previous.get('query_pid')
        if pid:
            try:
                state=Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1].split()[0]
                argv=Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0')
                if state!='Z' and any('nvidia-smi' in word for word in argv):return None
            except (OSError,ValueError,UnicodeError):pass
        stamp=time.time_ns();out=cache/f'gpu{gpu}_{stamp}.stdout';err=cache/f'gpu{gpu}_{stamp}.stderr'
        command=['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free,memory.total,utilization.gpu','--format=csv,noheader,nounits']
        with out.open('x') as stdout,err.open('x') as stderr:
            query=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,start_new_session=True)
        data={'query_pid':query.pid,'started_at':time.time(),'valid':False,'stdout':str(out),'stderr':str(err)}
        record.write_text(json.dumps(data)+'\n')
        start=time.monotonic()
        while query.poll() is None and time.monotonic()-start<deadline:time.sleep(.05)
        if query.poll() is None:
            # Never communicate()/wait() after timeout: a D-state kernel wait may
            # ignore SIGKILL until the driver wakes. Only this newly spawned probe is signaled.
            try:os.kill(query.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            data['timed_out']=True;record.write_text(json.dumps(data)+'\n');return None
        try:
            if query.returncode!=0:raise ValueError('nvidia-smi failed')
            free,total,util=[int(v.strip()) for v in out.read_text().strip().split(',')]
            data.update(valid=True,finished_at=time.time(),free_mib=free,total_mib=total,utilization=util)
            record.write_text(json.dumps(data)+'\n');return data
        except (OSError,ValueError):return None

def gpu_free_mib(gpu):
    result=gpu_probe(gpu)
    if result is None:raise ResourceUnavailable(f'GPU{gpu}: driver telemetry unavailable; no new launch allowed')
    return result['free_mib']

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--gpu',type=int,required=True);a=parser.parse_args()
    print(json.dumps(gpu_probe(a.gpu),indent=2))
