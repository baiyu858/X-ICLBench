"""Bounded CUDA-driver health; responsive NVML alone does not prove CUDA works."""
from pathlib import Path
import ctypes,fcntl,json,os,signal,subprocess,sys,time

ROOT=Path(__file__).resolve().parents[3]

def worker():
    row={'uvm_open_ok':False}
    try:
        fd=os.open('/dev/nvidia-uvm',os.O_RDWR|os.O_CLOEXEC);os.close(fd)
        row['uvm_open_ok']=True
    except OSError as error:
        row.update(uvm_open_errno=error.errno,uvm_open_error=str(error))
    try:
        cuda=ctypes.CDLL('libcuda.so.1');code=int(cuda.cuInit(0));name=ctypes.c_char_p()
        cuda.cuGetErrorName(code,ctypes.byref(name))
        row.update(cuInit=code,error_name=name.value.decode() if name.value else None)
        if code==0:
            count=ctypes.c_int();status=int(cuda.cuDeviceGetCount(ctypes.byref(count)))
            row.update(device_count_status=status,device_count=count.value)
    except (OSError,AttributeError) as error:row['library_error']=str(error)
    row['passed']=bool(row['uvm_open_ok'] and row.get('cuInit')==0 and row.get('device_count',0)>0)
    return row

def probe(*,deadline=8.,maximum_age=10.):
    cache=ROOT/'cache/cuda_health';cache.mkdir(parents=True,exist_ok=True)
    record=cache/'latest.json'
    with (cache/'probe.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:old=json.loads(record.read_text())
        except (OSError,ValueError):old={}
        if time.time()-old.get('finished_at',0)<maximum_age:return old
        for pid in old.get('pending_pids',[old.get('query_pid')]):
            if not pid:continue
            try:
                proc=Path(f'/proc/{pid}');state=(proc/'stat').read_text().split(') ',1)[1].split()[0]
                args=(proc/'cmdline').read_bytes().decode().split('\0')
                if state!='Z' and str(Path(__file__).resolve()) in args and '--worker' in args:
                    return {**old,'passed':False,'waiting_existing_probe':True}
            except (OSError,UnicodeError,ValueError):pass
        stamp=time.time_ns();out=cache/f'{stamp}.stdout';err=cache/f'{stamp}.stderr'
        tmp=ROOT/'cache/tmp';tmp.mkdir(exist_ok=True)
        command=['bwrap','--die-with-parent','--ro-bind','/','/','--bind',str(ROOT),str(ROOT),
            '--bind',str(tmp),'/tmp','--dev-bind','/dev','/dev','--proc','/proc',
            sys.executable,'-B',str(Path(__file__).resolve()),'--worker']
        env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',CUDA_CACHE_DISABLE='1',TMPDIR=str(tmp))
        with out.open('x') as stdout,err.open('x') as stderr:
            child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,start_new_session=True)
        row={'query_pid':child.pid,'started_at':time.time(),'passed':False,'stdout':str(out),'stderr':str(err)}
        record.write_text(json.dumps(row)+'\n');start=time.monotonic()
        while child.poll() is None and time.monotonic()-start<deadline:time.sleep(.05)
        if child.poll() is None:
            # Kernel D-state can ignore a signal; never wait/communicate here.
            pending=[child.pid];tracked=[]
            while pending:
                pid=pending.pop();tracked.append(pid)
                try:pending.extend(map(int,Path(f'/proc/{pid}/task/{pid}/children').read_text().split()))
                except OSError:pass
            row['pending_pids']=tracked
            try:os.killpg(child.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            row.update(timed_out=True);record.write_text(json.dumps(row)+'\n');return row
        row.update(finished_at=time.time(),returncode=child.returncode)
        try:
            payload=json.loads(out.read_text());row.update(payload)
            row['passed']=bool(child.returncode==0 and payload.get('passed'))
        except (OSError,ValueError):row.update(passed=False,error='invalid_probe_output')
        record.write_text(json.dumps(row)+'\n');return row

if __name__=='__main__':
    if '--worker' in sys.argv:print(json.dumps(worker()))
    else:
        result=probe();print(json.dumps(result,indent=2));raise SystemExit(0 if result['passed'] else 75)
