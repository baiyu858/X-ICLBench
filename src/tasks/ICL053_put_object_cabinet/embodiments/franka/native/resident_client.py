"""Serialize commands to the existing resident and await a unique receipt."""
import fcntl, json, os, time, uuid
from pathlib import Path
from run_guard import TASK, RUNTIME, atomic_json

def live_worker_pid():
    try:
        pid = int(json.loads((RUNTIME / 'worker.json').read_text())['pid'])
        proc = Path('/proc') / str(pid)
        status = (proc / 'status').read_text()
        state = next(line.split()[1] for line in status.splitlines()
                     if line.startswith('State:'))
        command = (proc / 'cmdline').read_bytes().split(b'\0')
        if state in ('Z', 'X') or str(TASK / 'code/resident_worker.py').encode() not in command:
            raise ProcessLookupError('ICL053 resident is no longer live: ' + str(pid))
        return pid
    except (OSError,ValueError,KeyError,TypeError,StopIteration) as exc:
        raise ProcessLookupError('ICL053 resident identity unavailable: '+str(exc)) from exc

def execute(code, timeout_s=1800):
    with (RUNTIME / 'command_client.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (RUNTIME / 'command.py').exists():
            raise RuntimeError('Resident already has a pending command')
        expected_pid = live_worker_pid()
        token = uuid.uuid4().hex
        receipt = RUNTIME / 'client_receipt.json'
        wrapper = (
            "import time as _ct,json as _cj,traceback as _ctb,os as _co\n"
            f"_client_token={token!r}\n_client_start=_ct.monotonic()\n"
            "try:\n"
            f" exec(compile({code!r},'<resident-client>', 'exec'),globals())\n"
            " _client_result={'status':'ok'}\n"
            "except BaseException as _ce:\n"
            " _client_result={'status':'error','error':repr(_ce),'traceback':_ctb.format_exc()}\n"
            " print(_client_result['traceback'],flush=True)\n"
            "finally:\n"
            " _client_result.update(token=_client_token,elapsed_s=_ct.monotonic()-_client_start,pid=_co.getpid())\n"
            f" _receipt=__import__('pathlib').Path({str(receipt)!r})\n"
            " _tmp=_receipt.with_suffix('.tmp');_tmp.write_text(_cj.dumps(_client_result,indent=2));_co.replace(_tmp,_receipt)\n"
        )
        queued = RUNTIME / 'client_queued.py'
        queued.write_text(wrapper)
        os.replace(queued, RUNTIME / 'command.py')
        started = time.monotonic()
        while time.monotonic() - started < timeout_s:
            pid = live_worker_pid()
            if pid != expected_pid:
                raise ProcessLookupError('ICL053 resident changed during command execution')
            if receipt.exists():
                try:
                    data = json.loads(receipt.read_text())
                    if data.get('token') == token:
                        return data
                except (OSError, ValueError):
                    pass
            time.sleep(2)
        raise TimeoutError('Resident command exceeded timeout; inspect live progress before retrying')
