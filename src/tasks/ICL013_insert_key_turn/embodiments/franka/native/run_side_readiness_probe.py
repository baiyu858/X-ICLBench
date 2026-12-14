from batch_common import *
import hashlib
atomic(R/'controller.json',dict(pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21],launched_at=time.time()))
reserve(existing=identity());d=json.load(open(T/'reports/batch_progress.json'));d.update(stage='scanning_side_grasp_full_path',updated_at=time.time());atomic(T/'reports/batch_progress.json',d)
for name in ['load_side_source_for_probe.py','scan_side_grasp_readiness.py']:
 p=T/'code/repairs'/name;receipt=execute('maintenance',script=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),timeout=600);assert receipt['status']=='ok',receipt
proof=json.load(open(T/'reports/source013_live_tracking_relaxed_readiness.json'));chosen=proof['chosen'];assert chosen,'Finite native side-grasp path scan exhausted'
if chosen['padlock_additional_y_m']>0:
 p=T/'configs/layout_adjustments.json';adjust=json.load(open(p));entry=adjust.setdefault('clean/episode013',{});base=entry.get('padlock_translation_m',[0,0,0]);entry.update(padlock_translation_m=[base[0],base[1]+chosen['padlock_additional_y_m'],base[2]],reason='Repeated side-grasp physical/planning failures with first joint within0.002rad of native limit. Smallest finite whole-padlock Y shift with full bounded chain and observed tracking margin selected; source side orientation and desktop retained.',authority='User-authorized small object position adjustment after repeated failures; 流程_ICL013.txt rule7',evidence='reports/source013_live_tracking_relaxed_readiness.json');atomic(p,adjust)
 p=T/'code/repairs/load_side_source_for_probe.py';receipt=execute('maintenance',script=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),timeout=600);assert receipt['status']=='ok',receipt
atomic(R/'side_grasp_candidate.json',chosen)
p=T/'code/repairs/probe_side_lock_candidate.py';receipt=execute('maintenance',script=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),timeout=600);assert receipt['status']=='ok',receipt
print(json.load(open(R/'last_side_grasp_candidate.json')),flush=True)
