"""Subtract only unmaterialized local GPU reservations from measured free memory."""
import socket
from pathlib import Path

def pending_reservation(reservation,usage,credited):
 requested=reservation.get('gpu_memory_mib',{});materialized={uid:0 for uid in requested};verified=[]
 local=reservation.get('host',reservation.get('hostname'))==socket.gethostname()
 if local:
  for process in reservation.get('processes',[]):
   if not process.get('start_ticks'):continue
   pid=int(process['pid'])
   try:stat=(Path('/proc')/str(pid)/'stat').read_text().split()
   except OSError:continue
   if stat[2] in ['Z','X'] or stat[21]!=str(process['start_ticks']):continue
   for uid in requested:
    key=(pid,uid)
    if key in credited or key not in usage:continue
    amount=usage[key];assert amount>=0
    credited.add(key);materialized[uid]+=amount
    verified.append(dict(pid=pid,start_ticks=stat[21],gpu_uuid=uid,used_mib=amount))
 pending={uid:max(0,int(amount)-materialized[uid]) for uid,amount in requested.items()}
 return pending,dict(task=reservation.get('task_id'),reserved_mib=requested,verified_materialized_mib=materialized,pending_mib=pending,verified_processes=verified,proof='Local hostname; live PID/start ticks; same GPU UUID in measured nvidia-smi snapshot; each PID/GPU credited at most once; duplicate nvidia rows collapsed by maximum')
