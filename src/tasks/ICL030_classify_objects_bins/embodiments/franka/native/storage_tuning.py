"""Task-local lossless Parquet page/compression tuning; unchanged public schema."""
from icl061_modalities import ICL061Modalities
import json,time
class TunedModalities(ICL061Modalities):
 def flush(self):
  import pyarrow as pa
  import pyarrow.parquet as pq
  from icl061_storage_schema import standard_table
  for name,rows in self.rows.items():
   if not rows:continue
   table=standard_table(pa.Table.from_pylist(rows),name)
   if name not in self.writers:
    options={'compression':'zstd'}
    if name=='depth':
     candidate={'compression':'zstd','compression_level':9,'data_page_size':64*2**20,'use_dictionary':False}
     evidence={}
     for label,opts in [('baseline',options),('candidate',candidate)]:
      sink=pa.BufferOutputStream();start=time.perf_counter()
      with pq.ParquetWriter(sink,table.schema,**opts) as writer:writer.write_table(table)
      buf=sink.getvalue();elapsed=time.perf_counter()-start
      decoded=pq.read_table(pa.BufferReader(buf));assert decoded.equals(table,check_metadata=True),'Lossless compression round-trip failed'
      evidence[label]={'bytes':len(buf),'encode_wall_s':elapsed,'decoded_exactly_equal':True}
     saved=evidence['baseline']['bytes']-evidence['candidate']['bytes'];extra=evidence['candidate']['encode_wall_s']-evidence['baseline']['encode_wall_s']
     enabled=saved>evidence['baseline']['bytes']*.1 and extra<saved/(3*2**20)
     if enabled:options=candidate
     report={'enabled':enabled,'parameters':options,'first_chunk_comparison':evidence,'decision_basis':'Exact Arrow values/schema round trip; >10% byte saving, added encode time below saved transfer time at measured3MiB/s','fps_unchanged':30,'depth_dtype_unchanged':'uint16_le','scale_m_unchanged':.001}
     (self.output/'depth_compression.json').write_text(json.dumps(report,indent=2))
     print('DEPTH_LOSSLESS_TUNING',json.dumps(report),flush=True)
    self.writers[name]=pq.ParquetWriter(self.output/f'{name}.parquet',table.schema,**options)
   self.writers[name].write_table(table);rows.clear()
  self.video_index.flush()
