def diagnose_current_duration(c):
 import collections,json,gzip,time
 counts=collections.Counter(row['phase'] for row in c.diagnostic_rows)
 d={'at':time.time(),'case':c.effective['delivery_relative'],'frames':len(c.diagnostic_rows),'settle_frames':sum(v for k,v in counts.items() if k.endswith('_settle')),'home_frames':sum(v for k,v in counts.items() if '_home' in k),'phase_counts':dict(counts),'report':c.report}
 folder=c.TASK/'reports/qualification'/c.effective['delivery_relative'];(folder/'duration_diagnosis.json').write_text(json.dumps(d,indent=2));(folder/'duration_candidate_actions.json.gz').write_bytes(gzip.compress(json.dumps(c.diagnostic_rows,separators=(',',':')).encode(),compresslevel=3))
 print('DURATION_TOTALS',d['frames'],d['settle_frames'],d['home_frames'],flush=True)
diagnose_current_duration(c)
