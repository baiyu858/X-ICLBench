def diagnose_duration(c):
 import collections,json,gzip,hashlib,time
 counts=collections.Counter(row['phase'] for row in c.diagnostic_rows)
 raw=json.dumps({'rows':c.diagnostic_rows,'final_samples':c.diagnostic_samples[-30:]},separators=(',',':')).encode()
 path=c.TASK/'reports/qualification/clean/episode008/duration_failure_76s.json.gz';path.write_bytes(gzip.compress(raw,compresslevel=3))
 report={'at':time.time(),'frames':len(c.diagnostic_rows),'home_frames':sum(v for k,v in counts.items() if '_home' in k),'phase_counts':dict(counts),'evidence_sha256':hashlib.sha256(raw).hexdigest()}
 (c.TASK/'reports/clean008_duration_diagnosis.json').write_text(json.dumps(report,indent=2));print('DURATION_DIAG',json.dumps(report),flush=True)
diagnose_duration(c)
