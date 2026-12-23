"""Versioned CPU-only conversion of accepted ICL001 recordings to the T32 Franka contract."""
import argparse,hashlib,json,shutil,sys
from pathlib import Path
import pyarrow.parquet as pq
from icl001_storage_schema import standard_table,metadata_contract,SCHEMA_VERSION
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from franka_config import load_config

def export_episode(source,destination):
    source=Path(source).resolve();destination=Path(destination)
    if destination.exists():raise FileExistsError(destination)
    result=json.loads((source/'result.json').read_text());assert result.get('accepted') and result.get('output_complete')
    shutil.copytree(source,destination,ignore=shutil.ignore_patterns('tmp','warmup_video','kit.log'))
    common=load_config(source/'franka_config_input.yml');old=json.loads((source/'modalities.json').read_text());hashes={}
    for name in ['joint','ee_pose','ee_delta','action']:
        f=source/f'{name}.parquet';hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest();table=pq.read_table(f)
        if name=='ee_delta':pq.write_table(standard_table(table,'ee_delta_pose6'),destination/'ee_delta_pose6.parquet',compression='zstd')
        pq.write_table(standard_table(table,name),destination/f.name,compression='zstd')
    counts={name:pq.ParquetFile(destination/f'{name}.parquet').metadata.num_rows for name in ['joint','ee_pose','ee_delta','action','depth','camera_pose','ee_delta_pose6']}
    meta=metadata_contract(common,old['frames'],old['cameras'],counts,old['fps']);(destination/'modalities.json').write_text(json.dumps(meta,indent=2)+'\n')
    conversion={'source':str(source),'source_format':old['format'],'target_schema':SCHEMA_VERSION,'source_parquet_sha256':hashes,'rgb_depth_camera_pose_unchanged':True,'timeline_preserved':True,'absolute_simulation_step_available':False,'changes':['state scalars float64 to float32 matching T32','Franka joint column ordering aligned to T32','ee_delta XYZ only; full original delta retained in ee_delta_pose6','metadata declares Franka DOF/TCP and timeline semantics']}
    (destination/'schema_conversion.json').write_text(json.dumps(conversion,indent=2)+'\n');result.update(dataset_schema_version=SCHEMA_VERSION,modalities=meta,schema_conversion=conversion)
    for name in ['result.json','ICL001_episode_000.json']:(destination/name).write_text(json.dumps(result,indent=2)+'\n')
    return destination

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);a=p.parse_args();print(export_episode(a.source,a.destination))
