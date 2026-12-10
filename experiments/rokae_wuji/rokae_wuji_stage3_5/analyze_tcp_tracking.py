#!/usr/bin/env python3
"""25Hz actual TCP versus moving command-FK reference, separately from final-goal errors."""
import argparse,csv,json,sys
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'rokae_wuji_stage2/src'))
from rokae_wuji_stage2.kinematics import PalmKinematics,pose_error

def main(path):
    path=path.resolve()
    # Materialize each compressed array once; repeated NpzFile indexing would
    # decompress the complete 54-joint trace for every sampled FK evaluation.
    with np.load(path/'trajectory_250hz.npz') as archive:data={key:archive[key] for key in ('time_s','q_target','q_actual','tcp_actual','segment_id')}
    mapping=json.loads((path/'joint_mapping.json').read_text())
    result={};rows=[]
    for i,side in enumerate(('left','right')):
        report=json.loads((path/f'models/{side}/model_report.json').read_text())
        model=PalmKinematics(report['source_mjcf'],side)
        # Recorded actual root remains fixed; source-to-PhysX gate verified it.
        base_file=path/f'{side}_planner_loaded.json'
        base=json.loads(base_file.read_text())['base_pose'] if base_file.exists() else report['base_pose_world_xyz_wxyz']
        errs=[];source_errs=[]
        for n in range(0,len(data['time_s']),10):
            ids=mapping[side]['arm_indices']
            reference,_=model.evaluate(data['q_target'][n,i,ids],base)
            measured_fk,_=model.evaluate(data['q_actual'][n,i,ids],base)
            err=pose_error(data['tcp_actual'][n,i],reference);se=pose_error(data['tcp_actual'][n,i],measured_fk)
            errs.append(err);source_errs.append(se)
            rows.append({'side':side,'time_s':float(data['time_s'][n]),'segment_id':int(data['segment_id'][n]),
                'moving_reference_position_error_mm':err[0]*1000,'moving_reference_orientation_error_deg':float(np.degrees(err[1])),
                'actual_q_source_vs_physx_position_m':se[0],'actual_q_source_vs_physx_orientation_rad':se[1]})
        e=np.array(errs);se=np.array(source_errs)
        result[side]={'sample_hz':25,'samples':len(e),'max_moving_reference_position_error_mm':float(e[:,0].max()*1000),
            'rms_moving_reference_position_error_mm':float(np.sqrt(np.mean(e[:,0]**2))*1000),
            'max_moving_reference_orientation_error_deg':float(np.degrees(e[:,1].max())),
            'max_actual_fk_source_physx_position_m':float(se[:,0].max()),'max_actual_fk_source_physx_orientation_rad':float(se[:,1].max())}
    with (path/'moving_tcp_tracking_25hz.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fig,axes=plt.subplots(2,1,figsize=(13,7),sharex=True)
    for side in ('left','right'):
        r=[x for x in rows if x['side']==side];t=[x['time_s'] for x in r]
        axes[0].plot(t,[x['moving_reference_position_error_mm'] for x in r],label=side)
        axes[1].plot(t,[x['moving_reference_orientation_error_deg'] for x in r],label=side)
    axes[0].set_ylabel('actual - moving command FK (mm)');axes[1].set_ylabel('orientation error (deg)');axes[1].set_xlabel('simulated seconds')
    for ax in axes:ax.legend();ax.grid(alpha=.3)
    fig.tight_layout();fig.savefig(path/'moving_tcp_tracking_25hz.png',dpi=150);plt.close(fig)
    (path/'moving_tcp_tracking_summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);main(p.parse_args().run)
