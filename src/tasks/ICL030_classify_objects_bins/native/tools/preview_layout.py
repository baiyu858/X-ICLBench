"""Save clean sampler coverage and a schematic; this is not a PhysX proof."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from layout import sample
from layout_diversity import evaluate

def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.transforms import Affine2D
    import numpy as np
    manifests=[sample(seed,'clean')[1] for seed in range(20000,20075)]
    report=evaluate(manifests)
    report['scope']='Sampler preview only; accepted episode coverage audited separately'
    (ROOT/'reports/clean_final_sampler_diversity.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(2,3,figsize=(12,7),sharex=True,sharey=True)
    colors={'basket0':'#e3e3df','basket1':'#304ce8','basket2':'#ef3c32',
            'figurine':'#d6ad6d','pen':'#333333','watch':'#8e64ab'}
    for ax,m in zip(axes.flat,manifests[:6]):
        ax.set_facecolor('#9e7252')
        for o in m['objects']:
            x,y=o['position_m'][:2];w,h=o['extents_m'][:2];q=o['quaternion_wxyz']
            yaw=2*np.arctan2(q[3],q[0]);label=o['label']
            p=Rectangle((x-w/2,y-h/2),w,h,facecolor=colors.get(label,colors.get(o['category'])),edgecolor='black',linewidth=.7)
            p.set_transform(Affine2D().rotate_around(x,y,yaw)+ax.transData);ax.add_patch(p)
            ax.text(x,y,label,ha='center',va='center',fontsize=6,color='white' if label=='basket1' else 'black')
        counts=m['initial_sorted_counts']
        ax.set(xlim=(-.49,.49),ylim=(-.43,.19),title=f"Seed {m['seed']} | in bins D/P/W: {counts['doll']}/{counts['pen']}/{counts['watch']}",aspect='equal')
        ax.set_xlabel('x (m)');ax.set_ylabel('y (m)')
    fig.suptitle('ICL030 Clean final — random initial bin inventory and layout (schematic)')
    fig.tight_layout();fig.savefig(ROOT/'reports/clean_final_layout_preview.png',dpi=160);plt.close(fig)
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
