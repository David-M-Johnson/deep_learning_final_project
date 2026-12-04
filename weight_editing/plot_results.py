"""Plot paired RankIC changes from completed editing summaries."""
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'weight-editing-mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def main():
    root=Path(__file__).resolve().parent
    specs=[('Pilot: temporal QK × 0.8','results_v3.json','pilot_qk_0.8'),
           ('PC direction suppression','results_v2.json','direction'),
           ('Targeted neuron pruning','results_controls.json','neurons'),
           ('Random neuron control','results_controls.json','random_neurons'),
           ('Same-norm random-direction control','results_norm_controls.json','norm_matched_random'),
           ('Shared attention rule','results_v3.json','attention'),
           ('Shared direction rule','results_v3.json','direction'),
           ('Shared gate/neuron rule','results_v3.json','gate_neuron'),
           ('Joint search winner (PC strength = 0)','results_v4.json','joint'),
           ('Joint random-direction control','results_v4.json','random')]
    fig,ax=plt.subplots(figsize=(10,6))
    labels=[]
    for i,(label,file,method) in enumerate(specs):
        source=json.loads((root/file).read_text())
        if source['finalists'][method]['recipe']['kind']=='identity':label+=' (unchanged)'
        summary=source['groups']['all_seeds'][method]
        p=summary['paired_RankIC'];mean=p['mean_delta']*100;lo,hi=np.array(p['date_block_ci95'])*100
        labels.append(f'{label} ({mean:+.3f} pp)')
        color='#9b6b35' if 'control' in label else '#2166ac'
        ax.errorbar(mean,i,xerr=[[mean-lo],[hi-mean]],fmt='o',color=color,capsize=3,lw=1.8)
        ax.scatter(np.array(p['seed_deltas'])*100,np.repeat(i,5),color='#555555',alpha=.45,s=13,zorder=3)
    ax.axvline(0,color='#333333',lw=1,ls='--')
    ax.set_yticks(range(len(specs)),labels);ax.invert_yaxis()
    ax.set_xlabel('Test RankIC change versus original (percentage points)')
    ax.set_title('Direct weight editing: five-seed comparison',loc='left',fontweight='bold')
    ax.grid(axis='x',alpha=.2);ax.spines[['top','right']].set_visible(False)
    fig.legend(handles=[Line2D([0],[0],marker='o',color='#2166ac',label='Mean and paired date-block 95% interval'),
                       Line2D([0],[0],marker='o',lw=0,color='#555555',alpha=.45,label='Individual seeds')],
              loc='lower right',bbox_to_anchor=(.995,.045),frameon=False,fontsize=8)
    fig.text(.02,.015,'Previously inspected CSI300 test period; intervals condition on selected edits and do not correct search bias.',fontsize=8)
    fig.tight_layout(rect=[0,.10,1,1])
    fig.savefig(root/'comparison.png',dpi=180)
    fig.savefig(root/'comparison.svg')


if __name__=='__main__':main()
