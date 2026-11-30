"""Build a presentation image showing the verified MASTER input layout."""
import os
from pathlib import Path
HERE=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(HERE/'.cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

INK='#172840'; BLUE='#2368A0'; TEAL='#238875'; ORANGE='#CB6435'; GRAY='#000000'
plt.rcParams.update({'font.family':'serif','mathtext.fontset':'cm','pdf.fonttype':42})


def label(ax,x,y,s,size=16,color=INK,weight='normal',**kw):
    ax.text(x,y,s,fontsize=size,color=color,weight=weight,transform=ax.transAxes,**kw)


def main():
    fig=plt.figure(figsize=(16,9));ax=fig.add_axes([0,0,1,1]);ax.set_axis_off();fig.patch.set_facecolor('white')
    label(ax,.055,.88,'What the model sees each day',38,weight='bold')

    # Eight lookback rows, grouped by actual stored columns.
    x0=.20;y0=.24;row_h=.043;gap=.009;stock_w=.34;market_w=.31;label_w=.15
    label(ax,x0+stock_w/2,.79,'Stock-level features',30,BLUE,'bold',ha='center')
    label(ax,x0+stock_w/2,.72,r'$\in \mathbb{R}^{8\times158}$',26,GRAY,ha='center')
    label(ax,x0+stock_w+market_w/2,.79,'Market features',30,TEAL,'bold',ha='center')
    label(ax,x0+stock_w+market_w/2,.72,r'$\in \mathbb{R}^{8\times63}$ · shared across stocks',26,GRAY,ha='center')
    label(ax,x0+stock_w+market_w+label_w/2,.79,'Target',30,ORANGE,'bold',ha='center')
    label(ax,x0+stock_w+market_w+label_w/2,.72,'1 label',26,GRAY,ha='center')
    for i in range(8):
        y=y0+(7-i)*(row_h+gap)
        label(ax,.065,y+row_h/2,f't−{7-i}' if i<7 else 't',27,GRAY,'bold',ha='center',va='center')
        for x,w,c in [(x0,stock_w,BLUE),(x0+stock_w,market_w,TEAL)]:
            ax.add_patch(FancyBboxPatch((x,y),w,row_h,boxstyle='round,pad=0.003',transform=ax.transAxes,
                fc=c+'18',ec=c,lw=1.1))
        label(ax,x0+stock_w/2,y+row_h/2,'…',16,BLUE,'bold',ha='center',va='center')
        label(ax,x0+stock_w+market_w/2,y+row_h/2,'…',16,TEAL,'bold',ha='center',va='center')
    target_x=x0+stock_w+market_w+.012;target_y=y0+.004;target_h=8*row_h+7*gap-.008
    ax.add_patch(FancyBboxPatch((target_x,target_y),label_w-.024,target_h,boxstyle='round,pad=0.004',transform=ax.transAxes,
        fc=ORANGE,ec=ORANGE,lw=1.1))
    label(ax,target_x+(label_w-.024)/2,target_y+target_h/2,'future\nreturn',26,'white','bold',ha='center',va='center')

    fig.savefig(HERE/'05_data_format.png',dpi=180,bbox_inches='tight')
    fig.savefig(HERE/'05_data_format.pdf',bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':main()
