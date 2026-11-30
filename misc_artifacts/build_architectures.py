"""Build concise 16:9 architecture slides for MASTER and its variants."""
import os
from pathlib import Path
HERE=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(HERE/'.cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.backends.backend_pdf import PdfPages

INK='#172840'; BLUE='#2368A0'; ORANGE='#CB6435'; GREEN='#238875'; GRAY='#617087'
plt.rcParams.update({'font.family':'serif','mathtext.fontset':'cm','pdf.fonttype':42})


def text(ax,x,y,s,size=18,color=INK,weight='normal',**kw):
    kw.setdefault('va','top')
    ax.text(x,y,s,fontsize=size,color=color,weight=weight,transform=ax.transAxes,**kw)


def box(ax,x,y,w,h,label,color=BLUE,filled=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012',transform=ax.transAxes,
        facecolor=color if filled else '#EEF3F8',edgecolor=color,linewidth=1.4))
    text(ax,x+w/2,y+h/2,label,18,'white' if filled else INK,'bold',ha='center',va='center')


def arrow(ax,start,end,color=GRAY):
    ax.add_patch(FancyArrowPatch(start,end,transform=ax.transAxes,arrowstyle='-|>',mutation_scale=15,lw=1.8,color=color))


def frame(pdf,number,title,subtitle,color):
    fig=plt.figure(figsize=(16,9));ax=fig.add_axes([0,0,1,1]);ax.set_axis_off();fig.patch.set_facecolor('white')
    ax.add_patch(Rectangle((.05,.92),.045,.009,transform=ax.transAxes,fc=color,ec='none'))
    text(ax,.05,.88,title,32,weight='bold');text(ax,.05,.80,subtitle,18,GRAY)
    text(ax,.05,.055,f'MASTER · CSI300  |  Architecture overview  ·  {number}/4',11,GRAY)
    return fig,ax


def save(pdf,fig,number,name):
    pdf.savefig(fig);fig.savefig(HERE/f'{number:02d}_{name}.png',dpi=160);plt.close(fig)


def base(pdf):
    fig=plt.figure(figsize=(16,9));ax=fig.add_axes([0,0,1,1]);ax.set_axis_off();fig.patch.set_facecolor('white')
    stages=[('Daily stock + market data',r'$N\times 8\times(158+63)$'),
            ('Market-guided features',r'$63\rightarrow158\rightarrow256$'),
            ('Temporal attention',r'$4$ heads $\times 64$ dimensions'),
            ('Inter-stock attention',r'$2$ heads $\times 128$ dimensions'),
            ('Temporal pooling + prediction',r'$8\times256\rightarrow256\rightarrow1$ per stock')]
    x=.27;w=.46;h=.105;ys=[.77,.63,.49,.35,.21]
    for i,(y,(title,purpose)) in enumerate(zip(ys,stages)):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012',transform=ax.transAxes,
            facecolor=BLUE if i==len(stages)-1 else '#EEF3F8',
            edgecolor=BLUE,linewidth=1.4))
        color='white' if i==len(stages)-1 else INK
        text(ax,x+w/2,y+.074,title,20,color,'bold',ha='center')
        text(ax,x+w/2,y+.035,purpose,15,color,ha='center')
        if i<len(ys)-1:arrow(ax,(.5,y-.012),(.5,ys[i+1]+h+.012))
    save(pdf,fig,1,'base')


def change(pdf,number,title,subtitle,change_title,change_body,color,name):
    fig,ax=frame(pdf,number,title,subtitle,color)
    ax.add_patch(FancyBboxPatch((.08,.30),.84,.34,boxstyle='round,pad=0.02',transform=ax.transAxes,
        facecolor='white',edgecolor=color,linewidth=1.4))
    text(ax,.12,.56,change_title,22,color,'bold')
    text(ax,.12,.46,change_body,24,INK,linespacing=1.45)
    text(ax,.12,.20,'All other parts follow the dense MASTER baseline.',16,GRAY)
    save(pdf,fig,number,name)


def main():
    with PdfPages(HERE/'master_architectures.pdf') as pdf:
        base(pdf)
        change(pdf,2,'Top-k attention','Sparse the cross-stock connections.','CHANGE · Inter-stock attention',
               'Keep each stock’s k strongest\nattention connections.',ORANGE,'top_k')
        change(pdf,3,'Ranking loss','Change how predictions are trained.','CHANGE · Training objective',
               r'$L = L_{\mathrm{MSE}} + 0.1L_{\mathrm{rank}}$'+'\n'+
               r'$L_{\mathrm{rank}}=\mathrm{mean}_{i<j,\ y_i\ne y_j}$'+'\n'+
               r'$\mathrm{softplus}(-\mathrm{sign}(y_i-y_j)(\hat y_i-\hat y_j))$',
               ORANGE,'ranking_loss')
        change(pdf,4,'Temporal recency','Give recent observations more influence.','CHANGE · Temporal attention',
               r'$A_t=\mathrm{softmax}(QK^\top+b)$'+'\n'+
               r'$b_j=-\log(2)\,\mathrm{age}_j/4$',GREEN,'temporal_recency')
    print(HERE/'master_architectures.pdf')


if __name__=='__main__':main()
