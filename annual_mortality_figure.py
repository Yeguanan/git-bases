"""Restore the original annual early-mortality figure using revised cohorts."""
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
R=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'Arial','font.size':8,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})

def draw_annual_mortality():
    fig,ax=plt.subplots(figsize=(7.2,3.9))
    for h,color,marker in [(30,'#377eb8','o'),(60,'#c74349','s')]:
        d=pd.read_csv(R/f'tables/annual_mortality_{h}d.csv')
        assert d.year.between(2004,2022).all()
        assert (d.deaths<=d.n).all()
        ax.plot(d.year,100*d.rate,color=color,marker=marker,ms=3.5,lw=1.2,label=f'{h}-day')
    ax.set(xlabel='Year of diagnosis',ylabel='Early mortality (%)',xticks=range(2004,2023,2),xlim=(2003.5,2022.5),ylim=(5,16.5))
    ax.set_axisbelow(True);ax.grid(axis='y',color='#e8ebee',lw=.6)
    ax.legend(frameon=False,loc='upper left')
    fig.tight_layout()
    fig.savefig(R/'figures/Supplementary_Fig1_annual_mortality.svg',bbox_inches='tight')
    fig.savefig(R/'figures/Supplementary_Fig1_annual_mortality.pdf',bbox_inches='tight')
    fig.savefig(R/'figures/Supplementary_Fig1_annual_mortality.png',dpi=400,bbox_inches='tight')
    fig.savefig(R/'figures/Supplementary_Fig1_annual_mortality.tiff',dpi=600,bbox_inches='tight',pil_kwargs={'compression':'tiff_lzw'})
    plt.close(fig)

if __name__=='__main__':draw_annual_mortality()
