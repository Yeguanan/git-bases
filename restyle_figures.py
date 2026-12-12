"""Apply original submission aesthetics to verified revised analysis outputs."""
from pathlib import Path
import string
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
from sklearn.metrics import roc_curve, precision_recall_curve, average_precision_score, roc_auc_score
import make_figures as m
ROOT=Path(__file__).resolve().parent
m.matplotlib.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42,'font.family':'Arial','font.size':8,'lines.linewidth':1.1,'axes.titlesize':9,'axes.titlelocation':'left'})
COLORS={'Logistic regression':'#333333','Random forest':'#377eb8','Extra Trees':'#64a6a6','Gradient boosting':'#59a14f','Histogram gradient boosting':'#169c95','XGBoost':'#c74349','Neural network':'#9672a6'}
m.COLORS={k:COLORS[k] for k in ['Logistic regression','Extra Trees','XGBoost']}
original_export=m.export
def export(fig,stem):
 if not getattr(fig,'_panel_labels_added',False):
  for a,label in zip(fig.axes,string.ascii_lowercase):
   a.text(-0.12,1.06,label,transform=a.transAxes,fontweight='bold',fontsize=10)
 fig.savefig(m.FIGURES/f'{stem}.svg',bbox_inches='tight')
 fig.savefig(m.FIGURES/f'{stem}.pdf',bbox_inches='tight')
 fig.savefig(m.FIGURES/f'{stem}.png',dpi=400,bbox_inches='tight')
 fig.savefig(m.FIGURES/f'{stem}.tiff',dpi=600,bbox_inches='tight',pil_kwargs={'compression':'tiff_lzw'})
 plt.close(fig)
m.export=export

from original_style_flow import draw_flow as flow


def discrimination():
 fig,axes=plt.subplots(2,2,figsize=(7.2,6.6),layout='constrained')
 for row,h in enumerate((30,60)):
  d=pd.read_csv(m.DATA/f'test_predictions_{h}d.csv');y=d.event
  for name,color in COLORS.items():
   p=d[name];fpr,tpr,_=roc_curve(y,p);precision,recall,_=precision_recall_curve(y,p)
   axes[row,0].plot(fpr,tpr,color=color,label=f'{name} ({roc_auc_score(y,p):.3f})')
   axes[row,1].plot(recall,precision,color=color,label=f'{name} ({average_precision_score(y,p):.3f})')
  axes[row,0].plot([0,1],[0,1],ls='--',color='#aaaaaa',lw=.7)
  axes[row,1].axhline(y.mean(),ls='--',color='#aaaaaa',lw=.7,label=f'Prevalence ({y.mean():.3f})')
  for col in (0,1):axes[row,col].set(xlim=(0,1),ylim=(0,1));axes[row,col].legend(fontsize=5.5,loc='lower right' if col==0 else 'upper right')
  axes[row,0].set(xlabel='1 - specificity',ylabel='Sensitivity',title=f'{h}-day ROC')
  axes[row,1].set(xlabel='Recall',ylabel='Precision',title=f'{h}-day precision-recall')
 export(fig,'Fig2_discrimination')

def calibration():
 fig,axes=plt.subplots(2,2,figsize=(7.2,6.6),layout='constrained')
 for col,h in enumerate((30,60)):
  d=pd.read_csv(m.DATA/f'test_predictions_{h}d.csv');y=d.event.to_numpy();a,b=axes[:,col]
  upper_bound=.4
  for name,color in m.COLORS.items():
   p=d[name].to_numpy();bins=pd.qcut(p,10,duplicates='drop');g=pd.DataFrame({'p':p,'y':y,'bin':bins}).groupby('bin',observed=True).agg(p=('p','mean'),y=('y','mean'),n=('y','size'))
   # Wilson 95% intervals for observed bin proportions.
   z=1.95996398454;den=1+z*z/g.n;center=(g.y+z*z/(2*g.n))/den;half=z*np.sqrt(g.y*(1-g.y)/g.n+z*z/(4*g.n*g.n))/den
   upper_bound=max(upper_bound,float(g.p.max())+.01,float((center+half).max())+.01)
   grid=np.linspace(.005,min(np.quantile(p,.995),.40),80);a.plot(grid,m.local_linear(p,y,grid),color=color,lw=1.2)
   a.errorbar(g.p,g.y,yerr=[g.y-(center-half),(center+half)-g.y],fmt='o',color=color,ms=3,lw=1,capsize=2,elinewidth=.6,label=name)
   ts=np.linspace(.02,.30,100);b.plot(ts,[m.net_benefit(y,p,t) for t in ts],color=color,label=name)
  upper_bound=np.ceil(upper_bound*20)/20
  a.plot([0,upper_bound],[0,upper_bound],ls='--',lw=.7,color='#aaaaaa');a.set(xlim=(0,upper_bound),ylim=(0,upper_bound),xlabel='Predicted probability',ylabel='Observed probability',title=f'{h}-day calibration');a.legend(fontsize=6)
  b.plot(ts,[y.mean()-(1-y.mean())*t/(1-t) for t in ts],ls='--',color='#666666',label='Treat all');b.axhline(0,color='#888888',label='Treat none',lw=.8)
  b.set(xlim=(0,.30),ylim=(-.015,y.mean()*1.1),xlabel='Threshold probability',ylabel='Net benefit',title=f'{h}-day decision curve');b.legend(fontsize=6)
 export(fig,'Fig3_calibration_utility')

if __name__=='__main__':
 from original_style_flow import draw_flow as flow
 flow();discrimination();calibration();m.draw_logistic_profiles();m.draw_shap()
 from annual_mortality_figure import draw_annual_mortality
 draw_annual_mortality()
 print('All revised figures exported in original visual style')
