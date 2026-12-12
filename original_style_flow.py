"""Original two-panel flowchart layout with verified revised cohort counts."""
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
import make_figures as m
plt.rcParams.update({'font.family':'Arial','svg.fonttype':'none','pdf.fonttype':42})

def draw_flow():
    f=pd.read_csv(m.TABLES/'cohort_flow.csv').set_index('step')
    n=lambda step:int(f.loc[step,'remaining'])
    e=lambda step:int(f.loc[step,'excluded'])
    fig,axs=plt.subplots(1,2,figsize=(7.2,4.7),gridspec_kw={'width_ratios':[1.23,1]})
    fig.subplots_adjust(left=.015,right=.99,top=.94,bottom=.025,wspace=.055)
    for ax in axs:ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    blue='#e5edf5';red='#f6e5e5';green='#e5efdc';edge='#758493'
    def box(ax,x,y,w,h,t,fill=blue,border=edge,bold=True,fs=5.5):
        ax.add_patch(Rectangle((x-w/2,y-h/2),w,h,facecolor=fill,edgecolor=border,lw=.8))
        ax.text(x,y,t,ha='center',va='center',fontsize=fs,fontweight='bold' if bold else 'normal',linespacing=1.05)
    def diamond(ax,x,y,w,h,t):
        ax.add_patch(Polygon([(x-w/2,y),(x,y+h/2),(x+w/2,y),(x,y-h/2)],facecolor=green,edgecolor=edge,lw=.8))
        ax.text(x,y,t,ha='center',va='center',fontsize=5.5,fontweight='bold',linespacing=1.05)
    def arrow(ax,start,end,rad=0):
        ax.annotate('',xy=end,xytext=start,arrowprops={'arrowstyle':'-|>','lw':.65,'color':'#707070','shrinkA':0,'shrinkB':0,'connectionstyle':f'arc3,rad={rad}'})
    ax=axs[0];x=.67
    box(ax,x,.94,.58,.075,f'Source esophageal tumor records\nN = {n("Source records"):,}',fill='#f3e9da')
    diamond(ax,x,.83,.48,.082,'Adult + primary + first/only\nmalignant primary')
    box(ax,.185,.83,.325,.10,f'Excluded, n = {e("exclusion_age")+e("exclusion_primary_rule")+e("exclusion_prior_primary"):,}\nAge <18: {e("exclusion_age"):,}\nNot primary: {e("exclusion_primary_rule"):,}\nNot first/only: {e("exclusion_prior_primary"):,}',red,'#c74349',False)
    box(ax,x,.72,.58,.075,f'Eligible malignant primary cohort\nN = {n("exclusion_prior_primary"):,}')
    diamond(ax,x,.61,.46,.078,'Invasive disease\nin situ disease excluded')
    box(ax,.185,.61,.325,.067,f'Excluded noninvasive disease\nn = {e("exclusion_noninvasive"):,}',red,'#c74349',False)
    box(ax,x,.51,.56,.075,f'Invasive disease\nN = {n("exclusion_noninvasive"):,}')
    diamond(ax,x,.40,.48,.082,'Histology + ascertainment\ncomplete dates; year ≤2022')
    keys=['exclusion_nonhistologic','exclusion_dco_autopsy','exclusion_incomplete_dates','exclusion_missing_survival','exclusion_year']
    box(ax,.185,.40,.325,.145,f'Excluded, n = {sum(e(k) for k in keys):,}\nNo positive histology: {e(keys[0]):,}\nDCO/autopsy only: {e(keys[1]):,}\nIncomplete dates: {e(keys[2]):,}\nSurvival unavailable: {e(keys[3]):,}\n2023 diagnoses: {e(keys[4]):,}',red,'#c74349',False)
    box(ax,x,.285,.58,.075,f'Final analytic base cohort\nN = {n("exclusion_year"):,}')
    for a,b in [(.9025,.871),(.789,.7575),(.6825,.649),(.571,.5475),(.4725,.441),(.359,.3225)]:arrow(ax,(x,a),(x,b))
    for y,left in [(.83,.43),(.61,.44),(.40,.43)]:arrow(ax,(left,y),(.3475,y))
    ax.plot([x,x],[.2475,.22],color='#707070',lw=.65)
    ax.plot([.28,.76],[.22,.22],color='#707070',lw=.65)
    for xx,h in [(.28,30),(.76,60)]:
        s=pd.read_csv(m.TABLES/f'split_counts_{h}d.csv');total=int(s['size'].sum());deaths=int(s['sum'].sum())
        box(ax,xx,.135,.46,.105,f'{h}-day cohort\nN = {total:,}; deaths = {deaths:,} ({deaths/total:.1%})\nExcluded: follow-up <{h} d, n = {n("exclusion_year")-total:,}',blue if h==30 else red,'#377eb8' if h==30 else '#c74349')
        arrow(ax,(xx,.22),(xx,.1875))
    ax=axs[1]
    box(ax,.5,.89,.52,.085,'Diagnosis year\n2004–2022',fill='#f3e9da')
    diamond(ax,.5,.72,.50,.10,'Outcome-stratified\nrandom 7:3 split')
    arrow(ax,(.5,.8475),(.5,.77))
    for xx,t,c in [(.25,'Training set 70%\nThree-fold tuning\nTraining-only preprocessing\nOut-of-fold recalibration','#377eb8'),(.76,'Validation set 30%\nHeld-out evaluation\nNo tuning, fitting\nor recalibration','#c74349')]:
        box(ax,xx,.53,.46,.14,t,red if xx>.5 else blue,c)
        arrow(ax,(.5,.67),(xx,.60),.17 if xx<.5 else -.17)
    box(ax,.5,.29,.72,.135,'Seven algorithms\n30- and 60-day endpoints\nDiscrimination, calibration, DCA and SHAP\nPaired comparisons and sensitivity analyses')
    arrow(ax,(.76,.46),(.5,.3575))
    for ax,label in zip(axs,'ab'):ax.text(.015,1.015,label,transform=ax.transAxes,fontweight='bold',fontsize=9)
    fig._panel_labels_added=True
    fig.savefig(m.FIGURES/'Fig1_cohort_flow.svg',bbox_inches='tight')
    fig.savefig(m.FIGURES/'Fig1_cohort_flow.pdf',bbox_inches='tight')
    fig.savefig(m.FIGURES/'Fig1_cohort_flow.png',dpi=400,bbox_inches='tight')
    fig.savefig(m.FIGURES/'Fig1_cohort_flow.tiff',dpi=600,bbox_inches='tight',pil_kwargs={'compression':'tiff_lzw'})
    plt.close(fig)

if __name__=='__main__':
    import restyle_figures
    draw_flow()
