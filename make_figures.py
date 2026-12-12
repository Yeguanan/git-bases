"""Rebuild the four retained manuscript figures and secondary SHAP figure."""

from __future__ import annotations

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import precision_recall_curve, roc_curve

from reanalyze import DATA, FIGURES, MODELS, TABLES, FEATURES

matplotlib.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "legend.frameon": False, "svg.fonttype": "none", "pdf.fonttype": 42})
COLORS = {"Logistic regression": "#183F55", "Extra Trees": "#208478", "XGBoost": "#BD6547"}


def export(fig, stem: str) -> None:
    fig.savefig(FIGURES / f"{stem}.png", dpi=400, bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.tiff", dpi=600, bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def draw_flow() -> None:
    flow = pd.read_csv(TABLES / "cohort_flow.csv")
    n_base = int(flow.iloc[-1].remaining)
    split30 = pd.read_csv(TABLES / "split_counts_30d.csv")
    split60 = pd.read_csv(TABLES / "split_counts_60d.csv")
    fig, ax = plt.subplots(figsize=(7.2, 4.7))
    ax.axis("off")
    lines = [
        ("SEER esophageal tumor records 2004-2023", f"n = {int(flow.iloc[0].remaining):,}"),
        ("Age, primary tumor, invasive status, histology and reporting criteria", f"n = {int(flow.loc[flow.step == 'exclusion_dco_autopsy', 'remaining'].iloc[0]):,}"),
        ("Complete dates and ascertainable survival days", f"n = {n_base:,}"),
        ("30-day cohort", f"n = {int(split30['size'].sum()):,} | deaths = {int(split30['sum'].sum()):,}"),
        ("60-day cohort", f"n = {int(split60['size'].sum()):,} | deaths = {int(split60['sum'].sum()):,}"),
    ]
    for i, (label, number) in enumerate(lines):
        y = 0.91 - i * 0.17
        ax.text(0.06, y, label, va="center", fontsize=9, transform=ax.transAxes)
        ax.text(0.94, y, number, va="center", ha="right", fontsize=9, fontweight="bold", transform=ax.transAxes)
        if i < len(lines) - 1:
            ax.plot([0.06, 0.94], [y - 0.075, y - 0.075], color="#D6DDE0", lw=0.9, transform=ax.transAxes)
    ax.text(0.06, 0.05, f"Excluded for incomplete dates: {int(flow.loc[flow.step == 'exclusion_incomplete_dates', 'excluded'].iloc[0]):,}. Endpoint-specific short follow-up was then removed.", fontsize=8, transform=ax.transAxes)
    export(fig, "Fig1_cohort_flow")


def draw_discrimination() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.6), constrained_layout=True)
    for row, horizon in enumerate((30, 60)):
        df = pd.read_csv(DATA / f"test_predictions_{horizon}d.csv")
        y = df.event.to_numpy()
        for name, color in COLORS.items():
            p = df[name].to_numpy()
            fpr, tpr, _ = roc_curve(y, p)
            precision, recall, _ = precision_recall_curve(y, p)
            auc = np.trapezoid(tpr, fpr)
            axes[row, 0].plot(fpr, tpr, color=color, label=f"{name}  {auc:.3f}")
            axes[row, 1].plot(recall, precision, color=color, label=name)
        axes[row, 0].plot([0, 1], [0, 1], color="#B8BEC2", linestyle="--")
        axes[row, 1].axhline(y.mean(), color="#B8BEC2", linestyle="--", label="Prevalence")
        axes[row, 0].set(xlabel="1 - specificity", ylabel="Sensitivity", title=f"{horizon}-day ROC")
        axes[row, 1].set(xlabel="Recall", ylabel="Precision", title=f"{horizon}-day precision-recall")
        axes[row, 0].legend(fontsize=7, loc="lower right")
        axes[row, 1].legend(fontsize=7, loc="upper right")
    export(fig, "Fig2_discrimination")


def local_linear(p: np.ndarray, y: np.ndarray, grid: np.ndarray) -> np.ndarray:
    out = []
    for point in grid:
        width = max(np.quantile(np.abs(p - point), 0.3), 0.01)
        d = np.abs(p - point) / width
        w = np.maximum(0, 1 - np.minimum(d, 1) ** 3) ** 3
        x = np.column_stack([np.ones(len(p)), p - point])
        beta = np.linalg.lstsq(x * np.sqrt(w[:, None]), y * np.sqrt(w), rcond=None)[0]
        out.append(np.clip(beta[0], 0, 1))
    return np.array(out)


def net_benefit(y: np.ndarray, p: np.ndarray, threshold: float) -> float:
    positive = p >= threshold
    return ((positive & (y == 1)).mean() - (positive & (y == 0)).mean() * threshold / (1 - threshold))


def draw_calibration_utility() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.6), constrained_layout=True)
    for row, horizon in enumerate((30, 60)):
        df = pd.read_csv(DATA / f"test_predictions_{horizon}d.csv")
        y = df.event.to_numpy()
        thresholds = np.linspace(0.02, 0.30, 80)
        ax1, ax2 = axes[row]
        ax1.plot([0, 0.35], [0, 0.35], color="#B8BEC2", linestyle="--", label="Ideal")
        for name, color in COLORS.items():
            p = df[name].to_numpy()
            supported_grid = np.linspace(0.005, min(np.quantile(p, 0.995), 0.35), 80)
            ax1.plot(supported_grid, local_linear(p, y, supported_grid), color=color, label=name)
            bins = pd.qcut(p, q=20, duplicates="drop")
            points = pd.DataFrame({"p": p, "y": y, "bin": bins}).groupby("bin", observed=True).agg(p=("p", "mean"), y=("y", "mean"))
            ax1.scatter(points.p, points.y, color=color, s=5, alpha=0.55)
            ax2.plot(thresholds, [net_benefit(y, p, t) for t in thresholds], color=color, label=name)
        ax2.plot(thresholds, [y.mean() - (1-y.mean())*t/(1-t) for t in thresholds], color="#777777", linestyle="--", label="Treat all")
        ax2.axhline(0, color="#111111", linestyle=":", label="Treat none")
        ax1.set(xlabel="Predicted probability", ylabel="Observed proportion", xlim=(0, 0.35), ylim=(0, 0.35), title=f"{horizon}-day calibration")
        ax2.set(xlabel="Threshold probability", ylabel="Net benefit", xlim=(0.02, 0.30), title=f"{horizon}-day decision curve")
        ax1.legend(fontsize=7, loc="upper left")
        ax2.legend(fontsize=7, loc="upper right")
    export(fig, "Fig3_calibration_utility")


def draw_logistic_profiles() -> None:
    processed = pd.read_csv(DATA / "processed_with_stage_source.csv", low_memory=False)
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.3), sharey=True)
    fig.subplots_adjust(left=.09, right=.98, bottom=.15, top=.93, wspace=.18, hspace=.38)
    stages = ["I", "II", "III", "IV", "Unknown"]
    for row, horizon in enumerate((30, 60)):
        pred = pd.read_csv(DATA / f"test_predictions_{horizon}d.csv")
        test = pred.merge(processed[["record_id", "age"]], on="record_id", validate="one_to_one")
        test["age_group"] = pd.cut(test.age, [17, 59, 75, 110], labels=["<60", "60-75", ">75"])
        grouped = test.groupby(["age_group", "stage"], observed=True).agg(n=("event", "size"), deaths=("event", "sum"), observed=("event", "mean"), predicted=("Logistic regression", "mean")).reset_index()
        z = 1.95996398454
        den = 1 + z*z/grouped.n
        center = (grouped.observed + z*z/(2*grouped.n))/den
        half = z*np.sqrt(grouped.observed*(1-grouped.observed)/grouped.n + z*z/(4*grouped.n**2))/den
        grouped['ci_low'], grouped['ci_high'] = center-half, center+half
        grouped.to_csv(TABLES/f'risk_profiles_{horizon}d.csv', index=False)
        for col, group in enumerate(["<60", "60-75", ">75"]):
            ax = axes[row, col]
            sub = grouped[grouped.age_group.astype(str) == group].set_index("stage").reindex(stages)
            x = np.arange(5)
            ax.errorbar(x-.08, sub.observed, yerr=[sub.observed-sub.ci_low,sub.ci_high-sub.observed],fmt='o',color='#333333',ms=3.3,capsize=2,elinewidth=.8)
            ax.scatter(x+.08,sub.predicted,marker='D',facecolors='white',edgecolors='#377eb8',s=18,zorder=3)
            ax.set_xticks(x,stages,fontsize=7)
            ax.set(xlim=(-.45,4.6),ylim=(0,.50),title=f'{horizon}-day mortality | Age {group}')
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            ax.set_axisbelow(True);ax.grid(axis='y',color='#eceff1',lw=.6)
            if col==0:ax.set_ylabel('Mortality')
            if row==1:ax.set_xlabel('TNM stage')
    fig.legend(handles=[Line2D([],[],marker='o',color='#333333',ls='none',markersize=4,label='Observed mortality (95% CI)'),Line2D([],[],marker='D',markerfacecolor='white',color='#377eb8',ls='none',markersize=4,label='Mean predicted probability')],loc='lower center',ncol=2,bbox_to_anchor=(.5,.015),fontsize=8)
    export(fig, "Fig4_logistic_risk_profiles")


def draw_shap() -> None:
    """Quantitative grid: full-cohort distributions above grouped importance.

    All eligible temporal-test observations are retained. Within-variable sums
    preserve SHAP additivity. Categorical groups are neutral gray because their
    codes have no meaningful continuous low-to-high order.
    """
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.lines import Line2D
    processed = pd.read_csv(DATA / "processed_with_stage_source.csv", low_memory=False).set_index("record_id")
    results = {}
    labels = {"stage": "TNM stage", "age": "Age", "marital": "Marital status", "site": "Anatomic site", "grade": "Grade", "histology": "Histology", "income": "County income", "race": "Race", "sex": "Sex", "residence": "Residence", "tumor size": "Tumor size", "tumor size missing": "Size missingness"}
    for horizon in (30,60):
        pred = pd.read_csv(DATA / f"test_predictions_{horizon}d.csv")
        assert pred.year.between(2004,2022).all()
        frame = processed.loc[pred.record_id, FEATURES]
        pipe = joblib.load(MODELS / f"xgboost_{horizon}d.joblib")
        transformed = pipe.named_steps["prep"].transform(frame)
        explainer = shap.TreeExplainer(pipe.named_steps["model"])
        values = explainer.shap_values(transformed)
        names = pipe.named_steps["prep"].get_feature_names_out()
        grouped = {}
        for j, name in enumerate(names):
            if name.startswith("size_missing__"):
                original = "tumor size missing"
            elif name.startswith("size__"):
                original = "tumor size"
            elif name.startswith("age__"):
                original = "age"
            else:
                original = next((c for c in FEATURES if name.startswith(f"cat__{c}_")), name)
            grouped.setdefault(original, np.zeros(len(pred)))
            grouped[original] += values[:, j]
        np.testing.assert_allclose(sum(grouped.values()),values.sum(axis=1),atol=1e-6)
        margin = pipe.named_steps['model'].predict(transformed,output_margin=True)
        np.testing.assert_allclose(sum(grouped.values())+explainer.expected_value,margin,atol=1e-4)
        importance = pd.Series({k: np.mean(np.abs(v)) for k, v in grouped.items()}).sort_values()
        importance.to_csv(TABLES / f"shap_grouped_{horizon}d.csv", header=["mean_absolute_shap"])
        pd.DataFrame(grouped,index=pred.record_id).to_csv(TABLES/f'shap_patient_contributions_{horizon}d.csv',index_label='record_id')
        results[horizon]=(frame,grouped,importance)
    order=(results[30][2]+results[60][2]).sort_values(ascending=False).index.tolist()
    cmap=LinearSegmentedColormap.from_list('feature_value',['#2478b5','#c5b9d6','#d52e6a'])
    fig=plt.figure(figsize=(7.2,7.4))
    gs=fig.add_gridspec(2,2,height_ratios=[1.28,1],left=.19,right=.96,top=.94,bottom=.13,wspace=.65,hspace=.38)
    axes=[fig.add_subplot(gs[0,i]) for i in range(2)]
    for ax,horizon in zip(axes,(30,60)):
        frame,grouped,importance=results[horizon]
        rng=np.random.default_rng(20261117)
        for pos,key in enumerate(order):
            v=grouped[key]
            # Density stacking changes vertical displacement only; x is exact SHAP.
            span=np.ptp(v)
            bins=np.floor((v-v.min())/max(span,1e-12)*80).astype(int)
            offsets=np.zeros(len(v))
            for bucket in np.unique(bins):
                ids=np.flatnonzero(bins==bucket);rng.shuffle(ids)
                offsets[ids]=((np.arange(len(ids))+1)//2)*np.where(np.arange(len(ids))%2,1,-1)
            offsets*=.34/max(np.max(np.abs(offsets)),1)
            numeric={'age':'age','tumor size':'tumor_size_mm','tumor size missing':'tumor_size_missing'}.get(key)
            color=np.tile(np.array([.50,.56,.62,1.]),(len(v),1))
            if numeric:
                raw=frame[numeric].to_numpy(dtype=float);known=np.isfinite(raw)
                if known.any():
                    lo,hi=np.quantile(raw[known],[.02,.98])
                    color[known]=cmap(np.clip((raw[known]-lo)/max(hi-lo,1e-12),0,1))
            ids=rng.permutation(len(v))
            ax.scatter(v[ids],pos+offsets[ids],c=color[ids],s=2,alpha=.65,linewidths=0,rasterized=True)
        ax.axvline(0,color='#aeb5bc',lw=.7,zorder=0)
        ax.set_yticks(range(len(order)),[labels.get(k,k) for k in order],fontsize=7)
        ax.set_ylim(len(order)-.4,-.7)
        ax.set_xlabel('SHAP value (log odds)',fontsize=8)
        ax.set_title(f'{horizon}-day mortality',fontsize=10,pad=18)
        ax.text(0,1.015,f'Random 30% validation  |  n = {len(frame):,}',transform=ax.transAxes,fontsize=6.5,color='#66717c')
        ax.tick_params(axis='y',length=0);ax.spines['left'].set_visible(False)
        ax.set_axisbelow(True);ax.grid(axis='y',color='#edf0f2',lw=.6)
    # Shared color key applies only to age, measured size and size missingness.
    cax=fig.add_axes([.42,.025,.17,.009]);cax.set_label('colorbar')
    cb=fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,1),cmap=cmap),cax=cax,orientation='horizontal')
    cb.set_ticks([0,1],labels=['Low','High']);cb.ax.tick_params(labelsize=6,length=0);cb.outline.set_visible(False)
    fig.text(.19,.033,'Numeric feature value',fontsize=6.5)
    fig.text(.65,.033,'Gray: categorical or missing',fontsize=6.5,color='#66717c')
    ax=fig.add_subplot(gs[1,:]);y=np.arange(len(order))
    p30=results[30][2].reindex(order).values;p60=results[60][2].reindex(order).values
    ax.hlines(y,np.minimum(p30,p60),np.maximum(p30,p60),color='#c5ccd2',lw=2,zorder=1)
    ax.scatter(p30,y,s=24,color='#377eb8',zorder=2,label='30 days')
    ax.scatter(p60,y,s=24,color='#c74349',marker='D',zorder=3,label='60 days')
    ax.set_yticks(y,[labels.get(k,k) for k in order],fontsize=7);ax.invert_yaxis()
    ax.set(xlabel='Mean absolute grouped SHAP value (log odds)',xlim=(-.008,max(p30.max(),p60.max())*1.08))
    ax.set_title('Global feature importance',fontsize=10,pad=10)
    ax.tick_params(axis='y',length=0);ax.spines['left'].set_visible(False)
    ax.set_axisbelow(True);ax.grid(axis='y',color='#edf0f2',lw=.6)
    ax.legend(loc='lower right',fontsize=8)
    for panel,label in zip([*axes,ax],'abc'):
        panel.text(-.12,1.08,label,transform=panel.transAxes,fontweight='bold',fontsize=10)
    fig._panel_labels_added=True
    export(fig, "Fig5_SHAP")


if __name__ == "__main__":
    draw_flow()
    draw_discrimination()
    draw_calibration_utility()
    draw_logistic_profiles()
    draw_shap()
