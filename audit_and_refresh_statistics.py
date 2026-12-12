"""Independent numerical checks and targeted corrections without retuning models."""
from pathlib import Path
import json, joblib, platform, importlib.metadata
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
from split_design import assign_split,training_oof_probabilities
from reanalyze import FEATURES,SEED,bootstrap_comparison,fit_calibration,metrics
R=Path(__file__).resolve().parent

def main():
    audit={}
    for h in (30,60):
        a=pd.read_csv(R/f'cleaned_data/analysis_{h}d_full.csv',low_memory=False).rename(columns={'TNM分期':'stage'})
        assert a.record_id.is_unique and a.year.between(2004,2022).all()
        assert a.survival_days.notna().all() and a.survival_flag.str.startswith('Complete dates').all()
        assert (a.event==((a.vital=='Dead') & (a.survival_days<=h)).astype(int)).all()
        assert not ((a.vital=='Alive') & (a.survival_days<h)).any()
        assert set(a.grade)=={'G1','G2','G3','G4','Unknown/Other'}
        dev=a[a.split=='training']; expected=assign_split(a); assert (expected.split==a.split).all()
        p=pd.read_csv(R/f'data_verified/test_predictions_{h}d.csv')
        test=a.set_index('record_id').loc[p.record_id]
        assert test.year.between(2004,2022).all() and (test.event.to_numpy()==p.event).all()
        perf=pd.read_csv(R/f'tables/test_performance_{h}d.csv').set_index('model')
        for name in perf.index:
            pipe=joblib.load(R/f'models/{name.lower().replace(" ","_")}_{h}d.joblib')
            raw=pipe.predict_proba(test[FEATURES])[:,1]
            pp=raw.copy()
            if name=='Logistic regression':
                beta=json.loads((R/f'models/logistic_recalibration_{h}d.json').read_text())
                pp=expit(beta['intercept']+beta['slope']*logit(raw.clip(1e-6,1-1e-6)))
                prep=pipe.named_steps['prep'];model=pipe.named_steps['model']
                spec={'horizon_days':h,'features':FEATURES,'intercept':float(model.intercept_[0]),'coefficients':dict(zip(prep.get_feature_names_out().tolist(),model.coef_[0].tolist())),'recalibration':beta,'categorical_levels':{k:v.tolist() for k,v in zip(prep.transformers_[0][2],prep.named_transformers_['cat'].named_steps['onehot'].categories_)},'numeric_transforms':{}}
                for key in ['age','size']:
                    trans=prep.named_transformers_[key]
                    spline=trans.named_steps['spline']
                    spec['numeric_transforms'][key]={'imputation_median':trans.named_steps['impute'].statistics_.tolist(),'degree':spline.degree,'knots':spline.bsplines_[0].t.tolist(),'basis_coefficients':spline.bsplines_[0].c.tolist(),'extrapolation':spline.extrapolation,'include_bias':spline.include_bias}
                (R/f'models/logistic_full_specification_{h}d.json').write_text(json.dumps(spec,indent=2),encoding='utf8')
            np.testing.assert_allclose(pp,p[name],atol=2e-7,rtol=1e-6)
            for metric,value in [('auc',roc_auc_score(p.event,pp)),('pr_auc',average_precision_score(p.event,pp)),('brier',brier_score_loss(p.event,pp))]:
                assert abs(value-perf.loc[name,metric])<1e-7,(h,name,metric)
        # Original-test differences are point estimates; bootstrap supplies CIs.
        bootstrap_comparison(p.event.to_numpy(),{name:p[name].to_numpy() for name in perf.index}).to_csv(R/f'tables/paired_comparisons_{h}d.csv',index=False)
        neutral=joblib.load(R/f'models/logistic_without_stage_size_{h}d.joblib')
        fs=[x for x in FEATURES if x not in {'stage','tumor_size_mm','tumor_size_missing'}]
        beta,_=fit_calibration(dev.event.to_numpy(),training_oof_probabilities(neutral,dev,fs))
        pp=expit(beta[0]+beta[1]*logit(neutral.predict_proba(test[fs])[:,1].clip(1e-6,1-1e-6)))
        pd.DataFrame([{'model':'Logistic without stage or size',**metrics(p.event.to_numpy(),pp)}]).to_csv(R/f'tables/unknown_signal_sensitivity_{h}d.csv',index=False)
        (R/f'models/logistic_without_stage_size_recalibration_{h}d.json').write_text(json.dumps({'intercept':float(beta[0]),'slope':float(beta[1])}),encoding='utf8')
        # Every baseline category must partition all observations.
        for col in ['grade','stage','site','histology','sex','race']:
            assert a.groupby(col,dropna=False).size().sum()==len(a)
        annual=pd.read_csv(R/f'tables/annual_mortality_{h}d.csv').set_index('year')
        g=a.groupby('year').event.agg(['size','sum','mean'])
        np.testing.assert_array_equal(annual.n,g['size']);np.testing.assert_array_equal(annual.deaths,g['sum'])
        np.testing.assert_allclose(annual.rate,g['mean'])
        audit[str(h)]={'n':len(a),'deaths':int(a.event.sum()),'test_n':len(test),'test_deaths':int(test.event.sum()),'model_count':len(perf),'saved_prediction_check':'all seven models pass','annual_counts':'pass'}
    versions={'python':platform.python_version(),**{x:importlib.metadata.version(x) for x in ['pandas','numpy','scipy','scikit-learn','xgboost','shap','matplotlib','joblib','python-docx','Pillow','pypdf']}}
    (R/'audit_results.json').write_text(json.dumps({'checks':audit,'versions':versions},indent=2),encoding='utf8')
    print(json.dumps(audit,indent=2))

if __name__=='__main__':main()
