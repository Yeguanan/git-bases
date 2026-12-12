"""Apply the saved logistic pipeline and training-derived recalibration to a CSV.

Usage: python predict_risk.py --input patients.csv --horizon 30 --output risks.csv
Input uses the eleven clinical fields plus tumor_size_missing, as specified in
the data dictionary. This is a research prediction utility, not a clinical tool.
"""
from pathlib import Path
import argparse,json,joblib
import pandas as pd
from scipy.special import expit,logit
from reanalyze import FEATURES

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True);parser.add_argument('--horizon',type=int,choices=[30,60],required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();r=Path(__file__).resolve().parent
    d=pd.read_csv(args.input).rename(columns={'TNM分期':'stage'})
    missing=[c for c in FEATURES if c not in d]
    if missing:raise ValueError('Missing model input columns: '+', '.join(missing))
    model=joblib.load(r/f'models/logistic_regression_{args.horizon}d.joblib')
    beta=json.loads((r/f'models/logistic_recalibration_{args.horizon}d.json').read_text())
    p=model.predict_proba(d[FEATURES])[:,1]
    output=pd.DataFrame({'record_id':d.get('record_id',pd.Series(range(1,len(d)+1))),'risk':expit(beta['intercept']+beta['slope']*logit(p.clip(1e-6,1-1e-6)))})
    output.to_csv(args.output,index=False)

if __name__=='__main__':main()
