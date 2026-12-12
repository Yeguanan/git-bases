"""Whole-cohort stratified random 70:30 internal validation design."""
import numpy as np
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_val_predict

SEED=20261117

def assign_split(frame):
    train,validation=train_test_split(frame.index,test_size=.3,stratify=frame.event,random_state=SEED)
    result=frame.copy()
    result['split']='validation'
    result.loc[train,'split']='training'
    assert not set(train)&set(validation)
    return result

def training_oof_probabilities(model,frame,features):
    cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED+1)
    return cross_val_predict(model,frame[features],frame.event,cv=cv,method='predict_proba',n_jobs=2)[:,1]
