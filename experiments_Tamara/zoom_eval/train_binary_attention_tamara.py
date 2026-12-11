import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
from sklearn.base import clone

def main():
 p=argparse.ArgumentParser(); p.add_argument('--predictions',required=True); p.add_argument('--out',required=True); a=p.parse_args()
 out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
 d=pd.read_csv(a.predictions); y=d.human.isin(['forward','down']).astype(int).to_numpy(); groups=d.tile_id.to_numpy()
 gaze=['pred_gaze_yaw','pred_gaze_pitch']; head=['head_yaw','head_pitch','head_roll']; corr=['corrected_gaze_yaw','corrected_gaze_pitch']
 sets={'gaze':gaze,'head':head,'combined':gaze+head,'corrected_combined':corr+head}
 models={'LR':make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=2000)), 'SVM':make_pipeline(StandardScaler(),SVC(class_weight='balanced')), 'RF':RandomForestClassifier(n_estimators=200,min_samples_leaf=3,class_weight='balanced',random_state=42,n_jobs=-1)}
 rows=[]; pred=d[['video','tile_id','timestamp','human']].copy(); pred['target']=y
 def score(name,v):
  pred[name]=v; rows.append(dict(method=name,n=len(y),accuracy=accuracy_score(y,v),balanced_accuracy=balanced_accuracy_score(y,v),macro_f1=f1_score(y,v,average='macro'),inattentive_recall=((v==0)&(y==0)).sum()/max(1,(y==0).sum())))
  pd.DataFrame(confusion_matrix(y,v,labels=[0,1]),index=['inattentive','attentive'],columns=['inattentive','attentive']).to_csv(out/f'{name}_confusion.csv')
 for name in ['raw_threshold','combined_RF']:
  score(name,d[name].isin(['forward','down']).astype(int).to_numpy())
 for name,cols in sets.items():
  X=d[cols].to_numpy(); assert np.isfinite(X).all(), 'Missing features'
  for m,est in models.items():
   v=np.zeros(len(y),int)
   for tr,te in LeaveOneGroupOut().split(X,y,groups):
    if len(np.unique(y[tr]))<2: raise ValueError('Training fold lacks a class')
    v[te]=clone(est).fit(X[tr],y[tr]).predict(X[te])
   score(f'{name}_{m}_binary',v)
 r=pd.DataFrame(rows).sort_values('macro_f1',ascending=False); r.to_csv(out/'comparison.csv',index=False); pred.to_csv(out/'predictions.csv',index=False); print(r.to_string(index=False))
if __name__=='__main__': main()
