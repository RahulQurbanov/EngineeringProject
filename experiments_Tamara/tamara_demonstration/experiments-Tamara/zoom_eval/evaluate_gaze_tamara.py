import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

p=argparse.ArgumentParser(); p.add_argument('--eligible',required=True); p.add_argument('--out',required=True); args=p.parse_args()
out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(args.eligible)
labels=['forward','left','right','up','down','away']
def direction(y,p):
    return np.select([abs(y)>60,(p< -15)&(abs(y)<=35),p>15,y>20,y< -20],['away','down','up','left','right'],default='forward')
methods={'raw_gaze':('pred_gaze_yaw','pred_gaze_pitch',1),'corrected_gaze':('corrected_gaze_yaw','corrected_gaze_pitch',1),'head_pose':('head_yaw','head_pitch',-1)}
for name,(y,p,s) in methods.items():
    d[name]=direction(d[y],s*d[p]); d.loc[~np.isfinite(d[[y,p]]).all(axis=1),name]=None
d['demo']=d.direction.str.lower(); d['reference']=d.overall_gaze_direction.str.lower(); d['head_reference']=d.head_direction.str.lower()
rows=[]
def score(g,method,ref,group,value,binary=False):
    z=g.dropna(subset=[method,ref]); z=z[z[ref].isin(labels)]
    if binary:
        y=z[ref].isin(['forward','down']); pred=z[method].eq(1) if method=='ml_attention' else z[method].isin(['forward','down'])
    else: y=z[ref]; pred=z[method]
    if len(z): rows.append(dict(group=group,value=value,method=method,target=ref,binary=binary,n=len(z),correct=int((y==pred).sum()),accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,average='macro',zero_division=0)))
for group,groups in [('overall',[('all',d)]),('scenario',d.groupby('scenario')),('participant',d.groupby('student_id'))]:
    for value,g in groups:
        for method in [*methods,'demo']:
            score(g,method,'reference',group,value); score(g,method,'reference',group,value,True)
        score(g,'ml_attention','reference',group,value,True); score(g,'head_pose','head_reference',group,value)
for method in [*methods,'demo']:
    z=d.dropna(subset=[method]); pd.DataFrame(confusion_matrix(z.reference,z[method],labels=labels),index=labels,columns=labels).to_csv(out/f'confusion_{method}.csv')
r=pd.DataFrame(rows); r.to_csv(out/'gaze_metrics.csv',index=False); d.to_csv(out/'gaze_predictions.csv',index=False); print(r[r.group.eq('overall')].to_string(index=False))
