import argparse,itertools
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
CLASSES=['forward','down','left','right','up','away']
def main():
 p=argparse.ArgumentParser();p.add_argument('--matched',required=True);p.add_argument('--session',required=True);p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 s=pd.read_csv(a.session).sort_values(['tile_id','timestamp']);m=pd.read_csv(a.matched);m=m[m.human.isin(CLASSES)].copy();m['timestamp']=m.t.astype(float);s['timestamp']=s.timestamp.astype(float)
 assert not s.duplicated(['tile_id','timestamp']).any();assert not m.duplicated(['tile_id','timestamp']).any()
 cols=['pred_gaze_yaw','pred_gaze_pitch'];s[cols]=s[cols].apply(pd.to_numeric,errors='coerce');s.loc[s.face_present!=1,cols]=np.nan
 j=m.merge(s[['tile_id','timestamp']+cols],on=['tile_id','timestamp'],how='left');j=j[np.isfinite(j[cols]).all(axis=1)].reset_index(drop=True);y=np.array([CLASSES.index(x) for x in j.human]);groups=j.tile_id.to_numpy();params=[];preds=[]
 # Common evaluation set: all candidates use timestamps >=30, so no calibration frames leak into evaluation.
 keep=j.timestamp.to_numpy()>=30;j=j.loc[keep].reset_index(drop=True);y=y[keep];groups=groups[keep]
 for baseline,window in itertools.product([0,5,10,15,30],[1,3,5]):
  f=s.copy();
  for _,g in f.groupby('tile_id'):
   b=g.loc[g.timestamp<baseline,cols].median().fillna(0) if baseline else pd.Series(0,index=cols)
   v=g[cols]-b
   if window>1:
    segment=(g[cols].isna().any(axis=1)|g.timestamp.diff().gt(3)).cumsum();v=v.groupby(segment).rolling(window,min_periods=1).median().reset_index(level=0,drop=True)
   f.loc[g.index,cols]=v
  x=j[['tile_id','timestamp']].merge(f[['tile_id','timestamp']+cols],on=['tile_id','timestamp'],how='left');yaw,pitch=x[cols].to_numpy().T
  for side,up,down in itertools.product([5,10,15,20,25,30],[5,10,15,20,25],[5,10,15,20,25]):
   pred=np.select([abs(yaw)>60,(pitch< -down)&(abs(yaw)<=35),pitch>up,yaw>side,yaw< -side],[5,1,4,2,3],default=0);params.append((side,up,down,baseline,window));preds.append(pred)
 P=np.array(preds);params=pd.DataFrame(params,columns=['side_deg','up_deg','down_deg','baseline_s','median_samples'])
 def scores(mask):
  yy=y[mask];pp=P[:,mask];fs=[]
  for c in np.unique(yy):
   tp=((pp==c)&(yy==c)).sum(1);den=(pp==c).sum(1)+(yy==c).sum();fs.append(2*tp/np.maximum(den,1))
  return np.mean(fs,axis=0),(pp==yy).mean(1)
 f,acc=scores(np.ones(len(y),bool));params['macro_f1']=f;params['accuracy']=acc;params.sort_values(['macro_f1','accuracy'],ascending=False).to_csv(out/'grid_results.csv',index=False)
 base=int(params.index[(params.side_deg==20)&(params.up_deg==15)&(params.down_deg==15)&(params.baseline_s==0)&(params.median_samples==1)][0]);cv=np.empty(len(y),int);folds=[]
 for g in np.unique(groups):
  test=groups==g;f,a=scores(~test);best=np.lexsort((-a,-f))[0];cv[test]=P[best,test];folds.append({'tile_id':g,**params.loc[best].to_dict()})
 pd.DataFrame(folds).to_csv(out/'fold_parameters.csv',index=False)
 from sklearn.metrics import f1_score,accuracy_score,balanced_accuracy_score
 rows=[]
 for name,pred in [('reference_no_calibration',P[base]),('participant_held_out_optimized',cv)]:
  rows.append(dict(method=name,n=len(y),accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,labels=np.unique(y),average='macro',zero_division=0),balanced_accuracy=balanced_accuracy_score(y,pred),binary_accuracy=np.mean((y<2)==(pred<2))))
  pd.DataFrame(confusion_matrix(y,pred,labels=range(6)),index=CLASSES,columns=CLASSES).to_csv(out/(name+'_confusion.csv'))
 pd.DataFrame(rows).to_csv(out/'comparison.csv',index=False);j['optimized_prediction']=[CLASSES[i] for i in cv];j.to_csv(out/'held_out_predictions.csv',index=False);print(pd.DataFrame(rows).to_string(index=False));print('Best exploratory parameters:',params.sort_values(['macro_f1','accuracy'],ascending=False).iloc[0].to_dict());print('Saved',out)
if __name__=='__main__':main()
