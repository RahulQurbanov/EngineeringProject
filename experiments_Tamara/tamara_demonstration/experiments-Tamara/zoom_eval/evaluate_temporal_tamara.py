import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.optimize import linear_sum_assignment

p=argparse.ArgumentParser(); p.add_argument('--matched',required=True); p.add_argument('--runs',required=True); p.add_argument('--out',required=True); a=p.parse_args()
out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(a.matched).sort_values(['student_id','timestamp']); assert not d.duplicated(['student_id','timestamp']).any()
valid=d.confidence.isin(['High','Medium']) & d.face_visibility.eq('Visible') & d.overall_gaze_direction.isin(['Forward','Down','Left','Right','Up','Away'])
d['observable']=valid; d['reference_episode']=False
# Independent reference: 10 consecutive away seconds, 5 consecutive attentive seconds; unknown resets.
for _,g in d.groupby('student_id'):
    active=False; away=good=0; last=None
    for i,r in g.iterrows():
        if last is not None and r.timestamp-last!=1: active=False; away=good=0
        last=r.timestamp
        if not r.observable: active=False; away=good=0; continue
        if r.overall_gaze_direction in ['Forward','Down']:
            good+=1; away=0
            if good>=5: active=False
        else:
            away+=1; good=0
            if away>=10: active=True
        d.loc[i,'reference_episode']=active

def episodes(g,col):
    result=[]
    for sid,s in g.groupby('student_id'):
        start=last=None
        for r in s.itertuples():
            on=getattr(r,col) and r.observable
            if start is not None and (not on or r.timestamp!=last+1):
                result.append((sid,start,last+1)); start=None
            if on and start is None: start=r.timestamp
            last=r.timestamp
        if start is not None: result.append((sid,start,last+1))
    return result
ref=episodes(d,'reference_episode'); pd.DataFrame(ref,columns=['student_id','start','end']).to_csv(out/'reference_episodes.csv',index=False)
rows=[]; matches=[]
for name,prefix in [('A','original_baseline_60'),('B','original_baseline_0'),('C','demo_baseline_off')]:
    pred=pd.read_csv(Path(a.runs)/(prefix+'_decisions.csv'))
    g=d.merge(pred[['student_id','timestamp','in_episode']].rename(columns={'in_episode':'pred_episode'}),on=['student_id','timestamp'],validate='one_to_one'); assert len(g)==len(d)
    g['pred_episode']=g.pred_episode.eq(1); pred_ep=episodes(g,'pred_episode')
    v=g[g.observable]; y=v.reference_episode; q=v.pred_episode
    tp=int((y&q).sum()); fp=int((~y&q).sum()); fn=int((y&~q).sum()); tn=int((~y&~q).sum())
    iou=np.zeros((len(ref),len(pred_ep)))
    for i,(s,b,e) in enumerate(ref):
        for j,(t,c,f) in enumerate(pred_ep):
            if s==t: iou[i,j]=max(0,min(e,f)-max(b,c))/(max(e,f)-min(b,c))
    ii,jj=linear_sum_assignment(-np.where(iou>=.5,1+iou,0)); pairs=[(i,j) for i,j in zip(ii,jj) if iou[i,j]>=.5]
    for i,j in pairs: matches.append(dict(config=name,student_id=ref[i][0],reference_start=ref[i][1],reference_end=ref[i][2],pred_start=pred_ep[j][1],pred_end=pred_ep[j][2],iou=iou[i,j]))
    n=len(pairs); ratio=lambda x,y: x/y if y else float('nan')
    rows.append(dict(config=name,observable_samples=len(v),reference_episodes=len(ref),predicted_observable_segments=len(pred_ep),matched_episodes=n,false_positive_segments=len(pred_ep)-n,missed_episodes=len(ref)-n,episode_precision=ratio(n,len(pred_ep)),episode_recall=ratio(n,len(ref)),episode_f1=ratio(2*n,len(ref)+len(pred_ep)),sample_accuracy=ratio(tp+tn,len(v)),sample_f1=ratio(2*tp,2*tp+fp+fn),start_mae_s=np.mean([abs(ref[i][1]-pred_ep[j][1]) for i,j in pairs]) if pairs else np.nan,end_mae_s=np.mean([abs(ref[i][2]-pred_ep[j][2]) for i,j in pairs]) if pairs else np.nan))
    g.to_csv(out/f'{name}_temporal_samples.csv',index=False)
pd.DataFrame(matches).to_csv(out/'episode_matches.csv',index=False); result=pd.DataFrame(rows); result.to_csv(out/'temporal_metrics.csv',index=False); print(result.to_string(index=False))
