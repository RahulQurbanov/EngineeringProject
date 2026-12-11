import argparse, sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import joblib
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

def main():
 p=argparse.ArgumentParser();p.add_argument('--video',required=True);p.add_argument('--layouts',required=True);p.add_argument('--session',required=True);p.add_argument('--matched',required=True);p.add_argument('--out',required=True);p.add_argument('--layout-name',default='online_004.mp4');p.add_argument('--reuse-head',action='store_true');a=p.parse_args()
 root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root));sys.path.insert(0,str(root/'data_abt_Armaan/time_rules'))
 from data_abt_Armaan.src.extract_features import head_pose; from uniface import RetinaFace
 from zoom_session import tiles
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 s=pd.read_csv(a.session);m=pd.read_csv(a.matched).rename(columns={'t':'timestamp'});keys=['tile_id','timestamp'];assert not s.duplicated(keys).any();assert not m.duplicated(keys).any()
 hp=out/'head_pose.csv';cols=['head_yaw','head_pitch','head_roll']
 if not a.reuse_head:
  layout=tiles(json.loads(Path(a.layouts).read_text(encoding='utf-8-sig'))[a.layout_name]);cap=cv2.VideoCapture(a.video);fps=cap.get(cv2.CAP_PROP_FPS);assert cap.isOpened() and fps>0;det=RetinaFace();rows=[]
  for t,g in s.groupby('timestamp'):
   cap.set(cv2.CAP_PROP_POS_FRAMES,round(t*fps));ok,frame=cap.read()
   if not ok: raise RuntimeError(f'Cannot read frame at {t}')
   H,W=frame.shape[:2]
   for r in g.itertuples():
    row=dict(tile_id=r.tile_id,timestamp=t,head_yaw=np.nan,head_pitch=np.nan,head_roll=np.nan)
    if r.face_present==1:
     x0,y0,x1,y1=layout[r.tile_id];tile=frame[round(y0*H):round(y1*H),round(x0*W):round(x1*W)];img=cv2.resize(tile,None,fx=2,fy=2) if tile.shape[1]<400 else tile;h,w=img.shape[:2]
     faces=[f for f in det.detect(img) if f.confidence>=.5 and min(f.bbox_xyxy[2]-f.bbox_xyxy[0],f.bbox_xyxy[3]-f.bbox_xyxy[1])>=8]
     if faces:
      f=max(faces,key=lambda f:(f.bbox_xyxy[2]-f.bbox_xyxy[0])*(f.bbox_xyxy[3]-f.bbox_xyxy[1]));b=np.clip(np.asarray(f.bbox_xyxy,float),0,[w,h,w,h]);cx=(b[0]+b[2])/2/w;cy=(b[1]+b[3])/2/h
      if abs(cx-r.face_cx_rel)<.05 and abs(cy-r.face_cy_rel)<.05:
       try: row.update(zip(cols,head_pose(f.landmarks,w,h)))
       except (cv2.error,ValueError,TypeError): pass
    rows.append(row)
   if round(t)%10==0: print('Processed',t,flush=True)
  cap.release();pd.DataFrame(rows).to_csv(hp,index=False)
 s=s.merge(pd.read_csv(hp),on=keys,validate='one_to_one');gaze=['pred_gaze_yaw','pred_gaze_pitch'];corr=['corrected_gaze_yaw','corrected_gaze_pitch'];s[corr]=s[gaze].to_numpy();s['correction_applied']=False
 model=joblib.load(root/'decision_Rahul/models/gaze_correction.joblib');features=model['features'];vr=model['valid_range'];print('Correction model:',model.get('name'),features,vr)
 mask=s[features].notna().all(axis=1)&s.face_present.eq(1)&s[gaze[0]].between(*vr['yaw'])&s[gaze[1]].between(*vr['pitch']);s.loc[mask,corr]=s.loc[mask,gaze].to_numpy()+model['model'].predict(s.loc[mask,features].to_numpy()) if mask.any() else s.loc[mask,gaze].to_numpy();s.loc[mask,'correction_applied']=True
 s.to_csv(out/'extended_session.csv',index=False);d=m.merge(s,on=keys,validate='one_to_one');d=d[(d.timestamp>=30)&d.face_present.eq(1)&d.human.isin(['forward','down','left','right','up'])].copy();d=d[np.isfinite(d[gaze+corr+cols]).all(axis=1)].reset_index(drop=True);assert len(d)>0
 y=d.human.to_numpy();groups=d.tile_id.to_numpy();classes=['forward','down','left','right','up','away'];scores=[]
 def evaluate(name,pred):
  d[name]=pred;scores.append(dict(method=name,n=len(y),accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,labels=np.unique(y),average='macro',zero_division=0),balanced_accuracy=balanced_accuracy_score(y,pred),binary_accuracy=np.mean(np.isin(y,['forward','down'])==np.isin(pred,['forward','down']))));pd.DataFrame(confusion_matrix(y,pred,labels=classes),index=classes,columns=classes).to_csv(out/(name+'_confusion.csv'))
 def rule(c):
  yaw,pitch=d[c].to_numpy().T;return np.select([abs(yaw)>60,(pitch< -15)&(abs(yaw)<=35),pitch>15,yaw>20,yaw< -20],['away','down','up','left','right'],default='forward')
 evaluate('raw_threshold',rule(gaze));evaluate('corrected_threshold',rule(corr))
 for name,features in [('gaze',gaze),('head',cols),('combined',gaze+cols),('corrected_combined',corr+cols)]:
  X=d[features].to_numpy()
  for alg,est in [('RF',RandomForestClassifier(n_estimators=150,class_weight='balanced',random_state=42)),('SVM',make_pipeline(StandardScaler(),SVC(class_weight='balanced'))),('LR',make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=2000)))]:
   pred=np.empty(len(y),dtype=object)
   for tr,te in LeaveOneGroupOut().split(X,y,groups):
    est.fit(X[tr],y[tr]);pred[te]=est.predict(X[te])
   evaluate(name+'_'+alg,pred)
 d.to_csv(out/'predictions.csv',index=False);res=pd.DataFrame(scores).sort_values('macro_f1',ascending=False);res.to_csv(out/'comparison.csv',index=False);print('Common samples:',len(d),'Correction applied:',d.correction_applied.sum());print(res.to_string(index=False))
if __name__=='__main__':main()

