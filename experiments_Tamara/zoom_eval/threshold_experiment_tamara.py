import argparse, sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'data_abt_Armaan'/'time_rules'))
from attention_time import TimeRules, run_session, summarize

p=argparse.ArgumentParser(); p.add_argument('--labels',required=True); p.add_argument('--runs',required=True); p.add_argument('--out',required=True); p.add_argument('--swap-lr',action='store_true'); a=p.parse_args()
out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
lab=pd.read_csv(a.labels); lab=lab[lab.label_origin.eq('human_review')].copy(); lab['human']=lab.head_direction.str.strip().str.lower(); lab=lab[lab.human.isin(['forward','down','left','right','up','away'])]; lab['video']=lab.video_name.str.replace(r'\.mp4$','',regex=True)
if a.swap_lr: lab.human=lab.human.replace({'left':'right','right':'left'})
configs={'A_original':{},'B_sensitive':dict(side_deg=12,up_deg=10,down_deg=10,down_side_deg=25),'C_short_calibration':dict(side_deg=12,up_deg=10,down_deg=10,down_side_deg=25,baseline_s=10)}
results=[]
for name,kw in configs.items():
 folder=out/name; folder.mkdir(exist_ok=True); matches=[]
 for video,g in lab.groupby('video'):
  path=Path(a.runs)/f'{video}_session.csv'
  if not path.exists(): print('Missing run:',video); continue
  sess=pd.read_csv(path); dec,eps=run_session(sess,TimeRules(**kw)); summarize(dec,eps).to_csv(folder/f'{video}_summary.csv',index=False); dec.to_csv(folder/f'{video}_decisions.csv',index=False); eps.to_csv(folder/f'{video}_episodes.csv',index=False)
  dec=dec.merge(sess[['student_id','tile_id','timestamp','face_present']],on=['student_id','timestamp'],validate='one_to_one')
  for tile,h in g.groupby('tile_id'):
   d=dec[dec.tile_id.eq(tile)].sort_values('timestamp'); h=h.sort_values('timestamp_seconds').copy(); h['timestamp_seconds']=h.timestamp_seconds.astype(float); d=d.copy(); d['timestamp']=d.timestamp.astype(float)
   if d.empty: continue
   m=pd.merge_asof(h,d[['timestamp','direction','face_present']],left_on='timestamp_seconds',right_on='timestamp',direction='nearest',tolerance=.01); matches.append(m.dropna(subset=['direction']))
 if not matches: raise SystemExit('No matching labels')
 m=pd.concat(matches,ignore_index=True); m.to_csv(folder/'matched.csv',index=False); v=m[m.face_present.eq(1)&m.direction.ne('not_visible')]; classes=['forward','down','left','right','up','away','not_visible']; cm=confusion_matrix(m.human,m.direction,labels=classes); pd.DataFrame(cm,index=classes,columns=classes).to_csv(folder/'confusion.csv'); ConfusionMatrixDisplay(cm,display_labels=classes).plot(xticks_rotation=45); plt.tight_layout(); plt.savefig(folder/'confusion.png',dpi=150); plt.close(); pd.DataFrame(classification_report(m.human,m.direction,labels=classes,output_dict=True,zero_division=0)).T.to_csv(folder/'classification_report.csv'); results.append(dict(configuration=name,eligible_labels=len(lab),matched=len(m),visible=len(v),direction_agreement=(m.human==m.direction).mean(),visible_direction_agreement=(v.human==v.direction).mean(),visible_binary_agreement=(v.human.isin(['forward','down'])==v.direction.isin(['forward','down'])).mean()))
r=pd.DataFrame(results); r.to_csv(out/'comparison.csv',index=False); print(r.to_string(index=False)); r.set_index('configuration')[['direction_agreement','visible_binary_agreement']].plot.bar(rot=0,ylim=(0,1)); plt.tight_layout(); plt.savefig(out/'comparison.png',dpi=150)
