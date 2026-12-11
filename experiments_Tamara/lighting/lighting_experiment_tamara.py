import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(); p.add_argument('--runs',required=True); p.add_argument('--out',required=True); a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True); rows=[]
for condition in ['normal','dim','backlight']:
 prefix=Path(a.runs)/condition; s=pd.read_csv(str(prefix)+'_session.csv'); d=pd.read_csv(str(prefix)+'_decisions.csv'); m=s.merge(d,on=['timestamp','student_id'],validate='one_to_one'); m=m[m.timestamp>=10]; v=m[m.face_present.eq(1)]; rows.append(dict(condition=condition,samples=len(m),detected=len(v),detection_pct=100*len(v)/len(m),forward_pct_visible=100*v.direction.eq('forward').mean(),unknown_pct=100*m.direction.eq('not_visible').mean()))
r=pd.DataFrame(rows); r.to_csv(out/'lighting_comparison.csv',index=False); print(r.to_string(index=False)); r.set_index('condition')[['detection_pct','forward_pct_visible','unknown_pct']].plot.bar(rot=0,ylim=(0,100)); plt.ylabel('Percent'); plt.tight_layout(); plt.savefig(out/'lighting_comparison.png',dpi=150)
