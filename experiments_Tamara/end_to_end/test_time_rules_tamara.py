import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'data_abt_Armaan'/'time_rules'))
from attention_time import TimeRules,run_session

def run(sequence):
 rows=[]
 for t,(yaw,pitch,face) in enumerate(sequence): rows.append(dict(timestamp=t,student_id='test',pred_gaze_yaw=yaw,pred_gaze_pitch=pitch,face_present=face,person_present=face))
 return run_session(pd.DataFrame(rows),TimeRules(baseline_s=10))
f=(0,0,1); side=(40,0,1); down=(0,-30,1); missing=(None,None,0)
tests=[('forward', [f]*30,lambda d,e:d[d.status!='calibrating'].direction.eq('forward').all()),('down',[f]*15+[down]*20,lambda d,e:d.iloc[-1].direction=='down' and len(e)==0),('short glance',[f]*15+[side]*4+[f]*20,lambda d,e:len(e)==0),('long glance and recovery',[f]*15+[side]*25+[f]*20,lambda d,e:len(e)==1 and d.iloc[-1].status=='attentive'),('camera off',[f]*15+[missing]*20,lambda d,e:d.iloc[-20:].status.eq('not_visible').all()),('missing gap must not create episode',[f]*15+[side]*6+[missing]*20+[side]*2+[f]*20,lambda d,e:len(e)==0)]
failed=0
for name,seq,check in tests:
 d,e=run(seq); ok=bool(check(d,e)); failed+=not ok; print(('PASS' if ok else 'FAIL')+' '+name)
print(f'{len(tests)-failed}/{len(tests)} passed'); sys.exit(int(bool(failed)))
