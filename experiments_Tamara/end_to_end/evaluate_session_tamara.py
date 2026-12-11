import argparse
from pathlib import Path
import pandas as pd
p=argparse.ArgumentParser(); p.add_argument('--decisions',required=True); p.add_argument('--student',required=True); p.add_argument('--scenario',default=str(Path(__file__).with_name('test_scenario.csv'))); p.add_argument('--out',required=True); a=p.parse_args(); d=pd.read_csv(a.decisions); d=d[d.student_id.astype(str).eq(a.student)]; rows=[]
for r in pd.read_csv(a.scenario).itertuples():
 g=d[(d.timestamp>=r.start)&(d.timestamp<r.end)]; rows.append(dict(action=r.action,start=r.start,end=r.end,expected=r.expected_direction,samples=len(g),direction_agreement=g.direction.eq(r.expected_direction).mean(),inattentive_samples=g.status.eq('inattentive').sum(),not_visible_samples=g.status.eq('not_visible').sum(),last_status=g.status.iloc[-1] if len(g) else 'missing'))
out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True); result=pd.DataFrame(rows); result.to_csv(out,index=False); print(result.to_string(index=False))
