"""
E4 (lighting): apply the final time rules (data_abt_Armaan/time_rules/attention_time.py, Table 4.4) to the three
per-second session files (normal, dim, backlight) and write one summary row per condition and the direction counts.

  python e4_final_rules.py --sessions <folder with normal_final_session.csv, dim_..., backlight_...> --out results/E4_final_rules
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'data_abt_Armaan' / 'time_rules'))
from attention_time import run_session, summarize  # noqa: E402

ORDER = ['forward', 'left', 'right', 'down', 'up', 'away']

ap = argparse.ArgumentParser(); ap.add_argument('--sessions', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True); rows, dirs = [], {}
for c in ['normal', 'dim', 'backlight']:
    s = pd.read_csv(Path(a.sessions) / f'{c}_final_session.csv'); s['student_id'] = 'S01'
    dec, eps = run_session(s); sm = summarize(dec, eps).iloc[0]
    rows.append(dict(condition=c, observations=len(s), face_found_pct=round(100 * s.face_present.mean(), 1), visible_s=sm.visible_s,
                     attentive_pct=sm.attentive_pct, episodes=int(sm.n_episodes), longest_episode_s=sm.longest_episode_s))
    dirs[c] = dec.direction.value_counts().reindex(ORDER).fillna(0).astype(int)
pd.DataFrame(rows).to_csv(out / 'summary.csv', index=False); pd.DataFrame(dirs).to_csv(out / 'direction_counts.csv')
print(pd.DataFrame(rows).to_string(index=False)); print(pd.DataFrame(dirs))
