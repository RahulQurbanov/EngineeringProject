"""
Confidence intervals for the E5 results (controlled four-participant recording).

  python e5_confidence_intervals.py --gaze-predictions <out of evaluate_gaze_tamara.py>/gaze_predictions.csv \
      --matched matched_gaze_head.csv --temporal <out of evaluate_temporal_tamara.py> --out results/E5/confidence_intervals

- gaze / head-pose / ML agreement: block bootstrap over participant x 10 s blocks (2,000 resamples), per-participant values,
  and the raw-gaze agreement on every observation with a known reference direction (no confidence/visibility filter,
  a missing face counts as a disagreement)
- temporal: per-second agreement (block bootstrap) and episode F1 (bootstrap over participants), paired difference C - A
The per-observation inputs stay private (real participants); only the summary tables are committed.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

L = ['forward', 'left', 'right', 'up', 'down', 'away']


def direction(y, p):
    return np.select([abs(y) > 60, (p < -15) & (abs(y) <= 35), p > 15, y > 20, y < -20], ['away', 'down', 'up', 'left', 'right'], default='forward')


def block_ci(ok, blocks, rng, B):
    t = pd.DataFrame({'ok': ok, 'b': blocks}).groupby('b').ok.agg(['sum', 'count'])
    s = [t.iloc[rng.integers(0, len(t), len(t))].pipe(lambda x: x['sum'].sum() / x['count'].sum()) for _ in range(B)]
    return np.percentile(s, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gaze-predictions', required=True); ap.add_argument('--matched', required=True)
    ap.add_argument('--temporal', required=True); ap.add_argument('--out', required=True); ap.add_argument('--B', type=int, default=2000)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(0)

    g = pd.read_csv(a.gaze_predictions)
    g['block'] = g.student_id.astype(str) + '_' + (g.timestamp // 10).astype(int).astype(str)
    rows = []
    for m, binary in [('raw_gaze', False), ('raw_gaze', True), ('corrected_gaze', False), ('corrected_gaze', True), ('head_pose', False), ('ml_attention', True)]:
        z = g.dropna(subset=[m]); z = z[z.reference.isin(L)]
        if binary:
            y = z.reference.isin(['forward', 'down']); p = z[m].eq(1) if m == 'ml_attention' else z[m].isin(['forward', 'down'])
        else:
            y, p = z.reference, z[m]
        ok = (y == p).values; lo, hi = block_ci(ok, z.block.values, rng, a.B)
        per = pd.Series(ok, index=z.student_id.values).groupby(level=0).mean()
        rows.append(dict(method=m, binary=binary, n=len(z), accuracy_pct=round(100 * ok.mean(), 2), ci95_low=round(100 * lo, 1), ci95_high=round(100 * hi, 1),
                         per_participant_min=round(100 * per.min(), 1), per_participant_max=round(100 * per.max(), 1)))
    pd.DataFrame(rows).to_csv(out / 'gaze_agreement_ci.csv', index=False)

    m = pd.read_csv(a.matched); ref = m.overall_gaze_direction.str.lower(); known = ref.isin(L)
    d = np.where(m.face_present.eq(1) & m.pred_gaze_yaw.notna(), direction(m.pred_gaze_yaw.fillna(0), m.pred_gaze_pitch.fillna(0)), 'not_visible')
    pd.DataFrame([dict(observations=len(m), with_known_reference=int(known.sum()),
                       raw_gaze_direction_pct=round(100 * (d[known] == ref[known]).mean(), 1),
                       raw_gaze_binary_pct=round(100 * (np.isin(d[known], ['forward', 'down']) == ref[known].isin(['forward', 'down'])).mean(), 1))]).to_csv(out / 'all_observations.csv', index=False)

    T = Path(a.temporal); refep = pd.read_csv(T / 'reference_episodes.csv'); mt = pd.read_csv(T / 'episode_matches.csv'); counts = {}; rows = []
    for c in 'ABC':
        s = pd.read_csv(T / f'{c}_temporal_samples.csv').sort_values(['student_id', 'timestamp'])
        pred = []
        for sid, gg in s.groupby('student_id'):
            start = last = None
            for r in gg.itertuples():
                on = r.pred_episode and r.observable
                if start is not None and (not on or r.timestamp != last + 1): pred.append(sid); start = None
                if on and start is None: start = r.timestamp
                last = r.timestamp
            if start is not None: pred.append(sid)
        t = pd.DataFrame({'ref': refep.student_id.value_counts(), 'pred': pd.Series(pred).value_counts(),
                          'match': mt[mt.config == c].student_id.value_counts()}).fillna(0)
        counts[c] = t
        f1 = lambda x: 2 * x.match.sum() / (x.ref.sum() + x.pred.sum())
        bs = [f1(t.iloc[rng.integers(0, len(t), len(t))]) for _ in range(a.B)]
        v = s[s.observable]; ok = (v.reference_episode == v.pred_episode).values
        lo, hi = block_ci(ok, (v.student_id + '_' + (v.timestamp // 10).astype(int).astype(str)).values, rng, a.B)
        rows.append(dict(config=c, episode_f1=round(f1(t), 3), f1_ci95_low=round(np.percentile(bs, 2.5), 2), f1_ci95_high=round(np.percentile(bs, 97.5), 2),
                         sample_agreement_pct=round(100 * ok.mean(), 2), sample_ci95_low=round(100 * lo, 1), sample_ci95_high=round(100 * hi, 1)))
    ids = list(counts['A'].index); diff = []
    for _ in range(a.B * 2):
        idx = [ids[k] for k in rng.integers(0, len(ids), len(ids))]
        f = lambda t: 2 * t.loc[idx].match.sum() / (t.loc[idx].ref.sum() + t.loc[idx].pred.sum())
        diff.append(f(counts['C']) - f(counts['A']))
    rows.append(dict(config='C - A', episode_f1=round(np.median(diff), 3), f1_ci95_low=round(np.percentile(diff, 2.5), 2), f1_ci95_high=round(np.percentile(diff, 97.5), 2)))
    pd.DataFrame(rows).to_csv(out / 'temporal_ci.csv', index=False)
    print((out / 'gaze_agreement_ci.csv').read_text(), (out / 'all_observations.csv').read_text(), (out / 'temporal_ci.csv').read_text())


if __name__ == '__main__':
    main()
