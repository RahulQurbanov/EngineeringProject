"""
Rahul (Person 4) - classifier + decision logic. Runs ALL experiments of my part.
Run from anywhere:   python decision_Rahul/models/train_models.py [part1|live|part2|gaze|all]
Needs: pandas numpy scikit-learn matplotlib joblib
Outputs -> decision_Rahul/models/results/ (csv tables, png plots) and decision_Rahul/models/ (joblib files)

Rules followed (HANDOFF.md section 4): only `feature` columns as inputs, never `reference`,
split by the group column (leave-one-group-out), no random splits, class_weight balanced.
"""
import os, warnings
import numpy as np, pandas as pd, joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestCentroid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
def repo_root(start):
    """The repo root = the nearest parent folder that contains decision_Rahul/ (or set the environment variable REPO_ROOT)."""
    if os.environ.get("REPO_ROOT"):
        return os.path.abspath(os.environ["REPO_ROOT"])
    p = os.path.abspath(start)
    while True:
        if os.path.isdir(os.path.join(p, "decision_Rahul")):
            return p
        if os.path.dirname(p) == p:
            raise SystemExit("Could not find the repo root (the folder that contains decision_Rahul/). Run from inside the repo, or set REPO_ROOT.")
        p = os.path.dirname(p)


def find_abt(root):
    """Armaan's ABT folder = the folder that holds abt_dipser.csv (under data_abt_Armaan/, data/abt/ or data/). Or set ABT_DIR."""
    if os.environ.get("ABT_DIR"):
        return os.path.abspath(os.environ["ABT_DIR"])
    for base in ("data_abt_Armaan", os.path.join("data", "abt"), "data"):
        for dp, _, files in os.walk(os.path.join(root, base)):
            if "abt_dipser.csv" in files:
                return dp
    raise SystemExit("Could not find Armaan's ABT files (abt_dipser.csv) under data_abt_Armaan/ or data/abt/. Set ABT_DIR=<folder> to point to them.")


HERE = os.path.dirname(os.path.abspath(__file__))              # = decision_Rahul/models
ABT = find_abt(repo_root(HERE))                        # Armaan's ABTs (data_abt_Armaan/...)
OUT = os.path.join(HERE, "results")                    # tables and plots
MOD = HERE                                             # saved models (.joblib) next to this script
os.makedirs(OUT, exist_ok=True); os.makedirs(MOD, exist_ok=True)
SEED = 0


# =====================================================================================
# PART 1  -  abt_dipser : attentive (1) vs less attentive (0)      [steps 2,4,5,6,7]
# =====================================================================================
def part1_dipser():
    df = pd.read_csv(f"{ABT}/abt_dipser.csv")
    G, H = ["pred_gaze_yaw", "pred_gaze_pitch"], ["head_yaw", "head_pitch"]
    FP = ["face_w_rel", "face_cx_rel", "face_cy_rel"]
    df = df.dropna(subset=G + H + FP).reset_index(drop=True)
    y = (df.attention == 3).astype(int).values            # 1 = attentive
    g = df.subject_id.values

    def norm(cols):                                        # subtract each student's own mean
        return df[cols] - df.groupby("subject_id")[cols].transform("mean")

    sets = {
        "gaze (raw)": df[G],
        "gaze (per-student norm)": norm(G),
        "gaze+head (raw)": df[G + H],
        "gaze+head (per-student norm)": norm(G + H),
        "gaze+head+face position (raw)": df[G + H + FP],
    }
    # model + small grid; the grid is tuned INSIDE each training fold (grouped inner CV)
    models = {
        "LogReg": (make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)),
                   {"logisticregression__C": [0.1, 1, 10]}),
        "kNN": (make_pipeline(StandardScaler(), KNeighborsClassifier()),
                {"kneighborsclassifier__n_neighbors": [15, 25, 50]}),
        "RandomForest": (RandomForestClassifier(300, class_weight="balanced", random_state=SEED, n_jobs=1),
                         {"min_samples_leaf": [5, 15, 30], "max_depth": [4, None]}),
        "GradBoost": (GradientBoostingClassifier(random_state=SEED),
                      {"n_estimators": [50, 150], "max_depth": [2, 3]}),
    }

    def loso(fit_predict):
        pred = np.zeros(len(df), dtype=int)
        for tr, te in LeaveOneGroupOut().split(df, y, g):
            pred[te] = fit_predict(tr, te)
        return pred

    # hand-made decision rule: attentive if gaze (and optionally head) stays near the student's own typical value
    gm = df[G] - df.groupby("subject_id")[G].transform("median")
    hm = df[H] - df.groupby("subject_id")[H].transform("median")
    d_gaze = np.sqrt((gm ** 2).sum(axis=1)).values
    d_both = np.sqrt((gm ** 2).sum(axis=1) + (hm ** 2).sum(axis=1)).values

    def rule(dist):
        def fp(tr, te):
            ts = np.arange(2, 80, 1.0)
            t = ts[np.argmax([balanced_accuracy_score(y[tr], (dist[tr] < t).astype(int)) for t in ts])]
            return (dist[te] < t).astype(int)
        return fp

    rows, per_student, cms, preds = [], [], {}, {}

    def report(model, fset, pred):
        rows.append(dict(features=fset, model=model,
                         balanced_acc=round(balanced_accuracy_score(y, pred), 3),
                         macro_f1=round(f1_score(y, pred, average="macro"), 3),
                         accuracy=round((pred == y).mean(), 3)))
        for s in np.unique(g):
            m = g == s
            per_student.append(dict(features=fset, model=model, student=s, n=int(m.sum()),
                                    accuracy=round((pred[m] == y[m]).mean(), 3),
                                    balanced_acc=round(balanced_accuracy_score(y[m], pred[m]), 3)))
        cms[(fset, model)] = confusion_matrix(y, pred, labels=[0, 1])
        preds[(fset, model)] = pred

    report("majority class", "-", np.full(len(df), 1))
    report("threshold rule", "gaze (distance from own median)", loso(rule(d_gaze)))
    report("threshold rule", "gaze+head (distance from own median)", loso(rule(d_both)))

    for fname, X in sets.items():
        X = X.values
        for mname, (est, grid) in models.items():
            def fp(tr, te, est=est, grid=grid, X=X):
                gs = GridSearchCV(est, grid, scoring="balanced_accuracy", cv=GroupKFold(4), n_jobs=1)
                gs.fit(X[tr], y[tr], groups=g[tr])
                return gs.predict(X[te])
            report(mname, fname, loso(fp))
            print(f"  dipser {fname:32s} {mname}")

    res = pd.DataFrame(rows).sort_values("balanced_acc", ascending=False)
    res.to_csv(f"{OUT}/part1_dipser_results.csv", index=False)
    pd.DataFrame(per_student).to_csv(f"{OUT}/part1_dipser_per_student.csv", index=False)
    best_ml = res[~res.model.isin(["majority class", "threshold rule"])].iloc[0]
    for key, tag in [((best_ml.features, best_ml.model), "best_ml"),
                     (("gaze (distance from own median)", "threshold rule"), "threshold_rule")]:
        pd.DataFrame(cms[key], index=["true less attentive", "true attentive"],
                     columns=["pred less attentive", "pred attentive"]).to_csv(f"{OUT}/part1_dipser_confusion_{tag}.csv")

    # plot: balanced accuracy of everything
    fig, ax = plt.subplots(figsize=(9, 6))
    lab = (res.model + " | " + res.features).values[::-1]
    ax.barh(lab, res.balanced_acc.values[::-1], color="#3b6ea5")
    ax.axvline(0.5, color="red", ls="--", label="majority class / chance (0.5)")
    ax.axvline(0.595, color="orange", ls="--", label="Armaan baseline (0.595)")
    ax.set_xlabel("balanced accuracy (leave-one-student-out)"); ax.legend(); ax.set_title("Part 1: attentive vs less attentive")
    plt.tight_layout(); plt.savefig(f"{OUT}/part1_dipser_balanced_accuracy.png", dpi=150); plt.close()

    # final decision-rule model for the live system = threshold rule on gaze, fitted on all 5 students
    ts = np.arange(2, 80, 1.0)
    t = float(ts[np.argmax([balanced_accuracy_score(y, (d_gaze < t).astype(int)) for t in ts])])
    joblib.dump({"threshold_deg": t, "description": "attentive if gaze angular distance from the student's own median gaze < threshold"},
                f"{MOD}/attention_rule.joblib")
    # also a trained ML model (best ML combination) for comparison / fallback
    return res, t


# =====================================================================================
# PART 2  -  abt_zone : notebook / other / phone / teacher           [steps 3,4,5,6,7]
# =====================================================================================
def part2_zone():
    z = pd.read_csv(f"{ABT}/abt_zone.csv").dropna(subset=["pred_gaze_yaw", "pred_gaze_pitch"]).reset_index(drop=True)
    G, POS = ["pred_gaze_yaw", "pred_gaze_pitch"], ["head_cx_rel", "head_cy_rel"]
    ZONES = ["notebook", "other", "phone", "teacher"]
    z = z.sort_values(["looker", "segment", "frame"]).reset_index(drop=True)

    def rf(): return RandomForestClassifier(300, min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=1)
    TEST_SEGS = [5, 6, 7, 8, 9]            # same test blocks for every calibration size
    rows, per_looker = [], []

    def score(name, k, tests, preds, cover):
        yt = np.concatenate(tests); yp = np.concatenate(preds)
        rows.append(dict(method=name, calib_blocks=k, accuracy=round((yt == yp).mean(), 3),
                         macro_f1=round(f1_score(yt, yp, labels=ZONES, average="macro", zero_division=0), 3),
                         balanced_acc=round(balanced_accuracy_score(yt, yp), 3),
                         zone_coverage=round(cover, 3)))

    for k in [0, 1, 2, 3, 5]:
        out = {m: ([], []) for m in ["majority class", "nearest centroid (own calibration)",
                                     "kNN (own calibration)", "RandomForest global + own calibration"]}
        cov_n = cov_t = 0
        for lk in z.looker.unique():
            own = z[z.looker == lk]
            te = own[own.segment.isin(TEST_SEGS)]
            cal = own[own.segment < k] if k else own.iloc[0:0]
            others = z[z.looker != lk]
            yte = te.zone.values
            cov_n += te.zone.isin(cal.zone.unique()).sum(); cov_t += len(te)
            if k == 0:                         # unseen student, no calibration
                maj = others.zone.mode()[0]
                out["majority class"][0].append(yte); out["majority class"][1].append(np.full(len(te), maj))
                m = rf().fit(others[G + POS], others.zone)
                p = m.predict(te[G + POS])
                out["RandomForest global + own calibration"][0].append(yte); out["RandomForest global + own calibration"][1].append(p)
                per_looker.append(dict(looker=lk, k=0, method="RF global (unseen)", accuracy=(p == yte).mean()))
                continue
            maj = cal.zone.mode()[0]
            out["majority class"][0].append(yte); out["majority class"][1].append(np.full(len(te), maj))
            if cal.zone.nunique() >= 2:
                nc = NearestCentroid().fit(cal[G], cal.zone); p_nc = nc.predict(te[G])
                kn = KNeighborsClassifier(min(3, len(cal))).fit(cal[G], cal.zone); p_kn = kn.predict(te[G])
            else:
                p_nc = p_kn = np.full(len(te), maj)
            out["nearest centroid (own calibration)"][0].append(yte); out["nearest centroid (own calibration)"][1].append(p_nc)
            out["kNN (own calibration)"][0].append(yte); out["kNN (own calibration)"][1].append(p_kn)
            tr = pd.concat([others, cal]); w = np.r_[np.ones(len(others)), np.full(len(cal), 10.0)]
            m = rf().fit(tr[G + POS], tr.zone, sample_weight=w); p_rf = m.predict(te[G + POS])
            out["RandomForest global + own calibration"][0].append(yte); out["RandomForest global + own calibration"][1].append(p_rf)
            per_looker.append(dict(looker=lk, k=k, method="RF global + calibration", accuracy=(p_rf == yte).mean()))
            per_looker.append(dict(looker=lk, k=k, method="kNN own calibration", accuracy=(p_kn == yte).mean()))
        for name, (tt, pp) in out.items():
            if tt and not (k == 0 and name in ["nearest centroid (own calibration)", "kNN (own calibration)"]):
                score(name if k else name.replace(" global + own calibration", " global (unseen student)"), k, tt, pp, cov_n / cov_t if k else 0.0)
        print(f"  zone calibration blocks = {k}")

    res = pd.DataFrame(rows); res.to_csv(f"{OUT}/part2_zone_results.csv", index=False)
    pd.DataFrame(per_looker).groupby(["method", "k"]).accuracy.agg(["mean", "min", "max"]).round(3).to_csv(f"{OUT}/part2_zone_per_looker_summary.csv")

    # confusion matrix for RF global + calibration at k=3
    yt, yp = [], []
    for lk in z.looker.unique():
        own = z[z.looker == lk]; te = own[own.segment.isin(TEST_SEGS)]; cal = own[own.segment < 3]; others = z[z.looker != lk]
        tr = pd.concat([others, cal]); w = np.r_[np.ones(len(others)), np.full(len(cal), 10.0)]
        yp += list(rf().fit(tr[G + POS], tr.zone, sample_weight=w).predict(te[G + POS])); yt += list(te.zone)
    pd.DataFrame(confusion_matrix(yt, yp, labels=ZONES), index=[f"true {c}" for c in ZONES],
                 columns=[f"pred {c}" for c in ZONES]).to_csv(f"{OUT}/part2_zone_confusion_k3.csv")

    # plot: accuracy vs calibration size
    fig, ax = plt.subplots(figsize=(8, 5))
    for m, d in res.groupby("method"):
        ax.plot(d.calib_blocks, d.accuracy, marker="o", label=m)
    ax.axhline(0.229, color="red", ls="--", label="Armaan baseline, unseen students (0.229)")
    ax.set_xlabel("labelled calibration blocks per student (0 = none)"); ax.set_ylabel("accuracy on later blocks")
    ax.set_title("Part 2: zone classifier, effect of calibration"); ax.legend(fontsize=7); plt.tight_layout()
    plt.savefig(f"{OUT}/part2_zone_calibration_curve.png", dpi=150); plt.close()

    # ---- reproduce Armaan's protocol (leave-one-segment-out) and show WHAT gives the 0.82 ----
    F = POS + G; acc = {}
    for tr, te in LeaveOneGroupOut().split(z, groups=z.segment):
        a, b = z.iloc[tr], z.iloc[te]
        for name, cols in [("RF position + gaze", F), ("RF position only (= seat)", POS), ("RF gaze only", G)]:
            p = rf().fit(a[cols], a.zone).predict(b[cols]); acc.setdefault(name, []).extend(list(p == b.zone))
        maj = a.groupby("looker").zone.agg(lambda s: s.mode()[0])
        acc.setdefault("student's usual zone (majority of other blocks)", []).extend(list(b.looker.map(maj) == b.zone))
    pd.DataFrame([dict(method=k, accuracy=round(float(np.mean(v)), 3)) for k, v in acc.items()]).to_csv(
        f"{OUT}/part2_zone_leave_one_segment_out.csv", index=False)
    print({k: round(float(np.mean(v)), 3) for k, v in acc.items()})
    return res


# =====================================================================================
# STEP 8  -  abt_gaze : correct the gaze model, error in degrees        [step 8]
# =====================================================================================
def ang_err(yaw_t, pit_t, yaw_p, pit_p):
    def v(y, p):
        y, p = np.radians(y), np.radians(p)
        return np.stack([-np.cos(p) * np.sin(y), -np.sin(p), -np.cos(p) * np.cos(y)], 1)
    a, b = v(yaw_t, pit_t), v(yaw_p, pit_p)
    return np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1)))


def part_gaze():
    d = pd.read_csv(f"{ABT}/abt_gaze.csv").dropna().reset_index(drop=True)
    P = ["pred_gaze_yaw", "pred_gaze_pitch"]; FACE = ["face_w_rel", "face_cx_rel", "face_cy_rel"]
    HEAD = ["est_head_yaw", "est_head_pitch", "est_head_roll"]
    T = d[["gaze_yaw", "gaze_pitch"]].values; pred0 = d[P].values; g = d.participant.values
    resid = T - pred0                                     # models learn the correction
    sets = {"gaze": P, "gaze + face position/size": P + FACE, "gaze + face + head pose": P + FACE + HEAD}
    models = {
        "Ridge": (make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": [1, 10, 100]}),
        "kNN": (make_pipeline(StandardScaler(), KNeighborsRegressor()), {"kneighborsregressor__n_neighbors": [10, 25, 50]}),
        "RandomForest": (RandomForestRegressor(200, random_state=SEED, n_jobs=1), {"min_samples_leaf": [5, 15], "max_features": [0.5, 1.0]}),
        "GradBoost": (MultiOutputRegressor(GradientBoostingRegressor(random_state=SEED)),
                      {"estimator__n_estimators": [100], "estimator__max_depth": [2, 3]}),
    }
    rows, bins = [], []
    e0 = ang_err(T[:, 0], T[:, 1], pred0[:, 0], pred0[:, 1])
    rows.append(dict(model="no correction", features="-", mean_err=e0.mean(), median_err=np.median(e0)))
    for b, m in pd.Series(e0).groupby(d.abs_head_yaw_bin.values): bins.append(dict(model="no correction", features="-", bin=b, mean_err=m.mean()))
    best = (1e9, None)
    for fname, cols in sets.items():
        for mname, (est, grid) in models.items():
            pr = np.zeros_like(resid)
            for tr, te in GroupKFold(5).split(d, groups=g):
                gs = GridSearchCV(est, grid, scoring="neg_mean_absolute_error", cv=GroupKFold(3), n_jobs=1)
                gs.fit(d.loc[tr, cols].values, resid[tr], groups=g[tr])
                pr[te] = gs.predict(d.loc[te, cols].values)
            fin = pred0 + pr
            e = ang_err(T[:, 0], T[:, 1], fin[:, 0], fin[:, 1])
            rows.append(dict(model=mname, features=fname, mean_err=e.mean(), median_err=np.median(e)))
            for b, m in pd.Series(e).groupby(d.abs_head_yaw_bin.values): bins.append(dict(model=mname, features=fname, bin=b, mean_err=m.mean()))
            if e.mean() < best[0]: best = (e.mean(), (mname, fname))
            print(f"  gaze {fname:28s} {mname:13s} {e.mean():.2f} deg")
    res = pd.DataFrame(rows).round(2).sort_values("mean_err"); res.to_csv(f"{OUT}/part_gaze_results.csv", index=False)
    pb = pd.DataFrame(bins).round(2); pb.to_csv(f"{OUT}/part_gaze_per_head_yaw_bin.csv", index=False)
    # plot best vs none per head-yaw bin
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (m, f), lab in [(("no correction", "-"), "no correction"), (best[1], f"best: {best[1][0]} ({best[1][1]})")]:
        s = pb[(pb.model == m) & (pb.features == f)].sort_values("bin"); ax.plot(s.bin, s.mean_err, marker="o", label=lab)
    ax.set_xlabel("|head yaw| bin (degrees)"); ax.set_ylabel("mean gaze error (degrees)"); ax.legend(fontsize=8)
    ax.set_title("Gaze error vs head angle"); plt.tight_layout(); plt.savefig(f"{OUT}/part_gaze_error_by_head_yaw.png", dpi=150); plt.close()
    # save the final correction model (best combination, fitted on everybody)
    mname, fname = best[1]; est, grid = models[mname]
    gs = GridSearchCV(est, grid, scoring="neg_mean_absolute_error", cv=GroupKFold(5), n_jobs=1).fit(d[sets[fname]].values, resid, groups=g)
    valid = {"yaw": [float(d.pred_gaze_yaw.quantile(.005)), float(d.pred_gaze_yaw.quantile(.995))],
             "pitch": [float(d.pred_gaze_pitch.quantile(.005)), float(d.pred_gaze_pitch.quantile(.995))]}
    # valid_range: the correction only works inside the gaze range it was trained on (laptop webcam, MPIIFaceGaze)
    joblib.dump({"model": gs.best_estimator_, "features": sets[fname], "name": f"{mname} / {fname}", "valid_range": valid},
                f"{MOD}/gaze_correction.joblib")
    return res, best


# =====================================================================================
# PART 1b - live-able attention rule: the baseline must be computed ONLINE (no whole-session median)
# =====================================================================================
def part1_live_rule(warm=60):
    """The 0.688 of part 1 uses each student's median over the WHOLE session, which a live system does not have.
    Here the baseline ('what this student's usual gaze looks like') is built only from the past.
    All methods are scored on the same rows (after the first `warm` seconds) so they are comparable."""
    d = pd.read_csv(f"{ABT}/abt_dipser.csv").dropna(subset=["pred_gaze_yaw", "pred_gaze_pitch"]).reset_index(drop=True)
    y = (d.attention == 3).astype(int).values; g = d.subject_id.values
    yaw, pit = d.pred_gaze_yaw.values, d.pred_gaze_pitch.values
    keep = np.ones(len(d), bool)
    for s_ in np.unique(g):
        keep[np.where(g == s_)[0][:warm]] = False

    def distances(kind, n):
        dist = np.zeros(len(d))
        for s_ in np.unique(g):
            idx = np.where(g == s_)[0]; a, b = yaw[idx], pit[idx]
            if kind == "full":
                ry = np.full(len(idx), np.median(a)); rp = np.full(len(idx), np.median(b))
            elif kind == "first":
                ry = np.full(len(idx), np.median(a[:n])); rp = np.full(len(idx), np.median(b[:n]))
            else:                                   # expanding: median of everything seen so far
                ry = np.array([np.median(a[:max(i, n)]) for i in range(len(idx))])
                rp = np.array([np.median(b[:max(i, n)]) for i in range(len(idx))])
            dist[idx] = np.hypot(a - ry, b - rp)
        return dist

    ts = np.arange(2, 80, 1.0)
    def best_t(dist, mask):
        return float(ts[np.argmax([balanced_accuracy_score(y[mask], (dist[mask] < t).astype(int)) for t in ts])])
    rows, thr_all = [], {}
    for name, kind, n in [("whole-session median (offline, not possible live)", "full", 0),
                          ("median of first 10 s", "first", 10), ("median of first 30 s", "first", 30),
                          ("median of first 60 s", "first", 60),
                          ("running median (all past seconds, from 10 s)", "expanding", 10)]:
        dist = distances(kind, n); pred = np.zeros(len(d), int); thr = []
        for s_ in np.unique(g):
            tr = (g != s_) & keep; te = (g == s_) & keep
            t = best_t(dist, tr); thr.append(t); pred[te] = (dist[te] < t).astype(int)
        rows.append(dict(baseline=name, balanced_acc=round(balanced_accuracy_score(y[keep], pred[keep]), 3),
                         macro_f1=round(f1_score(y[keep], pred[keep], average="macro"), 3),
                         median_threshold_deg=float(np.median(thr))))
        thr_all[kind + str(n)] = best_t(dist, keep)
    res = pd.DataFrame(rows); res.to_csv(f"{OUT}/part1_live_baselines.csv", index=False)
    joblib.dump({"threshold_deg": thr_all["expanding10"], "warmup_s": 10,
                 "description": "live rule: attentive if gaze angular distance from the RUNNING median of the student's past gaze < threshold"},
                f"{MOD}/attention_rule_live.joblib")
    print(res.to_string(index=False)); print("live threshold (deg):", thr_all["expanding10"])
    return res


if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "all"        # part1 | part2 | gaze | all
    if which in ("part1", "all"):
        print("PART 1 (dipser)"); r1, thr = part1_dipser(); print(r1.to_string(index=False)); print("rule threshold deg:", thr)
    if which in ("live", "all"):
        print("PART 1b (live-able rule)"); part1_live_rule()
    if which in ("part2", "all"):
        print("PART 2 (zone)"); r2 = part2_zone(); print(r2.to_string(index=False))
    if which in ("gaze", "all"):
        print("GAZE correction"); r3, best = part_gaze(); print(r3.to_string(index=False)); print("best:", best)
    print(f"\nAll tables and plots saved in {OUT}/ , models in {MOD}/")
