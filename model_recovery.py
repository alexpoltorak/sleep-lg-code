#!/usr/bin/env python3
"""Model-recovery study for the sleep Landau-Ginzburg paper.

Design points addressing prior review:
 - six generator archetypes incl. deterministic fold and a scoring-induced discontinuity;
 - the scoring-artifact class shares the SAME latent trajectory distribution as
   the smooth-crossover class; only the scoring operation differs, so any
   discrimination between them must come from scoring, not from latent shape;
 - noise ranges OVERLAP across classes (switching is not encoded by noise level);
 - preprocessing is fitted INSIDE each cross-validation fold (no leakage);
 - a held-out test shifts the noise regime of EVERY class (including switching);
   the full held-out confusion matrix is reported, not only aggregate accuracy.
Runtime ~1 min. Deterministic.
"""
import os, json
import os
# Limit BLAS/OpenMP threads: default multithreading can make these scripts
# run far slower; single-thread is fast and keeps results deterministic.
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.mixture import GaussianMixture

os.makedirs("media", exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 200})
DT, N = 0.01, 1500
MECHS = ["smooth", "fold", "continuous", "first_order", "switching", "scoring_artifact"]
LABELS = ["Smooth\ncrossover", "Fold\n(saddle-node)", "Continuous\n/pitchfork",
          "First-order\ncoexistence", "Stochastic\nswitching", "Scoring\nartifact"]

def batch(mech, Rn, rng, nscale):
    """Integrate Rn realizations as arrays. nscale shifts the noise regime."""
    s = np.linspace(0, 1, N)[None, :]
    # overlapping base noise ranges (switching higher but overlapping), scaled by regime
    D_ramp = rng.uniform(0.010, 0.040, (Rn, 1)) * nscale
    D_sw   = rng.uniform(0.025, 0.050, (Rn, 1)) * nscale
    def run(drift, psi0, D):
        sig = np.sqrt(2 * D * DT)
        p = np.array(psi0, float); traj = np.empty((Rn, N))
        for i in range(N):
            p = np.clip(p - DT * drift(p, i) + sig[:, 0] * rng.standard_normal(Rn), -4, 4)
            traj[:, i] = p
        return traj
    if mech in ("smooth", "scoring_artifact"):        # IDENTICAL latent generator
        m0 = rng.uniform(-1, -0.5, (Rn, 1)); m1 = rng.uniform(0.5, 1.0, (Rn, 1)); w = rng.uniform(0.15, 0.35, (Rn, 1))
        tgt = m0 + (m1 - m0) / (1 + np.exp(-(s - 0.5) / w))
        return run(lambda p, i: (p - tgt[:, i]), m0[:, 0], D_ramp), (mech == "scoring_artifact")
    if mech == "fold":
        r0 = rng.uniform(0.4, 0.9, (Rn, 1)); r1 = rng.uniform(-0.4, -0.1, (Rn, 1)); rr = r0 + (r1 - r0) * s
        return run(lambda p, i: -(rr[:, i] - p ** 2), np.sqrt(r0)[:, 0], D_ramp), False
    if mech == "continuous":
        a0 = rng.uniform(0.4, 0.8, (Rn, 1)); a1 = rng.uniform(-0.6, -0.2, (Rn, 1)); b = rng.uniform(0.8, 1.4, (Rn, 1))
        aa = a0 + (a1 - a0) * s
        return run(lambda p, i: aa[:, i] * p + b[:, 0] * p ** 3, np.full(Rn, 0.05), D_ramp), False
    if mech == "first_order":
        a = rng.uniform(-1.3, -0.7, (Rn, 1)); h0 = rng.uniform(-0.6, -0.3, (Rn, 1)); h1 = rng.uniform(0.3, 0.6, (Rn, 1))
        hh = h0 + (h1 - h0) * s
        return run(lambda p, i: p ** 3 + a[:, 0] * p - hh[:, i], (-np.sqrt(-a))[:, 0], D_ramp), False
    if mech == "switching":
        a = rng.uniform(-0.5, -0.25, (Rn, 1))
        return run(lambda p, i: p ** 3 + a[:, 0] * p, (-np.sqrt(-a))[:, 0], D_sw), False

def observe_feats(psi, rng, artifact):
    psi = np.nan_to_num(np.clip(psi, -4, 4))
    Lam = rng.uniform(0.7, 1.3); eps = rng.uniform(0.05, 0.15)
    y = Lam * psi + eps * rng.standard_normal(len(psi))
    win = int(rng.integers(9, 21)); y = np.convolve(y, np.ones(win) / win, mode="same")
    if artifact:                                    # coarse single-threshold scoring -> categorical step
        thr = np.median(y) + rng.uniform(-0.03, 0.03); scored = (y > thr).astype(int)
    else:                                            # ordinary tertile scoring
        q = np.quantile(y, [0.33, 0.66]) + rng.uniform(-0.05, 0.05, 2); scored = np.digitize(y, np.sort(q))
    b = 25; yb = y[:len(y) // b * b].reshape(-1, b).mean(1)
    sb = scored[:len(scored) // b * b].reshape(-1, b); sb = np.array([np.bincount(r).argmax() for r in sb])
    z = (yb - yb.mean()) / (yb.std() + 1e-9); n = len(z); h1, h2 = z[:n // 3], z[-n // 3:]
    var_rise = (h2.var() + 1e-6) / (h1.var() + 1e-6)
    def ar1(v, lag=2):
        v = v - v.mean(); return np.corrcoef(v[:-lag], v[lag:])[0, 1] if len(v) > lag + 3 else 0.0
    ar1_change = ar1(z[n // 3:2 * n // 3]) - ar1(h1)
    Y = z.reshape(-1, 1)
    bimod = GaussianMixture(1, random_state=0).fit(Y).bic(Y) - GaussianMixture(2, random_state=0).fit(Y).bic(Y)
    ss = (z > np.median(z)).astype(int); runs = np.diff(np.where(np.diff(np.r_[[-1], ss, [-1]]))[0])
    dwell_cv = runs.std() / (runs.mean() + 1e-9) if len(runs) > 2 else 0.0
    t = np.linspace(0, 1, n); trend = abs(np.polyfit(t, z, 1)[0])
    cont_jump = np.max(np.abs(np.diff(yb))) / (yb.std() + 1e-9)
    scored_jump = float(np.max(np.abs(np.diff(sb)))) if len(sb) > 1 else 0.0
    return [var_rise, ar1_change, bimod, dwell_cv, trend, cont_jump, scored_jump]

def build(per, seed0, nscale):
    X, y = [], []
    for mi, m in enumerate(MECHS):
        print(f"  generating archetype {mi+1}/{len(MECHS)}: {m}", flush=True)
        rng = np.random.default_rng(seed0 + mi * 777)
        traj, art = batch(m, per, rng, nscale)
        for k in range(per):
            X.append(observe_feats(traj[k], rng, art)); y.append(mi)
    return np.array(X), np.array(y)

def recalls(C): return {MECHS[i]: round(float(C[i, i]), 2) for i in range(len(MECHS))}

def main():
    print("building training set (6 archetypes x 150 realizations)...", flush=True)
    Xtr, ytr = build(150, 1, nscale=1.0)                       # training regime
    pipe = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=4000))])
    print("cross-validating...", flush=True)
    pred = cross_val_predict(pipe, Xtr, ytr, cv=StratifiedKFold(5, shuffle=True, random_state=0))
    accCV = accuracy_score(ytr, pred); Ccv = confusion_matrix(ytr, pred, normalize="true")
    print("building held-out set (shifted noise)...", flush=True)
    Xho, yho = build(100, 999, nscale=1.4)                     # held-out: noise regime shifted for ALL classes
    pipe.fit(Xtr, ytr); predho = pipe.predict(Xho)
    accHO = accuracy_score(yho, predho); Cho = confusion_matrix(yho, predho, normalize="true")
    print(f"CV accuracy      = {accCV:.3f} (balanced-class baseline {1/6:.3f})")
    print(f"held-out (x1.4 noise) accuracy = {accHO:.3f}")
    print("CV recalls:     ", recalls(Ccv))
    print("held-out recalls:", recalls(Cho))
    # two-panel figure: CV and held-out confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6))
    for ax, C, ttl in [(axes[0], Ccv, f"5-fold CV (acc {accCV:.2f})"),
                       (axes[1], Cho, f"held-out noise regime (acc {accHO:.2f})")]:
        im = ax.imshow(C, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(6)); ax.set_yticks(range(6))
        ax.set_xticklabels(LABELS, fontsize=6); ax.set_yticklabels(LABELS, fontsize=6)
        ax.set_xlabel("classified archetype"); ax.set_ylabel("generating archetype"); ax.set_title(ttl, fontsize=8.5)
        for i in range(6):
            for j in range(6):
                ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if C[i, j] > 0.5 else "black")
    fig.suptitle(f"Signature separability, six generator archetypes; nominal balanced-class baseline {1/6:.2f}", fontsize=9)
    fig.tight_layout(); fig.savefig("media/image4.png", bbox_inches="tight", pad_inches=0.1); plt.close(fig)
    json.dump({"cv_accuracy": round(float(accCV), 3), "heldout_accuracy": round(float(accHO), 3),
               "chance": round(1 / 6, 3), "cv_recall": recalls(Ccv), "heldout_recall": recalls(Cho)},
              open("recovery.json", "w"), indent=2)
    print("recovery.json + image4 written")

if __name__ == "__main__":
    main()
