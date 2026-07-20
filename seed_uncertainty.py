#!/usr/bin/env python3
"""REDUCED-DESIGN seed-sensitivity analysis: recomputes the onset exponents,
correlation lengths, and signature-separability accuracy across independent
master seeds at SMALLER sample sizes than the main scripts (fewer realizations
and shorter trajectories). It probes seed-to-seed stability; it is not an exact
rerun of the main experiment. Use simulation_figures.py / model_recovery.py for
the reported point values."""
import os
# Limit BLAS/OpenMP threads: default multithreading can make these scripts
# run far slower; single-thread is fast and keeps results deterministic.
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_recovery import build, MECHS
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score
DT = 0.01

def onset_exponents(seed, b, c, nrel=4):
    rng = np.random.default_rng(seed); absa = np.logspace(-1.4, -0.3, 9)
    M = np.zeros((nrel, absa.size))
    for r in range(nrel):
        for j, aa in enumerate(absa):
            psi = float(np.sqrt(aa) if c == 0 else aa**0.25)
            for _ in range(1500):
                psi = np.clip(psi - DT*(-aa*psi + b*psi**3 + c*psi**5) + np.sqrt(2*2e-4*DT)*rng.standard_normal(), -4, 4)
            acc = np.empty(2500)
            for i in range(2500):
                psi = np.clip(psi - DT*(-aa*psi + b*psi**3 + c*psi**5) + np.sqrt(2*2e-4*DT)*rng.standard_normal(), -4, 4); acc[i] = abs(psi)
            M[r, j] = acc.mean()
    return np.polyfit(np.log(absa), np.log(M.mean(0)), 1)[0]

def corr_len(seed, nrel=3):
    rng = np.random.default_rng(seed); alist = np.array([0.25, 0.18, 0.12, 0.08, 0.06]); N = 256
    out = np.zeros((nrel, alist.size))
    for r in range(nrel):
        for j, a in enumerate(alist):
            psi = 0.01*rng.standard_normal(N); tau = 1/a; every = int(tau/DT)
            def step(p):
                lap = np.roll(p, 1)+np.roll(p, -1)-2*p
                return p - DT*(a*p - lap) + np.sqrt(2*5e-3*DT)*rng.standard_normal(N)
            for _ in range(int(8*tau/DT)): psi = step(psi)
            Cacc = np.zeros(N)
            for s in range(20):
                for _ in range(every): psi = step(psi)
                f = psi - psi.mean(); Cacc += np.real(np.fft.ifft(np.abs(np.fft.fft(f))**2))
            C = Cacc/20; C = C/C[0]; rr = np.arange(N); hi = N//4
            m = (C[:hi] > 0.1) & (C[:hi] < 0.85) & (rr[:hi] > 0)
            out[r, j] = -1/np.polyfit(rr[:hi][m], np.log(C[:hi][m]), 1)[0] if m.sum() > 3 else np.nan
    return np.nanmean(out, 0)

def recovery_once(seed):
    Xtr, ytr = build(100, 1 + seed*9973, 1.0)
    pipe = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=4000))])
    pred = cross_val_predict(pipe, Xtr, ytr, cv=StratifiedKFold(5, shuffle=True, random_state=0))
    cv = accuracy_score(ytr, pred)
    Xho, yho = build(80, 5000 + seed*9973, 1.4); pipe.fit(Xtr, ytr)
    ho = accuracy_score(yho, pipe.predict(Xho))
    return cv, ho

K = 6
eo = [onset_exponents(10+s, 1.0, 0.0) for s in range(K)]
et = [onset_exponents(50+s, 0.0, 1.0) for s in range(K)]
print(f"onset ordinary  : {np.mean(eo):.3f} +/- {np.std(eo):.3f}")
print(f"onset tricritical: {np.mean(et):.3f} +/- {np.std(et):.3f}")
xis = np.array([corr_len(100+s) for s in range(K)])
xi_mean = np.nanmean(xis, 0); xi_sd = np.nanstd(xis, 0)
print("xi mean:", np.round(xi_mean, 2), "xi sd:", np.round(xi_sd, 3))
cvs, hos = zip(*[recovery_once(s) for s in range(5)])
print(f"recovery CV     : {np.mean(cvs):.3f} +/- {np.std(cvs):.3f}")
print(f"recovery heldout: {np.mean(hos):.3f} +/- {np.std(hos):.3f}")
json.dump({"K_seeds_dynamics": K, "K_seeds_recovery": 5,
           "onset_ordinary": [round(np.mean(eo),3), round(np.std(eo),3)],
           "onset_tricritical": [round(np.mean(et),3), round(np.std(et),3)],
           "xi_mean": [round(float(v),2) for v in xi_mean], "xi_sd": [round(float(v),3) for v in xi_sd],
           "recovery_cv": [round(np.mean(cvs),3), round(np.std(cvs),3)],
           "recovery_heldout": [round(np.mean(hos),3), round(np.std(hos),3)]},
          open("seeds.json", "w"), indent=2)
print("seeds.json written")
