#!/usr/bin/env python3
"""Figure 3 (and the Table IV parameter record) for the sleep Landau-Ginzburg paper.
Figure 1 is produced by the separate script figure1.py.

Every parameter reported in params.json is READ FROM THE SAME VARIABLE the loop
uses, so the record cannot drift from the code. Runtime ~1-2 min on a laptop.
"""
import os, json
import os
# Limit BLAS/OpenMP threads: default multithreading can make these scripts
# run far slower; single-thread is fast and keeps results deterministic.
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("media", exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                     "font.family": "DejaVu Sans", "figure.dpi": 200})
DT, KAPPA, GAMMA = 0.01, 1.0, 1.0
PARAMS = {"common": {"dt": DT, "kappa": KAPPA, "gamma": GAMMA}}

# ============================ FIGURE 3 ======================================
def figure3():
    fig, ax = plt.subplots(2, 2, figsize=(8.6, 6.0)); rng = np.random.default_rng(7)

    # ---- (A) quasi-static hysteresis, quartic cusp, 2e-4 per direction -----
    A_a, A_D, A_dhdt, A_hmax = -1.0, 5e-3, 2e-4, 0.6
    steps_per_dir = int((2*A_hmax / A_dhdt) / DT)         # each direction at rate A_dhdt
    hs = np.concatenate([np.linspace(-A_hmax, A_hmax, steps_per_dir),
                         np.linspace(A_hmax, -A_hmax, steps_per_dir)])
    psi = -1.2; keep = max(1, len(hs)//1200); rec_h, rec_p = [], []
    for i, h in enumerate(hs):
        psi = np.clip(psi - DT*(psi**3 + A_a*psi - h) + np.sqrt(2*A_D*DT)*rng.standard_normal(), -4, 4)
        if i % keep == 0: rec_h.append(h); rec_p.append(psi)
    rec_h = np.array(rec_h); rec_p = np.array(rec_p); half = len(rec_h)//2
    ax[0, 0].plot(rec_h[:half], rec_p[:half], color="#9e2a2b", lw=1.3, label="increasing $h$")
    ax[0, 0].plot(rec_h[half:], rec_p[half:], color="#1b4965", lw=1.3, ls="--", label="decreasing $h$")
    ax[0, 0].set_xlabel("biasing field $h$"); ax[0, 0].set_ylabel("$\\psi$")
    ax[0, 0].set_title("(A) First-order hysteresis (quartic cusp)"); ax[0, 0].legend(fontsize=7, loc="upper left")
    PARAMS["A"] = {"potential": "quartic cusp: dpsi=-(psi^3+a psi-h)", "a": A_a, "D": A_D,
                   "sweep_rate_dh_dt_per_direction": A_dhdt, "h_range": [-A_hmax, A_hmax],
                   "steps_per_direction": steps_per_dir}

    # ---- (B) continuous ordering + critical slowing, autocorr at lag ell=2 -
    B_b, B_D, B_lagtime = 1.0, 5e-3, 2.0
    B_stride = int(B_lagtime/DT); B_nrel = 12; B_nsteps = 3000; B_burn = int(15/DT)
    a_grid = np.linspace(0.8, -0.4, 22)
    order = np.zeros((B_nrel, a_grid.size)); var = np.zeros_like(order); ac = np.zeros_like(order)
    for r in range(B_nrel):
        rg = np.random.default_rng(100 + r)
        for j, a in enumerate(a_grid):
            psi = 0.1
            for _ in range(B_burn):
                psi = np.clip(psi - DT*(a*psi + B_b*psi**3) + np.sqrt(2*B_D*DT)*rg.standard_normal(), -4, 4)
            x = np.empty(B_nsteps)
            for i in range(B_nsteps):
                psi = np.clip(psi - DT*(a*psi + B_b*psi**3) + np.sqrt(2*B_D*DT)*rg.standard_normal(), -4, 4); x[i] = psi
            xs = x[::B_stride]; order[r, j] = np.abs(x).mean(); var[r, j] = x.var()
            ac[r, j] = np.corrcoef(xs[:-1], xs[1:])[0, 1] if xs.size > 5 else np.nan
    def band(A, y, c, l):
        mu = np.nanmean(y, 0); sd = np.nanstd(y, 0); A.plot(a_grid, mu, color=c, lw=1.5, label=l)
        A.fill_between(a_grid, mu-sd, mu+sd, color=c, alpha=0.2)
    band(ax[0, 1], order, "#1b4965", "$\\langle|\\psi|\\rangle$")
    axB = ax[0, 1].twinx(); band(axB, var, "#9e2a2b", "variance")
    band(axB, ac, "#e09f3e", f"autocorr. (lag $\\ell={B_lagtime:g}$)")
    ax[0, 1].set_xlabel("control parameter $a$"); ax[0, 1].set_ylabel("$\\langle|\\psi|\\rangle$")
    axB.set_ylabel("variance / autocorr."); ax[0, 1].invert_xaxis()
    ax[0, 1].set_title("(B) Continuous ordering + critical slowing")
    h1, l1 = ax[0, 1].get_legend_handles_labels(); h2, l2 = axB.get_legend_handles_labels()
    ax[0, 1].legend(h1+h2, l1+l2, fontsize=6, loc="upper center")
    PARAMS["B"] = {"potential": "pitchfork: dpsi=-(a psi+b psi^3)", "b": B_b, "D": B_D,
                   "a_grid_range": [0.8, -0.4], "n_realizations": B_nrel, "traj_steps": B_nsteps,
                   "burn_steps": B_burn, "autocorr_lag_time": B_lagtime}

    # ---- (C) correlation length (5 conditions; all estimable) --------------
    C_D, C_N = 5e-3, 256; C_alist = np.array([0.25, 0.18, 0.12, 0.08, 0.06])
    C_nrel, C_burnfac, C_nsamp = 5, 8, 20
    xi_meas = np.zeros((C_nrel, C_alist.size))
    for r in range(C_nrel):
        rg = np.random.default_rng(500 + r)
        for j, a in enumerate(C_alist):
            psi = 0.01*rg.standard_normal(C_N); tau = 1.0/a
            burn = int(C_burnfac*tau/DT); every = int(tau/DT)
            def step(psi):
                lap = np.roll(psi, 1) + np.roll(psi, -1) - 2*psi
                return psi - DT*(a*psi - KAPPA*lap) + np.sqrt(2*C_D*DT)*rg.standard_normal(C_N)
            for _ in range(burn): psi = step(psi)
            Cacc = np.zeros(C_N)
            for s in range(C_nsamp):
                for _ in range(every): psi = step(psi)
                f = psi - psi.mean(); Cacc += np.real(np.fft.ifft(np.abs(np.fft.fft(f))**2))
            C = Cacc/C_nsamp; C = C/C[0]; r_ax = np.arange(C_N); hi = C_N//4
            mmask = (C[:hi] > 0.1) & (C[:hi] < 0.85) & (r_ax[:hi] > 0)
            xi_meas[r, j] = (-1/np.polyfit(r_ax[:hi][mmask], np.log(C[:hi][mmask]), 1)[0]) if mmask.sum() > 3 else np.nan
    mu = np.nanmean(xi_meas, 0); sd = np.nanstd(xi_meas, 0); xi_th = np.sqrt(KAPPA/C_alist)
    ax[1, 0].errorbar(xi_th, mu, yerr=sd, fmt="o", color="#1b4965", ms=5, capsize=2, label="measured $\\xi$")
    lim = [0, xi_th.max()*1.15]; ax[1, 0].plot(lim, lim, color="#9e2a2b", lw=1.4, label="$\\xi=\\sqrt{\\kappa/|a|}$")
    ax[1, 0].set_xlabel("$\\sqrt{\\kappa/|a|}$ (predicted)"); ax[1, 0].set_ylabel("measured $\\xi$")
    ax[1, 0].set_title("(C) Spatial correlation length"); ax[1, 0].legend(fontsize=7)
    PARAMS["C"] = {"dynamics": "linearized: dpsi=-(a psi - kappa lap)", "D": C_D, "N": C_N,
                   "a_list": C_alist.tolist(), "n_realizations": C_nrel,
                   "burn_factor_x_tau": C_burnfac, "n_samples": C_nsamp,
                   "fit_region": "0.1<C<0.85, r<N/4",
                   "measured_xi": [round(float(v), 2) for v in mu],
                   "predicted_xi": [round(float(v), 2) for v in xi_th]}
    print("  C measured xi:", np.round(mu, 2), " predicted:", np.round(xi_th, 2))

    # ---- (D) onset exponents -----------------------------------------------
    D_absa = np.logspace(-1.4, -0.3, 9); D_D = 2e-4; D_nrel = 5; D_nsteps = 3000; D_burn = int(20/DT)
    def onset(b, c):
        M = np.zeros((D_nrel, D_absa.size))
        for r in range(D_nrel):
            rg = np.random.default_rng(900 + r)
            for j, aa in enumerate(D_absa):
                psi = float(np.sqrt(aa) if c == 0 else aa**0.25)
                for _ in range(D_burn):
                    psi = np.clip(psi - DT*(-aa*psi + b*psi**3 + c*psi**5) + np.sqrt(2*D_D*DT)*rg.standard_normal(), -4, 4)
                acc = np.empty(D_nsteps)
                for i in range(D_nsteps):
                    psi = np.clip(psi - DT*(-aa*psi + b*psi**3 + c*psi**5) + np.sqrt(2*D_D*DT)*rg.standard_normal(), -4, 4); acc[i] = abs(psi)
                M[r, j] = acc.mean()
        return M.mean(0), M.std(0)
    mo, so = onset(1.0, 0.0); mt, st = onset(0.0, 1.0)
    ax[1, 1].errorbar(D_absa, mo, yerr=so, fmt="o", color="#1b4965", ms=4, capsize=2, label="ordinary ($b>0$)")
    ax[1, 1].errorbar(D_absa, mt, yerr=st, fmt="s", color="#5fa8d3", ms=4, capsize=2, label="tricritical ($b=0$)")
    ax[1, 1].plot(D_absa, 0.9*D_absa**0.5, color="#9e2a2b", lw=1.1, ls="--", label="slope 1/2")
    ax[1, 1].plot(D_absa, 0.95*D_absa**0.25, color="#e09f3e", lw=1.1, ls=":", label="slope 1/4")
    ax[1, 1].set_xscale("log"); ax[1, 1].set_yscale("log")
    ax[1, 1].set_xlabel("$|a|$"); ax[1, 1].set_ylabel("ordered amplitude $|\\psi|$")
    ax[1, 1].set_title("(D) Onset exponents"); ax[1, 1].legend(fontsize=6.5)
    eo = np.polyfit(np.log(D_absa), np.log(mo), 1)[0]; et = np.polyfit(np.log(D_absa), np.log(mt), 1)[0]
    PARAMS["D"] = {"dynamics": "dpsi=-(-|a| psi + b psi^3 + c psi^5)", "absa_range": [float(D_absa.min()), float(D_absa.max())],
                   "D": D_D, "n_realizations": D_nrel, "traj_steps": D_nsteps, "burn_steps": D_burn,
                   "measured_exp_ordinary": round(float(eo), 3), "measured_exp_tricritical": round(float(et), 3)}
    fig.tight_layout(); fig.savefig("media/image3.png", bbox_inches="tight", pad_inches=0.1)
    plt.close(fig); print(f"Fig3 ok. onset exps ord={eo:.3f} tri={et:.3f}")

if __name__ == "__main__":
    figure3()
    json.dump(PARAMS, open("params.json", "w"), indent=2)
    print("params.json written with keys", list(PARAMS.keys()))
