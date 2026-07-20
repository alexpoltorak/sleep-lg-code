#!/usr/bin/env python3
"""Figure 1: transition order is set by the control path.
Top row: families of the effective Landau potential V(psi) as a control
parameter is swept. Bottom row: the corresponding bifurcation diagrams of the
equilibria along the swept control, with solid = stable, dashed = unstable.
Columns: continuous-like (quartic, b>0), tricritical-like (b=0, sextic), and
first-order-like (quartic cusp, a<0) with fold spinodals and a hysteresis loop.
Writes media/image1.png.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("media", exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                     "font.family": "DejaVu Sans", "figure.dpi": 200})
NAVY, SKY, RED = "#1b4965", "#5fa8d3", "#9e2a2b"
psi = np.linspace(-1.7, 1.7, 800)

fig, ax = plt.subplots(2, 3, figsize=(9.2, 5.4))

# ---------- Column 1: continuous-like (quartic, b=1), sweep a ----------
for a, col in zip([0.6, 0.2, -0.2, -0.6], plt.cm.viridis(np.linspace(0.15, 0.85, 4))):
    V = 0.5 * a * psi**2 + 0.25 * psi**4
    ax[0, 0].plot(psi, V - V.min(), color=col, lw=1.4)
ax[0, 0].set_title("Continuous-like\n(quartic, $b>0$)")
a_grid = np.linspace(0.8, -0.8, 400)
ax[1, 0].plot(a_grid[a_grid > 0], 0 * a_grid[a_grid > 0], color=NAVY, lw=2)      # stable psi=0
ax[1, 0].plot(a_grid[a_grid <= 0], 0 * a_grid[a_grid <= 0], color=NAVY, lw=1.3, ls="--")  # unstable psi=0
neg = a_grid[a_grid < 0]
ax[1, 0].plot(neg, np.sqrt(-neg), color=NAVY, lw=2)
ax[1, 0].plot(neg, -np.sqrt(-neg), color=NAVY, lw=2)
ax[1, 0].set_title("Pitchfork (continuous)")
ax[1, 0].set_xlabel("control $a$")

# ---------- Column 2: tricritical-like (b=0, c=1), sweep a ----------
for a, col in zip([0.4, 0.1, -0.1, -0.4], plt.cm.viridis(np.linspace(0.15, 0.85, 4))):
    V = 0.5 * a * psi**2 + (1/6) * psi**6
    ax[0, 1].plot(psi, V - V.min(), color=col, lw=1.4)
ax[0, 1].set_title("Tricritical-like\n(sextic, $b=0$)")
ax[1, 1].plot(a_grid[a_grid > 0], 0 * a_grid[a_grid > 0], color=SKY, lw=2)
ax[1, 1].plot(a_grid[a_grid <= 0], 0 * a_grid[a_grid <= 0], color=SKY, lw=1.3, ls="--")
ax[1, 1].plot(neg, (-neg)**0.25, color=SKY, lw=2)
ax[1, 1].plot(neg, -(-neg)**0.25, color=SKY, lw=2)
ax[1, 1].set_title(r"Tricritical onset ($|\psi|\sim|a|^{1/4}$)")
ax[1, 1].set_xlabel("control $a$")

# ---------- Column 3: first-order-like cusp (a=-1), sweep field h ----------
a = -1.0
for h, col in zip([-0.5, -0.2, 0.0, 0.2, 0.5], plt.cm.magma(np.linspace(0.2, 0.8, 5))):
    V = 0.25 * psi**4 + 0.5 * a * psi**2 - h * psi
    ax[0, 2].plot(psi, V - V.min(), color=col, lw=1.3)
ax[0, 2].set_title("First-order-like\n(quartic cusp, $a<0$)")
# bifurcation: solve psi^3 + a psi - h = 0 along swept h; stable where 3psi^2+a>0
hs = np.linspace(-0.6, 0.6, 600)
sol_h, sol_p, sol_stab = [], [], []
for h in hs:
    roots = np.roots([1, 0, a, -h])
    for r in roots[np.isreal(roots)].real:
        sol_h.append(h); sol_p.append(r); sol_stab.append(3 * r**2 + a > 0)
sol_h, sol_p, sol_stab = np.array(sol_h), np.array(sol_p), np.array(sol_stab)
ax[1, 2].plot(sol_h[sol_stab], sol_p[sol_stab], "o", ms=1.4, color=RED)
ax[1, 2].plot(sol_h[~sol_stab], sol_p[~sol_stab], "o", ms=1.4, color=RED, alpha=0.35)
hsp = abs(2 * (-a/3)**1.5)  # spinodal field |h_sp| = 2(-a/3)^{3/2}
for s in (-hsp, hsp):
    ax[1, 2].axvline(s, color="0.6", lw=0.7, ls=":")
ax[1, 2].annotate("hysteresis", xy=(0, 0.0), xytext=(0.12, 0.15), fontsize=7.5,
                  arrowprops=dict(arrowstyle="->", lw=0.7))
ax[1, 2].text(0.02, 0.03, f"fold spinodals\n$h\\approx\\pm{hsp:.3f}$", transform=ax[1, 2].transAxes,
              fontsize=6.8, va="bottom", bbox=dict(boxstyle="round", fc="white", ec="0.7", lw=0.5))
ax[1, 2].set_title("Cusp: folds + hysteresis")
ax[1, 2].set_xlabel("biasing field $h$")

for a_ in ax[0]:
    a_.set_xlabel("$\\psi$"); a_.set_ylabel("$V(\\psi)$"); a_.set_yticks([]); a_.axhline(0, color="0.9", lw=0.6)
for a_ in ax[1]:
    a_.set_ylabel("equilibria $\\psi_{\\mathrm{eq}}$"); a_.axhline(0, color="0.9", lw=0.5)
# legend proxy for stable/unstable
from matplotlib.lines import Line2D
ax[1, 0].legend([Line2D([0], [0], color=NAVY, lw=2), Line2D([0], [0], color=NAVY, lw=1.3, ls="--")],
                ["stable", "unstable"], fontsize=6.5, loc="lower left", frameon=False)
fig.tight_layout()
fig.savefig("media/image1.png", bbox_inches="tight", pad_inches=0.12)
print(f"Figure 1 written: media/image1.png (cusp spinodals h=+/-{hsp:.3f})")
