"""Generate the example notebooks from plain-Python cell sources.

Run with:  uv run python examples/_build_notebooks.py

The notebooks use the declarative, scikit-learn-style API in
``capyllary.model`` (materials / domains / physics / boundary conditions ->
``Model.solve`` -> ``Solution``).  Keeping the sources here makes them
reproducible and easy to keep in sync with the API.
"""

from __future__ import annotations

import pathlib

import nbformat as nbf

HERE = pathlib.Path(__file__).parent


def notebook(*cells):
    nb = nbf.v4.new_notebook()
    nb.cells = list(cells)
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python"},
    }
    return nb


def md(text):
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(src):
    return nbf.v4.new_code_cell(src.strip("\n"))


INTRO = r"""
Every notebook uses the declarative API:

```python
from capyllary.model import *
model = Model(domain=..., material=..., physics=..., bcs=[...])
solution = model.solve(steady=True)      # or .solve(dt=, steps=)
```
"""

# --------------------------------------------------------------------------- #
# 1) 1-D Kisch
# --------------------------------------------------------------------------- #
nb_1d = notebook(
    md(r"""
# 1-D steady percolation — Kisch (1959) theory

Steady **downward recharge** ``q`` percolating to a **water table at the base**.
With the **Gardner** conductivity ``K(psi)=Ks·exp(a·psi)`` the profile relaxes,
away from the table, to the **characteristic suction** ``psi_K`` where the
conductivity exactly carries the recharge by gravity (unit gradient):

$$ K(\psi_K)=q \;\Longrightarrow\; \psi_K=\tfrac1a\ln\tfrac{q}{K_s}. $$

We build the problem declaratively and check the numerical solution against this
closed form (the oracle).
"""),
    code(r"""
%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt

from capyllary.model import Gardner, Column, Head, Rain, Model
from capyllary.validate import oracle

H, a, Ks, q = 4.0, 2.0, 1e-5, 2e-6
psi_K = np.log(q / Ks) / a
print(f"characteristic suction  psi_K = {psi_K:.3f} m")

model = Model(
    domain=Column(height=H, nz=160),
    material=Gardner(a=a, Ks=Ks, theta_r=0.05, theta_s=0.40),
    bcs=[Head("bottom", 0.0), Rain("top", rate=q)],   # water table + recharge
    ic=lambda x: -0.3 * x[0],
)
sol = model.solve(steady=True)
"""),
    md("## Conductivity law and the characteristic suction"),
    code(r"""
pp = np.linspace(-3, 0, 200)
fig, ax = plt.subplots(figsize=(5, 4))
ax.semilogy(pp, Ks * np.exp(a * pp), "r-", lw=2, label=r"$K=K_s e^{a\psi}$")
ax.axhline(q, color="C2", ls="--", label="recharge q")
ax.axvline(psi_K, color="C2", ls=":")
ax.plot([psi_K], [q], "ko")
ax.set(xlabel=r"$\psi$ [m]", ylabel="K [m/s]", title="Gardner conductivity")
ax.legend();
"""),
    md("## Numerical solution vs Kisch's closed form"),
    code(r"""
z = sol.coords[0]
ana = oracle.gardner_steady_head(z, q=-q, k_s=Ks, a=a, psi_bottom=0.0)

fig, ax = plt.subplots(figsize=(5, 5.2))
ax.plot(ana, z, "k-", lw=3, alpha=0.35, label="Kisch (1959) analytical")
ax.plot(sol.head, z, "r--", lw=1.6, label="capyllary numerical")
ax.axvline(psi_K, color="C2", ls=":", label=r"$\psi_K$ asymptote")
ax.set(xlabel=r"$\psi$ [m]", ylabel="z above water table [m]",
       title="steady percolation profile")
ax.legend()
print("max |numerical - analytical| = %.2e m" % np.max(np.abs(sol.head - ana)))
"""),
)

# --------------------------------------------------------------------------- #
# 2) 2-D capillary barrier
# --------------------------------------------------------------------------- #
nb_2d = notebook(
    md(r"""
# 2-D steady flow: a capillary-barrier cover

A fine **silt** over coarse **sand** draping a **loam** body shaped as
*plateau / slope / plateau*.  Under suction the coarse sand's conductivity
collapses far faster than the silt's, so infiltrating rain is held in the silt —
the **capillary barrier**.

The geometry and the per-layer materials are declared by chaining
``LayeredSection(...).body(...).cover(...)``; heterogeneity is automatic.
"""),
    code(r"""
%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt

from capyllary.model import VanGenuchten, LayeredSection, Rain, Head, Model

silt = VanGenuchten(alpha=1.0, n=1.6, Ks=2e-6, theta_r=0.06, theta_s=0.45, name="silt")
sand = VanGenuchten(alpha=5.0, n=3.0, Ks=5e-5, theta_r=0.04, theta_s=0.38, name="sand")
loam = VanGenuchten(alpha=2.0, n=1.5, Ks=8e-6, theta_r=0.06, theta_s=0.40, name="loam")

domain = (LayeredSection(length=20, H=8, x1=5, x2=11, slope=1.0, nx=55, n_body=12)
          .body(loam)
          .cover(sand, thickness=0.5, n=2)
          .cover(silt, thickness=0.8, n=3))

model = Model(domain=domain,
              bcs=[Rain("surface", rate=1e-6), Head("base", 0.0)],
              ic=lambda x: -x[1])
sol = model.solve(steady=True, newton_maxit=100)
print("nodes:", domain.basis().N, " S_e in [%.2f, %.2f]" % (
    sol.saturation.min(), sol.saturation.max()))
"""),
    md("## The capillary break: wet silt over dry sand"),
    code(r"""
fig, ax = plt.subplots(figsize=(11, 4.5))
sol.plot("saturation", ax=ax, levels=np.linspace(0, 1, 21), cmap="Blues")
ax.set_title("effective saturation $S_e$")
soils, labels = domain.materials()
for lab, name, c in [(2, "silt", "C1"), (1, "sand", "C3")]:
    cen = domain.mesh.p[:, domain.mesh.t[:, labels == lab]].mean(axis=1)
    ax.plot(cen[0], cen[1], ".", ms=1.5, color=c, label=name)
ax.legend(loc="lower left");
"""),
    md("## Darcy flux: water shed along the cover, not into the dry sand"),
    code(r"""
cen, qf = sol.flux
cx, cy = cen
mag = np.hypot(qf[0], qf[1])
keep = (cx > 1) & (cx < 19) & (mag > 0) & (mag < np.percentile(mag, 97))
s = np.where(keep)[0][::2]
fig, ax = plt.subplots(figsize=(11, 4.5))
ax.quiver(cx[s], cy[s], qf[0, s] / mag[s], qf[1, s] / mag[s], np.log10(mag[s]),
          cmap="viridis", scale=35, width=0.0018)
ax.set(aspect="equal", title="Darcy flux direction (colour = log|q|)",
       xlabel="x [m]", ylabel="y [m]");
"""),
)

# --------------------------------------------------------------------------- #
# 3) 2-D slope stability
# --------------------------------------------------------------------------- #
nb_slope = notebook(
    md(r"""
# 2-D slope stability: critical slip surface

A **loam cut slope**.  We solve the groundwater flow declaratively for the
pore-pressure field, then search circular slip surfaces (anchored crest-to-toe)
with the method of slices for the **critical** factor of safety.
"""),
    code(r"""
%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from scipy.interpolate import LinearNDInterpolator

from capyllary.model import VanGenuchten, LayeredSection, Rain, Head, Model

L, H, X1, X2 = 20.0, 8.0, 5.0, 11.0
loam = VanGenuchten(alpha=1.2, n=1.4, Ks=1e-5, theta_r=0.06, theta_s=0.42)
domain = LayeredSection(length=L, H=H, x1=X1, x2=X2, slope=1.0, nx=60,
                        n_body=22).body(loam)

model = Model(domain=domain,
              bcs=[Head("base", 0.0), Head("bench", 0.0), Rain("surface", 1e-6)],
              ic=lambda x: -0.3 * x[1])
sol = model.solve(steady=True, newton_maxit=80)

surf = domain.surface
psi_at = LinearNDInterpolator(sol.coords.T, sol.head)
gamma_w = 9.81

fig, ax = plt.subplots(figsize=(11, 4.2))
sol.plot(gamma_w * sol.head, ax=ax, cmap="RdBu_r")
ax.set(title="pore pressure $\\gamma_w\\,\\psi$ [kPa]");
"""),
    md(r"""
## Method of slices (Fellenius)

Each trial slip is a circular arc anchored at the **toe** and entering near the
**crest**; we vary the entry point and radius (radius = depth).  With slice
weight $W_i$, base angle $\alpha_i$, length $\ell_i$ and pore pressure
$u_i=\gamma_w\psi\ge0$:

$$ \mathrm{FS}=\frac{\sum\big[c'\ell_i+(W_i\cos\alpha_i-u_i\ell_i)\tan\phi'\big]}
   {\sum W_i\sin\alpha_i}. $$
"""),
    code(r"""
gamma, cprime, phi = 19.0, 8.0, np.radians(26.0)
Tx, Ty = X2, float(surf(X2))

def _arc(xc, yc, R, xa, xb, n=120):
    a = np.linspace(xa, xb, n)
    return a, yc - np.sqrt(np.maximum(R**2 - (a - xc)**2, 0.0))

def fos_slip(xe, R, nslice=45):
    Ex, Ey = xe, float(surf(xe))
    half = 0.5 * np.hypot(Tx - Ex, Ty - Ey)
    if R <= half * 1.02:
        return np.inf, None
    mx, my = 0.5 * (Ex + Tx), 0.5 * (Ey + Ty)
    px, py = -(Ty - Ey), (Tx - Ex)
    nn = np.hypot(px, py); px, py = px / nn, py / nn
    if py < 0:
        px, py = -px, -py
    off = np.sqrt(R**2 - half**2)
    xc, yc = mx + off * px, my + off * py
    xm = np.linspace(Ex, Tx, nslice + 1); xm = 0.5 * (xm[:-1] + xm[1:])
    b = (Tx - Ex) / nslice
    yb = yc - np.sqrt(np.maximum(R**2 - (xm - xc)**2, 0.0))
    h = surf(xm) - yb
    if (h < -1e-6).any() or (yb < 0).any() or h.max() < 0.6:
        return np.inf, None
    al = np.arcsin(np.clip((xm - xc) / R, -1, 1))
    W = gamma * np.maximum(h, 0) * b
    u = np.maximum(gamma_w * np.nan_to_num(psi_at(xm, yb), nan=0.0), 0.0)
    drive = abs(np.sum(W * np.sin(al)))
    if drive <= 1.0:
        return np.inf, None
    resist = np.sum(cprime * b / np.cos(al)
                    + np.maximum(W * np.cos(al) - u * b / np.cos(al), 0.0) * np.tan(phi))
    return resist / drive, (xc, yc, R, Ex, Tx)

cands = []
for xe in np.linspace(X1 - 1, X1 + 2.5, 22):
    for R in np.linspace(4.5, 11, 40):
        fs, g = fos_slip(xe, R)
        if np.isfinite(fs):
            cands.append((fs, g))
cands.sort(key=lambda t: t[0])
fs_min, geom = cands[0]
print(f"{len(cands)} slip surfaces;  critical FS = {fs_min:.2f}")
"""),
    md("## Factor of safety over the trial surfaces, and the critical slip"),
    code(r"""
xs = np.linspace(0, L, 300)
show = cands[:40]; fsv = np.array([c[0] for c in show])
norm = mpl.colors.Normalize(fsv.min(), np.percentile(fsv, 95)); cmap = mpl.cm.RdYlGn
fig, ax = plt.subplots(figsize=(11, 4.8))
ax.fill_between(xs, 0, surf(xs), color="#e9efdc"); ax.plot(xs, surf(xs), "k-", lw=1)
for fs, g in show[::-1]:
    ax.plot(*_arc(*g), color=cmap(norm(fs)), lw=1.2, alpha=0.7)
ax.plot(*_arc(*geom), "b-", lw=3, label=f"critical  FS = {fs_min:.2f}")
ax.set(aspect="equal", xlim=(0, L), ylim=(0, 13), xlabel="x [m]", ylabel="y [m]",
       title="trial slip surfaces coloured by factor of safety")
plt.colorbar(mpl.cm.ScalarMappable(norm, cmap), ax=ax, shrink=0.8, label="FS")
ax.legend(loc="upper right");
"""),
)

# --------------------------------------------------------------------------- #
# 4) 2-D solute transport
# --------------------------------------------------------------------------- #
nb_transport = notebook(
    md(r"""
# 2-D solute transport — advection-dominated

A contaminant injected at the top is **advected** down by a strong near-saturated
throughflow and dispersed.  Physics is composed declaratively with ``+``:
``Richards() + Poromechanics() + Transport()`` (here mechanics is light;
``biot=0`` decouples it, leaving pure transport on the flow).
"""),
    code(r"""
%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt

from capyllary.model import (VanGenuchten, Rectangle, Richards, Transport,
                             Head, Fixed, Concentration, Model)

model = Model(
    domain=Rectangle(width=1, height=1, nx=24, ny=24),
    material=VanGenuchten(alpha=2.0, n=1.6, Ks=1e-4, theta_r=0.05, theta_s=0.40),
    physics=Richards() + Transport(alpha_L=0.03, alpha_T=0.003),
    bcs=[Head("top", -0.02), Head("bottom", -0.6), Fixed("bottom"),
         Concentration("top", 1.0)],
    ic=-0.6,
)
sol = model.solve(dt=200, steps=30, return_history=True)
y = sol.coords[1]
ch = sol.concentration_history
yc = [float((y * c).sum() / c.sum()) for c in ch]
print("plume centroid y:  %.2f -> %.2f  (advected downward)" % (yc[1], yc[-1]))
"""),
    code(r"""
x, ytri = sol.coords; tri = sol.mesh.t.T
fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
for ax, k in zip(axes, (4, 12, 20, 30)):
    tpc = ax.tricontourf(x, ytri, tri, np.clip(ch[k], 0, 1),
                         levels=np.linspace(0, 1, 21), cmap="magma")
    ax.set(aspect="equal", title=f"t = {k*200/60:.0f} min", xlabel="x")
    plt.colorbar(tpc, ax=ax, shrink=0.8)
fig.tight_layout()
"""),
    code(r"""
plt.figure(figsize=(5, 3.4))
plt.plot(np.arange(len(yc)) * 200 / 60, yc, "-o", ms=3)
plt.xlabel("time [min]"); plt.ylabel("plume centroid height y [m]")
plt.title("downward advection of the plume"); plt.tight_layout();
"""),
)

# --------------------------------------------------------------------------- #
# 5) Inverse problem (calibration)
# --------------------------------------------------------------------------- #
nb_inverse = notebook(
    md(r"""
# Inverse problem: calibrating a soil from observations

The distinctive feature of the API: the model is an **estimator**, and
``Inversion`` calibrates its material to head observations through the **PDE
adjoint** — one transposed-tangent solve per iteration, no finite differences,
stepping in *unconstrained* space so positivity holds by construction.

Here we generate synthetic observations from a "true" soil, then recover its van
Genuchten parameters from a deliberately wrong starting guess.
"""),
    code(r"""
%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt

from capyllary.model import VanGenuchten, Column, Head, Rain, Model, Inversion

domain = Column(height=1.0, nz=80)
bcs = [Head("bottom", 0.0), Rain("top", rate=1e-6)]
ic = lambda x: -0.3 * x[0]

# --- synthetic "truth" + noisy observations at a few depths ---
truth = VanGenuchten(alpha=2.5, n=1.8, Ks=1e-5, theta_r=0.05, theta_s=0.40)
psi_true = Model(domain=domain, material=truth, bcs=bcs, ic=ic).solve(steady=True).head
obs = np.arange(5, domain.basis().N, 8)
data = psi_true[obs]
print("observing head at", len(obs), "depths")
"""),
    md("## Calibrate alpha and n from a wrong start"),
    code(r"""
guess = truth.set_params(alpha=1.2, n=1.4)
model = Model(domain=domain, material=guess, bcs=bcs, ic=ic)

inv = Inversion(model, unknowns=["alpha", "n"], observe=obs, data=data,
                max_iter=50).fit()
print("alpha:  true 2.5,  start 1.2  ->  %.3f" % inv.params_["alpha"])
print("n    :  true 1.8,  start 1.4  ->  %.3f" % inv.params_["n"])
"""),
    code(r"""
z = domain.basis().mesh.p[0]
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].semilogy(inv.loss_, "-o", ms=3)
ax[0].set(xlabel="adjoint iteration", ylabel="misfit", title="convergence")
ax[1].plot(psi_true, z, "k-", lw=3, alpha=0.35, label="truth")
ax[1].plot(inv.predict(), z, "r--", lw=1.5, label="calibrated")
ax[1].plot(data, z[obs], "ko", ms=4, label="observations")
ax[1].set(xlabel=r"$\psi$ [m]", ylabel="z [m]", title="fit"); ax[1].legend()
fig.tight_layout()
"""),
    md(r"""
Because the adjoint gradient is taken in unconstrained (`log`) space, the
optimiser never hits a wall and positivity is automatic — the same parametrising
machinery (`capyllary.core.params`) the whole inverse design rests on.
"""),
)


def main():
    out = {
        "01_flow_1d.ipynb": nb_1d,
        "02_flow_2d.ipynb": nb_2d,
        "03_slope_stability_2d.ipynb": nb_slope,
        "04_solute_transport_2d.ipynb": nb_transport,
        "05_inverse_problem.ipynb": nb_inverse,
    }
    for name, nb in out.items():
        with open(HERE / name, "w", encoding="utf-8") as fh:
            nbf.write(nb, fh)
        print("wrote", name)


if __name__ == "__main__":
    main()
