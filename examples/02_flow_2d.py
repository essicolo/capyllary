import marimo

__generated_with = "0.23.10"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 2-D steady flow: a capillary-barrier cover

    A fine **silt** over coarse **sand** draping a **loam** body shaped as
    *plateau / slope / plateau*.  Under suction the coarse sand's conductivity
    collapses far faster than the silt's, so infiltrating rain is held in the silt —
    the **capillary barrier**.

    The geometry and the per-layer materials are declared by chaining
    ``LayeredSection(...).body(...).cover(...)``; heterogeneity is automatic.
    """)
    return


@app.cell
def _():
    # '%matplotlib inline' command supported automatically in marimo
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
    return domain, np, plt, sol


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The capillary break: wet silt over dry sand
    """)
    return


@app.cell
def _(domain, np, plt, sol):
    _fig, _ax = plt.subplots(figsize=(11, 4.5))
    sol.plot('saturation', ax=_ax, levels=np.linspace(0, 1, 21), cmap='Blues')
    _ax.set_title('effective saturation $S_e$')
    soils, labels = domain.materials()
    for lab, name, c in [(2, 'silt', 'C1'), (1, 'sand', 'C3')]:
        _cen = domain.mesh.p[:, domain.mesh.t[:, labels == lab]].mean(axis=1)
        _ax.plot(_cen[0], _cen[1], '.', ms=1.5, color=c, label=name)
    _ax.legend(loc='lower left')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Darcy flux: water shed along the cover, not into the dry sand
    """)
    return


@app.cell
def _(np, plt, sol):
    _cen, qf = sol.flux
    cx, cy = _cen
    mag = np.hypot(qf[0], qf[1])
    keep = (cx > 1) & (cx < 19) & (mag > 0) & (mag < np.percentile(mag, 97))
    s = np.where(keep)[0][::2]
    _fig, _ax = plt.subplots(figsize=(11, 4.5))
    _ax.quiver(cx[s], cy[s], qf[0, s] / mag[s], qf[1, s] / mag[s], np.log10(mag[s]), cmap='viridis', scale=35, width=0.0018)
    _ax.set(aspect='equal', title='Darcy flux direction (colour = log|q|)', xlabel='x [m]', ylabel='y [m]')
    return


if __name__ == "__main__":
    app.run()
