import marimo

__generated_with = "0.23.10"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
        # 2-D solute transport — a plume from a localised source

        A contaminant enters through a **small patch** of the surface and is
        carried down by a uniform throughflow while **hydrodynamic dispersion**
        spreads it — longitudinally (along the flow) and transversely (across
        it).  The result is the classic 2-D advection–dispersion **plume**: a
        downward cone, narrow at the source and widening with depth.  (The old
        version injected across the *whole* top, so the plume was a flat band
        with no lateral structure — effectively 1-D.)

        The source is placed with the **region algebra** —
        `Concentration(X.between(...) & Y(top), 1.0)` — so no special named
        boundary is needed.  Physics composes with `+`: `Richards() +
        Transport(...)`, the solute riding on the converged flow.
        """
    )
    return


@app.cell
def _():
    import numpy as np
    import matplotlib.pyplot as plt

    from capyllary.model import (
        Concentration, Fixed, Head, Model, Rectangle, Richards, Transport,
        VanGenuchten, X, Y,
    )

    W, Hgt = 2.0, 1.0
    source = X.between(0.85, 1.15) & Y(Hgt)        # a 0.3 m inlet at top-centre
    model = Model(
        domain=Rectangle(width=W, height=Hgt, nx=64, ny=32),
        material=VanGenuchten(alpha=2.0, n=1.6, Ks=1e-4, theta_r=0.05, theta_s=0.40),
        physics=Richards() + Transport(alpha_L=0.02, alpha_T=0.015),
        bcs=[Head("top", -0.05), Head("bottom", -0.6), Fixed("bottom"),
             Concentration(source, 1.0)],
        ic=-0.6,
    )
    sol = model.solve(dt=200, steps=40, return_history=True)

    _x, _y = sol.coords
    ch = sol.concentration_history
    # plume centroid: moves down (advection) and its x stays centred (symmetric)
    _cN = np.clip(ch[-1], 0, 1)
    _yc = float((_y * _cN).sum() / _cN.sum())
    _half = _cN.max() / 2.0
    _width = float(np.ptp(_x[_cN > _half])) if np.any(_cN > _half) else 0.0
    print("plume centroid y = %.2f m;  plume width at final step ~ %.2f m"
          % (_yc, _width))
    return Hgt, W, ch, np, plt, sol


@app.cell
def _(W, ch, np, plt, sol):
    _x, _y = sol.coords
    _tri = sol.mesh.t.T
    _fig, _axes = plt.subplots(2, 2, figsize=(11, 5.2))
    for _ax, _k in zip(_axes.ravel(), (8, 18, 28, 40)):
        _tpc = _ax.tricontourf(_x, _y, _tri, np.clip(ch[_k], 0, 1),
                               levels=np.linspace(0, 1, 21), cmap="magma",
                               extend="both")
        _ax.set(aspect="equal", title=f"t = {_k * 200 / 60:.0f} min",
                xlim=(0, W), xlabel="x [m]", ylabel="y [m]")
        plt.colorbar(_tpc, ax=_ax, shrink=0.8)
    _fig.suptitle("2-D plume: advected down, spreading by dispersion")
    _fig.tight_layout()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
        ## Transverse spreading: the plume widens with depth

        A genuinely 2-D plume has lateral structure — sampling concentration
        across `x` at several depths shows the transverse Gaussian broadening as
        the plume travels (the hallmark of transverse dispersion).
        """
    )
    return


@app.cell
def _(Hgt, ch, np, plt, sol):
    _x, _y = sol.coords
    _c = np.clip(ch[-1], 0, 1)
    plt.figure(figsize=(6, 3.6))
    for _depth in (0.2, 0.45, 0.7):
        _yy = Hgt - _depth
        _band = np.abs(_y - _yy) < 0.04
        _order = np.argsort(_x[_band])
        plt.plot(_x[_band][_order], _c[_band][_order], "-", label=f"y = {_yy:.2f} m")
    plt.xlabel("x [m]")
    plt.ylabel("concentration")
    plt.title("transverse plume profiles (broaden with depth)")
    plt.legend()
    plt.tight_layout()
    plt.show()
    return


if __name__ == "__main__":
    app.run()
