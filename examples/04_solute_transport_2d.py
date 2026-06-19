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
    # 2-D solute transport — advection-dominated

    A contaminant injected at the top is **advected** down by a strong near-saturated
    throughflow and dispersed.  Physics is composed declaratively with ``+``:
    ``Richards() + Poromechanics() + Transport()`` (here mechanics is light;
    ``biot=0`` decouples it, leaving pure transport on the flow).
    """)
    return


@app.cell
def _():
    # '%matplotlib inline' command supported automatically in marimo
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
    return ch, np, plt, sol, yc


@app.cell
def _(ch, np, plt, sol):
    x, ytri = sol.coords; tri = sol.mesh.t.T
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
    for ax, k in zip(axes, (4, 12, 20, 30)):
        tpc = ax.tricontourf(x, ytri, tri, np.clip(ch[k], 0, 1),
                             levels=np.linspace(0, 1, 21), cmap="magma")
        ax.set(aspect="equal", title=f"t = {k*200/60:.0f} min", xlabel="x")
        plt.colorbar(tpc, ax=ax, shrink=0.8)
    fig.tight_layout()
    return


@app.cell
def _(np, plt, yc):
    plt.figure(figsize=(5, 3.4))
    plt.plot(np.arange(len(yc)) * 200 / 60, yc, "-o", ms=3)
    plt.xlabel("time [min]"); plt.ylabel("plume centroid height y [m]")
    plt.title("downward advection of the plume"); plt.tight_layout();
    return


if __name__ == "__main__":
    app.run()
