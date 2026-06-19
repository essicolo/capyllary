import marimo

__generated_with = "0.23.10"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
        # 2-D slope stability: critical slip surface

        A **loam cut slope**. We solve the unsaturated groundwater flow for the
        pore-pressure field, then find the **critical** (minimum factor-of-safety)
        slip surface — free to be **non-circular** — by two independent methods
        from `capyllary.stability`:

        * **Janbu's simplified** method of slices (limit equilibrium), and
        * the **finite-element stress-based** method (the FS read directly off an
          elastic self-weight stress field).

        Their agreement on the critical FS is the cross-check. The critical
        surface is found by `scipy.optimize.differential_evolution` over the
        surface geometry — no hand-picked arcs.
        """
    )
    return


@app.cell
def _():
    import numpy as np
    import matplotlib.pyplot as plt

    from capyllary.model import VanGenuchten, LayeredSection, Rain, Head, Model

    L, H, X1, X2 = (20.0, 8.0, 5.0, 11.0)
    loam = VanGenuchten(alpha=1.2, n=1.4, Ks=1e-05, theta_r=0.06, theta_s=0.42)
    domain = LayeredSection(length=L, H=H, x1=X1, x2=X2, slope=1.0,
                            nx=60, n_body=22).body(loam)
    sol = Model(domain=domain,
                bcs=[Head("base", 0.0), Head("bench", 0.0), Rain("surface", 1e-06)],
                ic=lambda x: -0.3 * x[1]).solve(steady=True, newton_maxit=80)
    return Model, domain, np, plt, sol


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
        ## Critical surface by two methods

        `critical_surface(domain, strength, pore_pressure=u, method=...)` searches
        over slip surfaces parametrised by entry/exit and interior depths, so the
        optimum can be **wavy**, not just a circle. Pore pressure comes straight
        from the flow solution (`u = γ_w · ψ`, suction ignored — conservative).
        """
    )
    return


@app.cell
def _(domain, sol):
    from capyllary.stability import (
        MohrCoulomb, critical_surface, pore_pressure_from_solution,
    )

    strength = MohrCoulomb(c=8e3, phi=26.0, gamma=19e3)   # Pa, deg, N/m^3
    u = pore_pressure_from_solution(sol)

    common = dict(pore_pressure=u, x_bounds=(4.0, 12.0), n_nodes=5, seed=0)
    lem = critical_surface(domain, strength, method="janbu", **common)
    fem = critical_surface(domain, strength, method="fem", **common)
    print(f"Janbu (LEM)     critical FS = {lem.fs:.2f}")
    print(f"FE stress-based critical FS = {fem.fs:.2f}")
    return fem, lem


@app.cell
def _(fem, lem, np, plt, sol):
    fig, ax = plt.subplots(figsize=(11, 4.6))
    # pore pressure field [kPa] as the backdrop
    sol.plot(9.81 * sol.head, ax=ax, cmap="RdBu_r")
    for res, color, label in [(lem, "navy", "Janbu (LEM)"),
                              (fem, "magenta", "FE stress")]:
        s = res.surface
        ax.plot(s.x, s.y, color=color, lw=3,
                label=f"{label}   FS = {res.fs:.2f}")
    ax.set(aspect="equal", xlabel="x [m]", ylabel="y [m]",
           title="critical slip surfaces — limit equilibrium vs FE stress")
    ax.legend(loc="upper right")
    ax
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
        The two methods bracket the same factor of safety from independent
        principles — limit equilibrium (slice force balance) and the FE stress
        field — without assuming a circular surface. The third FE route, the
        **strength-reduction method**, needs a Mohr-Coulomb *elastoplastic*
        solver (reduce `c'`/`tanφ'` to non-convergence); that is noted as future
        work in `docs/mesh-bc-workflow.md`'s sibling, since capyllary's mechanics
        is currently linear-elastic.
        """
    )
    return


if __name__ == "__main__":
    app.run()
