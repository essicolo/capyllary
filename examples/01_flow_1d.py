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
    # 1-D steady percolation — Kisch (1959) theory

    Steady **downward recharge** ``q`` percolating to a **water table at the base**.
    With the **Gardner** conductivity ``K(psi)=Ks·exp(a·psi)`` the profile relaxes,
    away from the table, to the **characteristic suction** ``psi_K`` where the
    conductivity exactly carries the recharge by gravity (unit gradient):

    $$ K(\psi_K)=q \;\Longrightarrow\; \psi_K=\tfrac1a\ln\tfrac{q}{K_s}. $$

    We build the problem declaratively and check the numerical solution against this
    closed form (the oracle).
    """)
    return


@app.cell
def _():
    # '%matplotlib inline' command supported automatically in marimo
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
    return Ks, a, np, oracle, plt, psi_K, q, sol


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Conductivity law and the characteristic suction
    """)
    return


@app.cell
def _(Ks, a, np, plt, psi_K, q):
    pp = np.linspace(-3, 0, 200)
    _fig, _ax = plt.subplots(figsize=(5, 4))
    _ax.semilogy(pp, Ks * np.exp(a * pp), 'r-', lw=2, label='$K=K_s e^{a\\psi}$')
    _ax.axhline(q, color='C2', ls='--', label='recharge q')
    _ax.axvline(psi_K, color='C2', ls=':')
    _ax.plot([psi_K], [q], 'ko')
    _ax.set(xlabel='$\\psi$ [m]', ylabel='K [m/s]', title='Gardner conductivity')
    _ax.legend()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Numerical solution vs Kisch's closed form
    """)
    return


@app.cell
def _(Ks, a, np, oracle, plt, psi_K, q, sol):
    z = sol.coords[0]
    ana = oracle.gardner_steady_head(z, q=-q, k_s=Ks, a=a, psi_bottom=0.0)
    _fig, _ax = plt.subplots(figsize=(5, 5.2))
    _ax.plot(ana, z, 'k-', lw=3, alpha=0.35, label='Kisch (1959) analytical')
    _ax.plot(sol.head, z, 'r--', lw=1.6, label='capyllary numerical')
    _ax.axvline(psi_K, color='C2', ls=':', label='$\\psi_K$ asymptote')
    _ax.set(xlabel='$\\psi$ [m]', ylabel='z above water table [m]', title='steady percolation profile')
    _ax.legend()
    print('max |numerical - analytical| = %.2e m' % np.max(np.abs(sol.head - ana)))
    return


if __name__ == "__main__":
    app.run()
