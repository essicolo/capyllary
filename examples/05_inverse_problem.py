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
    # Inverse problem: calibrating a soil from observations

    The distinctive feature of the API: the model is an **estimator**, and
    ``Inversion`` calibrates its material to head observations through the **PDE
    adjoint** — one transposed-tangent solve per iteration, no finite differences,
    stepping in *unconstrained* space so positivity holds by construction.

    Here we generate synthetic observations from a "true" soil, then recover its van
    Genuchten parameters from a deliberately wrong starting guess.
    """)
    return


@app.cell
def _():
    # '%matplotlib inline' command supported automatically in marimo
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
    return Inversion, Model, bcs, data, domain, ic, obs, plt, psi_true, truth


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Calibrate alpha and n from a wrong start
    """)
    return


@app.cell
def _(Inversion, Model, bcs, data, domain, ic, obs, truth):
    guess = truth.set_params(alpha=1.2, n=1.4)
    model = Model(domain=domain, material=guess, bcs=bcs, ic=ic)

    inv = Inversion(model, unknowns=["alpha", "n"], observe=obs, data=data,
                    max_iter=50).fit()
    print("alpha:  true 2.5,  start 1.2  ->  %.3f" % inv.params_["alpha"])
    print("n    :  true 1.8,  start 1.4  ->  %.3f" % inv.params_["n"])
    return (inv,)


@app.cell
def _(data, domain, inv, obs, plt, psi_true):
    z = domain.basis().mesh.p[0]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].semilogy(inv.loss_, "-o", ms=3)
    ax[0].set(xlabel="adjoint iteration", ylabel="misfit", title="convergence")
    ax[1].plot(psi_true, z, "k-", lw=3, alpha=0.35, label="truth")
    ax[1].plot(inv.predict(), z, "r--", lw=1.5, label="calibrated")
    ax[1].plot(data, z[obs], "ko", ms=4, label="observations")
    ax[1].set(xlabel=r"$\psi$ [m]", ylabel="z [m]", title="fit"); ax[1].legend()
    fig.tight_layout()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Because the adjoint gradient is taken in unconstrained (`log`) space, the
    optimiser never hits a wall and positivity is automatic — the same parametrising
    machinery (`capyllary.core.params`) the whole inverse design rests on.
    """)
    return


if __name__ == "__main__":
    app.run()
