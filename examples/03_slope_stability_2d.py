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
    # 2-D slope stability: critical slip surface

    A **loam cut slope**.  We solve the groundwater flow declaratively for the
    pore-pressure field, then search circular slip surfaces (anchored crest-to-toe)
    with the method of slices for the **critical** factor of safety.
    """)
    return


@app.cell
def _():
    # '%matplotlib inline' command supported automatically in marimo
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    from scipy.interpolate import LinearNDInterpolator
    from capyllary.model import VanGenuchten, LayeredSection, Rain, Head, Model
    L, H, X1, X2 = (20.0, 8.0, 5.0, 11.0)
    loam = VanGenuchten(alpha=1.2, n=1.4, Ks=1e-05, theta_r=0.06, theta_s=0.42)
    domain = LayeredSection(length=L, H=H, x1=X1, x2=X2, slope=1.0, nx=60, n_body=22).body(loam)
    model = Model(domain=domain, bcs=[Head('base', 0.0), Head('bench', 0.0), Rain('surface', 1e-06)], ic=lambda x: -0.3 * x[1])
    sol = model.solve(steady=True, newton_maxit=80)
    surf = domain.surface
    psi_at = LinearNDInterpolator(sol.coords.T, sol.head)
    gamma_w = 9.81
    _fig, _ax = plt.subplots(figsize=(11, 4.2))
    sol.plot(gamma_w * sol.head, ax=_ax, cmap='RdBu_r')
    _ax.set(title='pore pressure $\\gamma_w\\,\\psi$ [kPa]')
    return L, X1, X2, gamma_w, mpl, np, plt, psi_at, surf


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Method of slices (Fellenius)

    Each trial slip is a circular arc anchored at the **toe** and entering near the
    **crest**; we vary the entry point and radius (radius = depth).  With slice
    weight $W_i$, base angle $\alpha_i$, length $\ell_i$ and pore pressure
    $u_i=\gamma_w\psi\ge0$:

    $$ \mathrm{FS}=\frac{\sum\big[c'\ell_i+(W_i\cos\alpha_i-u_i\ell_i)\tan\phi'\big]}
       {\sum W_i\sin\alpha_i}. $$
    """)
    return


@app.cell
def _(X1, X2, gamma_w, np, psi_at, surf):
    gamma, cprime, phi = (19.0, 8.0, np.radians(26.0))
    Tx, Ty = (X2, float(surf(X2)))

    def arc(xc, yc, R, xa, xb, n=120):
        a = np.linspace(xa, xb, n)
        return (a, yc - np.sqrt(np.maximum(R ** 2 - (a - xc) ** 2, 0.0)))

    def fos_slip(xe, R, nslice=45):
        Ex, Ey = (xe, float(surf(xe)))
        half = 0.5 * np.hypot(Tx - Ex, Ty - Ey)
        if R <= half * 1.02:
            return (np.inf, None)
        mx, my = (0.5 * (Ex + Tx), 0.5 * (Ey + Ty))
        px, py = (-(Ty - Ey), Tx - Ex)
        nn = np.hypot(px, py)
        px, py = (px / nn, py / nn)
        if py < 0:
            px, py = (-px, -py)
        off = np.sqrt(R ** 2 - half ** 2)
        xc, yc = (mx + off * px, my + off * py)
        xm = np.linspace(Ex, Tx, nslice + 1)
        xm = 0.5 * (xm[:-1] + xm[1:])
        b = (Tx - Ex) / nslice
        yb = yc - np.sqrt(np.maximum(R ** 2 - (xm - xc) ** 2, 0.0))
        h = surf(xm) - yb
        if (h < -1e-06).any() or (yb < 0).any() or h.max() < 0.6:
            return (np.inf, None)
        al = np.arcsin(np.clip((xm - xc) / R, -1, 1))
        W = gamma * np.maximum(h, 0) * b
        u = np.maximum(gamma_w * np.nan_to_num(psi_at(xm, yb), nan=0.0), 0.0)
        drive = abs(np.sum(W * np.sin(al)))
        if drive <= 1.0:
            return (np.inf, None)
        resist = np.sum(cprime * b / np.cos(al) + np.maximum(W * np.cos(al) - u * b / np.cos(al), 0.0) * np.tan(phi))
        return (resist / drive, (xc, yc, R, Ex, Tx))
    cands = []
    for xe in np.linspace(X1 - 1, X1 + 2.5, 22):
        for R in np.linspace(4.5, 11, 40):
            _fs, _g = fos_slip(xe, R)
            if np.isfinite(_fs):
                cands.append((_fs, _g))
    cands.sort(key=lambda t: t[0])
    fs_min, geom = cands[0]
    print(f'{len(cands)} slip surfaces;  critical FS = {fs_min:.2f}')
    return arc, cands, fs_min, geom


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Factor of safety over the trial surfaces, and the critical slip
    """)
    return


@app.cell
def _(L, arc, cands, fs_min, geom, mpl, np, plt, surf):
    xs = np.linspace(0, L, 300)
    show = cands[:40]
    fsv = np.array([c[0] for c in show])
    norm = mpl.colors.Normalize(fsv.min(), np.percentile(fsv, 95))
    cmap = mpl.cm.RdYlGn
    _fig, _ax = plt.subplots(figsize=(11, 4.8))
    _ax.fill_between(xs, 0, surf(xs), color='#e9efdc')
    _ax.plot(xs, surf(xs), 'k-', lw=1)
    for _fs, _g in show[::-1]:
        _ax.plot(*arc(*_g), color=cmap(norm(_fs)), lw=1.2, alpha=0.7)
    _ax.plot(*arc(*geom), 'b-', lw=3, label=f'critical  FS = {fs_min:.2f}')
    _ax.set(aspect='equal', xlim=(0, L), ylim=(0, 13), xlabel='x [m]', ylabel='y [m]', title='trial slip surfaces coloured by factor of safety')
    plt.colorbar(mpl.cm.ScalarMappable(norm, cmap), ax=_ax, shrink=0.8, label='FS')
    _ax.legend(loc='upper right')
    return


if __name__ == "__main__":
    app.run()
