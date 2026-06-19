import numpy as np
from capyllary.model import (
    Concentration, Fixed, Head, Model, Richards, Transport,
    VanGenuchten, X, CrossSection, profile,
)

L = 24.0
ground = profile([
    (0,  5.4),
    (3,  4.6),
    (6,  4.4),    # upper basin floor
    (9,  4.9),    # sill
    (12, 4.5),
    (16, 2.7),    # slope down
    (19, 2.0),    # lower basin floor
    (22, 2.0),
    (24, 2.6),
])
rock = profile([(0, 0.0), (24, 0.5)])

sand = VanGenuchten(alpha=3.0, n=2.2, Ks=3e-5, theta_r=0.05, theta_s=0.38, name="aquifer sand")
silt = VanGenuchten(alpha=1.2, n=1.5, Ks=4e-6, theta_r=0.07, theta_s=0.43, name="silt cover")

section = (CrossSection(length=L, surface=ground, bedrock=rock)
           .layer(sand, up_to=2.5)
           .layer(silt, up_to=ground)
           .mesh(h=0.5, refine=1))

surf = section.where("surface")
pond = X.between(4.0, 8.0) & surf
outlet = X.between(18.0, 23.0) & surf

model = Model(
    domain=section,
    physics=Richards() + Transport(alpha_L=0.05, alpha_T=0.02),
    bcs=[Head(pond, 0.0), Head(outlet, 0.0), Fixed("bedrock"),
         Concentration(pond, 1.0)],
    ic=-1.0,
)
sol = model.solve(dt=5e4, steps=40, return_history=True)
x, y = sol.coords
ch = sol.concentration_history
c = np.clip(ch[-1], 0, 1)
print("head finite:", np.all(np.isfinite(sol.head)), "max|h|", np.abs(sol.head).max())
print("conc range:", c.min(), c.max())
# centroid of plume
m = c.sum()
print("plume centroid x=%.2f y=%.2f" % ((x*c).sum()/m, (y*c).sum()/m))
# how much reached the lower basin (x>16)?
print("mass fraction x>16:", c[x>16].sum()/m)
