"""
plot_surface_gna_gh.py
----------------------
Render the V(gna, gh) equilibrium surface produced by
surface_gna_gh.py.  Plain Python -- no AUTO needed.

    $ python3 plot_surface_gna_gh.py

Produces three views, because a raw 3D surface is often the least
readable of the three:

  1. 3D surface, coloured by V, with the Hopf curve drawn ON it and
     the unstable region shown as a separate translucent sheet
  2. the same data as a 2D heatmap with the Hopf curve overlaid
  3. the stack of raw slices, which is the honest view -- it shows
     exactly where data exists and where the surface is interpolated

View 3 is worth checking first.  Interpolation will happily invent a
smooth surface across a region where no equilibrium was computed, and
the slice plot is what reveals that.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D          # noqa: F401
from matplotlib import cm

CSV = os.path.join('csv', 'surface_gna_gh.csv')

if not os.path.exists(CSV):
    raise SystemExit('missing %s -- run surface_gna_gh.py inside AUTO first'
                     % CSV)

df = pd.read_csv(CSV)
print('loaded %d rows, %d gh slices' % (len(df), df.gh.nunique()))

hb = df[df.type == 'HB'].sort_values('gh')
print('Hopf points: %d' % len(hb))


# ------------------------------------------------------------------
# 1. interpolated 3D surface
# ------------------------------------------------------------------
from scipy.interpolate import griddata

gna_lin = np.linspace(df.gna.min(), df.gna.max(), 160)
gh_lin = np.linspace(df.gh.min(), df.gh.max(), 120)
GNA, GH = np.meshgrid(gna_lin, gh_lin)

V = griddata((df.gna, df.gh), df.v, (GNA, GH), method='linear')

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

surf = ax.plot_surface(GNA, GH, V, cmap=cm.viridis, alpha=0.85,
                       linewidth=0, antialiased=True, rstride=2,
                       cstride=2)

if len(hb):
    ax.plot(hb.gna, hb.gh, hb.v, color='red', lw=3,
            label='Hopf (stability boundary)')
    ax.scatter(hb.gna, hb.gh, hb.v, color='red', s=18)

ax.set_xlabel(r'$g_{Na}$ (nS)', labelpad=10)
ax.set_ylabel(r'$g_{h}$ (nS)', labelpad=10)
ax.set_zlabel('V (mV)', labelpad=10)
ax.set_title('Equilibrium surface $V(g_{Na}, g_{h})$')
ax.view_init(elev=22, azim=-125)
if len(hb):
    ax.legend(loc='upper left', fontsize=8)
fig.colorbar(surf, ax=ax, shrink=0.55, label='V (mV)', pad=0.1)
fig.tight_layout()
fig.savefig('fig_surface_gna_gh_3d.png', dpi=160)
print('wrote fig_surface_gna_gh_3d.png')


# ------------------------------------------------------------------
# 2. heatmap projection -- usually the most readable
# ------------------------------------------------------------------
fig2, ax2 = plt.subplots(figsize=(7.5, 5.5))
pc = ax2.pcolormesh(GNA, GH, V, cmap=cm.viridis, shading='auto')
cs = ax2.contour(GNA, GH, V, levels=12, colors='k',
                 linewidths=0.4, alpha=0.5)
ax2.clabel(cs, inline=True, fontsize=6, fmt='%.0f')

if len(hb):
    ax2.plot(hb.gna, hb.gh, 'r-', lw=2.5, label='Hopf')
    ax2.plot(hb.gna, hb.gh, 'r.', ms=6)
    ax2.legend(fontsize=8, loc='best')

ax2.set_xlabel(r'$g_{Na}$ (nS)')
ax2.set_ylabel(r'$g_{h}$ (nS)')
ax2.set_title(r'$V$ at rest over $(g_{Na}, g_{h})$; red = Hopf boundary')
fig2.colorbar(pc, ax=ax2, label='V (mV)')
fig2.tight_layout()
fig2.savefig('fig_surface_gna_gh_heatmap.png', dpi=160)
print('wrote fig_surface_gna_gh_heatmap.png')


# ------------------------------------------------------------------
# 3. raw slices -- shows where data actually exists
# ------------------------------------------------------------------
fig3 = plt.figure(figsize=(10, 7))
ax3 = fig3.add_subplot(111, projection='3d')

ghs = sorted(df.gh.unique())
cmap = cm.plasma
for i, g in enumerate(ghs):
    sl = df[df.gh == g].sort_values('gna')
    col = cmap(i / max(len(ghs) - 1, 1))

    st = sl[sl.stable == 1]
    un = sl[sl.stable == 0]
    if len(st):
        ax3.plot(st.gna, [g] * len(st), st.v, '-', color=col, lw=1.6)
    if len(un):
        ax3.plot(un.gna, [g] * len(un), un.v, '--', color=col, lw=0.9)

if len(hb):
    ax3.plot(hb.gna, hb.gh, hb.v, color='red', lw=3, label='Hopf')
    ax3.scatter(hb.gna, hb.gh, hb.v, color='red', s=20)
    ax3.legend(loc='upper left', fontsize=8)

ax3.set_xlabel(r'$g_{Na}$ (nS)', labelpad=10)
ax3.set_ylabel(r'$g_{h}$ (nS)', labelpad=10)
ax3.set_zlabel('V (mV)', labelpad=10)
ax3.set_title('Raw slices (solid = stable, dashed = unstable)')
ax3.view_init(elev=22, azim=-125)
fig3.tight_layout()
fig3.savefig('fig_surface_gna_gh_slices.png', dpi=160)
print('wrote fig_surface_gna_gh_slices.png')

print("""
Check fig_surface_gna_gh_slices.png FIRST.  The interpolated surface in
figure 1 will look smooth and complete even across regions where no
equilibrium was computed -- the slice view is what shows you the real
coverage.  If slices stop short at some gh, widen GNA_RANGE in
surface_gna_gh.py or add gh values there.
""")

plt.show()
