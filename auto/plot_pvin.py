"""
plot_pvin.py
------------
Plot the exported CSVs with matplotlib.  Runs in ordinary Python --
no AUTO needed.

    $ python3 plot_pvin.py

Expects ./csv/*.csv, produced by running export_pvin.py inside AUTO.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

CSV = 'csv'

# marker style per bifurcation type
MARK = {'HB': ('o', 'tab:red',    'Hopf'),
        'LP': ('s', 'tab:cyan',   'fold'),
        'PD': ('^', 'tab:olive',  'period doubling'),
        'BP': ('D', 'tab:purple', 'branch point'),
        'TR': ('v', 'tab:orange', 'torus'),
        'ZH': ('*', 'k',          'zero-Hopf'),
        'GH': ('P', 'tab:brown',  'gen. Hopf'),
        'BT': ('X', 'k',          'Bogdanov-Takens'),
        'CP': ('h', 'k',          'cusp')}


def _read(name):
    path = os.path.join(CSV, name + '.csv')
    if not os.path.exists(path):
        print('missing: %s' % path)
        return None
    return pd.read_csv(path)


def one_par(tag, parcol, xlabel, extra_tags=(), title=None, out=None):
    """V vs one parameter, equilibria + limit-cycle envelope."""
    df = _read(tag)
    if df is None:
        return
    frames = [df]
    for t in extra_tags:
        d = _read(t)
        if d is not None:
            frames.append(d)
    df = pd.concat(frames, ignore_index=True)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))

    eq = df[df.solution == 'equilibrium'].copy()
    # AUTO encodes stability in the sign of PT: negative = stable
    stable = eq[eq.point < 0].sort_values(parcol)
    unstab = eq[eq.point >= 0].sort_values(parcol)
    ax.plot(stable[parcol], stable.v_max, '-',  color='k', lw=1.6,
            label='equilibrium (stable)')
    ax.plot(unstab[parcol], unstab.v_max, '--', color='k', lw=1.0,
            label='equilibrium (unstable)')

    # ---- limit cycles, split by stability ---------------------
    # AUTO encodes stability in the SIGN of the point index for
    # periodic branches exactly as it does for equilibria:
    #   PT < 0  -> stable   (all Floquet multipliers inside the
    #                        unit circle apart from the trivial one)
    #   PT >= 0 -> unstable
    po = df[df.solution == 'periodic'].sort_values(parcol)
    po_s = po[po.point < 0]
    po_u = po[po.point >= 0]

    if len(po_s):
        ax.plot(po_s[parcol], po_s.v_max, '.', color='tab:blue', ms=2.5,
                label='limit cycle (stable)')
        ax.plot(po_s[parcol], po_s.v_min, '.', color='tab:blue', ms=2.5)
    if len(po_u):
        ax.plot(po_u[parcol], po_u.v_max, '.', color='tab:green', ms=2.5,
                label='limit cycle (unstable)')
        ax.plot(po_u[parcol], po_u.v_min, '.', color='tab:green', ms=2.5)

    if len(po):
        print('  %s: %d cycle points (%d stable, %d unstable)'
              % (tag, len(po), len(po_s), len(po_u)))
        if len(po_s) == 0 or len(po_u) == 0:
            print('    NOTE: all cycle points share one stability class.'
                  '  If that looks wrong, check that the periodic runs'
                  ' used ISP=2 -- Floquet multipliers are not computed'
                  ' with ISP=1, so everything comes back one colour.')

    seen = set()
    for t, (m, c, lab) in MARK.items():
        s = df[df.type == t]
        if not len(s):
            continue
        ax.plot(s[parcol], s.v_max, m, mfc='none', mec=c, ms=8, ls='none',
                label=lab if lab not in seen else None)
        seen.add(lab)

    ax.set_xlabel(xlabel)
    ax.set_ylabel('V (mV)')
    ax.set_title(title or tag)
    ax.legend(fontsize=7, loc='best')
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=160)
        print('wrote %s' % out)


def two_par(tags, xcol, ycol, xlabel, ylabel, title, out=None):
    """Curves in a two-parameter plane."""
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    any_data = False

    for tag, colour, lab in tags:
        df = _read(tag)
        if df is None or not len(df):
            continue
        any_data = True
        df = df.sort_values(xcol)
        ax.plot(df[xcol], df[ycol], '-', color=colour, lw=1.6, label=lab)

        for t, (m, c, tlab) in MARK.items():
            if t in ('HB', 'LP'):      # not meaningful along the curve
                continue
            s = df[df.type == t]
            if len(s):
                ax.plot(s[xcol], s[ycol], m, mfc='none', mec=c, ms=9,
                        ls='none', label=tlab)

    if not any_data:
        plt.close(fig)
        print('no data for %s' % title)
        return

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=7, loc='best')
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=160)
        print('wrote %s' % out)


# ==================================================================
if __name__ == '__main__':

    # ---- one-parameter diagrams ----
    one_par('pvin_isom', 'par36', 'I$_{som}$ (pA)',
            extra_tags=('pvin_isom_po1', 'pvin_isom_po2',
                        'pvin_isom_pd1'),
            title='V vs applied somatic current',
            out='fig_V_vs_Isom.png')

    # one_par('pvin_gna', 'par6', r'$g_{Na}$ (nS)',
    #         extra_tags=('pvin_gna_po1', 'pvin_gna_pd1'),
    #         title='V vs somatic Na conductance',
    #         out='fig_V_vs_gNa.png')

    # one_par('pvin_gm', 'par5', r'$g_{M}$ (nS)',
    #         extra_tags=('pvin_gm_po1', 'pvin_gm_pd1'),
    #         title='V vs M-type K conductance',
    #         out='fig_V_vs_gM.png')

    # # ---- two-parameter planes ----
    # two_par([('hopf_gna_gh', 'tab:red',   'Hopf'),
    #          ('lp_gna_gh',   'tab:blue',  'fold of equilibria'),
    #          ('lpc_gna_gh',  'tab:green', 'fold of cycles (bistable edge)')],
    #         'par6', 'par2', r'$g_{Na}$ (nS)', r'$g_{h}$ (nS)',
    #         r'Two-parameter: $g_{Na}$ vs $g_{h}$',
    #         out='fig_2par_gNa_gh.png')

    # two_par([('hopf_gna_gm', 'tab:red',   'Hopf'),
    #          ('lp_gna_gm',   'tab:blue',  'fold of equilibria'),
    #          ('lpc_gna_gm',  'tab:green', 'fold of cycles (bistable edge)')],
    #         'par6', 'par5', r'$g_{Na}$ (nS)', r'$g_{M}$ (nS)',
    #         r'Two-parameter: $g_{Na}$ vs $g_{M}$',
    #         out='fig_2par_gNa_gM.png')

    plt.show()
