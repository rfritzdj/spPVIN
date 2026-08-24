"""
export_pvin.py
--------------
Dump AUTO branch data to plain CSV so you can plot in matplotlib
without AUTO's plotting layer.

    AUTO> execfile('export_pvin.py')

Writes one CSV per saved run, into ./csv/ :

    csv/pvin_isom.csv       equilibria + limit cycles vs Isom
    csv/pvin_gna.csv        ... vs gna
    csv/pvin_gm.csv         ... vs gm
    csv/pvin_hopf_gna_gh.csv    two-parameter Hopf curve
    ...

COLUMNS
    branch      AUTO branch index (BR)
    point       point index within the branch (PT)
    label       AUTO label (LAB), 0 if unlabelled
    type        AUTO type string: EP, HB, LP, BP, PD, TR, UZ, MX, ''
    solution    'equilibrium' or 'periodic'
    par1,par2   the continuation parameter value(s)
    period      orbit period (0 for equilibria)
    v_max       max of v over the orbit (= v itself for equilibria)
    v_min       min of v over the orbit; equals v_max for equilibria
                UNLESS the full solution is available in the s.* file
    l2norm      AUTO's L2-NORM column

WHY v_min MATTERS
    A bifurcation diagram of a limit-cycle branch is normally drawn as
    the max/min envelope of v.  AUTO's b.* file stores only MAX U(i),
    so v_min has to come from the actual orbit stored in the s.* file.
    This script reads the s.* data where it exists, so you get a real
    envelope rather than a single line.
"""

import os
import auto

def load_bd(tag):
    """Read a saved bifurcation diagram (b./s./d.<tag>) from disk.

    NOTE: auto.load() is the WRONG function for this.  load() builds a
    *runnable* object and therefore insists on finding an equations
    file, which is why it fails with the misleading message
        "No equations file found for: '<tag>'"
    even when b.<tag> is sitting right there.  auto.loadbd() reads the
    diagram files only, which is what we want.  Older AUTO builds
    spell it bd() or expose it as auto.bifDiag -- try each.
    """
    import auto
    for fname in ('loadbd', 'bd'):
        fn = getattr(auto, fname, None)
        if fn is None:
            continue
        try:
            return fn(tag)
        except Exception:
            continue
    # last resort: parse the b./s./d. files directly
    from auto import bifDiag
    return bifDiag.bifDiag('b.' + tag, 's.' + tag, 'd.' + tag)



OUTDIR = 'csv'


import math


def _finite(*vals):
    for v in vals:
        try:
            if math.isnan(float(v)) or math.isinf(float(v)):
                return False
        except Exception:
            return False
    return True


def _orbit_envelope(tag):
    """Return {label: (v_min, v_max)} read from the s.<tag> file.

    THIS IS THE ONLY PLACE A TRUE MINIMUM COMES FROM.  The b.* file
    stores MAX U(1) and nothing else, so a diagram built from b.* alone
    draws the TOP of every limit cycle and no bottom -- which is
    exactly the "only the upper branch" symptom.

    Important limitation: AUTO writes a full orbit to s.* only at
    LABELLED points, and labels are emitted every NPR steps.  With a
    large NPR you get a handful of labels and therefore a sparse
    envelope.  Lower NPR on the periodic runs for a denser one.
    """
    env = {}
    path = 's.' + tag
    if not os.path.exists(path):
        return env
    try:
        from auto.parseS import parseS
        sols = parseS(path)
    except Exception:
        try:
            import auto
            sols = auto.loadbd(tag)
        except Exception:
            return env

    for sol in sols:
        lab = None
        for key in ('Label', 'LAB'):
            try:
                lab = int(sol[key]); break
            except Exception:
                continue
        if lab is None:
            try:
                lab = int(sol.get('Label'))
            except Exception:
                continue

        arr = None
        for acc in (lambda s: s['U(1)'],
                    lambda s: s.coordarray[0],
                    lambda s: [p['U(1)'] for p in s]):
            try:
                cand = acc(sol)
                arr = [float(x) for x in cand]
                if arr:
                    break
            except Exception:
                continue
        if arr:
            env[lab] = (min(arr), max(arr))
    return env


def _coordnames(pt):
    """Column names available on this point (varies by branch type)."""
    try:
        return list(pt.coordnames)
    except Exception:
        pass
    try:
        return list(pt.keys())
    except Exception:
        return []


def _get(pt, names, default=None):
    """First of `names` that exists on `pt`, as a float."""
    for n in names:
        try:
            return float(pt[n])
        except Exception:
            continue
    return default


def _type_name(pt):
    try:
        t = pt['TY name']
    except Exception:
        t = ''
    return '' if t is None else str(t)


def export(tag, par_nos, outname=None):
    """Write one CSV for the saved run `tag`.

    par_nos: list of AUTO PAR numbers that were free in this run,
             e.g. [36] for the Isom sweep, [6, 2] for a two-parameter
             gna-vs-gh curve.
    """
    outname = outname or tag
    try:
        bd = load_bd(tag)
    except Exception as err:
        print('  skip %-22s (%s)' % (tag, err))
        return

    if not os.path.isdir(OUTDIR):
        os.makedirs(OUTDIR)
    path = os.path.join(OUTDIR, outname + '.csv')

    header = ['branch', 'point', 'label', 'type', 'solution']
    header += ['par%d' % p for p in par_nos]
    header += ['period', 'v_max', 'v_min', 'l2norm']

    envelope = _orbit_envelope(tag)
    nrow = 0
    nskip = 0
    nenv = 0
    with open(path, 'w') as fh:
        fh.write(','.join(header) + '\n')

        for br_i, branch in enumerate(bd):
            for pt in branch:
                # AUTO names the columns DIFFERENTLY depending on the
                # branch type.  An equilibrium branch has:
                #     PAR(n), L2-NORM, U(1), U(2), ...
                # a periodic branch has:
                #     PAR(n), L2-NORM, MAX U(1), ..., PERIOD
                # There is no 'U(1)' on a periodic branch and no
                # 'PAR(11)' either -- the period is called 'PERIOD'.
                # So probe the names present on THIS point rather than
                # assuming either layout.
                names = _coordnames(pt)

                period = _get(pt, ['PERIOD', 'PAR(11)'], 0.0)
                periodic = ('PERIOD' in names) or (period > 0.0)

                # ---- v envelope -----------------------------------
                vmax = _get(pt, ['MAX U(1)', 'U(1)'], None)
                if vmax is None:
                    nskip += 1
                    continue
                vmin = _get(pt, ['MIN U(1)'], vmax)

                if periodic:
                    lab = int(_get(pt, ['LAB'], 0) or 0)
                    if lab in envelope:
                        vmin, vmax = envelope[lab]
                        nenv += 1

                l2 = _get(pt, ['L2-NORM'], 0.0)
                if not _finite(vmax, period, l2):
                    nskip += 1
                    continue

                row = [str(br_i + 1),
                       str(_get(pt, ['PT'], 0)).replace('.0', ''),
                       str(_get(pt, ['LAB'], 0)).replace('.0', ''),
                       _type_name(pt),
                       'periodic' if periodic else 'equilibrium']
                for p in par_nos:
                    try:
                        row.append('%.10g' % float(pt['PAR(%d)' % p]))
                    except Exception:
                        row.append('')
                row += ['%.10g' % period,
                        '%.10g' % vmax,
                        '%.10g' % vmin,
                        '%.10g' % l2]
                fh.write(','.join(row) + '\n')
                nrow += 1

    msg = '  wrote %-28s  %5d rows' % (path, nrow)
    if nskip:
        msg += '   (%d NaN rows dropped)' % nskip
    if nenv:
        msg += '   [%d true envelopes from s.*]' % nenv
    print(msg)


# ==================================================================
print('exporting AUTO data to ./%s/ ...' % OUTDIR)

# one-parameter diagrams
export('pvin_isom', [36])
export('pvin_gna',  [6])
export('pvin_gm',   [5])

# individual periodic branches (finer detail than the merged file)
for t in ('pvin_isom_po1', 'pvin_isom_po2'):
    export(t, [36])
for t in ('pvin_gna_po1', 'pvin_gna_po2'):
    export(t, [6])
for t in ('pvin_gm_po1', 'pvin_gm_po2'):
    export(t, [5])

# period-doubled branches
for t in ('pvin_isom_pd1', 'pvin_gna_pd1', 'pvin_gm_pd1'):
    export(t, [36] if 'isom' in t else ([6] if 'gna' in t else [5]))

# two-parameter curves
export('hopf_gna_gh', [6, 2])
export('lp_gna_gh',   [6, 2])
export('hopf_gna_gm', [6, 5])
export('lp_gna_gm',   [6, 5])

# fold-of-limit-cycle curves (bistability boundaries)
export('lpc_gna_gh',   [6, 2])
export('lpc_gna_gm',   [6, 5])
export('lpc_gna_isom', [6, 36])
export('lpc_isom_gna', [36, 6])

print("""
done.  In plain Python (no AUTO needed):

    import pandas as pd, matplotlib.pyplot as plt
    df = pd.read_csv('csv/pvin_isom.csv')

    eq = df[df.solution == 'equilibrium'].sort_values('par36')
    po = df[df.solution == 'periodic']

    plt.plot(eq.par36, eq.v_max, 'k-', lw=1)
    plt.plot(po.par36, po.v_max, 'r.', ms=2)
    plt.plot(po.par36, po.v_min, 'r.', ms=2)

    for t, m in [('HB','o'), ('LP','s'), ('PD','^'), ('BP','D')]:
        s = df[df.type == t]
        plt.plot(s.par36, s.v_max, m, mfc='none')

    plt.xlabel('Isom (pA)'); plt.ylabel('V (mV)')
    plt.show()

NOTE ON STABILITY
    AUTO encodes stability in the SIGN of the PT index in the b.* file
    (negative = stable).  The 'point' column here preserves that sign,
    so you can split solid/dashed with  df.point < 0.
""")
