from auto import run, save, merge, relabel

PAR_GH     = 2
PAR_GM     = 5
PAR_GNA    = 6
PAR_PERIOD = 11
PAR_ISOM   = 36


def load_bd(tag):
    import auto
    for fname in ('loadbd', 'bd'):
        fn = getattr(auto, fname, None)
        if fn is None:
            continue
        try:
            return fn(tag)
        except Exception:
            continue
    from auto import bifDiag
    return bifDiag.bifDiag('b.' + tag, 's.' + tag, 'd.' + tag)


def lpc_curve(source_tag, p1, p2, tag, p1_range, p2_range,
              which=0, ntst=200, ds=0.5, dsmin=1e-5, dsmax=5.0,
              nmx=1500, period_max=1000.0):
    """Continue a fold-of-limit-cycles as a curve in (p1, p2).

    source_tag : a saved PERIODIC branch containing LP labels,
                 e.g. 'pvin_gna_po1'
    which      : which LP on that branch to seed from
    """
    print('\n' + '=' * 62)
    print('  LPC curve in PAR(%d) x PAR(%d)   (tag: %s)'
          % (p1, p2, tag))
    print('=' * 62)

    try:
        bd = load_bd(source_tag)
    except Exception as err:
        print('  cannot load %s: %s' % (source_tag, err))
        return None

    try:
        lps = bd('LP')
    except Exception:
        lps = []

    if len(lps) <= which:
        print('  %s has %d LP point(s); need index %d -- skipping.'
              % (source_tag, len(lps), which))
        return None

    seed = lps[which]
    try:
        print('  seed: PAR(%d) = %.6g, period = %.6g'
              % (p1, seed['PAR(%d)' % p1], seed['PERIOD']))
    except Exception:
        print('  seed selected')

    common = dict(IPS=2, ISW=2,
                  ICP=[p1, p2, PAR_PERIOD],   # period MUST be free
                  NTST=ntst, NCOL=4, ISP=2, IAD=3, IADS=1,
                  NMX=nmx, DSMIN=dsmin, DSMAX=dsmax,
                  EPSL=1e-6, EPSU=1e-6, EPSS=1e-4,
                  ITNW=7, NWTN=3, ITMX=10,
                  THL={PAR_PERIOD: 0.0},
                  UZSTOP={p1: list(p1_range), p2: list(p2_range),
                          PAR_PERIOD: period_max})

    out = None
    for direction in (ds, -ds):
        try:
            br = run(seed, DS=direction, **common)
            if len(br()) > 1:
                out = br if out is None else out + br
                last = br()[-1]
                print('    DS=%+g -> PAR(%d)=%.5g, PAR(%d)=%.5g  [%s]'
                      % (direction, p1, last['PAR(%d)' % p1],
                         p2, last['PAR(%d)' % p2],
                         last['TY name'] or 'end'))
            else:
                print('    DS=%+g produced no branch' % direction)
        except Exception as err:
            print('    DS=%+g failed: %s' % (direction, err))

    if out is None:
        print('  no LPC curve obtained.')
        return None

    out = relabel(out)
    save(out, tag)
    print('  saved: b.%s / s.%s / d.%s' % (tag, tag, tag))
    return out


# ==================================================================
# gna is the parameter whose cycle branch actually had LP labels
# (near 131-134 nS), so every curve below seeds from there.
# ==================================================================

lpc_gna_gh = lpc_curve('pvin_gna_po1', PAR_GNA, PAR_GH,
                       'lpc_gna_gh',
                       p1_range=(0.0, 400.0), p2_range=(0.0, 40.0))

lpc_gna_gm = lpc_curve('pvin_gna_po1', PAR_GNA, PAR_GM,
                       'lpc_gna_gm',
                       p1_range=(0.0, 400.0), p2_range=(0.0, 40.0))

lpc_gna_isom = lpc_curve('pvin_gna_po1', PAR_GNA, PAR_ISOM,
                         'lpc_gna_isom',
                         p1_range=(0.0, 400.0),
                         p2_range=(-50.0, 1000.0))

# if the Isom cycle branch has its own LP (it showed one near
# Isom = 895 on the depolarisation-block side), seed from that too
lpc_isom_gna = lpc_curve('pvin_isom_po2', PAR_ISOM, PAR_GNA,
                         'lpc_isom_gna',
                         p1_range=(-50.0, 1000.0),
                         p2_range=(0.0, 400.0))

print("""
==============================================================
LPC runs complete.

Plot an LPC curve on the SAME axes as the matching Hopf curve from
run_pvin_2par.py.  The wedge between them is the bistable region:
inside it a stable rest state and a stable limit cycle coexist, and
the cell will show hysteresis as you sweep the parameter up vs down.

The two curves should meet at a GH (Bautin) point.  If they do, that
is a good internal consistency check -- it is where the Hopf changes
from supercritical to subcritical, and it is the origin of the
fold-of-cycles pair you found near gna = 131-134.

Export with:  execfile('export_pvin.py')
==============================================================
""")
