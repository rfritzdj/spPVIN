from auto import run, save, merge, relabel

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
    # last resort: parse the b./s./d. files directly
    from auto import bifDiag
    return bifDiag.bifDiag('b.' + tag, 's.' + tag, 'd.' + tag)



PAR_GH     = 2
PAR_GM     = 5
PAR_GNA    = 6
PAR_PERIOD = 11
PAR_ISOM   = 36


def two_par(source_tag, bif_type, p1, p2, tag,
            p1_range, p2_range,
            ds=0.5, dsmin=1e-4, dsmax=5.0, nmx=3000,
            which=0):

    print('\n' + '=' * 62)
    print('  %s curve in PAR(%d) x PAR(%d)   (tag: %s)'
          % (bif_type, p1, p2, tag))
    print('=' * 62)

    try:
        bd = load_bd(source_tag)
    except Exception as err:
        print('  cannot load %s: %s' % (source_tag, err))
        return None

    seeds = bd(bif_type)
    if len(seeds) <= which:
        print('  no %s point #%d in %s -- skipping.'
              % (bif_type, which + 1, source_tag))
        return None
    seed = seeds[which]
    print('  seed: PAR(%d) = %.6g' % (p1, seed['PAR(%d)' % p1]))

    common = dict(ICP=[p1, p2], ISW=2, IPS=1, ISP=2, ILP=0,
                  NMX=nmx, DSMIN=dsmin, DSMAX=dsmax,
                  EPSL=1e-7, EPSU=1e-7, EPSS=1e-5,
                  ITNW=7, NWTN=3, ITMX=10,
                  UZSTOP={p1: list(p1_range), p2: list(p2_range)})

    out = None
    for direction in (ds, -ds):
        try:
            br = run(seed, DS=direction, **common)
            out = br if out is None else out + br
            last = br()[-1]
            print('    DS=%+g ended at PAR(%d)=%.5g, PAR(%d)=%.5g  [%s]'
                  % (direction, p1, last['PAR(%d)' % p1],
                     p2, last['PAR(%d)' % p2],
                     last['TY name'] or 'end'))
        except Exception as err:
            print('    DS=%+g failed: %s' % (direction, err))

    if out is None:
        return None

    out = relabel(out)
    save(out, tag)
    print(out)
    print('  saved: b.%s / s.%s / d.%s' % (tag, tag, tag))
    return out



hopf_gna_gh = two_par('pvin_gna_eq', 'HB', PAR_GNA, PAR_GH,
                      'hopf_gna_gh',
                      p1_range=(0.0, 400.0), p2_range=(0.0, 40.0),
                      ds=0.5, dsmax=5.0)


lp_gna_gh = two_par('pvin_gna_eq', 'LP', PAR_GNA, PAR_GH,
                    'lp_gna_gh',
                    p1_range=(0.0, 400.0), p2_range=(0.0, 40.0),
                    ds=0.5, dsmax=5.0)

hopf_gna_gm = two_par('pvin_gna_eq', 'HB', PAR_GNA, PAR_GM,
                      'hopf_gna_gm',
                      p1_range=(0.0, 400.0), p2_range=(0.0, 40.0),
                      ds=0.5, dsmax=1.0)

lp_gna_gm = two_par('pvin_gna_eq', 'LP', PAR_GNA, PAR_GM,
                    'lp_gna_gm',
                    p1_range=(0.0, 400.0), p2_range=(0.0, 40.0),
                    ds=0.5, dsmax=1.0)

