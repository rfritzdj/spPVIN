from auto import run, save, load, merge, relabel, plot

# ---- AUTO (1-based) parameter numbers ----
PAR_GNA    = 6
PAR_GM     = 5
PAR_PERIOD = 11      # reserved by AUTO
PAR_ISOM   = 36


# ==================================================================
# STEP 0 : integrate to a genuine steady state
# ==================================================================
def settle(tmax=3000.0, dt=0.05):

    print('\n' + '=' * 62)
    print('  STEP 0: relaxing to steady state (IPS=-2, dt=%g, tmax=%g)'
          % (dt, tmax))
    print('=' * 62)

    nmx = int(tmax / dt)
    tr = run(e='pvin', c='pvin', IPS=-2, ILP=0, ISP=0,
             NMX=nmx, DS=dt, DSMIN=dt, DSMAX=dt, IADS=0,
             NPR=max(nmx // 20, 1))
    save(tr, 'pvin_settle')

    pts = tr()
    v_tail = [p['U(1)'] for p in pts[-6:]]
    swing = max(v_tail) - min(v_tail)
    print('\nfinal v = %.6f mV   vais = %.6f mV'
          % (pts[-1]['U(1)'], pts[-1]['U(9)']))
    print('spread of v over last recorded points: %.4f mV' % swing)
    if swing > 1.0:
        print('\n  *** WARNING: still oscillating -- the cell is SPIKING at')
        print('  *** these parameters, so this is not a rest state.  The')
        print('  *** equilibrium continuation below will start from a')
        print('  *** point on the limit cycle and Newton may land on the')
        print('  *** (unstable) equilibrium inside it -- which is usually')
        print('  *** what you want for a bifurcation diagram, but check')
        print('  *** the first branch point looks sane.')
    else:
        print('  -> converged to a rest state.')
    return tr


import math


def _isnan(x):
    try:
        return math.isnan(float(x))
    except Exception:
        return False


def strip_nan(branch, par_no):
    good, had_nan = [], False
    for p in branch():
        vals = [p['PAR(%d)' % par_no], p['PAR(%d)' % PAR_PERIOD],
                p['L2-NORM'], p['U(1)']]
        if any(_isnan(v) for v in vals):
            had_nan = True
            break
        good.append(p)
    return good, had_nan


def continue_po(hb, par_no, pmin, pmax, tag,
                ntst_ladder=(400, 800),
                nmx=2000, ds=0.1, dsmin=1e-5, dsmax=0.2,
                period_max=2000.0):

    common = dict(IPS=2, ICP=[par_no, PAR_PERIOD], ISW=1, ISP=2,
                  NCOL=4, IAD=3, IADS=1,
                  NPR=2,        # label often -> dense s.* envelope
                  DSMIN=dsmin, DSMAX=dsmax, NMX=nmx,
                  EPSL=1e-6, EPSU=1e-6, EPSS=1e-4,
                  ITNW=7, NWTN=3, ITMX=10,
                  THL={PAR_PERIOD: 0.0},
                  UZSTOP={par_no: [pmin, pmax], PAR_PERIOD: period_max})

    collected = None
    start = hb
    direction = ds

    for k, ntst in enumerate(ntst_ladder):
        try:
            po = run(start, NTST=ntst, DS=direction, **common)
        except Exception as err:
            print('       NTST=%d run raised: %s' % (ntst, err))
            break

        if len(po()) == 0:
            print('       NTST=%d produced no points; stopping.' % ntst)
            break

        good, had_nan = strip_nan(po, par_no)

        if had_nan:
            print('       NTST=%-4d DIVERGED (NaN) -- branch truncated at '
                  '%d good points' % (ntst, len(good)))
        if not good:
            print('       nothing usable at NTST=%d; stopping.' % ntst)
            break

        collected = po if collected is None else collected + po
        last = good[-1]
        ty = last['TY name'] if 'TY name' in last.keys() else ''

        print('       NTST=%-4d ended at PAR(%d)=%.4g, period=%.4g, type=%s'
              % (ntst, par_no, last['PAR(%d)' % par_no],
                 last['PAR(%d)' % PAR_PERIOD], ty or '(none)'))

        if not had_nan and ty != 'MX':
            # UZ / EP / LP etc -- a clean, meaningful termination
            break

        # died on MX or NaN: restart from the last converged solution
        good = [p for p in good if p['TY name'] != 'MX']
        if not good:
            print('       no converged point to restart from; giving up.')
            break
        start = good[-1]
        direction = ds          # keep the same sweep direction
        if k + 1 < len(ntst_ladder):
            print('       -> MX: restarting with NTST=%d'
                  % ntst_ladder[k + 1])

    return collected


def continue_pd(po_branch, par_no, pmin, pmax, ntst=200,
                nmx=1000, ds=0.2, dsmin=1e-5, dsmax=2.0,
                period_max=4000.0, max_branches=2):

    if po_branch is None:
        return None

    flips = []
    for ty in ('PD', 'BP'):
        try:
            flips += list(po_branch(ty))
        except Exception:
            pass

    if not flips:
        print('       no PD/BP points on this branch.')
        return None

    print('       %d PD/BP point(s) to switch onto' % len(flips))
    out = None

    for i, pt in enumerate(flips[:max_branches]):
        ty = pt['TY name']
        print('       -> branch switch at %s, PAR(%d)=%.5g, period=%.5g'
              % (ty, par_no, pt['PAR(%d)' % par_no],
                 pt['PAR(%d)' % PAR_PERIOD]))
        for direction in (ds, -ds):
            try:
                br = run(pt, IPS=2, ICP=[par_no, PAR_PERIOD],
                         ISW=-1,                # <-- branch switch
                         NTST=ntst, NCOL=4, ISP=2, IAD=3, IADS=1,
                         NMX=nmx, DS=direction,
                         DSMIN=dsmin, DSMAX=dsmax,
                         EPSL=1e-6, EPSU=1e-6, EPSS=1e-4,
                         ITNW=7, NWTN=3, ITMX=10,
                         THL={PAR_PERIOD: 0.0},
                         UZSTOP={par_no: [pmin, pmax],
                                 PAR_PERIOD: period_max})
                if len(br()) > 1:
                    out = br if out is None else out + br
                    last = br()[-1]
                    print('          DS=%+g -> PAR(%d)=%.5g, period=%.5g [%s]'
                          % (direction, par_no, last['PAR(%d)' % par_no],
                             last['PAR(%d)' % PAR_PERIOD],
                             last['TY name'] or 'end'))
            except Exception as err:
                print('          DS=%+g failed: %s' % (direction, err))

    return out


def sweep(settled, par_no, tag, pmin, pmax,
          ds=0.5, dsmin=1e-4, dsmax=5.0, nmx=10000,
          ds_po=0.2, dsmax_po=2.0, nmx_po=2000,
          period_max=2000.0):

    print('\n' + '=' * 62)
    print('  continuation in PAR(%d)  over [%g, %g]   (tag: %s)'
          % (par_no, pmin, pmax, tag))
    print('=' * 62)

    common = dict(ICP=[par_no], IPS=1, ISW=1, ILP=1, ISP=2,
                  NMX=nmx, DSMIN=dsmin, DSMAX=dsmax,
                  UZSTOP={par_no: [pmin, pmax]})

    start = settled()[-1]
    fwd = run(start, DS=ds,  **common)
    # bwd = run(start, DS=-ds, **common)

    # eq = relabel(merge(fwd + bwd))
    eq = fwd

    save(eq, tag + '_eq')
    print(eq)

    branches = eq
    hbs = eq('HB')
    print('\nHopf points found: %d' % len(hbs))

    for i, hb in enumerate(hbs):
        print('  -> periodic orbits from HB #%d  (PAR(%d) = %g)'
              % (i + 1, par_no, hb['PAR(%d)' % par_no]))
        po = continue_po(hb, par_no, pmin, pmax, tag,
                         nmx=nmx_po, ds=ds_po, dsmax=dsmax_po,
                         period_max=period_max)
        if po is not None:
            save(po, '%s_po%d' % (tag, i + 1))
            branches = branches + po

            # follow any period-doubled branches off this cycle family
            pd = continue_pd(po, par_no, pmin, pmax)
            if pd is not None:
                save(pd, '%s_pd%d' % (tag, i + 1))
                branches = branches + pd

    bd = relabel(merge(branches))
    save(bd, tag)
    print('\nsaved: b.%s / s.%s / d.%s' % (tag, tag, tag))
    return bd



settled = settle()

bd_isom = sweep(settled, PAR_ISOM, 'pvin_isom', -10.0, 1000.0,ds=0.1, dsmax=1.0)

# bd_gna = sweep(settled, PAR_GNA, 'pvin_gna', 100.0, 200.0, ds=0.1, dsmax=0.1)


# bd_gm = sweep(settled, PAR_GM, 'pvin_gm', 0.5, 20.0, ds=0.1, dsmax=0.1, nmx_po=600, period_max=600.0)

# plot(bd_isom)
# plot(bd_gna)
# plot(bd_gm)

