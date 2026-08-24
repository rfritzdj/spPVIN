import numpy as np

try:
    from numba import njit, prange
    HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False
    prange = range

    def njit(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f

SWEEP = "ca"             # "iapp" | "gna" | "gm" | "gh" | "ca"
N_POINTS = 400
N_TRIALS = 1             # repeats per point; >1 averages the rate

RANGES = {
    "iapp": (0.0, 800.0),
    "gna":  (100.0, 200.0),
    "gm":   (0.0, 10.0),
    "gh":   (0.0, 20.0),
    "ca":   (0.0, 1.0),        # uM, clamped
}

IAPP = 0.0               # held fixed when not the swept parameter (whole-cell pA)

TF = 20000.0             # ms per point
DT = 0.01                # ms
BURN = 2000.0            # ms discarded before collecting the envelope

TC = 100.0               # OU correlation time (ms)
SIGMA = 0.03             # mV/ms; converted to D below
CM_SOMA = 27.0           # needed for the sigma -> D conversion

SPIKE_UP = 0.0           # spike detected on upward crossing of this level
SPIKE_DOWN = -20.0       # and reset below this one

KAPPA = 0.9              # soma fraction of membrane area
SEED0 = 1234


def sigma_to_D(sigma, tc, cm=CM_SOMA):
    """sigma [mV/ms] -> D [pA^2/ms]; stationary SD is sqrt(D) pA."""
    return 0.5 * (cm * sigma) ** 2 * tc


D = sigma_to_D(SIGMA, TC)


@njit(cache=True)
def vtrap(x, y):
    if abs(x / y) < 1e-6:
        return y * (1.0 - x / (2.0 * y))
    return x / (1.0 - np.exp(-x / y))


@njit(cache=True)
def gating(vin):
    v = min(max(vin, -150.0), 100.0)

    a1 = -0.00292 * vtrap(v + 152.397, -24.22)
    b1 = 0.02800 * vtrap(v - 38.357, 17.80)
    tau_h1 = 1.0 / (a1 + b1)
    h1inf = a1 / (a1 + b1)

    a2 = -0.00318 * vtrap(v + 220.126, -26.00)
    b2 = 0.02160 * vtrap(v - 49.305, 15.05)
    tau_h2 = 1.0 / (a2 + b2)
    h2inf = a2 / (a2 + b2)

    minf = 1.0 / (1.0 + np.exp(-(v + 25.0) / 12.3))
    ah = 0.0024 / np.exp((v - 5.0) / 10.7)
    bh = 0.060 * vtrap(v + 23.0, 5.0)
    tau_h = 1.0 / (ah + bh)
    hinf = ah / (ah + bh)

    an1 = 0.002 * vtrap(v + 14.0, 9.3)
    bn1 = 0.014 / np.exp((v + 54.0) / 6.0)
    tau_n1 = 1.0 / (an1 + bn1)
    n1inf = an1 / (an1 + bn1)

    an3 = 1.8 * vtrap(v - 80.0, 12.0)
    bn3 = 0.095 / np.exp((v + 36.0) / 9.5)
    tau_n3 = 1.0 / (an3 + bn3)
    n3inf = an3 / (an3 + bn3)

    ainf = 1.0 / (1.0 + np.exp(-(v + 2.8) / 5.0))

    nminf = 1.0 / (1.0 + np.exp(-(v + 25.0) / 11.0))
    tau_nm = 1.0 / (0.003 / np.exp(-(v + 78.0) / 19.0)
                    + 0.003 / np.exp((v + 78.0) / 19.0))

    return (h1inf, tau_h1, h2inf, tau_h2, minf, hinf, tau_h,
            n1inf, tau_n1, n3inf, tau_n3, ainf, nminf, tau_nm)


# mode: 0 iapp, 1 gna, 2 gm, 3 gh, 4 calcium clamp
@njit(cache=True)
def run_single(mode, value, iapp_total, tf, dt, burn, tc, D, seed):

    np.random.seed(seed)
    k = 0.9                      # kappa, hard-coded so numba can inline it

    # ---- whole-cell defaults, split by area -----------------------------
    gna_t, gm_t, gh_t = 118.0, 5.0, 10.0
    if mode == 1:
        gna_t = value
    elif mode == 2:
        gm_t = value
    elif mode == 3:
        gh_t = value

    Iapp = iapp_total
    if mode == 0:
        Iapp = value

    gna, gnaA = gna_t * k, gna_t * (1.0 - k)
    gm, gmA = gm_t * k, gm_t * (1.0 - k)
    gh, ghA = gh_t * k, gh_t * (1.0 - k)

    gkv1, gkv1A = 20.0 * k, 20.0 * (1.0 - k)
    gkv3, gkv3A = 80.0 * k, 80.0 * (1.0 - k)
    gsk, gskA = 10.0 * k, 10.0 * (1.0 - k)
    gca, gcaA = 6.0 * k, 6.0 * (1.0 - k)
    gleak, gleakA = 4.0 * k, 4.0 * (1.0 - k)

    cm, cma = 30.0 * k, 30.0 * (1.0 - k)
    area = 3000.0 * k
    gc = 0.09                    # absolute, bare on both sides

    f0, f0A = 0.6, 0.6
    ena, ek, eca, eh, eleak = 49.0, -88.0, 63.0, -22.0, -60.0
    gamma, ca_r = 0.01, 0.07
    d, kd, F, btot, ksk = 0.1, 0.1, 0.0964853321, 92.0, 0.8

    Isom = Iapp * k              # the soma receives its area share

    ca_clamped = (mode == 4)

    # ---- state ----------------------------------------------------------
    v, va = -65.0, -65.0
    ca = value if ca_clamped else ca_r
    eta = 0.0

    g0 = gating(v)
    h, n1, n3 = g0[5], g0[7], g0[9]
    mh1, mh2, nm = g0[0], g0[2], g0[12]
    hA, n1A, n3A, mh1A, mh2A, nmA = h, n1, n3, mh1, mh2, nm

    ou_amp = np.sqrt(2.0 * D / tc)
    steps = int(tf / dt)
    burn_steps = int(burn / dt)

    spikes = 0
    in_spike = False
    v_max, v_min = -1e9, 1e9

    for step in range(steps):

        eta += (-eta / tc) * dt + ou_amp * np.sqrt(dt) * np.random.randn()

        gs = gating(v)
        ga = gating(va)

        Ina = gna * gs[4] ** 3 * h * (v - ena)
        Ikv1 = gkv1 * n1 ** 4 * (v - ek)
        Ikv3 = gkv3 * n3 ** 2 * (v - ek)
        Im = gm * nm * (v - ek)
        Ica = gca * gs[11] ** 2 * (v - eca)
        Isk = gsk * (ca ** 5 / (ksk ** 5 + ca ** 5)) * (v - ek)
        Ilk = gleak * (v - eleak)
        Ih = gh * (f0 * mh1 + (1.0 - f0) * mh2) * (v - eh)

        InaA = gnaA * ga[4] ** 3 * hA * (va - ena)
        Ikv1A = gkv1A * n1A ** 4 * (va - ek)
        Ikv3A = gkv3A * n3A ** 2 * (va - ek)
        ImA = gmA * nmA * (va - ek)
        IcaA = gcaA * ga[11] ** 2 * (va - eca)
        IskA = gskA * (ca ** 5 / (ksk ** 5 + ca ** 5)) * (va - ek)
        IlkA = gleakA * (va - eleak)
        IhA = ghA * (f0A * mh1A + (1.0 - f0A) * mh2A) * (va - eh)

        # coupling INSIDE the /cm division; eta is a current in pA
        dv = (-(Ina + Ikv1 + Ikv3 + Ica + Isk + Ih + Im + Ilk) + Isom + eta
              + gc * (va - v)) / cm
        dva = (-(InaA + Ikv1A + Ikv3A + IcaA + IskA + IhA + ImA + IlkA)
               + gc * (v - va)) / cma

        v += dt * dv
        va += dt * dva

        if not ca_clamped:
            dca = (1.0 + btot / kd) ** -1 * (-Ica / (2.0 * F * area * d)
                                             - gamma * (ca - ca_r))
            ca += dt * dca

        # exponential Euler: stable even where a time constant gets small
        h = gs[5] + (h - gs[5]) * np.exp(-dt / gs[6])
        n1 = gs[7] + (n1 - gs[7]) * np.exp(-dt / gs[8])
        n3 = gs[9] + (n3 - gs[9]) * np.exp(-dt / gs[10])
        mh1 = gs[0] + (mh1 - gs[0]) * np.exp(-dt / gs[1])
        mh2 = gs[2] + (mh2 - gs[2]) * np.exp(-dt / gs[3])
        nm = gs[12] + (nm - gs[12]) * np.exp(-dt / gs[13])

        hA = ga[5] + (hA - ga[5]) * np.exp(-dt / ga[6])
        n1A = ga[7] + (n1A - ga[7]) * np.exp(-dt / ga[8])
        n3A = ga[9] + (n3A - ga[9]) * np.exp(-dt / ga[10])
        mh1A = ga[0] + (mh1A - ga[0]) * np.exp(-dt / ga[1])
        mh2A = ga[2] + (mh2A - ga[2]) * np.exp(-dt / ga[3])
        nmA = ga[12] + (nmA - ga[12]) * np.exp(-dt / ga[13])

        # spikes and envelope, both only after the burn-in, so that the rate
        # and the envelope refer to the same stretch of the trace
        if step > burn_steps:
            if v > 0.0 and not in_spike:
                spikes += 1
                in_spike = True
            elif v < -20.0 and in_spike:
                in_spike = False
            if v > v_max:
                v_max = v
            if v < v_min:
                v_min = v

    rate = spikes / ((tf - burn) / 1000.0)
    return rate, v_max, v_min


@njit(parallel=True, cache=True)
def run_sweep(mode, values, iapp_total, tf, dt, burn, tc, D, n_trials, seed0):
    n = len(values)
    rates = np.zeros((n, n_trials))
    vmax = np.zeros((n, n_trials))
    vmin = np.zeros((n, n_trials))
    for i in prange(n):
        for j in range(n_trials):
            r, hi, lo = run_single(mode, values[i], iapp_total,
                                   tf, dt, burn, tc, D,
                                   seed0 + 977 * i + j)
            rates[i, j] = r
            vmax[i, j] = hi
            vmin[i, j] = lo
    return rates, vmax, vmin


MODES = {"iapp": 0, "gna": 1, "gm": 2, "gh": 3, "ca": 4}
mode = MODES[SWEEP]

lo, hi = RANGES[SWEEP]
values = np.linspace(lo, hi, N_POINTS)

print(f"sweep: {SWEEP}   {lo:g} .. {hi:g}   ({N_POINTS} points, "
      f"{N_TRIALS} trial(s))")
print(f"noise: tc = {TC:g} ms, sigma = {SIGMA:g} mV/ms  ->  "
      f"D = {D:.4g} pA^2/ms,  SD = {np.sqrt(D):.2f} pA")
print(f"time:  {TF:g} ms per point, dt = {DT:g}, burn-in {BURN:g} ms")
if not HAVE_NUMBA:
    print("NOTE: numba not available -- this will be very slow. "
          "pip install numba")

rates, vmax, vmin = run_sweep(mode, values, IAPP, TF, DT, BURN,
                              TC, D, N_TRIALS, SEED0)

rate_mean = rates.mean(axis=1)
vmax_mean = vmax.mean(axis=1)
vmin_mean = vmin.mean(axis=1)

print(f"done.  rate {rate_mean.min():.2f} - {rate_mean.max():.2f} Hz;  "
      f"V {vmin_mean.min():.1f} - {vmax_mean.max():.1f} mV")



outfile = f"stoch_bif_{SWEEP}_sigma_003.npz"
np.savez(outfile,
         sweep=SWEEP, values=values,
         rates=rates, vmax=vmax, vmin=vmin,
         rate_mean=rate_mean, vmax_mean=vmax_mean, vmin_mean=vmin_mean,
         tc=TC, sigma=SIGMA, D=D, iapp=IAPP,
         tf=TF, dt=DT, burn=BURN, n_trials=N_TRIALS, kappa=KAPPA)
print(f"saved {outfile}")