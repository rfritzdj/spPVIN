import numpy as np
import matplotlib
# matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from numba import njit
except ImportError:                      # numba is optional
    def njit(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f

@njit(cache=True)
def vtrap(x, y):
    if abs(x / y) < 1e-6:
        return y * (1.0 - x / (2.0 * y))
    return x / (1.0 - np.exp(-x / y))


@njit(cache=True)
def gating(vin):
    v = min(max(vin, -150.0), 100.0)

    # Ih, slow component (mh1)
    a1 = -0.00292 * vtrap(v + 152.397, -24.22)
    b1 = 0.02800 * vtrap(v - 38.357, 17.80)
    tau_h1 = 1.0 / (a1 + b1)
    h1inf = a1 / (a1 + b1)

    # Ih, fast component (mh2)
    a2 = -0.00318 * vtrap(v + 220.126, -26.00)
    b2 = 0.02160 * vtrap(v - 49.305, 15.05)
    tau_h2 = 1.0 / (a2 + b2)
    h2inf = a2 / (a2 + b2)

    # INa activation (instantaneous) and inactivation
    minf = 1.0 / (1.0 + np.exp(-(v + 25.0) / 12.3))
    ah = 0.0024 / np.exp((v - 5.0) / 10.7)
    bh = 0.060 * vtrap(v + 23.0, 5.0)
    tau_h = 1.0 / (ah + bh)
    hinf = ah / (ah + bh)

    # IKv1.3
    an1 = 0.002 * vtrap(v + 14.0, 9.3)
    bn1 = 0.014 / np.exp((v + 54.0) / 6.0)
    tau_n1 = 1.0 / (an1 + bn1)
    n1inf = an1 / (an1 + bn1)

    # IKv3.1
    an3 = 1.8 * vtrap(v - 80.0, 12.0)
    bn3 = 0.095 / np.exp((v + 36.0) / 9.5)
    tau_n3 = 1.0 / (an3 + bn3)
    n3inf = an3 / (an3 + bn3)

    # ICa activation (instantaneous)
    ainf = 1.0 / (1.0 + np.exp(-(v + 2.8) / 5.0))

    # Im (M-current)
    nminf = 1.0 / (1.0 + np.exp(-(v + 25.0) / 11.0))
    tau_nm = 1.0 / (0.003 / np.exp(-(v + 78.0) / 19.0)
                    + 0.003 / np.exp((v + 78.0) / 19.0))

    return (h1inf, tau_h1, h2inf, tau_h2, minf, hinf, tau_h,
            n1inf, tau_n1, n3inf, tau_n3, ainf, nminf, tau_nm)

@njit(cache=True)
def run_model(T, dt, warmup, tc, D, Isom, seed,
              gh, f0, gm, gna, gkv1, gkv3, gsk, gca, gleak,
              ghA, f0A, gmA, gnaA, gkv1A, gkv3A, gskA, gcaA, gleakA,
              ena, ek, eca, eh, eleak,
              cm, cma, gamma, ca_r, area, d, kd, F, btot, ksk, gc):

    np.random.seed(seed)

    n_warm = int(warmup / dt)
    n_rec = int(T / dt)

    V = np.zeros(n_rec)
    VA = np.zeros(n_rec)
    CA = np.zeros(n_rec)
    ETA = np.zeros(n_rec)

    # sqrt(2*D*tc)/tc = sqrt(2*D/tc) is the Euler-Maruyama diffusion coefficient
    ou_amp = np.sqrt(2.0 * D / tc)

    v, va, ca, eta = -60.0, -60.0, ca_r, 0.0
    g0 = gating(v)
    h, n1, n3 = g0[5], g0[7], g0[9]
    mh1, mh2, nm = g0[0], g0[2], g0[12]
    hA, n1A, n3A, mh1A, mh2A, nmA = h, n1, n3, mh1, mh2, nm

    for i in range(n_warm + n_rec):

        if i >= n_warm:
            eta += (-eta / tc) * dt + ou_amp * np.sqrt(dt) * np.random.randn()

        gs = gating(v)
        ga = gating(va)

        # --- somatic currents ----------------------------------------------
        Ina = gna * gs[4] ** 3 * h * (v - ena)
        Ikv1 = gkv1 * n1 ** 4 * (v - ek)
        Ikv3 = gkv3 * n3 ** 2 * (v - ek)
        Im = gm * nm * (v - ek)
        Ica = gca * gs[11] ** 2 * (v - eca)
        Isk = gsk * (ca ** 5 / (ksk ** 5 + ca ** 5)) * (v - ek)
        Ilk = gleak * (v - eleak)
        Ih = gh * (f0 * mh1 + (1.0 - f0) * mh2) * (v - eh)

        # --- AIS currents ---------------------------------------------------
        InaA = gnaA * ga[4] ** 3 * hA * (va - ena)
        Ikv1A = gkv1A * n1A ** 4 * (va - ek)
        Ikv3A = gkv3A * n3A ** 2 * (va - ek)
        ImA = gmA * nmA * (va - ek)
        IcaA = gcaA * ga[11] ** 2 * (va - eca)
        IskA = gskA * (ca ** 5 / (ksk ** 5 + ca ** 5)) * (va - ek)
        IlkA = gleakA * (va - eleak)
        IhA = ghA * (f0A * mh1A + (1.0 - f0A) * mh2A) * (va - eh)

        # --- voltage equations ----------------------------------------------
        # eta is a current (pA), so it sits alongside Iapp inside the bracket.
        dv = (-(Ina + Ikv1 + Ikv3 + Ica + Isk + Ih + Im + Ilk) + Isom + eta
              + gc * (va - v)) / cm

        dva = (-(InaA + Ikv1A + Ikv3A + IcaA + IskA + IhA + ImA + IlkA)
               + gc * (v - va)) / cma

        dca = (1.0 + btot / kd) ** -1 * (-Ica / (2.0 * F * area * d)
                                         - gamma * (ca - ca_r))

        v += dt * dv
        va += dt * dva
        ca += dt * dca

        # --- exponential Euler for the gating variables ----------------------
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

        if i >= n_warm:
            j = i - n_warm
            V[j] = v
            VA[j] = va
            CA[j] = ca
            ETA[j] = eta

    t = np.arange(n_rec) * dt
    return t, V, VA, CA, ETA



P = dict(
    # --- soma (90%) ------------------------------------------------------
    cm=27.0,                                   # total 30 pF
    gh=9.0, f0=0.6,                            # gh total 10
    gm=4.5,                                    # total 5
    gna=106.2,                                 # total 118
    gkv1=18.0, gkv3=72.0,                      # totals 20, 80
    gsk=9.0, gca=5.4, gleak=3.6,               # totals 10, 6, 4
    area=2700.0,                               # total 3000

    # --- AIS (10%) -------------------------------------------------------
    cma=3.0,                                   # total 30 pF
    ghA=1.0, f0A=0.6,                          # gh total 10
    gmA=0.5,                                   # total 5
    gnaA=11.8,                                 # total 118
    gkv1A=2.0, gkv3A=8.0,                      # totals 20, 80
    gskA=0.0, gcaA=0.6, gleakA=0.4,            # totals 10, 6, 4

    # --- shared (intensive) ----------------------------------------------
    ena=49.0, ek=-88.0, eca=63.0, eh=-22.0, eleak=-60.0,
    gamma=0.01, ca_r=0.07,
    d=0.1, kd=0.1, F=0.0964853321,
    btot=92.0, ksk=0.8,

    # axial coupling: absolute, no area factor, same on both sides
    gc=10,
)

KAPPA = 0.9      # soma fraction of membrane, for converting totals only


def to_soma(total, kappa=KAPPA):
    return total * kappa


def to_total(somatic, kappa=KAPPA):
    return somatic / kappa


def sigma_to_D(sigma, tc, cm=27.0):

    return 0.5 * (cm * sigma) ** 2 * tc


def D_to_sigma(D, tc, cm=27.0):
    return np.sqrt(2.0 * D / tc) / cm


def noise_sd(D):
    return np.sqrt(D)


def simulate(T=30000.0, dt=0.01, warmup=3000.0,
             tc=1000.0, D=1.0e4, Iapp=0.0, seed=0,
             total_iapp=True, **overrides):
    p = dict(P)
    p.update(overrides)
    Isom = to_soma(Iapp) if total_iapp else Iapp
    return run_model(T, dt, warmup, tc, D, Isom, seed,
                     p["gh"], p["f0"], p["gm"], p["gna"], p["gkv1"], p["gkv3"],
                     p["gsk"], p["gca"], p["gleak"],
                     p["ghA"], p["f0A"], p["gmA"], p["gnaA"], p["gkv1A"],
                     p["gkv3A"], p["gskA"], p["gcaA"], p["gleakA"],
                     p["ena"], p["ek"], p["eca"], p["eh"], p["eleak"],
                     p["cm"], p["cma"], p["gamma"], p["ca_r"], p["area"],
                     p["d"], p["kd"], p["F"], p["btot"], p["ksk"], p["gc"])


def spike_times(t, V, thresh=0.0):
    up = np.where((V[:-1] < thresh) & (V[1:] >= thresh))[0]
    return t[up]


if __name__ == "__main__":
    tc, D = 10.0, 6.0

    t, V, VA, Ca, eta = simulate(T=30000.0, dt=0.01, tc=tc, D=D,
                                 Iapp=0.0, seed=1)

    sp = spike_times(t, V)
    print(f"tc = {tc:.0f} ms,  D = {D:.4g} pA^2/ms,  "
          f"noise SD = {noise_sd(D):.2f} pA  "
          f"(sigma = {D_to_sigma(D, tc):.4g} mV/ms)")
    print(f"spikes: {len(sp)}   mean rate: {1000.0*len(sp)/t[-1]:.2f} Hz")
    print(f"V range: {V.min():.1f} to {V.max():.1f} mV")
    print(f"[Ca2+]i range: {Ca.min():.3f} to {Ca.max():.3f} uM")

    fig, ax = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
    ax[0].plot(t / 1000, V, lw=0.5, color="darkred")
    ax[0].set_ylabel("V soma (mV)")
    ax[1].plot(t / 1000, Ca, lw=0.8, color="green")
    ax[1].set_ylabel(r"[Ca$^{2+}$]$_i$ ($\mu$M)")
    ax[2].plot(t / 1000, eta, lw=0.5, color="gray")
    ax[2].set_ylabel(r"OU noise $\eta$ (pA)")
    ax[2].set_xlabel("t (s)")
    fig.tight_layout()
    fig.savefig("pvin_single_run.png", dpi=150)
    print("saved pvin_single_run.png")