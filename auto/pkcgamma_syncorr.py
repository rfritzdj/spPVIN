"""
Dorsal horn microcircuit: Ab afferent -> PVIN -| PKCgamma.
RUN + SAVE only -- plotting lives in plot_circuit.py.

Conditions swept over Ab input frequency:
    intact PVIN   (gh = 10 nS whole-cell)
    impaired PVIN (gh = 0)
    no PVIN       (feed-forward inhibition removed)

PVIN model conventions now match pvin.ode / pvin_sde.py:
  * UN-NORMALISED: soma carries 90% of every extensive quantity, AIS 10%.
    cm = 27 pF, cma = 3 pF, area = 2700 um^2; gc is absolute and bare on
    BOTH sides, with the coupling term inside the /Cm division.
  * gna = 118 nS whole-cell.
  * OU noise in the Longtin form, d(eta)/dt = (1/tc)[-eta + sqrt(2*D*tc)*xi],
    eta a current in pA, stationary SD = sqrt(D).

Output: circuit_results.npz
"""

#%% ------------------------------------------------------------ CONFIG
import time
import numpy as np

try:
    from numba import njit
    HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False

    def njit(*a, **k):
        if a and callable(a[0]):
            return a[0]
        return lambda f: f

F_AB_VALS = np.arange(0.0, 16.0, 1.0)     # Ab input frequencies (Hz)
N_TRIALS = 50
DT = 0.04                                  # ms
T_REST1, T_STIM, T_REST2 = 1000.0, 1000.0, 500.0
T_WARMUP = 1000.0

# --- noise (Longtin form) ---------------------------------------------
TC = 100.0            # correlation time (ms)
SIGMA = 0.0           # mV/ms; 0 disables noise.  Converted to D below.
CM_SOMA = 27.0

GH_INTACT = 10.0      # whole-cell nS
GH_IMPAIRED = 0.0

# --- PKCgamma soma geometry -------------------------------------------
# 20 x 20 um -> area ~1257 um^2 -> Cm ~12.6 pF at 1 uF/cm^2, appropriate for
# a small lamina II interneuron.
PKCG_L, PKCG_D = 20.0, 20.0

# --- synaptic weights (nS) --------------------------------------------
# Lumped over the Ab fibre population, not unitary synaptic conductances.
W_AMPA_PVIN, W_NMDA_PVIN = 2.0, 3.0
W_AMPA_PKCG, W_NMDA_PKCG = 5.5, 2.0
W_EXC_PKCG = 1.0          # scales both PKCgamma excitatory weights
W_GLY, W_GABA = 5.32, 10.0

OUTFILE = "circuit_results.npz"
SEED_BASE = 20240101


def sigma_to_D(sigma, tc, cm=CM_SOMA):
    """sigma [mV/ms] -> D [pA^2/ms]; stationary SD is sqrt(D) pA."""
    return 0.5 * (cm * sigma) ** 2 * tc


D_NOISE = sigma_to_D(SIGMA, TC)

KAPPA = 0.9           # used only to split whole-cell values below
GC = 10.0             # axial soma<->AIS conductance (nS), absolute.

# whole-cell PVIN parameters; the split happens in build_pvin_params()
PVIN_TOTALS = dict(
    gh=10.0, f0=0.6, gm=5.0, gna=118.0, gkv1=20.0, gkv3=80.0,
    gsk=10.0, gca=6.0, gleak=4.0, cm=30.0, area=3000.0,
)


def build_pvin_params(gh_total):
    """Whole-cell values -> the compartment values the integrator uses."""
    k = KAPPA
    t = dict(PVIN_TOTALS)
    t["gh"] = gh_total
    p = {}
    for name in ("gh", "gm", "gna", "gkv1", "gkv3", "gsk", "gca", "gleak"):
        p[name] = t[name] * k
        p[name + "A"] = t[name] * (1.0 - k)
    p["cm"] = t["cm"] * k             # 27 pF
    p["cma"] = t["cm"] * (1.0 - k)    # 3 pF
    p["area"] = t["area"] * k         # 2700 um^2, matching the somatic Ica
    p["f0"] = p["f0A"] = t["f0"]      # intensive: not scaled
    p["gc"] = GC                      # absolute, bare on both sides
    return p


#%% ------------------------------------------------------------ PVIN model
@njit(cache=True)
def vtrap(x, y):
    """Safe x/(1-exp(-x/y)) at the removable singularity x = 0."""
    if abs(x / y) < 1e-6:
        return y * (1.0 - x / (2.0 * y))
    return x / (1.0 - np.exp(-x / y))


@njit(cache=True)
def pvin_gating(vin):
    v = min(max(vin, -150.0), 100.0)

    # Ih slow.
    a1 = -0.00292 * vtrap(v + 152.397, -24.22)
    b1 = 0.02800 * vtrap(v - 38.357, 17.80)
    tauh1 = 1.0 / (a1 + b1)
    h1inf = a1 / (a1 + b1)

    # Ih fast
    a2 = -0.00318 * vtrap(v + 220.126, -26.00)
    b2 = 0.02160 * vtrap(v - 49.305, 15.05)
    tauh2 = 1.0 / (a2 + b2)
    h2inf = a2 / (a2 + b2)

    minf = 1.0 / (1.0 + np.exp(-(v + 25.0) / 12.3))
    ah = 0.0024 / np.exp((v - 5.0) / 10.7)
    bh = 0.060 * vtrap(v + 23.0, 5.0)
    tauh = 1.0 / (ah + bh)
    hinf = ah / (ah + bh)

    an1 = 0.002 * vtrap(v + 14.0, 9.3)
    bn1 = 0.014 / np.exp((v + 54.0) / 6.0)
    taun1 = 1.0 / (an1 + bn1)
    n1inf = an1 / (an1 + bn1)

    an3 = 1.8 * vtrap(v - 80.0, 12.0)
    bn3 = 0.095 / np.exp((v + 36.0) / 9.5)
    taun3 = 1.0 / (an3 + bn3)
    n3inf = an3 / (an3 + bn3)

    ainf = 1.0 / (1.0 + np.exp(-(v + 2.8) / 5.0))
                                                                                                                                                                                                                                                                                                                                                                                          
    m2inf = 1.0 / (1.0 + np.exp(-(v + 25.0) / 11.0))
    taum = 1.0 / (0.003 / np.exp(-(v + 78.0) / 19.0)
                  + 0.003 / np.exp((v + 78.0) / 19.0))

    return (h1inf, tauh1, h2inf, tauh2, minf, hinf, tauh,
            n1inf, taun1, n3inf, taun3, ainf, m2inf, taum)


@njit(cache=True)
def pvin_ode(v, vais, ca, h, n1, n3, mh1, mh2, nm,
             hA, n1A, n3A, mh1A, mh2A, nmA,
             eta, g_exc_nS,
             gh, f0, gm, gna, gkv1, gkv3, gsk, gca, gleak,
             ghA, f0A, gmA, gnaA, gkv1A, gkv3A, gskA, gcaA, gleakA,
             ena, ek, eca, eh, eleak,
             cm, cma, gamma, ca2r, area, d, kd, F, cabuffer, ksk, gc):

    (h1inf, tauh1, h2inf, tauh2, minf, hinf, tauh, n1inf, taun1,
     n3inf, taun3, ainf, m2inf, taum) = pvin_gating(v)
    (h1infA, tauh1A, h2infA, tauh2A, minfA, hinfA, tauhA, n1infA, taun1A,
     n3infA, taun3A, ainfA, m2infA, taumA) = pvin_gating(vais)

    Ina = gna * minf ** 3 * h * (v - ena)
    Ikv1 = gkv1 * n1 ** 4 * (v - ek)
    Ikv3 = gkv3 * n3 ** 2 * (v - ek)
    Im = gm * nm * (v - ek)
    Ica = gca * ainf ** 2 * (v - eca)
    Isk = gsk * (ca ** 5 / (ksk ** 5 + ca ** 5)) * (v - ek)
    Ileak = gleak * (v - eleak)
    Ih = gh * (f0 * mh1 + (1.0 - f0) * mh2) * (v - eh)

    InaA = gnaA * minfA ** 3 * hA * (vais - ena)
    Ikv1A = gkv1A * n1A ** 4 * (vais - ek)
    Ikv3A = gkv3A * n3A ** 2 * (vais - ek)
    ImA = gmA * nmA * (vais - ek)
    IcaA = gcaA * ainfA ** 2 * (vais - eca)
    IskA = gskA * (ca ** 5 / (ksk ** 5 + ca ** 5)) * (vais - ek)
    IleakA = gleakA * (vais - eleak)
    IhA = ghA * (f0A * mh1A + (1.0 - f0A) * mh2A) * (vais - eh)

    # synaptic current recomputed from THIS stage's voltage (Eexc = 0 mV)
    I_syn = -g_exc_nS * (v - 0.0)

    # coupling inside the /cm division; eta is a current in pA
    dv = (-(Ina + Ikv1 + Ikv3 + Ica + Isk + Ih + Im + Ileak)
          + I_syn + eta + gc * (vais - v)) / cm
    dvais = (-(InaA + Ikv1A + Ikv3A + IcaA + IskA + IhA + ImA + IleakA)
             + gc * (v - vais)) / cma

    dca = (1.0 / (1.0 + cabuffer / kd)) * (-Ica / (2.0 * F * area * d)
                                           - gamma * (ca - ca2r))

    return (dv, dvais, dca,
            (hinf - h) / tauh, (n1inf - n1) / taun1, (n3inf - n3) / taun3,
            (h1inf - mh1) / tauh1, (h2inf - mh2) / tauh2, (m2inf - nm) / taum,
            (hinfA - hA) / tauhA, (n1infA - n1A) / taun1A,
            (n3infA - n3A) / taun3A, (h1infA - mh1A) / tauh1A,
            (h2infA - mh2A) / tauh2A, (m2infA - nmA) / taumA)


#%% ------------------------------------------------------------ PKCg model
@njit(cache=True)
def vtrap_pkcg(x, y):
    """x/(exp(x/y) - 1): the OPPOSITE sign convention to vtrap above.
    Do not conflate the two."""
    if abs(x / y) < 1e-6:
        return y * (1.0 - x / (2.0 * y))
    return x / (np.exp(x / y) - 1.0)


@njit(cache=True)
def gate_IBNa(v):
    ma = 0.182 * vtrap_pkcg(-(v - 7.0 + 35.0), 9.0)
    mb = 0.124 * vtrap_pkcg((v - 7.0 + 35.0), 9.0)
    minf = ma / (ma + mb)
    mtau = 1.0 / (ma + mb)
    hinf = 1.0 / (1.0 + np.exp((v + 75.0 - 11.0) / 9.0))
    ha = 0.061 * vtrap_pkcg(-(v - 13.0 + 48.0), 3.0) + 0.0166
    hb = 0.0018 * vtrap_pkcg((v - 13.0 + 84.0), 18.0)
    return minf, mtau, hinf, 1.0 / (ha + hb)


@njit(cache=True)
def gate_INa(v, celsius):
    tadj = 3.0 ** ((celsius - 36.0) / 10.0)
    v2 = v - (-63.0)
    vh = -2.0
    ma = 0.32 * vtrap_pkcg(13.0 - v2, 4.0)
    mb = 0.28 * vtrap_pkcg(v2 - 40.0, 5.0)
    ha = 0.128 * np.exp((17.0 - v2 - vh) / 18.0)
    hb = 4.0 / (1.0 + np.exp((40.0 - v2 - vh) / 5.0))
    return (ma / (ma + mb), 1.0 / (ma + mb) / tadj,
            ha / (ha + hb), 1.0 / (ha + hb) / tadj)


@njit(cache=True)
def gate_IK(v, celsius):
    tadj = 3.0 ** ((celsius - 36.0) / 10.0)
    v2 = v - (-50.2)
    na = 0.032 * vtrap_pkcg(15.0 - v2, 5.0)
    nb = 0.5 * np.exp((10.0 - v2) / 40.0)
    return na / (na + nb), 1.0 / (na + nb) / tadj


@njit(cache=True)
def gate_IA(v, celsius):
    vhalfn, vhalfl, vhalfm, vhalfk = -45.0, -67.0, -76.0, -15.0
    a0l, a0n = 0.023, 0.04
    zetan, zetal, gmn, gml, zetam, zetak = -3.0, 2.0, 0.45, 1.0, 4.0, -0.4
    q10 = 3.0 ** ((celsius - 30.0) / 10.0)
    FRT = 9.648e4 / (8.315 * (273.16 + celsius))
    alpn = np.exp(1e-3 * zetan * (v - vhalfn) * FRT)
    alpk = np.exp(1e-3 * zetak * (v - vhalfk) * FRT)
    betn = np.exp(1e-3 * zetan * gmn * (v - vhalfn) * FRT)
    alpl = np.exp(1e-3 * zetal * (v - vhalfl) * FRT)
    alpm = np.exp(1e-3 * zetam * (v - vhalfm) * FRT)
    betl = np.exp(1e-3 * zetal * gml * (v - vhalfl) * FRT)
    return (1.0 / (1.0 + alpk) * 1.2,
            betn / (q10 * a0n * (1.0 + alpn)) * 0.1,
            1.0 / (1.0 + alpm),
            betl / (q10 * a0l * (1.0 + alpl)) * 1.2)


@njit(cache=True)
def gate_IKDR(v):
    na = 0.035 * vtrap_pkcg(-v - 15.0, 9.0)
    nb = 0.014 * np.exp((-v + 12.0) / 46.0)
    ha = 0.0083 * (1.0 / (np.exp((v + 20.0) / 10.0) + 1.0) + 1.0)
    hb = 0.0083 / (np.exp((-v - 20.0) / 10.0) + 1.0)
    return (na / (na + nb), 1.0 / (na + nb),
            ha / (ha + hb), 1.0 / (ha + hb))


@njit(cache=True)
def nmda_mgblock(v, mg):
    return 1.0 / (1.0 + (mg / 3.57) * np.exp(-0.062 * v))


@njit(cache=True)
def pkcg_ode(V, mBNa, hBNa, mNa, hNa, nK, nA, lA, nKDR, hKDR, ca,
             g_ampa_nS, g_nmda_nS, g_inh_nS, celsius, area_um2):
    ENa, EK, Eleak, Eexc, Einh = 50.0, -70.0, -65.0, 0.0, -70.0
    gbna, gna, gk, gka, gkdr, gleak = 0.1625, 85.48, 4.3, 10.9, 3.111, 0.96

    IBNa = gbna * mBNa ** 3 * hBNa * (V - ENa)
    INa = gna * mNa ** 3 * hNa * (V - ENa)
    IK = gk * nK ** 4 * (V - EK)
    IA = gka * nA * lA * (V - EK)
    IKDR = gkdr * nKDR ** 4 * hKDR * (V - EK)
    Ileak = gleak * (V - Eleak)

    # Calculate synaptic currents individually 
    I_ampa_pA = g_ampa_nS * (V - Eexc)
    I_nmda_pA = g_nmda_nS * (V - Eexc)
    I_syn_pA = I_ampa_pA + I_nmda_pA + g_inh_nS * (V - Einh)
    
    # Total synaptic current mapped to density for the voltage equation
    I_density = (-I_syn_pA) / area_um2 * 100.0

    dV = (-IBNa - INa - IK - IA - IKDR - Ileak + I_density) / 1.0

    # --- Calcium Dynamics ---
    # Fractional Ca2+ currents: 3% for AMPA, 10% for NMDA
    I_Ca_syn_pA = 0.03 * I_ampa_pA + 0.10 * I_nmda_pA
    
    # Generic buffering parameters
    gamma_ca = 0.01       # decay rate
    ca_r = 0.07           # resting Ca2+ concentration (uM)
    d_depth = 0.1         # shell depth (um)
    kd = 0.1              # buffer dissociation constant
    btot = 92.0           # total buffer concentration
    F = 0.0964853321      # Faraday's constant adjustment
    
    # Ca2+ differential equation
    dca = (1.0 / (1.0 + btot / kd)) * (-I_Ca_syn_pA / (2.0 * F * area_um2 * d_depth) 
                                       - gamma_ca * (ca - ca_r))

    mi_b, mt_b, hi_b, ht_b = gate_IBNa(V)
    mi_n, mt_n, hi_n, ht_n = gate_INa(V, celsius)
    ni_k, nt_k = gate_IK(V, celsius)
    ni_a, nt_a, li_a, lt_a = gate_IA(V, celsius)
    ni_d, nt_d, hi_d, ht_d = gate_IKDR(V)

    return (dV, (mi_b - mBNa) / mt_b, (hi_b - hBNa) / ht_b,
            (mi_n - mNa) / mt_n, (hi_n - hNa) / ht_n,
            (ni_k - nK) / nt_k, (ni_a - nA) / nt_a, (li_a - lA) / lt_a,
            (ni_d - nKDR) / nt_d, (hi_d - hKDR) / ht_d, dca)


#%% ------------------------------------------------------------ synapses
@njit(cache=True)
def factor_syn(dtau, rtau):
    if rtau >= dtau:
        return 1.0
    tp = np.log(rtau / dtau) / (1.0 / dtau - 1.0 / rtau)
    return np.exp(tp / dtau) * dtau / (dtau - rtau)


@njit(cache=True)
def poisson_spikes(f_Hz, n, dt):
    p = f_Hz * dt * 1e-3
    s = np.zeros(n, dtype=np.bool_)
    for i in range(n):
        if np.random.rand() < p:
            s[i] = True
    return s


@njit(cache=True)
def build_gsyn(spikes, n, dt, w, rtau, dtau):
    f = factor_syn(dtau, rtau)
    g = np.zeros(n)
    for i in range(n):
        if spikes[i]:
            for j in range(i, n):
                tt = (j - i) * dt
                if tt > 5.0 * dtau:
                    break
                g[j] += w * f * (-np.exp(-tt / rtau) + np.exp(-tt / dtau))
    return g


@njit(cache=True)
def inhib_conductance(t_now, st, n_sp, w_gly, r_gly, d_gly,
                      w_gaba, r_gaba, d_gaba):
    g_gly = 0.0
    g_gaba = 0.0
    f_gly = factor_syn(d_gly, r_gly)
    f_gaba = factor_syn(d_gaba, r_gaba)
    n_recent = min(n_sp, 200)
    for k in range(n_recent):
        dts = t_now - st[n_sp - n_recent + k]
        if 0.0 < dts < 5.0 * d_gly:
            g_gly += w_gly * f_gly * (-np.exp(-dts / r_gly)
                                      + np.exp(-dts / d_gly))
        if 0.0 < dts < 5.0 * d_gaba:
            g_gaba += w_gaba * f_gaba * (-np.exp(-dts / r_gaba)
                                         + np.exp(-dts / d_gaba))
    return g_gly, g_gaba


#%% ------------------------------------------------------------ integrators
@njit(cache=True)
def rk4_pvin(state, eta, g_exc, dt, P):
    v, va, ca, h, n1, n3, mh1, mh2, nm, hA, n1A, n3A, mh1A, mh2A, nmA = state

    k1 = pvin_ode(v, va, ca, h, n1, n3, mh1, mh2, nm,
                  hA, n1A, n3A, mh1A, mh2A, nmA, eta, g_exc,
                  P[0], P[1], P[2], P[3], P[4], P[5], P[6], P[7], P[8],
                  P[9], P[10], P[11], P[12], P[13], P[14], P[15], P[16], P[17],
                  P[18], P[19], P[20], P[21], P[22],
                  P[23], P[24], P[25], P[26], P[27], P[28], P[29], P[30],
                  P[31], P[32], P[33])
    s2 = np.empty(15)
    for i in range(15):
        s2[i] = state[i] + 0.5 * dt * k1[i]
    k2 = pvin_ode(s2[0], s2[1], s2[2], s2[3], s2[4], s2[5], s2[6], s2[7],
                  s2[8], s2[9], s2[10], s2[11], s2[12], s2[13], s2[14],
                  eta, g_exc,
                  P[0], P[1], P[2], P[3], P[4], P[5], P[6], P[7], P[8],
                  P[9], P[10], P[11], P[12], P[13], P[14], P[15], P[16], P[17],
                  P[18], P[19], P[20], P[21], P[22],
                  P[23], P[24], P[25], P[26], P[27], P[28], P[29], P[30],
                  P[31], P[32], P[33])
    s3 = np.empty(15)
    for i in range(15):
        s3[i] = state[i] + 0.5 * dt * k2[i]
    k3 = pvin_ode(s3[0], s3[1], s3[2], s3[3], s3[4], s3[5], s3[6], s3[7],
                  s3[8], s3[9], s3[10], s3[11], s3[12], s3[13], s3[14],
                  eta, g_exc,
                  P[0], P[1], P[2], P[3], P[4], P[5], P[6], P[7], P[8],
                  P[9], P[10], P[11], P[12], P[13], P[14], P[15], P[16], P[17],
                  P[18], P[19], P[20], P[21], P[22],
                  P[23], P[24], P[25], P[26], P[27], P[28], P[29], P[30],
                  P[31], P[32], P[33])
    s4 = np.empty(15)
    for i in range(15):
        s4[i] = state[i] + dt * k3[i]
    k4 = pvin_ode(s4[0], s4[1], s4[2], s4[3], s4[4], s4[5], s4[6], s4[7],
                  s4[8], s4[9], s4[10], s4[11], s4[12], s4[13], s4[14],
                  eta, g_exc,
                  P[0], P[1], P[2], P[3], P[4], P[5], P[6], P[7], P[8],
                  P[9], P[10], P[11], P[12], P[13], P[14], P[15], P[16], P[17],
                  P[18], P[19], P[20], P[21], P[22],
                  P[23], P[24], P[25], P[26], P[27], P[28], P[29], P[30],
                  P[31], P[32], P[33])

    out = np.empty(15)
    for i in range(15):
        out[i] = state[i] + (dt / 6.0) * (k1[i] + 2 * k2[i]
                                          + 2 * k3[i] + k4[i])
    return out


@njit(cache=True)
def rk4_pkcg(state, g_ampa, g_nmda, g_inh, dt, celsius, area_um2):
    k1 = pkcg_ode(state[0], state[1], state[2], state[3], state[4],
                  state[5], state[6], state[7], state[8], state[9], state[10],
                  g_ampa, g_nmda, g_inh, celsius, area_um2)
    s2 = np.empty(11)
    for i in range(11):
        s2[i] = state[i] + 0.5 * dt * k1[i]
    k2 = pkcg_ode(s2[0], s2[1], s2[2], s2[3], s2[4], s2[5], s2[6], s2[7],
                  s2[8], s2[9], s2[10], g_ampa, g_nmda, g_inh, celsius, area_um2)
    s3 = np.empty(11)
    for i in range(11):
        s3[i] = state[i] + 0.5 * dt * k2[i]
    k3 = pkcg_ode(s3[0], s3[1], s3[2], s3[3], s3[4], s3[5], s3[6], s3[7],
                  s3[8], s3[9], s3[10], g_ampa, g_nmda, g_inh, celsius, area_um2)
    s4 = np.empty(11)
    for i in range(11):
        s4[i] = state[i] + dt * k3[i]
    k4 = pkcg_ode(s4[0], s4[1], s4[2], s4[3], s4[4], s4[5], s4[6], s4[7],
                  s4[8], s4[9], s4[10], g_ampa, g_nmda, g_inh, celsius, area_um2)
    out = np.empty(11)
    for i in range(11):
        out[i] = state[i] + (dt / 6.0) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i])
    return out


@njit(cache=True)
def warmup(P, tc, D, dt, t_warm, seed):
    np.random.seed(seed)
    state = np.array([-60.0, -60.0, 0.07,
                      0.5, 0.5, 0.5, 0.5, 0.5, 0.5,
                      0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    eta = 0.0
    amp = np.sqrt(2.0 * D / tc) if D > 0.0 else 0.0
    for _ in range(int(t_warm / dt)):
        if amp > 0.0:
            eta += (-eta / tc) * dt + amp * np.sqrt(dt) * np.random.randn()
        state = rk4_pvin(state, eta, 0.0, dt, P)
    return state, eta


@njit(cache=True)
def run_trial(f_ab, P, tc, D, dt,
              t1, t2, t3, ic_state, ic_eta,
              w_ampa_pv, w_nmda_pv, w_ampa_pk, w_nmda_pk, w_gly, w_gaba,
              r_ampa, d_ampa, r_nmda, d_nmda,
              r_gly, d_gly, r_gaba, d_gaba, seed, pkcg_area):

    np.random.seed(seed)
    n1_ = int(t1 / dt)
    n2_ = int(t2 / dt)
    n3_ = int(t3 / dt)
    N = n1_ + n2_ + n3_

    g_ampa_pv = build_gsyn(poisson_spikes(f_ab, n2_, dt), n2_, dt,
                           w_ampa_pv, r_ampa, d_ampa)
    g_nmda_pv = build_gsyn(poisson_spikes(f_ab, n2_, dt), n2_, dt,
                           w_nmda_pv, r_nmda, d_nmda)
    g_ampa_pk = build_gsyn(poisson_spikes(f_ab, n2_, dt), n2_, dt,
                           w_ampa_pk, r_ampa, d_ampa)
    g_nmda_pk = build_gsyn(poisson_spikes(f_ab, n2_, dt), n2_, dt,
                           w_nmda_pk, r_nmda, d_nmda)

    V_pv = np.zeros(N)
    V_pk = np.zeros(N)
    sp_pv = np.zeros(N, dtype=np.bool_)
    sp_pk = np.zeros(N, dtype=np.bool_)

    state = ic_state.copy()
    eta = ic_eta
    amp = np.sqrt(2.0 * D / tc) if D > 0.0 else 0.0

    celsius = 23.0
    Vp = -65.0
    mi_b, _, hi_b, _ = gate_IBNa(Vp)
    mi_n, _, hi_n, _ = gate_INa(Vp, celsius)
    ni_k, _ = gate_IK(Vp, celsius)
    ni_a, _, li_a, _ = gate_IA(Vp, celsius)
    ni_d, _, hi_d, _ = gate_IKDR(Vp)
    
    # ADDED: Ca_r initial value (0.07) at the end of the array to make it 11 elements
    pk = np.array([Vp, mi_b, hi_b, mi_n, hi_n, ni_k, ni_a, li_a, ni_d, hi_d, 0.07])

    st = np.zeros(50000)
    n_sp = 0
    pv_above = False
    pk_above = False
    thr = -20.0

    V_pv[0] = state[0]
    V_pk[0] = pk[0]

    for i in range(N - 1):
        t_now = i * dt

        if n1_ <= i < n1_ + n2_:
            j = i - n1_
            ge_pv = g_ampa_pv[j] + g_nmda_pv[j] * nmda_mgblock(state[0], 1.0)
            
            # SPLIT the conductances here instead of lumping them into ge_pk
            g_ampa_pk_now = g_ampa_pk[j]
            g_nmda_pk_now = g_nmda_pk[j] * nmda_mgblock(pk[0], 1.0)
        else:
            ge_pv = 0.0
            g_ampa_pk_now = 0.0
            g_nmda_pk_now = 0.0

        g_gly, g_gaba = inhib_conductance(t_now, st, n_sp,
                                          w_gly, r_gly, d_gly,
                                          w_gaba, r_gaba, d_gaba)

        if amp > 0.0:
            eta += (-eta / tc) * dt + amp * np.sqrt(dt) * np.random.randn()

        state = rk4_pvin(state, eta, ge_pv, dt, P)
        
        # PASS the unlumped conductances into the updated integrator
        pk = rk4_pkcg(pk, g_ampa_pk_now, g_nmda_pk_now, g_gly + g_gaba, dt, celsius, pkcg_area)

        V_pv[i + 1] = state[0]
        V_pk[i + 1] = pk[0]

        if state[0] >= thr:
            if not pv_above:
                sp_pv[i + 1] = True
                if n_sp < len(st):
                    st[n_sp] = (i + 1) * dt
                    n_sp += 1
            pv_above = True
        else:
            pv_above = False

        if pk[0] >= thr:
            if not pk_above:
                sp_pk[i + 1] = True
            pk_above = True
        else:
            pk_above = False

    return V_pv, V_pk, sp_pv, sp_pk


#%% ------------------------------------------------------------ driver
def pack_params(p):
    """Flatten the parameter dict into the fixed-order array pvin_ode wants."""
    return np.array([
        p["gh"], p["f0"], p["gm"], p["gna"], p["gkv1"], p["gkv3"],
        p["gsk"], p["gca"], p["gleak"],
        p["ghA"], p["f0A"], p["gmA"], p["gnaA"], p["gkv1A"], p["gkv3A"],
        p["gskA"], p["gcaA"], p["gleakA"],
        49.0, -88.0, 63.0, -22.0, -60.0,          # ena ek eca eh eleak
        p["cm"], p["cma"], 0.01, 0.07, p["area"],  # cm cma gamma ca2r area
        0.1, 0.1, 0.0964853321, 92.0, 0.8,         # d kd F cabuffer ksk
        p["gc"],
    ])


def run_condition(gh_total, no_pvin, seeds, label):
    p = build_pvin_params(gh_total)
    P = pack_params(p)

    print(f"  {label}: warmup ({T_WARMUP:g} ms)...", flush=True)
    ic_state, ic_eta = warmup(P, TC, max(D_NOISE, 1e-30), DT,
                              T_WARMUP, int(seeds[0]))
    print(f"    rest: V = {ic_state[0]:.2f} mV, "
          f"V_AIS = {ic_state[1]:.2f} mV, Ca = {ic_state[2]:.3f} uM")

    w = dict(ampa_pv=0.0 if no_pvin else W_AMPA_PVIN,
             nmda_pv=0.0 if no_pvin else W_NMDA_PVIN,
             ampa_pk=W_AMPA_PKCG * W_EXC_PKCG,
             nmda_pk=W_NMDA_PKCG * W_EXC_PKCG,
             gly=0.0 if no_pvin else W_GLY,
             gaba=0.0 if no_pvin else W_GABA)

    n1_ = int(T_REST1 / DT)
    n2_ = int(T_STIM / DT)
    f_pv = np.zeros((len(F_AB_VALS), len(seeds)))
    f_pk = np.zeros((len(F_AB_VALS), len(seeds)))

    for i, f_ab in enumerate(F_AB_VALS):
        for j, sd in enumerate(seeds):
            V_pv, V_pk, sp_pv, sp_pk = run_trial(
                f_ab, P, TC, max(D_NOISE, 1e-30), DT,
                T_REST1, T_STIM, T_REST2, ic_state, ic_eta,
                w["ampa_pv"], w["nmda_pv"], w["ampa_pk"], w["nmda_pk"],
                w["gly"], w["gaba"],
                0.1, 5.0, 2.0, 100.0, 0.1, 10.0, 0.1, 20.0, int(sd),
                PKCG_L * PKCG_D * np.pi)
            f_pv[i, j] = sp_pv[n1_:n1_ + n2_].sum() / (T_STIM / 1000.0)
            f_pk[i, j] = sp_pk[n1_:n1_ + n2_].sum() / (T_STIM / 1000.0)
        print(f"    f_Ab = {f_ab:4.1f} Hz -> PVIN {f_pv[i].mean():6.2f} Hz, "
              f"PKCg {f_pk[i].mean():5.2f} Hz", flush=True)

    return f_pv, f_pk


if __name__ == "__main__":
    rng = np.random.default_rng(SEED_BASE)
    seeds = rng.integers(0, 1_000_000, size=N_TRIALS)

    print(f"noise: tc = {TC:g} ms, sigma = {SIGMA:g} mV/ms -> "
          f"D = {D_NOISE:.4g} pA^2/ms, SD = {np.sqrt(D_NOISE):.2f} pA")
    print(f"grid: {len(F_AB_VALS)} frequencies x {N_TRIALS} paired seeds")
    if not HAVE_NUMBA:
        print("NOTE: numba unavailable -- this will be very slow.")

    t0 = time.time()
    out = {}
    out["intact"] = run_condition(GH_INTACT, False, seeds, "intact PVIN")
    out["impaired"] = run_condition(GH_IMPAIRED, False, seeds, "impaired PVIN")
    out["nopvin"] = run_condition(GH_INTACT, True, seeds, "no PVIN")
    print(f"total {time.time() - t0:.1f} s")

    if out["nopvin"][1].max() == 0.0:
        print("\nWARNING: PKCgamma never fired even with inhibition removed, "
              "so all PKCgamma rates are 0.\n"
              "         Raise W_EXC_PKCG until the no-PVIN condition reaches "
              "a sensible rate,\n"
              "         then rerun all three conditions with that value.")

    np.savez(OUTFILE,
             f_ab=F_AB_VALS, n_trials=N_TRIALS, seeds=seeds,
             tc=TC, sigma=SIGMA, D=D_NOISE,
             gh_intact=GH_INTACT, gh_impaired=GH_IMPAIRED,
             dt=DT, t_rest1=T_REST1, t_stim=T_STIM, t_rest2=T_REST2,
             intact_pvin=out["intact"][0], intact_pkcg=out["intact"][1],
             impaired_pvin=out["impaired"][0], impaired_pkcg=out["impaired"][1],
             nopvin_pvin=out["nopvin"][0], nopvin_pkcg=out["nopvin"][1])
    print(f"saved {OUTFILE}")