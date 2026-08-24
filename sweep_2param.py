#%%
import sys
import numpy as np
import matplotlib.pyplot as plt
from multiprocessing import Pool

from pvin_sde import simulate, spike_times, sigma_to_D, P, KAPPA

# ================================================================== CONFIG
PARAM_X = "btot"          # parameter on the x-axis
PARAM_Y = "gh"            # parameter on the y-axis

N_X = 20                   # grid resolution
N_Y = 20
N_TRIALS = 5              # repeats per grid point (different noise seeds)

T = 90000.0               # ms of recorded data per trial
DT = 0.01
WARMUP = 3000.0

TC = 100.0                 # OU correlation time (ms)
SIGMA = 0.05              # noise amplitude (mV/ms), converted to D internally
IAPP = 0.0                # whole-cell applied current (pA)


D = sigma_to_D(SIGMA, TC, P["cm"])

REPORT_TOTALS = False     # label axes with whole-cell totals instead of
                          # compartment values (only affects extensive params)


EXTENSIVE = {"cm", "gh", "gm", "gna", "gkv1", "gkv3", "gsk", "gca", "gleak",
             "area"}

DEFAULT_RANGES = {
    "btot": (25.0, 95.0),          # calcium buffer, intensive
    "gh": (0.0,20.0),             # compartment value; totals 0 - 20
    "gm": (0.0, 10.0),              # compartment value; totals 0 - 10
    "gna": (90.0, 160.0),
    "gsk": (0.0, 18.0),
    "gca": (2.0, 10.0),
    "gleak": (1.8, 7.2),
    "ksk": (0.4, 1.2),
    "gc": (0.01, 1.0),
    "f0": (0.0, 1.0),
}


def spike_metrics(t, V, dt):
    peaks = []
    dVdt = np.gradient(V, dt)
    up = np.where((V[:-1] < 0.0) & (V[1:] >= 0.0))[0]
    if len(up) == 0:
        return np.nan, np.nan, np.nan

    amps, widths, thrs = [], [], []
    win = int(3.0 / dt)                      # +/- 3 ms around each crossing
    for k in up:
        lo, hi = max(k - win, 0), min(k + win, len(V) - 1)
        seg = V[lo:hi]
        if len(seg) < 5:
            continue
        ip = lo + int(np.argmax(seg))
        peak = V[ip]

        # trough before the spike sets the baseline
        base = V[lo:ip].min() if ip > lo else V[lo]
        amps.append(peak - base)

        # half-width at the midpoint between base and peak
        half = 0.5 * (peak + base)
        a = ip
        while a > lo and V[a] > half:
            a -= 1
        b = ip
        while b < hi - 1 and V[b] > half:
            b += 1
        widths.append((b - a) * dt)

        # threshold: first crossing of dV/dt = 10 mV/ms on the upstroke
        seg_d = dVdt[lo:ip]
        idx = np.where(seg_d >= 10.0)[0]
        thrs.append(V[lo + idx[0]] if len(idx) else np.nan)

    if not amps:
        return np.nan, np.nan, np.nan
    return (float(np.nanmean(amps)),
            float(np.nanmean(widths)),
            float(np.nanmean(thrs)))


def rest_potential(V, dt):

    sub = V[V < -35.0]
    return float(np.median(sub)) if sub.size else np.nan


def one_run(args):
    i, j, trial, px, py = args
    seed = 10000 * i + 100 * j + trial
    over = {PARAM_X: px, PARAM_Y: py}
    t, V, VA, Ca, eta = simulate(T=T, dt=DT, warmup=WARMUP,
                                 tc=TC, D=D, Iapp=IAPP, seed=seed, **over)
    sp = spike_times(t, V)
    rate = 1000.0 * len(sp) / T
    amp, hw, thr = spike_metrics(t, V, DT)
    return (i, j, trial, rate, rest_potential(V, DT), float(Ca.mean()),
            amp, hw, thr)


def axis_values(name, n):
    lo, hi = DEFAULT_RANGES.get(
        name, (0.5 * P[name], 1.5 * P[name]))
    return np.linspace(lo, hi, n)


def label(name):
    nice = {"btot": r"$B_{tot}$", "gh": r"$g_h$", "gm": r"$g_m$",
            "gna": r"$g_{Na}$", "gsk": r"$g_{SK}$", "gca": r"$g_{Ca}$",
            "gleak": r"$g_{leak}$", "ksk": r"$k_{SK}$", "gc": r"$g_c$",
            "f0": r"$f_0$", "area": "area", "cm": r"$C_m$"}
    base = nice.get(name, name)
    if REPORT_TOTALS and name in EXTENSIVE:
        return base + " (total)"
    return base


# def main():
# global PARAM_X, PARAM_Y
if len(sys.argv) >= 3:
    PARAM_X, PARAM_Y = sys.argv[1], sys.argv[2]
for nm in (PARAM_X, PARAM_Y):
    if nm not in P:
        raise SystemExit(f"'{nm}' is not a model parameter. "
                         f"Options: {sorted(P)}")

xs = axis_values(PARAM_X, N_X)
ys = axis_values(PARAM_Y, N_Y)

print(f"sweeping {PARAM_Y} (y) vs {PARAM_X} (x)")
print(f"  x: {xs[0]:g} .. {xs[-1]:g}   ({N_X} points)")
print(f"  y: {ys[0]:g} .. {ys[-1]:g}   ({N_Y} points)")
print(f"  tc={TC:g} ms, sigma={SIGMA:g} mV/ms "
      f"-> D={D:.3g} pA^2/ms, SD={np.sqrt(D):.2f} pA")
print(f"  Iapp={IAPP:g} pA, {N_TRIALS} trials\n")

jobs = [(i, j, k, x, y)
        for i, x in enumerate(xs)
        for j, y in enumerate(ys)
        for k in range(N_TRIALS)]

shape = (N_X, N_Y, N_TRIALS)
out = {k: np.full(shape, np.nan) for k in
       ("rate", "rest", "ca", "amp", "hw", "thr")}

with Pool() as pool:
    for n, r in enumerate(pool.imap_unordered(one_run, jobs), 1):
        i, j, k, rate, rest, ca, amp, hw, thr = r
        out["rate"][i, j, k] = rate
        out["rest"][i, j, k] = rest
        out["ca"][i, j, k] = ca
        out["amp"][i, j, k] = amp
        out["hw"][i, j, k] = hw
        out["thr"][i, j, k] = thr
        print(f"  {n}/{len(jobs)}  {PARAM_X}={xs[i]:g} "
              f"{PARAM_Y}={ys[j]:g}  rate={rate:.2f} Hz", flush=True)

mean = {k: np.nanmean(v, axis=2) for k, v in out.items()}

fname = f"sweep_{PARAM_Y}_vs_{PARAM_X}"
np.savez(fname + ".npz", x=xs, y=ys, param_x=PARAM_X, param_y=PARAM_Y,
         tc=TC, sigma=SIGMA, D=D, Iapp=IAPP, **out)

xplot = xs / KAPPA if (REPORT_TOTALS and PARAM_X in EXTENSIVE) else xs
yplot = ys / KAPPA if (REPORT_TOTALS and PARAM_Y in EXTENSIVE) else ys
ext = [xplot[0], xplot[-1], yplot[0], yplot[-1]]

panels = [("rate", "Firing Rate (Hz)", "viridis"),
          ("rest", "Resting Potential (mV)", "magma"),
          ("ca", r"Mean [Ca$^{2+}$] ($\mu$M)", "hot"),
          ("amp", "Spike Amplitude (mV)", "hot"),
          ("hw", "Spike Half-Width (ms)", "magma"),
          ("thr", "Spike Threshold (mV)", "viridis")]

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for ax, (key, title, cmap) in zip(axes.ravel(), panels):
    im = ax.imshow(mean[key].T, origin="lower", aspect="auto",
                   extent=ext, cmap=cmap)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(label(PARAM_X))
    ax.set_ylabel(label(PARAM_Y))
    fig.colorbar(im, ax=ax)

fig.suptitle(f"{label(PARAM_Y)} vs {label(PARAM_X)}   "
             f"($t_c$={TC:g} ms, $\\sigma$={SIGMA:g} mV/ms, "
             f"$I_{{app}}$={IAPP:g} pA, n={N_TRIALS})", fontsize=12)
fig.tight_layout()
fig.savefig(fname + ".png", dpi=150, bbox_inches="tight")
print(f"\nsaved {fname}.npz and {fname}.png")

plt.show()


