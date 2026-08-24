#%%
import numpy as np
import matplotlib
# matplotlib.use("Agg")
import matplotlib.pyplot as plt
from multiprocessing import Pool

from pvin_sde import simulate, spike_times, sigma_to_D, P

# ---------------------------------------------------------------- sweep grid
TC_VALUES = np.array([1.0, 10.0, 100.0])                  # ms
# SIGMA_VALUES = np.array([0.1, 0.25, 0.5, 0.75,
#                          1.0, 1.5, 2.0, 3.0])           # mV/ms
SIGMA_VALUES = np.arange(0,0.11,0.01)

N_TRIALS = 10
T = 90000.0          # ms of recorded data per trial
DT = 0.01
WARMUP = 1000.0
IAPP = 0.0


def one_run(args):
    i, j, trial, sigma, tc = args
    D = sigma_to_D(sigma, tc, P["cm"])
    seed = 1000 * i + 10 * j + trial
    t, V, VA, Ca, eta = simulate(T=T, dt=DT, warmup=WARMUP,
                                 tc=tc, D=D, Iapp=IAPP, seed=seed)
    sp = spike_times(t, V)
    rate = 1000.0 * len(sp) / T
    # coefficient of variation of the ISIs: >1 indicates bursty, irregular firing
    if len(sp) > 3:
        isi = np.diff(sp)
        cv = isi.std() / isi.mean()
    else:
        cv = np.nan
    # keep the first trial's trace for plotting, subsampled to 1 kHz
    trace = V[::int(1.0 / DT)].astype(np.float32) if trial == 0 else None
    return i, j, trial, rate, cv, trace


def main():
    jobs = [(i, j, k, s, tc)
            for i, s in enumerate(SIGMA_VALUES)
            for j, tc in enumerate(TC_VALUES)
            for k in range(N_TRIALS)]

    rates = np.full((len(SIGMA_VALUES), len(TC_VALUES), N_TRIALS), np.nan)
    cvs = np.full_like(rates, np.nan)
    traces = {}

    with Pool() as pool:
        for n, (i, j, k, rate, cv, trace) in enumerate(
                pool.imap_unordered(one_run, jobs), 1):
            rates[i, j, k] = rate
            cvs[i, j, k] = cv
            if trace is not None:
                traces[(i, j)] = trace
            print(f"  {n}/{len(jobs)}  sigma={SIGMA_VALUES[i]:.2f} "
                  f"tc={TC_VALUES[j]:.0f}  rate={rate:.2f} Hz", flush=True)

    mean, sd = np.nanmean(rates, axis=2), np.nanstd(rates, axis=2)

    np.savez("sweep_sigma_tc.npz",
             sigma=SIGMA_VALUES, tc=TC_VALUES,
             rates=rates, cvs=cvs,
             **{f"trace_{i}_{j}": v for (i, j), v in traces.items()})

    # ------------------------------------------------------------- figure
    fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1], hspace=0.35, wspace=0.28)

    ax = fig.add_subplot(gs[0, 0])
    for j, tc in enumerate(TC_VALUES):
        ax.errorbar(SIGMA_VALUES, mean[:, j], yerr=sd[:, j],
                    marker="o", capsize=3, label=f"$t_c$ = {tc:.0f} ms")
    ax.set_xlabel(r"$\sigma$ (mV/ms)")
    ax.set_ylabel("firing rate (Hz)")
    ax.set_title("Firing rate vs noise amplitude")
    ax.legend(frameon=False)

    ax = fig.add_subplot(gs[0, 1])
    im = ax.imshow(mean.T, origin="lower", aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(SIGMA_VALUES)))
    ax.set_xticklabels([f"{s:g}" for s in SIGMA_VALUES])
    ax.set_yticks(range(len(TC_VALUES)))
    ax.set_yticklabels([f"{t:g}" for t in TC_VALUES])
    ax.set_xlabel(r"$\sigma$ (mV/ms)")
    ax.set_ylabel(r"$t_c$ (ms)")
    ax.set_title("Mean firing rate (Hz)")
    fig.colorbar(im, ax=ax)

    # representative traces, one row per tc
    inner = gs[1, :].subgridspec(len(TC_VALUES), len(SIGMA_VALUES),
                                 hspace=0.1, wspace=0.05)
    for j, tc in enumerate(TC_VALUES):
        for i, s in enumerate(SIGMA_VALUES):
            a = fig.add_subplot(inner[j, i])
            tr = traces.get((i, j))
            if tr is not None:
                a.plot(np.arange(len(tr)) / 1000.0, tr, lw=0.3, color="navy")
            a.set_ylim(-90, 40)
            a.set_xticks([])
            a.set_yticks([])
            if j == 0:
                a.set_title(f"{s:g}", fontsize=8)
            if i == 0:
                a.set_ylabel(f"{tc:g}", fontsize=8, rotation=0,
                             labelpad=14, va="center")
    fig.text(0.5, 0.055, r"$\sigma$ (mV/ms)", ha="center")
    fig.text(0.075, 0.27, r"$t_c$ (ms)", va="center", rotation="vertical")

    fig.savefig("sweep_sigma_tc_noIh.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("saved sweep_sigma_tc_noIh.npz and sweep_sigma_tc.png")


if __name__ == "__main__":
    main()