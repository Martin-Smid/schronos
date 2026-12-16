"""Cross-code comparison with jaxion: reads ours_<case>_N<N>.npz and jx_<case>_N<N>_<mode>.npz (same IC, same step, same snapshot
steps), prints a table and writes CSV + PNG + a text summary. Measurement script, not a pass/fail test.
Run:  python tests/ULDM/crosscode_jaxion_compare.py <case> <N> [matched|native]   (numpy + matplotlib only)
Output: tests/ULDM/results/crosscode/jaxion/compare_<case>_N<N>_<mode>.{csv,png,txt}"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/ULDM"))
import crosscode_jaxion_diag as dg

OUT = ROOT / "tests/ULDM/results/crosscode/jaxion"


def peak_frequency(t, y):
    """Dominant frequency [1/Gyr] of y(t) - mean(y): zero-padded FFT with parabolic interpolation of the peak."""
    y = y - y.mean()
    dt = t[1] - t[0]
    n = 1 << 18
    f = np.fft.rfftfreq(n, dt)
    a = np.abs(np.fft.rfft(y * np.hanning(len(y)), n))
    a[f < 1.5 / (len(y) * dt)] = 0.0                     # ignore the drift / mean (frequencies below 1.5 / T)
    i = int(np.argmax(a))
    d = 0.5 * (a[i - 1] - a[i + 1]) / (a[i - 1] - 2 * a[i] + a[i + 1])
    return f[i] + d * (f[1] - f[0])


def main(case, N, mode):
    A = np.load(OUT / f"ours_{case}_N{N}.npz")
    B = np.load(OUT / f"jx_{case}_N{N}_{mode}.npz")
    L, hbt, G, H = float(A["L"]), float(A["hbt"]), float(A["G"]), float(A["h"])
    t = A["t"]
    assert len(t) == len(B["t"]) and np.allclose(t, B["t"]), "different snapshot times"
    lines = []
    P = lambda s: (print(s), lines.append(s))
    P(f"## {case} N={N} mode={mode}: h = {H:g} Gyr, steps = {int(A['steps'])}, T = {t[-1]:.3f} Gyr, dx = {L / N:.4f} kpc; "
      f"jaxion dt limit dx^2/(6 hbt) = {float(A['jaxion_dt_limit']):.3e} (h/limit = {H / float(A['jaxion_dt_limit']):.3f}); "
      f"wall ours {float(A['wall']):.0f} s, jaxion {float(B['wall']):.0f} s (incl. compile)")
    rel = lambda a, b: np.abs(a - b) / np.abs(b)
    dm_o, dm_j = A["mass"] / A["mass"][0] - 1, B["mass"] / B["mass"][0] - 1
    dE_o, dE_j = (A["E"] - A["E"][0]) / abs(A["E"][0]), (B["E"] - B["E"][0]) / abs(B["E"][0])
    P(f"mass drift max|M/M0-1|: ours {np.abs(dm_o).max():.2e}, jaxion {np.abs(dm_j).max():.2e}; "
      f"mass ours vs jaxion at t=T: {rel(A['mass'][-1], B['mass'][-1]):.2e}")
    P(f"energy drift max|E/E0-1| (same numpy diagnostic for both): ours {np.abs(dE_o).max():.2e}, jaxion {np.abs(dE_j).max():.2e}; "
      f"E0 ours {A['E'][0]:.6e}, jaxion {B['E'][0]:.6e}; max |E_o - E_j| / |E0| = {np.abs(A['E'] - B['E']).max() / abs(A['E'][0]):.2e}")
    if "log_E" in A.files and len(A["log_E"]) > 1:
        P(f"(our logged E_total drift, informative: {np.abs(A['log_E'] / A['log_E'][0] - 1).max():.2e}; "
          f"it is not used: logged diagnostics differ from the snapshot diagnostic by definition of K/W)")
    rm = rel(A["rho_max"], B["rho_max"])
    P(f"peak density: ours {A['rho_max'][0]:.5e} -> {A['rho_max'][-1]:.5e}, jaxion {B['rho_max'][0]:.5e} -> {B['rho_max'][-1]:.5e}; "
      f"max rel diff over time {rm.max():.2e}, at t=T {rm[-1]:.2e}; peak-to-peak variation ours {np.ptp(A['rho_max']) / A['rho_max'].mean():.3e}")
    # matched-time L2 of |psi|^2
    l2 = []
    for pa, pb in zip(A["psi_sel"], B["psi_sel"]):
        ra, rb = np.abs(pa) ** 2, np.abs(pb) ** 2
        l2.append(np.sqrt(np.sum((ra - rb) ** 2) / np.sum(rb ** 2)))
    l2 = np.array(l2)
    P("relative L2 of |psi|^2 (ours vs jaxion) at matched times: " +
      ", ".join(f"t={ts:.2f}: {v:.1e}" for ts, v in zip(A["t_sel"], l2)))
    P(f"max over matched times: {l2.max():.2e}")
    # momentum
    p_scale = float(A["M_sol"]) * float(A.get("V0", 1.0)) if case == "merger" else float(A["M_sol"]) * float(A["v_c"])
    P(f"momentum |P|/(M v_ref): max ours {np.abs(np.stack([A['px'], A['py'], A['pz']])).max() / p_scale:.2e}, "
      f"jaxion {np.abs(np.stack([B['px'], B['py'], B['pz']])).max() / p_scale:.2e}")

    # radial profile at the end about the density peak of the OURS final state (same centre for both)
    pa, pb = A["psi_last"], B["psi_last"]
    ia = np.unravel_index(np.argmax(np.abs(pa) ** 2), pa.shape)
    dx = L / N
    centre = tuple(-L / 2 + dx * i for i in ia)
    r, pro_a = dg.radial_profile(np.abs(pa) ** 2, L, centre)
    _, pro_b = dg.radial_profile(np.abs(pb) ** 2, L, centre)
    core_r = 1.5 * float(A["r_c"])
    msk = r < core_r
    P(f"final radial profile about the peak at ({centre[0]:.2f}, {centre[1]:.2f}, {centre[2]:.2f}) kpc: max rel diff for r<{core_r:.2f} kpc "
      f"{np.max(rel(pro_a[msk], pro_b[msk])):.2e}, for all r (relative to the central value) {np.max(np.abs(pro_a - pro_b)) / pro_b[0]:.2e}")

    def core_mass(psi):
        rho = np.abs(psi) ** 2
        d = [(-L / 2 + dx * np.arange(N) - c + L / 2) % L - L / 2 for c in centre]
        rr = np.sqrt(d[0][:, None, None] ** 2 + d[1][None, :, None] ** 2 + d[2][None, None, :] ** 2)
        return rho[rr < core_r].sum() * dx ** 3

    cm_a, cm_b = core_mass(pa), core_mass(pb)
    P(f"mass inside {core_r:.2f} kpc of the final peak: ours {cm_a:.6e}, jaxion {cm_b:.6e}, rel diff {abs(cm_a / cm_b - 1):.2e}")

    # case specific
    if case == "squeezed":
        fo, fj = peak_frequency(t, A["rho_max"]), peak_frequency(t, B["rho_max"])
        P(f"breathing frequency of the peak density: ours {fo:.5f} /Gyr (period {1 / fo:.4f} Gyr), jaxion {fj:.5f} /Gyr; rel diff {abs(fo / fj - 1):.2e}")
    if case in ("soliton", "squeezed"):
        for nm, D in (("ours", A), ("jaxion", B)):
            ph = np.unwrap(np.angle(D["overlap"]))
            sl = np.polyfit(t, ph, 1)[0]
            P(f"phase rate of <psi0|psi> ({nm}): {sl:.6f} rad/Gyr; profile-file omega*hbt = {-hbt * float(A['omega_file']):+.5f} "
              f"(differs by the periodic-box shift, see test_soliton_frequency.py)")
    if case == "merger":
        xa, xb = -L / 2 + dx * A["ix"], -L / 2 + dx * B["ix"]
        P(f"peak position x: max |x_o - x_j| = {np.abs(xa - xb).max():.3f} kpc ({np.abs(xa - xb).max() / dx:.1f} cells); "
          f"time of first 1.5x single-soliton peak: ours {t[np.argmax(A['rho_max'] > 1.5 * A['rho_max'][0])]:.3f}, "
          f"jaxion {t[np.argmax(B['rho_max'] > 1.5 * B['rho_max'][0])]:.3f} Gyr; "
          f"max peak density: ours {A['rho_max'].max():.5e}, jaxion {B['rho_max'].max():.5e} (rel diff {abs(A['rho_max'].max() / B['rho_max'].max() - 1):.2e})")
        # (the periodic centre of mass is ill-defined for a symmetric two-lump state, so it is not reported; see peak position)

    # CSV
    cols = ["t", "mass", "rho_max", "ix", "cx", "px", "K", "W", "E"]
    hdr = ",".join([f"{c}_ours" for c in cols] + [f"{c}_jax" for c in cols[1:]] + ["rel_rho_max"])
    data = np.column_stack([A[c] for c in cols] + [B[c] for c in cols[1:]] + [rm])
    np.savetxt(OUT / f"compare_{case}_N{N}_{mode}.csv", data, delimiter=",", header=hdr, comments="")
    (OUT / f"compare_{case}_N{N}_{mode}.txt").write_text("\n".join(lines) + "\n")

    fig, ax = plt.subplots(2, 3, figsize=(16, 8))
    ax[0, 0].plot(t, A["rho_max"], label="ours"); ax[0, 0].plot(t, B["rho_max"], "--", label="jaxion")
    ax[0, 0].set(xlabel="t [Gyr]", ylabel="peak density [Msun/kpc^3]", title="Peak density"); ax[0, 0].legend()
    ax[0, 1].semilogy(t, np.maximum(rm, 1e-17)); ax[0, 1].set(xlabel="t [Gyr]", ylabel="|rho_max,o / rho_max,j - 1|", title="Peak density, relative difference")
    ax[0, 2].semilogy(A["t_sel"], np.maximum(l2, 1e-17), "o-"); ax[0, 2].set(xlabel="t [Gyr]", ylabel="relative L2 of |psi|^2", title="Matched-time L2 difference")
    ax[1, 0].plot(t, dE_o, label="ours"); ax[1, 0].plot(t, dE_j, "--", label="jaxion")
    ax[1, 0].plot(t, dm_o, ":", label="mass ours"); ax[1, 0].plot(t, dm_j, ":", label="mass jaxion")
    ax[1, 0].set(xlabel="t [Gyr]", ylabel="relative change", title="Energy (E = K + W from snapshots) and mass"); ax[1, 0].legend(fontsize=8)
    ax[1, 1].semilogy(r, pro_a, label="ours"); ax[1, 1].semilogy(r, pro_b, "--", label="jaxion")
    ax[1, 1].set(xlabel="r [kpc]", ylabel="rho [Msun/kpc^3]", title="Final radial profile"); ax[1, 1].legend()
    if case == "merger":
        ax[1, 2].plot(t, -L / 2 + dx * A["ix"], label="ours"); ax[1, 2].plot(t, -L / 2 + dx * B["ix"], "--", label="jaxion")
        ax[1, 2].set(xlabel="t [Gyr]", ylabel="x of density peak [kpc]", title="Peak position"); ax[1, 2].legend()
    else:
        ax[1, 2].plot(t, np.unwrap(np.angle(A["overlap"])), label="ours"); ax[1, 2].plot(t, np.unwrap(np.angle(B["overlap"])), "--", label="jaxion")
        ax[1, 2].set(xlabel="t [Gyr]", ylabel="arg <psi0|psi> [rad]", title="Phase of overlap with IC"); ax[1, 2].legend()
    for a in ax.ravel():
        a.grid(True)
    fig.suptitle(f"{case}, N = {N}, mode {mode}, h = {H:g} Gyr")
    fig.tight_layout()
    fig.savefig(OUT / f"compare_{case}_N{N}_{mode}.png", dpi=120)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "matched")
