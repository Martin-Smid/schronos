"""Optics test 8: absorbing boundary (the solver's `sponge_potential`, use_sponge=True) for a tilted beam leaving the periodic box.

Mapping: see optics_common.py (k = 1, z = t, 1D). A beam with a transverse tilt A = exp(-x^2/w0^2) exp(i p x) moves at the transverse velocity p
(Ehrenfest, V = 0: <x> = <x>_0 + p z); without absorption it wraps around the periodic box. Use of the sponge: Simulation_Class(use_sponge=True,
sponge_V0=V0) builds V_s(r) = -(i/2) V0 [2 + tanh((r - r_s)/delta) - tanh(r_s/delta)] theta(r - r_p), r = distance from the box centre,
r_N = L/2, r_p = 7 r_N / 8, r_s = (r_N + r_p)/2, delta = r_N - r_p (Simulation_Class._build_sponge_potential, after PRD 94, 043513). It enters the kick
propagator exp(-i dt V / hbar) (Propagator.compute_total_potential), i.e. it also works with use_gravity = False, and in 1D r = |x|. It damps the
INTENSITY at the rate gamma(x) = V0 S(|x|), S = bracket above (amplitude rate gamma/2), V0 in units 1/z.
Analytic references (written here, from the definition of the sponge; not from the solver run):
  (1) WKB transmission of one crossing at wave number q: T(q) = exp(-2 int Im q'(r) dr), q' = sqrt(q^2 + i V0 S(r)) (the perturbative form
      exp(-(V0 / q) int S dr) overestimates the damping since V0 S / q^2 ~ 0.6); averaged over the momentum distribution of the beam; the wrapped beam crosses
      the sponge on the right (entering) and on the left (leaving), so the power left at z_end is T^2 P_0 (+ the reflected part);
  (2) reflection: the sponge switches on with a jump at r_p (S(r_p) = 0.54 > 0, a step of the imaginary potential), reflection amplitude of a step
      for a plane wave q: r = (q - q')/(q + q'), q' = sqrt(q^2 - 2 V_s(r_p)) = sqrt(q^2 + i V0 S(r_p)); R_step = sum_q |r(q)|^2 |A_q|^2 / sum |A_q|^2 over the
      momentum distribution of the beam. This is the step contribution; the smooth tanh part adds a little, so R_step is an estimate, not a bound.
The measured reflection coefficient is the power in the left-moving components (q < 0) at z_end divided by the initial power (the beam starts at q = p >> 0, the
initial q < 0 power is subtracted).
Setup: L = 120, N = 512, w0 = 8, p = 1, start x = 20, V0 = 0.6 (the default of the solver), order 2, h = 0.1, z = 0 ... 90. The beam front reaches the sponge at z ~ 20 (L = 120, w0 = 8: a wider beam has a narrow angular spectrum; a w0 = 4 beam has
fast components in its angular tail that reach the sponge much earlier and lose power before the 'bulk' arrives).
Measured (RTX 3070): power conserved before the sponge to 1.4e-7 (z < 15); reflection coefficient R_num = 8.4e-3 vs R_step = 7.3e-3 (ratio 1.15: the
step explains the reflection, the smooth part adds ~15%); remaining forward power ~3e-4 P0 vs T^2 (complex WKB) 3e-4; total P_end/P0 = 8.7e-3,
i.e. 99.1% of the power is removed, 0.84% is reflected back into the box. Limits: pre-loss 1e-6, R_num / R_step in (0.5, 2), forward / T^2 within 50%.
Figure: tests/ULDM/results/optics/optics_absorbing_boundary.png (power in the box vs z with the WKB level, intensity profile before / in / after the sponge)."""
import sys
import time
from pathlib import Path

import numpy as np

_trapezoid = getattr(np, "trapezoid", None) or np.trapz   # numpy < 2 on the clusters

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optics_common as oc

N, L = 512, 120.0
DX = L / N
W0, P, X0 = 8.0, 1.0, 20.0
V0S = 0.6
H, SPP, NSNAP = 0.1, 30, 30             # z = 0 ... 90 in steps of 3


def sponge_S(r):
    rN = L / 2
    rp = 7 * rN / 8
    rs = 0.5 * (rN + rp)
    d = rN - rp
    return np.where(r > rp, 2 + np.tanh((r - rs) / d) - np.tanh(rs / d), 0.0)


def main():
    t0 = time.time()
    x = oc.grid_axes(N, L, 1)[0]
    A0 = np.exp(-(x - X0) ** 2 / W0 ** 2 + 1j * P * x)
    z, psi = oc.run_solver(1, N, L, lambda ax: np.exp(-(ax[0] - X0) ** 2 / W0 ** 2 + 1j * P * ax[0]), h=H, steps_per_snap=SPP, n_snap=NSNAP,
                           order=2, use_sponge=True, sponge_V0=V0S)
    power = np.array([np.sum(np.abs(p) ** 2) * DX for p in psi])
    P0 = power[0]
    q = 2 * np.pi * np.fft.fftfreq(N, d=DX)
    Aq = np.abs(np.fft.fft(A0)) ** 2
    left0 = Aq[q < 0].sum() / Aq.sum()
    Pq = np.array([np.abs(np.fft.fft(p)) ** 2 for p in psi])
    left = np.array([pq[q < 0].sum() / Aq.sum() for pq in Pq])          # power fraction (of P0) in left-moving components
    # WKB reference
    rN, rp = L / 2, 7 * L / 16
    rr = np.linspace(rp, rN, 200001)
    Sint = _trapezoid(sponge_S(rr), rr)
    S_rp = float(sponge_S(np.array([rp + 1e-9]))[0])
    qp = np.sqrt(q ** 2 + 1j * V0S * S_rp + 0j)
    rq = np.abs((q - qp) / (q + qp)) ** 2
    rq[q <= 0] = 0.0
    R_step = (rq * Aq).sum() / Aq.sum()
    qpos = q > 0.05
    # momentum-averaged WKB transmission of the two crossings (each component q > 0 moves at the velocity q)
    # local complex wave number q'(r) = sqrt(q^2 + i V0 S(r)) (exact for a locally constant sponge; the perturbative V0 S / q overestimates the damping
    # because V0 S / q^2 = 0.6 is not small): intensity factor exp(-2 int Im q' dr) per crossing, two crossings
    Sr = sponge_S(rr)
    expo = np.zeros(N)
    for i in np.where(qpos)[0]:
        expo[i] = 4 * _trapezoid(np.imag(np.sqrt(q[i] ** 2 + 1j * V0S * Sr)), rr)
    T2 = (np.exp(-expo) * Aq)[qpos].sum() / Aq.sum()
    T1 = np.sqrt(T2)
    pre = np.abs(power[z < 15] - P0).max() / P0
    R_num = left[-1] - left0
    P_end = power[-1] / P0
    print(f"power conserved before the sponge (z < 15): {pre:.1e}; WKB T = {T1:.4f}, T^2 = {T2:.4f}; P_end/P0 = {P_end:.4f}; "
          f"reflected R_num = {R_num:.2e}, R_step = {R_step:.2e}; forward/T^2 = {(P_end - R_num) / T2:.2f} (wall {oc.run_solver.last_wall:.1f} s)")
    assert pre < 1e-6, "no loss before the beam reaches the sponge"
    assert np.all(np.diff(power[z > 30]) <= 1e-9 * P0), "power in the box must not grow"
    assert abs((P_end - R_num) / T2 - 1) < 0.5, f"forward power vs WKB T^2: {(P_end - R_num) / T2:.3f}"
    assert 0.5 < R_num / R_step < 2.0, f"reflection coefficient {R_num:.2e} vs the step estimate {R_step:.2e}"
    assert P_end < 0.03, "the beam must be absorbed"
    plot(x, z, power / P0, psi, T2, R_num)
    print(f"PASS: sponge absorbs a tilted beam leaving the box ({time.time() - t0:.1f} s)")


def plot(x, z, pw, psi, T2, R):
    plt = oc.style()
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.3))
    ax[0].semilogy(z, pw, "o--", ms=4, mfc="none", color="#d1495b", label="solver, power in the box")
    ax[0].axhline(T2, **oc.ANALYTIC, lw=1.0, label="WKB: T^2")
    ax[0].axhline(T2 + R, color="0.6", lw=1.0, label="T^2 + measured reflection")
    ax[0].set_xlabel("z")
    ax[0].set_ylabel("P(z) / P(0)")
    ax[0].legend(fontsize=7)
    for j, c in ((8, "#1f3b73"), (11, "#4c8c4a"), (15, "#b5651d"), (22, "#7a3e9d")):
        ax[1].semilogy(x, np.abs(psi[j]) ** 2 + 1e-12, color=c, label=f"|A|^2 at z = {z[j]:.0f}")
    ax[1].axvspan(7 * L / 16, L / 2, color="0.9")
    ax[1].axvspan(-L / 2, -7 * L / 16, color="0.9")
    ax[1].set_ylim(1e-8, 2)
    ax[1].set_xlabel("x (shaded: sponge)")
    ax[1].legend(fontsize=7)
    fig.suptitle("Absorbing boundary (sponge) for a tilted beam, p = 1")
    oc.save_fig(fig, "optics_absorbing_boundary.png")


if __name__ == "__main__":
    main()
