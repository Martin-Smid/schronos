"""Model 1 ('kerr', V = g |psi|^2), 1D, hbt = m = 1, full sim.evolve (order 2), against exact / analytic results.

(b) homogeneous psi = A: the phase rotates as exp(-i g A^2 t), |psi| constant (exact, measured error 1e-15, threshold 1e-10);
(c) Bogoliubov dispersion omega^2 = (k^2/2)(k^2/2 + 2 g n): a real density perturbation delta n ~ cos(omega t); omega = arccos(ratio)/T
    measured at T = pi / (2 omega) (N = 32, L = 20, h = 0.02, delta = 1e-4, modes m = 1, 2, 3): relative error measured <= 5e-6,
    threshold 3e-5;
(d) bright soliton, g = -1: psi = sech(x) exp(i t / 2) (N = 256, L = 40, h = 0.02, T = 6): relative L2 error measured 2.4e-4
    (6e-5 at h = 0.01, second order), threshold 7e-4; two counter-propagating solitons (v = +-1 from x = -+8, T = 16): norm and logged energy conserved
    (h = 0.02: |dN/N| 5e-14, max |dE/E| measured 1.8e-3, second order in h; thresholds 1e-12 and 5e-3), amplitude after the collision 1 within 1e-2 (integrable, elastic).
"""
from selfint_helpers import *      # noqa: F401,F403


def homogeneous():
    N, L, g, A, T = 16, 20.0, 0.5, 0.7, 2.0
    sim, root = make_sim([np.full(N, A) + 0j], L, 0.01, int(T / 0.01), self_int_model="kerr", self_int_g=g)
    (psi,), _ = run(sim, root, diagnostics_every=50)
    err = np.abs(psi - A * np.exp(-1j * g * A ** 2 * T)).max()
    assert err < 1e-10, f"homogeneous phase error {err:.2e}"
    print(f"  (b) homogeneous: max error {err:.2e}")


def bogoliubov():
    N, L, g, A, delta = 32, 20.0, 0.5, 1.0, 1e-4
    x = grid(N, L)
    for m in (1, 2, 3):
        k = 2 * np.pi * m / L
        omega = np.sqrt(k * k / 2 * (k * k / 2 + 2 * g * A * A))
        steps = int(round(np.pi / (2 * omega) / 0.02))
        T = steps * 0.02                                       # cos(omega T) ~ 0: the amplitude there is ~ linear in the frequency error
        sim, root = make_sim([A + delta * np.cos(k * x) + 0j], L, 0.02, steps, self_int_model=1, self_int_g=g)
        (psi,), _ = run(sim, root, diagnostics_every=steps)
        mode = lambda p: float(np.real(np.fft.fft(np.abs(p) ** 2)[m]))
        ratio = mode(psi) / mode(A + delta * np.cos(k * x) + 0j)
        omega_measured = np.arccos(np.clip(ratio, -1, 1)) / T
        rel = abs(omega_measured / omega - 1)
        assert rel < 3e-5, f"m={m}: omega {omega_measured:.5f} vs {omega:.5f} (rel {rel:.2e})"
        print(f"  (c) m={m}: omega {omega_measured:.5f} exact {omega:.5f} rel {rel:.2e}")


def solitons():
    N, L, h = 256, 40.0, 0.02
    x = grid(N, L)
    steps = 300
    sim, root = make_sim([1 / np.cosh(x) + 0j], L, h, steps, self_int_model="kerr", self_int_g=-1.0)
    (psi,), _ = run(sim, root, diagnostics_every=50)
    exact = np.exp(0.5j * steps * h) / np.cosh(x)
    err = np.linalg.norm(psi - exact) / np.linalg.norm(exact)
    assert err < 7e-4, f"soliton L2 error {err:.2e}"
    print(f"  (d) soliton L2 error {err:.2e}")

    steps = 800
    psi0 = 1 / np.cosh(x - 8) * np.exp(-1j * x) + 1 / np.cosh(x + 8) * np.exp(1j * x)
    sim, root = make_sim([psi0], L, h, steps, self_int_model="kerr", self_int_g=-1.0)
    (psi,), energy = run(sim, root, diagnostics_every=20)
    dN = abs(np.sum(np.abs(psi) ** 2) / np.sum(np.abs(psi0) ** 2) - 1)
    dE = (energy["E_total"] / energy["E_total"][0] - 1).abs().max()
    amplitude = max(np.abs(psi[x > 0]).max(), np.abs(psi[x < 0]).max())
    assert dN < 1e-12 and dE < 5e-3 and abs(amplitude - 1) < 1e-2, (dN, dE, amplitude)
    print(f"  (d) collision: dN {dN:.1e}, max|dE/E| {dE:.2e}, amplitude after {amplitude:.4f}")


def main():
    homogeneous()
    bogoliubov()
    solitons()
    print("PASS: kerr model: homogeneous phase, Bogoliubov dispersion, bright soliton, soliton collision")


if __name__ == "__main__":
    main()
