"""Cross-code comparison with jaxion, JAXION side: reads the initial condition written by crosscode_jaxion_ours.py (psi0 array, box, N,
hbar~, G, step) and evolves it with jaxion 0.0.13 (library not modified; only the public `callback` hook and the `constants` dict
are used). Measurement script, not a pass/fail test.

mode matched : jaxion's constants are overridden so that G and hbar/m equal OURS exactly and the time unit is the Gyr
               (jaxion only needs G and m/hbar; velocity unit is then kpc/Gyr). Differences to our code then come from the algorithms only.
mode native  : jaxion's own constants (kpc, km/s, Msun; time unit 0.977792 Gyr); shows the effect of the constants (G 3.4e-4, hbar/m).
Run:  python tests/ULDM/crosscode_jaxion_run.py <case> <N> [matched|native]
Output: tests/ULDM/results/crosscode/jaxion/jx_<case>_N<N>_<mode>.npz, units_check_N<N>.txt (case units)."""
import os, sys, time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests/ULDM"))

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
import jaxion  # noqa: E402
from jaxion.constants import constants  # noqa: E402
import crosscode_jaxion_diag as dg  # noqa: E402

OUT = ROOT / "tests/ULDM/results/crosscode/jaxion"
GYR_PER_TU = 3.0856775814913673e16 / 3.15576e16        # kpc / (km/s) in Gyr


def build(ic, mode, gravity=True):
    N, L, H, steps = int(ic["N"]), float(ic["L"]), float(ic["h"]), int(ic["steps"])
    hbt, G = float(ic["hbt"]), float(ic["G"])
    m22 = float(ic["m_ev"]) / 1e-22
    m_ax = m22 * 1e-22 * constants["electron_volt"] / constants["speed_of_light"] ** 2
    if mode == "matched":
        constants["gravitational_constant"] = G                       # kpc^3 / (Msun Gyr^2), the value used by our code
        constants["reduced_planck_constant"] = m_ax * hbt             # m/hbar = 1/hbt [Gyr/kpc^2]
        tu = 1.0
    else:
        tu = GYR_PER_TU
    dt = H / tu
    dx = L / N
    base = jaxion.Simulation({"domain": {"box_size": L, "resolution_multiplier": N // 32}, "output": {"save": False},
                              "quantum": {"m_22": m22}, "physics": {"gravity": gravity}})
    safety = dt / (float(base.m_per_hbar) / 6.0 * dx * dx)           # jaxion: dt = safety * (m/hbar / 6) dx^2
    sim = jaxion.Simulation({"domain": {"box_size": L, "resolution_multiplier": N // 32},
                             "time": {"end": steps * dt, "safety_factor": safety},
                             "output": {"save": False, "num_checkpoints": 1}, "quantum": {"m_22": m22},
                             "physics": {"gravity": gravity}})
    assert sim.nt == steps, (sim.nt, steps)
    return sim, tu, dt, safety


def run_case(case, N, mode):
    ic = np.load(OUT / f"ic_{case}_N{N}.npz")
    sim, tu, dt, safety = build(ic, mode)
    steps, SE, H = int(ic["steps"]), int(ic["save_every"]), float(ic["h"])
    L, hbt, G = float(ic["L"]), float(ic["hbt"]), float(ic["G"])
    psi0 = np.asarray(ic["psi0"], dtype=np.complex128)
    print(f"jaxion {case} N={N} mode={mode}: devices {jax.devices()}, m_per_hbar = {float(sim.m_per_hbar):.8e} "
          f"(1/hbt_ours = {1 / hbt:.8e} in Gyr units, x tu = {tu / hbt:.8e}), G_jx = {constants['gravitational_constant']:.8e}, "
          f"nt = {sim.nt}, dt = {dt:.3e} (code units), limit/dt = {1 / safety:.3f}", flush=True)
    nS = steps // SE + 1
    sim.state["psi"] = jnp.asarray(psi0)
    sim.state["snaps"] = jnp.zeros((nS,) + psi0.shape, dtype=jnp.complex128).at[0].set(jnp.asarray(psi0))

    def callback(i, state):
        j = (i + 1) // SE
        state["snaps"] = jax.lax.cond((i + 1) % SE == 0, lambda b: b.at[j].set(state["psi"]), lambda b: b, state["snaps"])

    sim.callback = callback
    t0 = time.time()
    sim.run()
    jax.block_until_ready(sim.state["snaps"])
    wall = time.time() - t0
    snaps = np.asarray(sim.state["snaps"])
    t = np.arange(nS) * SE * H
    res = dg.analyse(((t[i], snaps[i]) for i in range(nS)), L, hbt, G, psi0, nsnap=nS)
    np.savez(OUT / f"jx_{case}_N{N}_{mode}.npz", wall=wall, dt_code=dt, tu=tu, jx_nt=sim.nt, **res)
    print(f"jaxion done: wall {wall:.1f} s incl. compile, {steps} steps -> {wall / steps * 1e3:.2f} ms/step; mass drift "
          f"{np.max(np.abs(res['mass'] / res['mass'][0] - 1)):.2e}; E drift {np.max(np.abs(res['E'] / res['E'][0] - 1)):.2e}", flush=True)


def run_units(N):
    ic = np.load(OUT / f"ic_units_N{N}.npz")
    ours = np.load(OUT / f"ours_units_N{N}.npz")
    lines = []
    hbt, G = float(ic["hbt"]), float(ic["G"])
    for mode in ("native", "matched"):
        sim0, tu, dt, safety = build(ic, mode)
        m_hbt_jx_gyr = (1.0 / float(sim0.m_per_hbar)) / tu                      # hbar/m in kpc^2/Gyr as jaxion sees it
        G_jx_gyr = constants["gravitational_constant"] / tu ** 2                # kpc^3 / (Msun Gyr^2)
        lines.append(f"[{mode}] hbar/m jaxion = {m_hbt_jx_gyr:.9f} kpc^2/Gyr (ours {hbt:.9f}, ratio {m_hbt_jx_gyr / hbt:.7f}); "
                     f"G jaxion = {G_jx_gyr:.9e} (ours {G:.9e}, ratio {G_jx_gyr / G:.7f})")
        # (a) free packet: sigma_x(t) against sqrt(1 + (hbt t / (2 s0^2))^2)
        sim, tu, dt, safety = build(ic, mode, gravity=False)
        steps, SE, H = int(ic["steps"]), int(ic["save_every"]), float(ic["h"])
        nS = steps // SE + 1
        psi0 = np.asarray(ic["psi0"], dtype=np.complex128)
        sim.state["psi"] = jnp.asarray(psi0)
        sim.state["snaps"] = jnp.zeros((nS,) + psi0.shape, dtype=jnp.complex128).at[0].set(jnp.asarray(psi0))

        def callback(i, state):
            j = (i + 1) // SE
            state["snaps"] = jax.lax.cond((i + 1) % SE == 0, lambda b: b.at[j].set(state["psi"]), lambda b: b, state["snaps"])

        sim.callback = callback
        sim.run()
        snaps = np.asarray(sim.state["snaps"])
        Nn = psi0.shape[0]
        x = -float(ic["L"]) / 2 + float(ic["L"]) / Nn * np.arange(Nn)
        X = x[:, None, None]
        t = np.arange(nS) * SE * H
        s0 = float(ic["s0"])
        sig = np.array([np.sqrt(np.sum(np.abs(s) ** 2 * X ** 2) / np.sum(np.abs(s) ** 2)) for s in snaps])
        ana = s0 * np.sqrt(1 + (hbt * t / (2 * s0 ** 2)) ** 2)
        sig_o = ours["sigma_x"]
        lines.append(f"[{mode}] free packet sigma_x(t) at t = {t[-1]:.3f} Gyr: jaxion {sig[-1]:.8f}, analytic {ana[-1]:.8f}, ours {sig_o[-1]:.8f}; "
                     f"rel. dev. jaxion-analytic {abs(sig[-1] / ana[-1] - 1):.2e}, ours-analytic {abs(sig_o[-1] / ana[-1] - 1):.2e}, "
                     f"max over snapshots jaxion {np.max(np.abs(sig / ana - 1)):.2e}")
        # (b) Poisson: Phi = -4 pi G rho0 eps cos(kx) / k^2
        simp, tu, dt, safety = build(ic, mode)
        rho_c = np.asarray(ic["rho_cos"])
        simp.state["psi"] = jnp.asarray(np.sqrt(rho_c) + 0j)
        phi_jx = np.asarray(simp.potential)                                     # in code units (kpc^2 / time_unit^2) -> Gyr
        phi_jx = phi_jx / tu ** 2
        k, eps, rho0 = float(ic["k_cos"]), float(ic["eps"]), float(ic["rho0"])
        Xg = x[:, None, None] + 0 * rho_c
        phi_an = -4 * np.pi * G * rho0 * eps * np.cos(k * Xg) / k ** 2
        phi_o = ours["phi_cos"]
        sc = np.max(np.abs(phi_an))
        lines.append(f"[{mode}] Poisson (cosine, amplitude {sc:.4e} kpc^2/Gyr^2): jaxion vs analytic max rel dev {np.max(np.abs(phi_jx - phi_an)) / sc:.2e}, "
                     f"ours vs analytic {np.max(np.abs(phi_o - phi_an)) / sc:.2e}, jaxion vs ours {np.max(np.abs(phi_jx - phi_o)) / sc:.2e}")
    txt = "\n".join(lines)
    print(txt)
    (OUT / f"units_check_N{N}.txt").write_text(txt + "\n")


if __name__ == "__main__":
    case, N = sys.argv[1], int(sys.argv[2])
    if case == "units":
        run_units(N)
    else:
        run_case(case, N, sys.argv[3] if len(sys.argv) > 3 else "matched")
