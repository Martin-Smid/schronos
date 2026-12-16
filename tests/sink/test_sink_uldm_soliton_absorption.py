"""Test T-A: absorption of psi by a small sink at the centre of a stationary self-gravitating soliton (gravity ON).

Setup: ground-state Schroedinger-Poisson soliton (no BH), a light BH-like sink (M_bh << M_sol, so xi << 1 and the "area" and "hui"
models differ only by the small factor S(xi)) at rest in its centre, the real Simulation_Class.evolve loop with sink_accretion and
sink_accretion_uldm, physical cross-section (uldm_cross_section_scale = 1), fixed physical kernel width. The sink also acts on psi
through gravity.
Prediction, computed here independently of accrete_from_uldm from the psi stored just before every call (SI constants via astropy):
    area: dM = K0 rho_W dt,            K0 = 16 pi (G M)^2 / c^3,  rho_W = int W |psi|^2 dV
    hui : dM = K0 S(xi) rho_W dt,      xi = 2 pi G M / (hbar_tilde v_eff),  S = xi / (1 - exp(-xi)),
          v_eff^2 = int W |hbar_tilde grad psi - i V psi|^2 dV / int W |psi|^2 dV  (own spectral gradient, V = sink velocity)
Only W is taken from the code (_periodic_kernel). Expected gain = sum over the calls; compared with the compensated sink gain
(mass_bh - M + mass_bh_pending). Checks: code/prediction, independence of the resolution (same physical sigma at N = 32 and 64),
psi mass lost = sink gain, stationarity of the central density, hui/area = S(xi)."""

from pathlib import Path
import sys
import io
import contextlib
import shutil
import time
import warnings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cupy as cp
import numpy as np
from astropy import constants, units

from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_vector_class import Wave_vector_class
from test_sink_uldm_absorption_model import kernel                      # normalised periodic Gaussian W (the only code helper used)

# Schroedinger-Poisson scaling (x -> x / LAM, M -> M LAM, t -> t / LAM^2, rho -> rho LAM^4) maps the soliton of
# test_sink_oscillation_in_soliton onto a compact one. It is needed because the physical K0 = 16 pi (G M)^2 / c^3 is tiny: for
# M_bh = 3e5 Msun in a 1-kpc soliton the removed fraction per cell and step (~4e-19) is below the float64 resolution of psi.
# The cross-section scale stays 1; only the soliton is more compact and more massive. xi is invariant under this scaling.
LAM = 1.0e3
BOX, H, NSTEPS = 5.0 / LAM, 5.0e-4 / LAM ** 2, 20    # half box [kpc], step [Gyr], steps (stable for N >= 32 as in the unscaled test)
M_SOL = 53090072.0 * LAM                  # soliton mass [Msun]
M_BH = 3.0e5 * LAM                        # sink mass [Msun] (M_bh / M_sol ~ 6e-3)
M_S = 2.5e-22                             # boson mass [eV]
SIGMA = 0.625 / LAM                       # kernel std [kpc] = 2 cells at N = 32, 4 cells at N = 64
TOL, TOL_N, TOL_S = 1.0e-2, 3.0e-3, 1.0e-2
TOL_STATIONARY = 5.0e-2                   # relative change of the central density over the run
XI_MAX = 0.3


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


# SI constants converted to kpc, Msun, Gyr (independent of sim.G, sim.c, sim.h_bar_tilde)
G_SI = constants.G.to(units.kpc ** 3 / (units.Msun * units.Gyr ** 2)).value
C_SI = constants.c.to(units.kpc / units.Gyr).value
HBAR_TILDE_SI = (constants.hbar / (M_S * units.eV / constants.c ** 2)).to(units.kpc ** 2 / units.Gyr).value


def hui_factor(xi):
    return xi / -np.expm1(-xi)


def predict(sim, wf, sink, model):
    """Expected mass gain rate [Msun/Gyr] for the current psi, sink position, velocity and mass; returns (rate, rho_W, xi, v_eff)."""
    psi = cp.asarray(wf.psi)
    W = kernel(sim, cp.asnumpy(sink.positions)[0], SIGMA)
    dens = cp.abs(psi) ** 2
    rho_w = float(cp.sum(W * dens)) * sim.dV
    M = float(sink.mass_bh[0])
    k0 = 16.0 * np.pi * (G_SI * M) ** 2 / C_SI ** 3
    if model == "area":
        return k0 * rho_w, rho_w, 0.0, 0.0
    V = cp.asnumpy(sink.velocities)[0]
    psi_k = cp.fft.fftn(psi)
    num = 0.0
    for d in range(3):
        k = 2.0 * np.pi * np.fft.fftfreq(psi.shape[d], d=float(sim.dx[d]))
        shape = [1, 1, 1]
        shape[d] = -1
        grad = cp.fft.ifftn(1j * cp.asarray(k).reshape(shape) * psi_k)
        num = num + cp.abs(HBAR_TILDE_SI * grad - 1j * float(V[d]) * psi) ** 2
    v_eff = float(np.sqrt(float(cp.sum(W * num)) * sim.dV / rho_w))
    xi = 2.0 * np.pi * G_SI * M / (HBAR_TILDE_SI * v_eff)
    return k0 * hui_factor(xi) * rho_w, rho_w, xi, v_eff


def run_case(N, model):
    with quiet():
        sim = Simulation_Class(dim=3, boundaries=[(-BOX, BOX)] * 3, N=N, total_time=NSTEPS * H, h=H, order_of_evolution=2,
                               use_gravity=True, use_units=True, use_sponge=False, self_int=False, save_max_vals=False, m_s=M_S)
        sim.add_wave_vector(Wave_vector_class(packet_type="schronos/solitons/GroundState(1).dat", means=[0, 0, 0],
                                              st_deviations=[0.5] * 3, simulation=sim, mass=1, omega=1, momenta=[0, 0.0, 0],
                                              spin=0, desired_soliton_mass=M_SOL))
    sim.sink_accretion, sim.sink_accretion_uldm = True, True
    sink = SinkNBody(simulation=sim, N_sinks=1, initial_masses=[M_BH], initial_positions=[[0.0, 0.0, 0.0]],
                     initial_velocities=[[0.0, 0.0, 0.0]])
    sink.uldm_model, sink.uldm_cross_section_scale, sink.uldm_kernel_sigma = model, 1.0, SIGMA
    sim.add_baryons(sink)
    with quiet():
        sim.initialize_simulation()
    wf = sim.wave_functions[0]
    wf.psi = cp.asarray(wf.psi).astype(cp.complex128)
    psi0 = float(cp.sum(cp.abs(wf.psi) ** 2)) * sim.dV
    rho_c0 = float(cp.abs(wf.psi[tuple(n // 2 for n in wf.psi.shape)]) ** 2)
    calls = []
    original = SinkNBody.accrete_from_uldm

    def spy(self, wave_functions, dt):
        rate, rho_w, xi, v_eff = predict(sim, wf, self, model)
        rho_max = float(cp.max(cp.abs(wf.psi) ** 2))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out = original(self, wave_functions, dt)
        calls.append(dict(dt=dt, pred=rate * dt, rho_w=rho_w, xi=xi, v_eff=v_eff, rho_max=rho_max,
                          unresolved=self.uldm_last_report["unresolved_mass_fraction"], report=self.uldm_last_report["dM"]))
        return out

    SinkNBody.accrete_from_uldm = spy
    t0 = time.time()
    try:
        with quiet():
            sim.evolution.evolve(sim.wave_functions, save_every=10 ** 9, diagnostics_every=10 ** 9)
    finally:
        SinkNBody.accrete_from_uldm = original
        shutil.rmtree(sim.evolution.scribe.snapshot_directory, ignore_errors=True)
    gain = (float(sink.mass_bh[0]) - M_BH) + float(sink.mass_bh_pending[0])      # compensated: mass_bh alone is quantised at ulp(M)
    psi1 = float(cp.sum(cp.abs(wf.psi) ** 2)) * sim.dV
    rho_max = np.array([c["rho_max"] for c in calls])
    return dict(N=N, model=model, gain=gain, expected=sum(c["pred"] for c in calls), psi0=psi0, psi_loss=psi0 - psi1,
                steps=len(calls), dt_sum=sum(c["dt"] for c in calls), xi=calls[0]["xi"], v_eff=calls[0]["v_eff"],
                rho_w=calls[0]["rho_w"], rho_w_drift=abs(calls[-1]["rho_w"] / calls[0]["rho_w"] - 1.0),
                unresolved=max(c["unresolved"] for c in calls), report=sum(c["report"] for c in calls),
                central_change=abs(float(cp.abs(wf.psi[tuple(n // 2 for n in wf.psi.shape)]) ** 2) / rho_c0 - 1.0),
                rho_max_change=float(np.max(np.abs(rho_max / rho_max[0] - 1.0))), speed=float(np.linalg.norm(cp.asnumpy(sink.velocities))),
                pos=float(np.linalg.norm(cp.asnumpy(sink.positions))), seconds=time.time() - t0, dx=float(sim.dx[0]),
                xi_max=max(c["xi"] for c in calls), xi_min=min(c["xi"] for c in calls),
                all_pred=sum(c["pred"] for c in calls))


def main():
    results = {}
    for model in ("area", "hui"):
        for N in (32, 64):
            r = results[(model, N)] = run_case(N, model)
            ratio = r["gain"] / r["expected"]
            r["ratio"] = ratio
            print(f"{model} N={N} (dx {r['dx']:.3e} kpc, sigma/dx {SIGMA / r['dx']:.1f}, {r['seconds']:.0f} s): M_sol {r['psi0']:.4e}, "
                  f"M_bh/M_sol {M_BH / r['psi0']:.1e}, steps {r['steps']}, sum dt {r['dt_sum']:.3e} Gyr, rho_W {r['rho_w']:.4e}, "
                  f"xi {r['xi']:.4f} (v_eff {r['v_eff']:.4g}), gain {r['gain']:.6e}, predicted {r['expected']:.6e}, ratio {ratio:.6f}, "
                  f"gain/psi0 {r['gain'] / r['psi0']:.2e}, psi loss {r['psi_loss']:.4e}, unresolved {r['unresolved']:.1e}, "
                  f"rho_W change {r['rho_w_drift']:.1e}, central density change {r['central_change']:.2e}, max density change "
                  f"{r['rho_max_change']:.2e}, sink |v| {r['speed']:.2e}, |x| {r['pos']:.2e}")
            assert r["xi_max"] < XI_MAX, f"xi = {r['xi_max']:.3f}: not in the weak-absorption regime"
            assert r["gain"] > 1.0e-12 * r["psi0"], "absorbed fraction below 1e-12 of the psi mass: enlarge M_bh / rho"
            assert abs(ratio - 1.0) < TOL, f"{model} N={N}: code/prediction = {ratio:.6f}"
            assert r["unresolved"] < 1.0e-3, "a visible part of the absorption is below the float resolution of psi"
            assert abs(r["gain"] - r["report"]) <= 1.0e-9 * r["report"]
            # psi loses what the sink gains (rounding of the total mass of psi ~ 1e-15 of it)
            assert abs(r["psi_loss"] - r["gain"]) <= 1.0e-3 * r["gain"] + 1.0e-14 * r["psi0"], "psi mass loss != sink gain"
            assert r["rho_max_change"] < TOL_STATIONARY, f"soliton not stationary: max density changed by {r['rho_max_change']:.2e}"
        spread = abs(results[(model, 32)]["ratio"] - results[(model, 64)]["ratio"])
        rate_spread = abs(results[(model, 32)]["gain"] / results[(model, 64)]["gain"] - 1.0)
        print(f"  {model}: ratio spread over N {spread:.2e}; raw gain N=32 vs 64 differs by {rate_spread:.2e} (physics of the resolved soliton)")
        assert spread < TOL_N, f"{model}: code/prediction depends on N"
    for N in (32, 64):
        a, h = results[("area", N)], results[("hui", N)]
        s_pred = h["expected"] / a["expected"]
        s_code = h["gain"] / a["gain"]
        print(f"N={N}: S(xi) predicted (hui/area) {s_pred:.5f}, code gain ratio {s_code:.5f}, S(xi at start) {hui_factor(h['xi']):.5f}")
        assert abs(s_code / s_pred - 1.0) < TOL_S
    print("PASS")


if __name__ == "__main__":
    main()
