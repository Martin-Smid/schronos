"""Test: passive angular-momentum bookkeeping of the sinks (SinkNBody.angular_momentum, shape (N, 3)).

L_s collects sum m (r - x_s) x (v - v_s) of everything the sink takes (minimum image, about the sink position and velocity at
the start of the event). It has no feedback on the dynamics. Channels:
a) particle capture   b) Bondi gas (CIC cells, cell velocities)   c) ULDM absorption (continuum allocation, area model)
d) formation (about the centre of mass of the consumed matter)   e) merge: L_i + L_j + orbital L of the pair about the new centre
f) checkpoint: the array is stored and restored; a file without it loads with zeros."""

from pathlib import Path
import contextlib
import io
import shutil
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for path in (PROJECT_ROOT, Path(__file__).resolve().parent, PROJECT_ROOT / "tests" / "other"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import cupy as cp
import numpy as np

from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons
from schronos.Classes.Nbody_classes.Fluid import Fluid
from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody, _periodic_kernel
from schronos.Classes.Simulation_Class import Simulation_Class

BOX = 5.0
RTOL = 1.0e-9


def make(N=16, box=BOX):
    with contextlib.redirect_stdout(io.StringIO()):
        return Simulation_Class(dim=3, boundaries=[(-box, box)] * 3, N=N, total_time=0.01, h=1.0e-3, order_of_evolution=2,
                                use_gravity=True, use_units=True, use_sponge=False, self_int=False)


def sink_in(sim, masses, positions, velocities, **kw):
    return SinkNBody(simulation=sim, N_sinks=len(masses), initial_masses=masses, initial_positions=positions,
                     initial_velocities=velocities, **kw)


def close(got, expected, label):
    got, expected = np.asarray(got, dtype=float), np.asarray(expected, dtype=float)
    err = np.abs(got - expected).max() / max(np.abs(expected).max(), 1.0e-300)
    print(f"{label}: L = {got}, expected {expected}, relative error {err:.1e}")
    assert err < RTOL, f"{label}: angular momentum differs from the expected value"


def check_particles():
    sim = make()
    xs, vs = np.array([0.1, 0.2, -0.1]), np.array([0.5, 0.0, 0.2])
    sink = sink_in(sim, [1.0e9], [xs.tolist()], [vs.tolist()], capture_radius=1.0)
    assert sink.angular_momentum.shape == (1, 3) and np.all(cp.asnumpy(sink.angular_momentum) == 0.0)
    dx, v, m = np.array([0.3, -0.1, 0.2]), np.array([1.0, 3.0, -2.0]), 1.0e6
    stars = Baryons(sim, N_particles=1, total_mass=m, init_profile="uniform")
    stars.positions = cp.asarray([xs + dx])
    stars.velocities = cp.asarray([v])
    assert sink.accrete_from_baryons([stars]) == 1
    close(cp.asnumpy(sink.angular_momentum)[0], m * np.cross(dx, v - vs), "a) capture")


def check_gas():
    sim = make()
    x, y, z = [cp.asarray(g) for g in sim.grids]
    rho = 1.0e3 * (1.0 + 0.3 * cp.sin(x) * cp.cos(y))
    gas = Fluid(simulation=sim, rho=rho, vx=0.5 + 0.1 * y, vy=-0.3 - 0.1 * x, vz=0.2 + 0.0 * z, cs=1.0, gamma=5.0 / 3.0, name="gas")
    gas.rho_floor = 1.0e-12
    xs, vs = np.array([0.3, -0.2, 0.1]), np.array([0.4, 0.1, -0.2])
    sink = sink_in(sim, [1.0e9], [xs.tolist()], [vs.tolist()])
    rho0, vx, vy, vz = (cp.asnumpy(a) for a in (gas.rho, gas.vx, gas.vy, gas.vz))
    grids = [cp.asnumpy(g) for g in (x, y, z)]
    sink.accrete_from_gas(gas, dt=2.0e-8, sound_speed=1.0)
    removed = (rho0 - cp.asnumpy(gas.rho)) * float(sim.dV)                       # mass that each cell actually gave
    expected = np.zeros(3)
    for idx in zip(*np.nonzero(removed)):
        pos = np.array([grids[d][idx] for d in range(3)])
        vel = np.array([vx[idx], vy[idx], vz[idx]])
        expected += removed[idx] * np.cross(pos - xs, vel - vs)
    close(cp.asnumpy(sink.angular_momentum)[0], expected, "b) Bondi gas")


def check_uldm(vs=(0.0, 0.0, 0.0), label="c) ULDM absorption", offset=(0.0, 0.0, 0.0)):
    from test_sink_uldm_absorption_model import DT, Field, M_BH, k0_of, make_sim, scale_for
    sim = make_sim()
    sigma, xs = 1.0, np.array([0.3, -0.2, 0.1])
    x, y, z = [cp.asarray(g) for g in sim.grids]
    xr, yr, zr = x - xs[0], y - xs[1], z - xs[2]
    xc, yc, zc = xr - offset[0], yr - offset[1], zr - offset[2]                   # the packet is centred at xs + offset
    psi = (1.0e2 * (xc + 1j * yc) * cp.exp(-(xc ** 2 + yc ** 2 + zc ** 2) / (4.0 * 1.5 ** 2))).astype(cp.complex128)
    scale = scale_for(sim, M_BH, 1.0e-3, sigma)
    sink = sink_in(sim, [M_BH], [xs.tolist()], [list(vs)])
    sink.uldm_cross_section_scale, sink.uldm_kernel_sigma = scale, sigma
    psi0 = psi.copy()
    sink.accrete_from_uldm([Field(psi)], DT)
    W = _periodic_kernel(sim, xs, sigma)
    f = -cp.expm1(-scale * k0_of(sim, M_BH) * W * DT)
    psi_k = cp.fft.fftn(psi0)
    grad = [cp.fft.ifftn(1j * sim.k_space[d] * psi_k) for d in range(3)]
    j = [sim.h_bar_tilde * cp.imag(cp.conj(psi0) * g) for g in grad]
    r = [xr, yr, zr]
    rho = cp.abs(psi0) ** 2
    jr = [j[d] - rho * vs[d] for d in range(3)]                                  # momentum density relative to the sink
    L = [float(cp.sum(f * (r[(d + 1) % 3] * jr[(d + 2) % 3] - r[(d + 2) % 3] * jr[(d + 1) % 3]))) * float(sim.dV) for d in range(3)]
    assert abs(L[2]) > 0.0
    close(cp.asnumpy(sink.angular_momentum)[0], L, label)
    return cp.asnumpy(sink.angular_momentum)[0]


def check_uldm_moving():
    # Galilean invariance: a moving sink gets L about its own frame, not the lab-frame r x j (independent numpy reference
    # in check_uldm with j - rho V_s); the lab-frame value differs clearly
    offset = (0.8, 0.5, -0.4)
    L_rest = check_uldm(offset=offset)
    vs = (0.7, -0.4, 0.3)
    L_moving = check_uldm(vs, "c2) ULDM absorption, moving sink", offset)
    assert np.abs(L_moving - L_rest).max() > 1.0e-3 * np.abs(L_rest).max(), "the sink velocity must change L"


def check_formation():
    from test_sink_formation import build_few, quiet
    positions = [[0.10, 0.0, 0.0], [0.30, 0.1, 0.0], [0.80, -0.1, 0.2]]
    velocities = [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 6.0]]
    sim, _ = build_few(positions, velocities, dict(density_threshold=1.0, consecutive_steps=1))
    with quiet():
        sim.evolution._check_and_form_sinks(0)
    sink = sim.evolution.sink_system
    p, v, m = np.array(positions), np.array(velocities), 1.0e9
    X, V = p.mean(axis=0), v.mean(axis=0)
    expected = sum(m * np.cross(p[i] - X, v[i] - V) for i in range(3))
    close(cp.asnumpy(sink.angular_momentum)[0], expected, "d) formation")


def check_merge():
    sim = make()
    x1, x2 = np.array([0.0, 0.0, 0.0]), np.array([0.6, 0.2, -0.1])
    v1, v2 = np.array([0.0, -5.0, 1.0]), np.array([1.0, 4.0, 0.0])
    sink = sink_in(sim, [3.0e10, 1.0e10], [x1.tolist(), x2.tolist()], [v1.tolist(), v2.tolist()])
    L1, L2 = np.array([1.0e9, -2.0e9, 3.0e9]), np.array([-4.0e8, 5.0e8, 6.0e8])
    sink.angular_momentum = cp.asarray([L1, L2])
    n, _ = sink.merge_close_sinks(r_merge=2.0, bound_check=False)
    assert n == 1 and sink.N == 1 and sink.angular_momentum.shape == (1, 3)
    m1, m2 = 3.0e10, 1.0e10
    X, V = (m1 * x1 + m2 * x2) / (m1 + m2), (m1 * v1 + m2 * v2) / (m1 + m2)
    expected = L1 + L2 + m1 * np.cross(x1 - X, v1 - V) + m2 * np.cross(x2 - X, v2 - V)
    close(cp.asnumpy(sink.angular_momentum)[0], expected, "e) merge")


def check_checkpoint():
    from test_checkpoint_sink_state import build, load, run, sink_of
    tmp = tempfile.mkdtemp(prefix="sink_L_")
    try:
        sim, sink = build(tmp, steps=4, uldm=False)
        sink.angular_momentum = cp.asarray([[1.5, -2.5, 3.5]])
        run_dir = run(sim)
        assert np.all(cp.asnumpy(sink_of(load(run_dir)).angular_momentum) == [[1.5, -2.5, 3.5]])
        files = list(run_dir.glob("checkpoints/step_*/component_*SinkNBody*.npz"))
        assert files, "no sink component file found"
        for file in files:                                                          # a file written before the array existed
            with np.load(file) as data:
                kept = {k: data[k] for k in data.files if k != "angular_momentum"}
            np.savez(file, **kept)
        old = sink_of(load(run_dir))
        print(f"f) checkpoint round trip ok; a file without the array loads as {cp.asnumpy(old.angular_momentum).tolist()}")
        assert np.all(cp.asnumpy(old.angular_momentum) == 0.0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    check_particles()
    check_gas()
    check_uldm_moving()
    check_formation()
    check_merge()
    check_checkpoint()
    print("PASS: sink angular-momentum bookkeeping (capture, Bondi, ULDM, formation, merge, checkpoint)")


if __name__ == "__main__":
    main()
