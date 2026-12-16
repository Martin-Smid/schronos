"""Check: NBody (particle-mesh mechanics) and Baryons (initial conditions) after the review fixes.

NBody:
    1) CIC deposit conserves mass and wraps periodically; trilinear force interpolation is exact at nodes / midpoints,
    2) integrate_leapfrog: the second force evaluation sees the density of the drifted positions (stale-cache bug),
    3) drift: +dt and -dt get the same number of substeps, dt = 0 is a no-op, non-finite dt / v / a are rejected,
    4) force grids and potential grids of the wrong shape / representation are rejected,
    5) a component with zero particles drifts, deposits zero density and has zero kinetic energy,
    6) more than 50 requested substeps give a rate-limited warning (the limit itself is unchanged),
    7) constructor validation.
Baryons:
    8) initialize_from_file scales positions with dist_factor and velocities with vel_factor, malformed files raise,
    9) exponential disk: R ~ Gamma(2, Rd) (mean 2 Rd, cumulative 1 - exp(-x)(1 + x)),
   10) Hernquist rotation about an arbitrary axis, ring (default / scalar velocity / planes / vector rejected),
       uniform bulk velocity + momenta + dispersion, cold_clump momentum paths, input validation,
   11) every initialize_* invalidates the density cache.
Statistical checks use a fixed seed and tolerances of several standard errors."""

from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
import io
import sys
import tempfile
import warnings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cupy as cp
import numpy as np

from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons
from schronos.Classes.Nbody_classes.NBody import NBody
from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Classes.Simulation_Class import Simulation_Class

N_GRID = 8
L = 1.0
DX = L / N_GRID


def make_sim(**kwargs):
    with redirect_stdout(io.StringIO()):
        return Simulation_Class(dim=3, boundaries=[(0.0, L)] * 3, N=N_GRID, total_time=1.0, h=1e-3, use_gravity=False,
                                use_units=False, use_sponge=False, self_int=False, save_max_vals=False, m_s=2.5e-22,
                                **kwargs)


def body(sim, n=4, mass=2.0):
    return NBody(sim, n, mass * n)       # NBody stores total_mass / N, so the particle mass is `mass`


def zero_grids():
    return tuple(cp.zeros((N_GRID,) * 3) for _ in range(3))


def raises(exception, function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except exception:
        return True
    return False


def check_deposit_and_interpolation(sim):
    b = body(sim, n=3, mass=2.0)
    # one particle outside the box (wraps), one between the last cell and the first one (periodic split), one on a node
    b.positions = cp.asarray([[1.3 * L, -0.4 * L, 2.1 * L],
                              [(N_GRID - 1 + 0.25) * DX, 0.0, 0.0],
                              [3 * DX, 4 * DX, 5 * DX]])
    b.invalidate_density_cache()
    rho = b.deposit_to_grid()
    mass = float(rho.sum() * sim.dV)
    assert abs(mass - 3 * 2.0) < 1e-12, mass
    assert abs(float(rho[N_GRID - 1, 0, 0] * sim.dV) - 2.0 * 0.75) < 1e-12
    assert abs(float(rho[0, 0, 0] * sim.dV) - 2.0 * 0.25) < 1e-12
    assert abs(float(rho[3, 4, 5] * sim.dV) - 2.0) < 1e-12

    rng = np.random.default_rng(0)
    grids = tuple(cp.asarray(rng.normal(size=(N_GRID,) * 3)) for _ in range(3))
    b.positions = cp.asarray([[3 * DX, 4 * DX, 5 * DX],
                              [3.5 * DX, 4 * DX, 5 * DX],
                              [(N_GRID - 1 + 0.5) * DX, 0.0, 0.0]])
    f = cp.asnumpy(b._interpolate_force_trilinear(*grids))
    g = [cp.asnumpy(x) for x in grids]
    for c in range(3):
        assert abs(f[0, c] - g[c][3, 4, 5]) < 1e-12
        assert abs(f[1, c] - 0.5 * (g[c][3, 4, 5] + g[c][4, 4, 5])) < 1e-12
        assert abs(f[2, c] - 0.5 * (g[c][N_GRID - 1, 0, 0] + g[c][0, 0, 0])) < 1e-12
    print("  deposit and interpolation: OK")


def check_leapfrog_cache(sim):
    b = body(sim, n=5)
    rng = np.random.default_rng(1)
    b.positions = cp.asarray(rng.uniform(0.2, 0.8, (5, 3)))
    b.velocities = cp.asarray(rng.normal(0.0, 1.0, (5, 3)))
    seen = []

    def force_computer():
        seen.append((b.positions.copy(), b.deposit_to_grid().copy()))      # a density-dependent force
        return cp.zeros((5, 3))

    b.integrate_leapfrog(force_computer, 0.05)
    assert len(seen) == 2
    for positions, rho in seen:
        fresh = b.__class__.deposit_to_grid(_clone_with(b, positions))
        assert float(cp.abs(fresh - rho).max()) < 1e-14, "force evaluated with the density of other positions"
    assert not cp.array_equal(seen[0][1], seen[1][1])
    # whatever is cached on return belongs to the final positions
    if b._density_cache_valid:
        b2 = _clone_with(b, b.positions)
        assert float(cp.abs(b2.deposit_to_grid() - b._density_cache).max()) < 1e-14
    print("  leapfrog density cache: OK")


def _clone_with(b, positions):
    c = NBody(b.simulation, b.N, b.m_particle * b.N)
    c.positions = positions.copy()
    return c


def drift_calls(b, dt, grids):
    calls = []
    original = b._interpolate_force_trilinear

    def counting(*args):
        calls.append(1)
        return original(*args)

    b._interpolate_force_trilinear = counting
    b.drift(dt, grids)
    del b._interpolate_force_trilinear
    return len(calls)


def fast_body(sim):
    b = body(sim, n=3)
    b.positions = cp.asarray([[0.3, 0.4, 0.5], [0.5, 0.5, 0.5], [0.7, 0.6, 0.4]])
    b.velocities = cp.asarray([[1.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, -0.25]])
    return b


def check_drift_dt(sim):
    grids = zero_grids()
    a, c = fast_body(sim), fast_body(sim)
    p0 = cp.asnumpy(a.positions)
    v = cp.asnumpy(a.velocities)
    n_plus = drift_calls(a, 0.1, grids)
    n_minus = drift_calls(c, -0.1, grids)
    assert n_plus == n_minus and n_plus > 2, (n_plus, n_minus)      # 1 initial evaluation + >= 2 substeps
    assert np.allclose(cp.asnumpy(a.positions), p0 + 0.1 * v, atol=1e-12)
    assert np.allclose(cp.asnumpy(c.positions), p0 - 0.1 * v, atol=1e-12)

    z = fast_body(sim)
    assert drift_calls(z, 0.0, grids) == 0
    assert cp.array_equal(z.positions, fast_body(sim).positions) and cp.array_equal(z.velocities, fast_body(sim).velocities)
    z.drift(cp.asarray(0.01), grids)                                 # zero-dimensional CuPy array is accepted
    for bad in (float("nan"), float("inf"), -float("inf")):
        assert raises(ValueError, fast_body(sim).drift, bad, grids), bad
    print("  drift dt (+/-, 0, non-finite):", n_plus, "evaluations: OK")


def check_nonfinite_state(sim):
    for index in (0, 1):
        for value in (float("nan"), float("inf")):
            b = fast_body(sim)
            b.velocities[index, 0] = value
            assert raises(FloatingPointError, b.drift, 0.01, zero_grids()), ("v", index, value)
    grids = list(zero_grids())
    grids[1] = grids[1].copy()
    grids[1][2, 2, 2] = float("nan")
    b = fast_body(sim)
    b.positions = cp.asarray([[2 * DX, 2 * DX, 2 * DX]] * 3)
    assert raises(FloatingPointError, b.drift, 0.01, tuple(grids))
    print("  non-finite velocity / acceleration rejected: OK")


def check_grid_validation(sim):
    ok = zero_grids()
    bad_shape = tuple(cp.zeros((N_GRID + 1,) * 3) for _ in range(3))
    mixed = (ok[0], ok[1], cp.zeros((N_GRID, N_GRID, N_GRID + 1)))
    for bad in (bad_shape, mixed, ok[:2], ok + ok[:1], [ok[0], ok[1]], cp.zeros((N_GRID + 1,) * 3),
                cp.zeros((N_GRID, N_GRID)), None, 3.0):
        assert raises((ValueError, TypeError), fast_body(sim).drift, 0.01, bad), type(bad)
    assert raises((ValueError, TypeError), fast_body(sim).interpolate_force_from_grid, cp.zeros((N_GRID + 1,) * 3))
    assert raises((ValueError, TypeError), fast_body(sim).interpolate_force_from_grid, cp.zeros((N_GRID, N_GRID)))
    b = fast_body(sim)
    b.drift(0.01, list(ok))                                          # a list of three grids is legitimate
    b.drift(0.01, cp.zeros((N_GRID,) * 3))                           # so is a potential
    assert b.interpolate_force_from_grid(cp.zeros((N_GRID,) * 3)).shape == (3, 3)
    print("  grid shape / representation validation: OK")


def check_grid_spacing(sim):
    for dx in ([0.1, float("nan"), 0.1], [0.1, 0.1, -0.1], [0.1, 0.1], [0.1, float("inf"), 0.1]):
        b = fast_body(SimpleNamespace(dim=3, N=N_GRID, boundaries=sim.boundaries, dx=dx))
        assert raises(ValueError, b.drift, 0.01, zero_grids()), dx
    print("  grid spacing validation (all components): OK")


def check_empty_component(sim):
    b = body(sim, n=4)
    b.positions = cp.asarray(np.random.default_rng(2).uniform(0.1, 0.9, (4, 3)))
    b.velocities = cp.ones((4, 3))
    first = b.deposit_to_grid().copy()
    assert float(first.sum()) > 0.0
    # particles removed (as in sink accretion) without anybody invalidating the cache
    b.positions, b.velocities, b.N = b.positions[:0], b.velocities[:0], 0
    b.drift(0.1, zero_grids())
    assert float(cp.abs(b.deposit_to_grid()).max()) == 0.0
    assert float(b.kinetic_energy()) == 0.0
    b.integrate_leapfrog(lambda: cp.zeros((0, 3)), 0.1)
    assert float(cp.abs(b.deposit_to_grid()).max()) == 0.0
    print("  empty component: OK")


def check_substep_warning(sim):
    b = fast_body(sim)
    b.velocities = cp.asarray([[200.0, 0.0, 0.0]] * 3)               # dt_vel = 0.25 dx / 200 -> far more than 50 substeps
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        n = drift_calls(b, 0.1, zero_grids())
        first = [w for w in caught if "substeps" in str(w.message)]
        for _ in range(5):
            b.velocities = cp.asarray([[200.0, 0.0, 0.0]] * 3)
            drift_calls(b, 0.1, zero_grids())
        total = [w for w in caught if "substeps" in str(w.message)]
    assert n == 51, n                                                # limit unchanged: 1 initial + 50 substeps
    assert len(first) == 1 and len(total) == 1, (len(first), len(total))   # informative once, not at every call
    print("  substep cap warning (rate limited): OK")


def check_constructor_validation(sim):
    for n in (0, -3, 2.5, True, "4"):
        assert raises((ValueError, TypeError), NBody, sim, n, 1.0), n
    for m in (float("nan"), float("inf"), 0.0, -1.0):
        assert raises(ValueError, NBody, sim, 4, m), m
    # dim = 1, 2, 3 are supported (test_particle_dim_agnostic.py); other dimensions and a boundary list of the wrong length are not
    assert NBody(SimpleNamespace(dim=2, N=8, boundaries=[(0.0, 1.0)] * 2), 4, 1.0).positions.shape == (4, 2)
    assert raises(ValueError, NBody, SimpleNamespace(dim=4, N=8, boundaries=[(0.0, 1.0)] * 4), 4, 1.0)
    assert raises(ValueError, NBody, SimpleNamespace(dim=2, N=8, boundaries=[(0.0, 1.0)] * 3), 4, 1.0)
    sim2d = SimpleNamespace(dim=2, N=8, boundaries=[(0.0, 1.0)] * 2)
    assert raises(ValueError, SinkNBody, sim2d, 1, [1.0], [[0.5, 0.5, 0.5]], [[0.0, 0.0, 0.0]])      # sinks stay 3D only
    bad_box = SimpleNamespace(dim=3, N=8, boundaries=[(0.0, 1.0), (1.0, 1.0), (0.0, float("inf"))])
    assert raises(ValueError, NBody, bad_box, 4, 1.0)
    sink = SinkNBody(sim, 1, [1.0], [[0.5, 0.5, 0.5]], [[0.0, 0.0, 0.0]])       # subclass constructor still valid
    assert sink.N == 1
    Baryons(sim, 4, 1.0, init_profile="uniform")
    print("  constructor validation: OK")


# ------------------------------------------------------------------------------------------------ Baryons

def write_particle_file(path, mass, n, scale=1.0):
    rng = np.random.default_rng(3)
    blocks = [rng.uniform(0.0, 0.04, n) for _ in range(3)] + [rng.uniform(-1.0, 1.0, n) * 0.01 for _ in range(3)]
    np.concatenate([[mass], *blocks]).astype(np.float64).tofile(path)
    return blocks


def check_from_file(sim, tmp):
    path = str(Path(tmp) / "particles.bin")
    blocks = write_particle_file(path, 7.5, 6)
    with redirect_stdout(io.StringIO()):
        b = Baryons(sim, 4, 1.0, init_profile="from_file", file_path=path, apply_center_offset=False,
                    dist_factor=2.0, vel_factor=10.0)
    for c in range(3):
        assert np.allclose(cp.asnumpy(b.positions[:, c]), blocks[c][:4] * 2.0, atol=1e-14), c
        assert np.allclose(cp.asnumpy(b.velocities[:, c]), blocks[3 + c][:4] * 10.0, atol=1e-14), c
    assert b.m_particle == 7.5

    good = body_baryons(sim)
    before = (good.positions.copy(), good.velocities.copy(), good.m_particle)
    center = (0.5, 0.5, 0.5)

    def load(file_bytes_writer, **kw):
        bad_path = str(Path(tmp) / "bad.bin")
        file_bytes_writer(bad_path)
        with redirect_stdout(io.StringIO()):
            good.initialize_from_file(bad_path, center, False, **kw)

    cases = {
        "too short": lambda p: np.zeros(6).tofile(p),
        "layout": lambda p: np.zeros(8).tofile(p),
        "nan mass": lambda p: np.concatenate([[np.nan], np.zeros(6 * 6)]).tofile(p),
        "negative mass": lambda p: np.concatenate([[-1.0], np.zeros(6 * 6)]).tofile(p),
        "zero mass": lambda p: np.concatenate([[0.0], np.zeros(6 * 6)]).tofile(p),
        "nan data": lambda p: np.concatenate([[1.0], np.full(6 * 6, np.nan)]).tofile(p),
        "truncated float": lambda p: open(p, "wb").write(np.concatenate([[1.0], np.zeros(6 * 6)]).tobytes() + b"\x00\x00\x00"),
        "too few particles": lambda p: np.concatenate([[1.0], np.zeros(6 * 3)]).tofile(p),
    }
    for name, writer in cases.items():
        assert raises(ValueError, load, writer), name
    good_writer = lambda p: write_particle_file(p, 1.0, 6)
    for kw in ({"dist_factor": float("nan")}, {"dist_factor": 0.0}, {"dist_factor": -1.0}, {"vel_factor": float("inf")}):
        assert raises(ValueError, load, good_writer, **kw), kw
    assert cp.array_equal(good.positions, before[0]) and cp.array_equal(good.velocities, before[1])
    assert good.m_particle == before[2], "object modified by a rejected file"
    print("  initialize_from_file: OK")


def body_baryons(sim, n=4, profile="uniform", **kw):
    return Baryons(sim, n, 1.0, init_profile=profile, **kw)


def check_disk(sim):
    n, rd = 200000, 0.07
    cp.random.seed(11)
    b = Baryons(sim, n, 1.0, init_profile="disk", radius=rd, center=(0.0, 0.0, 0.0))
    p = cp.asnumpy(b.positions)
    R = np.hypot(p[:, 0], p[:, 1])
    mean_err = abs(R.mean() - 2 * rd) / (np.sqrt(2.0) * rd / np.sqrt(n))
    assert mean_err < 5.0, mean_err                                   # mean of Gamma(2, Rd) is 2 Rd (std sqrt(2) Rd)
    x = np.sort(R) / rd
    cdf = 1.0 - np.exp(-x) * (1.0 + x)
    ks = np.max(np.maximum(np.arange(1, n + 1) / n - cdf, cdf - np.arange(0, n) / n))
    assert ks < 2.2 / np.sqrt(n), ks
    v = cp.asnumpy(b.velocities)                                      # tangential prescription is unchanged
    assert abs(np.hypot(v[:, 0], v[:, 1]).mean() - 200.0 * 1.0227) < 1e-9
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        c = body_baryons(sim)
        assert raises(ValueError, c.initialize_exponential_disk, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), radius=bad), bad
    print(f"  exponential disk: mean R / Rd = {R.mean() / rd:.4f} (expect 2), KS = {ks:.5f}: OK")


def check_hernquist_rotation(sim):
    j = 2.0
    cp.random.seed(5)
    for axis in ((1.0, 0.0, 0.0), (1.0, 2.0, -2.0), (0.0, 0.0, 1.0), None):
        b = body_baryons(sim, n=500, profile="hernquist", center=(0.5, 0.5, 0.5), scale_radius=0.1)
        b.initialize_hernquist((0.5, 0.5, 0.5), (0.0, 0.0, 0.0), angular_momentum=j, rotation_axis=axis)
        n_hat = np.asarray(axis if axis is not None else (0.0, 0.0, 1.0))
        n_hat = n_hat / np.linalg.norm(n_hat)
        r = cp.asnumpy(b.positions) - 0.5
        v = cp.asnumpy(b.velocities)
        r_perp = r - (r @ n_hat)[:, None] * n_hat
        R = np.linalg.norm(r_perp, axis=1)
        keep = R > 1e-3
        assert np.allclose(v @ n_hat, 0.0, atol=1e-9), axis                       # no motion along the axis
        L_n = np.cross(r, v) @ n_hat                                              # specific angular momentum about n
        assert np.allclose(L_n[keep], j, rtol=1e-6), (axis, L_n[keep][:3])        # right sense and magnitude
        assert np.allclose(np.linalg.norm(v, axis=1)[keep], j / R[keep], rtol=1e-6)
    # exactly on the axis: finite, zero rotation
    b = body_baryons(sim)
    v = cp.asnumpy(b._rotation_velocity(cp.asarray([[0.0, 0.0, 0.3], [0.0, 0.0, 0.0], [1e-12, 0.0, 0.1]]), 2.0,
                                        (0.0, 0.0, 2.0)))
    assert np.all(np.isfinite(v)) and np.allclose(v[:2], 0.0)
    for bad in ((0.0, 0.0, 0.0), (float("nan"), 0.0, 1.0), (1.0, 0.0), (float("inf"), 0.0, 0.0)):
        c = body_baryons(sim)
        pos = c.positions.copy()
        assert raises(ValueError, c.initialize_hernquist, (0.5, 0.5, 0.5), (0, 0, 0), angular_momentum=1.0,
                      rotation_axis=bad), bad
        assert cp.array_equal(c.positions, pos), "state changed by a rejected axis"
    print("  Hernquist rotation about arbitrary axis: OK")


def check_ring(sim):
    center = np.asarray([0.5, 0.5, 0.5])
    b = Baryons(sim, 40, 1.0, init_profile="ring", center=tuple(center), radius=0.2)
    assert float(cp.abs(b.velocities).max()) == 0.0
    for plane, normal in (("xy", 2), ("xz", 1), ("yz", 0)):
        b = Baryons(sim, 40, 1.0, init_profile="ring", center=tuple(center), radius=0.2, velocity=0.3, plane=plane)
        r = cp.asnumpy(b.positions) - center
        v = cp.asnumpy(b.velocities)
        assert np.allclose(np.linalg.norm(r, axis=1), 0.2) and np.allclose(r[:, normal], 0.0), plane
        assert np.allclose(np.linalg.norm(v, axis=1), 0.3) and np.allclose(v[:, normal], 0.0), plane
        assert np.allclose(np.sum(r * v, axis=1), 0.0, atol=1e-12), plane            # tangential
    cp.random.seed(9)
    b = Baryons(sim, 20000, 1.0, init_profile="ring", center=tuple(center), radius=0.2, velocity=0.0, vel_sigma=0.05)
    assert abs(float(b.velocities.std()) - 0.05) < 0.002
    for bad in ((0.0, 0.0, 0.0), [0.1, 0.2], np.ones(40)):
        assert raises(ValueError, Baryons, sim, 40, 1.0, init_profile="ring", radius=0.2, velocity=bad), bad
    assert raises(ValueError, Baryons, sim, 40, 1.0, init_profile="ring", radius=0.2, momenta=(1.0, 0.0, 0.0))
    assert raises(ValueError, Baryons, sim, 40, 1.0, init_profile="ring", radius=0.2, velocity=float("nan"))
    assert raises(ValueError, Baryons, sim, 40, 1.0, init_profile="ring", radius=-0.2)
    assert not hasattr(NBody, "_circular_speed_from_grid")
    legacy = make_sim(baryonic_model="ring")                          # Simulation_Class(baryonic_model="ring")
    ring = legacy.baryonic_matter[0]
    assert ring.N == 5000 and float(cp.abs(ring.velocities).max()) == 0.0
    print("  ring: OK")


def check_uniform(sim):
    b = Baryons(sim, 50, 2.0, init_profile="uniform")
    assert float(cp.abs(b.velocities).max()) == 0.0                   # new default: no implicit dispersion
    b = Baryons(sim, 50, 2.0, init_profile="uniform", velocity=(1.0, 2.0, 3.0))
    assert np.allclose(cp.asnumpy(b.velocities), [1.0, 2.0, 3.0])
    b = Baryons(sim, 50, 2.0, init_profile="uniform", momenta=(1.0, 2.0, 3.0))   # m_particle = 2/50
    assert np.allclose(cp.asnumpy(b.velocities), np.asarray([1.0, 2.0, 3.0]) / (2.0 / 50))
    cp.random.seed(4)
    b = Baryons(sim, 20000, 1.0, init_profile="uniform", velocity=(1.0, 0.0, 0.0), vel_sigma=0.3)
    v = cp.asnumpy(b.velocities)
    assert np.all(np.abs(v.mean(axis=0) - [1.0, 0.0, 0.0]) < 5 * 0.3 / np.sqrt(20000))
    assert np.all(np.abs(v.std(axis=0) - 0.3) < 0.01)
    print("  uniform: OK")


def check_cold_clump(sim):
    kw = dict(init_profile="cold_clump", center=(0.5, 0.5, 0.5), pos_sigma=0.01)
    m = 3.0 / 10
    a = Baryons(sim, 10, 3.0, velocity=(0.6, 0.0, 0.0), **kw)
    b = Baryons(sim, 10, 3.0, velocity=(0.6, 0.0, 0.0), as_momenta=True, **kw)
    c = Baryons(sim, 10, 3.0, momenta=(0.6, 0.0, 0.0), **kw)
    assert np.allclose(cp.asnumpy(a.velocities), [0.6, 0, 0])
    assert np.allclose(cp.asnumpy(b.velocities), [0.6 / m, 0, 0])
    assert np.allclose(cp.asnumpy(c.velocities), [0.6 / m, 0, 0])
    assert raises(ValueError, Baryons, sim, 10, 3.0, momenta=(0.6, 0.0, 0.0), as_momenta=True, **kw)
    for frac in (-0.1, 1.5, float("nan")):
        assert raises(ValueError, Baryons, sim, 10, 3.0, frac_main=frac, **kw), frac
    cp.random.seed(2)
    z = Baryons(sim, 50, 3.0, frac_main=0.0, init_profile="cold_clump", center=(0.5, 0.5, 0.5), pos_sigma=1e-7)
    near = cp.sum(cp.max(cp.abs(z.positions - 0.5), axis=1) < 1e-4)
    assert int(near) == 1, int(near)                                  # existing minimum of one main-clump particle kept
    print("  cold_clump: OK")


def check_validation(sim):
    cases = [
        dict(init_profile="hernquist", scale_radius=0.0),
        dict(init_profile="hernquist", scale_radius=float("nan")),
        dict(init_profile="hernquist", truncation_radius=-1.0),
        dict(init_profile="hernquist", vel_sigma=-0.1),
        dict(init_profile="hernquist", vel_sigma=float("nan")),
        dict(init_profile="hernquist", center=(0.5, 0.5)),
        dict(init_profile="hernquist", center=(0.5, float("nan"), 0.5)),
        dict(init_profile="hernquist", velocity=(0.0, float("inf"), 0.0)),
        dict(init_profile="uniform", vel_sigma=-1.0),
        dict(init_profile="spherical_clump", radius=0.0),
        dict(init_profile="spherical_clump", vel_sigma=-1.0),
        dict(init_profile="cold_clump", pos_sigma=-1.0),
        dict(init_profile="cold_clump", vel_sigma=-1.0),
        dict(init_profile="disk", vel_sigma=-1.0),
        dict(init_profile="hernquist", momenta=(float("nan"), 0.0, 0.0)),
        dict(init_profile="hernquist", momenta=(1.0, 0.0), velocity=None),
        dict(init_profile="hernquist", momenta=(1.0, 0.0, 0.0), velocity=(0.0, 0.0, 0.0)),
    ]
    for kw in cases:
        assert raises(ValueError, Baryons, sim, 10, 1.0, **kw), kw
    # unknown keywords (typo, or a key of another profile) are rejected instead of being ignored
    for profile, kw in (("cold_clump", dict(frac_man=0.5)), ("uniform", dict(plane="xy")), ("ring", dict(frac_main=0.5)),
                        ("hernquist", dict(dist_factor=2.0)), ("from_file", dict(file_path="x", frac_main=1.0))):
        assert raises(ValueError, Baryons, sim, 10, 1.0, init_profile=profile, **kw), (profile, kw)
    Baryons(sim, 10, 1.0, init_profile="spherical_clump", radius=0.1, velocity=(1, 0, 0), vel_sigma=0.1)
    print("  profile argument validation: OK")


def check_reinit_cache(sim, tmp):
    path = str(Path(tmp) / "reinit.bin")
    write_particle_file(path, 1.0, 6)
    c, v0 = (0.5, 0.5, 0.5), (0.0, 0.0, 0.0)
    inits = {
        "hernquist": lambda b: b.initialize_hernquist(c, v0),
        "uniform": lambda b: b.initialize_uniform(),
        "cold_clump": lambda b: b.initialize_cold_clump(c, v0),
        "ring": lambda b: b.initialize_circular_ring(c, 0.2),
        "spherical_clump": lambda b: b.initialize_spherical_clump(c, 0.2, v0),
        "disk": lambda b: b.initialize_exponential_disk(c, v0, radius=0.1),
        "from_file": lambda b: b.initialize_from_file(path, c, True),
    }
    for name, init in inits.items():
        b = body_baryons(sim, n=4)
        stale = b.deposit_to_grid().copy()
        assert b._density_cache_valid
        with redirect_stdout(io.StringIO()):
            init(b)
        assert not b._density_cache_valid, name
        assert not cp.array_equal(b.deposit_to_grid(), stale), name
    print("  reinitialisation invalidates the density cache: OK")


def check_kinetic_energy_and_docstrings(sim):
    b = Baryons(sim, 4, 2.0, init_profile="uniform", velocity=(1.0, 2.0, 2.0))
    ke = b.kinetic_energy()
    assert abs(float(ke) - 0.5 * 2.0 * 9.0) < 1e-12, ke              # returns a 0-d CuPy array (no host sync), as before
    assert Baryons(sim, 4, 1.0, init_profile="hernquist").truncation_radius is None     # default Hernquist is untruncated
    # docstrings go to Sphinx: a "|name|" is an RST substitution reference ("Undefined substitution" ERROR)
    import inspect
    from docutils.core import publish_doctree
    for cls in (NBody, Baryons):
        for name, member in vars(cls).items():
            doc = inspect.getdoc(member)
            if not doc or not callable(member):
                continue
            stream = io.StringIO()
            publish_doctree(doc, settings_overrides={"warning_stream": stream, "report_level": 2})
            assert "substitution" not in stream.getvalue().lower(), (cls.__name__, name, stream.getvalue())
    print("  kinetic_energy value, docstrings free of RST substitutions: OK")


def main():
    sim = make_sim()
    with tempfile.TemporaryDirectory() as tmp:
        check_deposit_and_interpolation(sim)
        check_leapfrog_cache(sim)
        check_drift_dt(sim)
        check_nonfinite_state(sim)
        check_grid_validation(sim)
        check_grid_spacing(sim)
        check_empty_component(sim)
        check_substep_warning(sim)
        check_constructor_validation(sim)
        check_from_file(sim, tmp)
        check_disk(sim)
        check_hernquist_rotation(sim)
        check_ring(sim)
        check_uniform(sim)
        check_cold_clump(sim)
        check_validation(sim)
        check_reinit_cache(sim, tmp)
        check_kinetic_energy_and_docstrings(sim)
    print("PASS")


if __name__ == "__main__":
    main()
