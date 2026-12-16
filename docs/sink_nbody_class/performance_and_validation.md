# Performance and validation

Examples and initial timings are historical results from December 1, 2026, on a notebook RTX 3070 (source based on `fee87ac`). Tests ran sequentially with outputs redirected to scratch storage. Reported test times exclude the 5–6 seconds of Python and CuPy startup per file.

(sn-cost)=
## Cost

Measured during the initial timing run after a warm-up call, as the mean of 3 to 10 calls with `cp.cuda.Stream.null.synchronize()` before and after the loop, on a possibly shared GPU **[run]**. The timings scatter by tens of percent between repeats. The environment force, the pair force, the sink source and the production step with many sinks are not in this table: they were re-measured on an A100 after the sink operators were batched, see the second table.

| Call | $N_g=32$ | $N_g=64$ |
|---|---|---|
| `accrete_from_baryons`, 3 sinks, none captured, $10^4$ and $10^6$ particles | 4.9 and 149 ms | 4.6 and 150 ms |
| `accrete_from_gas`, 3 sinks, $\mathrm dt=10^{-9}$ Gyr | 52.6 ms | 55.2 ms |
| `accrete_from_uldm`, 3 sinks, 1 wave function, `"area"` and `"hui"` | 26.8 and 39.5 ms | 31.1 and 44.9 ms |
| `merge_close_sinks`, 100 sinks, no pair within the radius | 2.9 ms | 2.5 ms |

A `drift` call needs $n+1$ force evaluations for $n$ substeps ([Particles](nb-drift)). With waves and sinks alone, the default second-order step calls `drift` once on ordinary steps and twice on phase-check steps. Each call took one substep in this benchmark.

The cost of the accretion from particles is dominated by the arrays of shape `(N_particles, N_sinks, 3)` (each such array has $24\,N_\mathrm{particles}N_\mathrm{sinks}$ bytes, 240 MB for $10^6$ particles and 10 sinks, and several are alive at once; counted from the code, not measured **[unverified]**). `accrete_from_uldm` forms the kernel of every sink twice per wave function and does one `float()` and one reduction per sink. Production step with psi (soliton, $10^9\,M_\odot$) and $S$ sinks (no particles or gas, defaults, $10^7\,M_\odot$ each, random positions), A100, median of at least 4 blocks of 9 or 10 steps after a warm-up with GPU synchronisation, two repeats within 1 % **[run]**. Before: per-sink loops with a full-grid phase array and a dense pair force built from many small CuPy operations. After: the phase is factorised into three one-dimensional factors (batched matrix products), the pair force is one CUDA kernel, and the trial drift of the sinks is skipped on ordinary steps (mean over a 10-step phase-check interval):

| ms per step | $S=0$ | $S=1$ | $S=2$ | $S=8$ | $S=32$ | $S=128$ |
|---|---|---|---|---|---|---|
| $N_g=128$, before | 1.04 | 11.7 | 37.3 | 58.5 | 141 | 479 |
| $N_g=128$, after | 1.05 | 7.2 | 7.8 | 7.8 | 7.8 | 8.1 |
| $N_g=256$, before | 7.7 | 69 | 97 | 249 | 856 | 3283 |
| $N_g=256$, after | 7.7 | 35.9 | 36.3 | 36.5 | 37.5 | 57.2 |

The remaining cost for $S\ge1$ is the FFT work of the environment forces (18 to 22 FFT calls per step); it no longer grows with the number of sinks up to about 32. The change is numerically equivalent, not bitwise: forces and potentials agree with the previous summation to $10^{-14}$ relative to the largest value, and the dynamics of the checked configurations (psi, positions, masses) are bitwise equal except for rounding-level velocity differences of $\sim10^{-16}$.

The CuPy memory pool of the production step is 0.48 GB at $128^3$ without sinks and 0.8 to 1.8 GB with 1 to 128 sinks, 4.2 GB and 8.3 to 13 GB at $256^3$. These timings exclude sink formation.

(sn-example-force)=
## Example 1: sink potential and the smoothed force against analytic formulas

A single sink of $5\times10^{10}$ Msun at the centre of a $[-10,10]^3$ kpc box with $N_g=32$ ($\sigma_\mathrm b=1.5\,\mathrm dx=0.9375$ kpc). (1) The force grids of `_compute_sink_potential_analytic_kspace` on the $+x$ axis against $a_r(r)$ of [the scheme](sn-source) (Gaussian source plus the mean-density term). (2) The reciprocal environment acceleration for the force $F_x=A\sin(kx)$, $k=2\,(2\pi/L)$, at a sub-cell position, against $A\sin(kx_s)\,e^{-k^2\sigma^2/2}$, for the BH alone and for a BH with a reservoir of 40 % of its mass ([scheme](sn-force)).

```python
import io, sys
from contextlib import redirect_stdout
import numpy as np, cupy as cp
from scipy.special import erf
sys.path.insert(0, ".")
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody

N, BOX = 32, 10.0                                  # box [-10, 10]^3 kpc, dx = 0.625; node 16 is x = 0
with redirect_stdout(io.StringIO()):
    sim = Simulation_Class(dim=3, boundaries=[(-BOX, BOX)] * 3, N=N, total_time=0.01, h=1e-4, output_root="<an ASCII path>")
    sim.initialize_simulation()
G, L, dx, M = float(sim.G), 2 * BOX, 2 * BOX / N, 5.0e10
sink = SinkNBody(sim, 1, [M], [[0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]])        # softening_bh = 1.5 dx, no reservoir
sim.add_baryons(sink)
sigma = float(sink.softening_bh)

# 1) grid force of the analytic sink potential on the +x axis against the Gaussian formula with the periodic mean-density term
phi = sim.evolution._compute_sink_potential_analytic_kspace()
Fx = cp.asnumpy(sim.propagator.compute_force_grids_from_potential(phi)[0])[:, N // 2, N // 2]
print(f"1) sigma = {sigma:.4f} kpc, mean(phi) = {float(phi.mean()):.1e}")
for n in (3, 4, 6, 8):                              # r = 1.9 ... 5 kpc = L/4
    r = n * dx; x = r / (np.sqrt(2) * sigma)
    a_r = G * M / r**2 * (erf(x) - 2 * x * np.exp(-x * x) / np.sqrt(np.pi)) - 4 * np.pi / 3 * G * M * r / L**3
    print(f"   r = {r:.3f}: grid force {-Fx[N // 2 + n]:.6e}, formula {a_r:.6e}, relative difference {abs(-Fx[N // 2 + n] / a_r - 1):.1e}")

# 2) smooth_force: the sink feels the environment force smoothed by its own Gaussians. F_x = A sin(k x) with k = 2 (2 pi / L):
#    the smoothed force at the sink is A sin(k x_s) exp(-k^2 s^2 / 2), s = softening_bh for the BH and softening_cusp for the reservoir
xs = np.array([0.3, -0.7, 1.1]); A, k = 2.0, 2 * (2 * np.pi / L)
x_grid = cp.asarray(sim.grids[0]); Fgrid = (A * cp.sin(k * x_grid), cp.zeros_like(x_grid), cp.zeros_like(x_grid))
sink.positions = cp.asarray(xs[None, :]); sink._prepare_force_spectra(Fgrid)
a_bh = float(sink._reciprocal_environment_acceleration()[0, 0])
f = lambda s: A * np.sin(k * xs[0]) * np.exp(-0.5 * (k * s) ** 2)
print(f"2) BH only: a_x = {a_bh:.10f}, expected {f(sigma):.10f}, relative difference {abs(a_bh / f(sigma) - 1):.1e}; unsmoothed A sin(k x_s) = {A * np.sin(k * xs[0]):.6f}")
sink.softening_cusp = 1.5625                                                  # explicit (the default is softening_bh)
sink.mass_res = 0.4 * sink.mass_bh; sink.masses = sink.mass_bh + sink.mass_res        # reservoir of 40 % of the BH mass
a_mix = float(sink._reciprocal_environment_acceleration()[0, 0]); w = 0.4 / 1.4
expected = (1 - w) * f(sigma) + w * f(float(sink.softening_cusp))
print(f"   BH + reservoir (softening_cusp = {float(sink.softening_cusp):.4f}): a_x = {a_mix:.10f}, expected {expected:.10f}, relative difference {abs(a_mix / expected - 1):.1e}")
```

Result (**[run]**; the mean of the potential is $2.3\times10^{-13}$, the zero mode is removed):

| Check | Result |
|---|---|
| grid force against the formula at $r=1.875,\,2.5,\,3.75,\,5$ kpc ($=L/4$) | relative differences $1.2\times10^{-4}$, $4.1\times10^{-4}$, $3.0\times10^{-3}$, $1.3\times10^{-2}$ |
| smoothed acceleration, BH only | 0.3150727917, expected 0.3150727917, relative difference $2.4\times10^{-15}$ (the unsmoothed value would be 0.374763) |
| smoothed acceleration, BH + reservoir ($\sigma_\mathrm r=1.5625$) | 0.2911815370, expected 0.2911815370, relative difference $2.4\times10^{-15}$ |

The first part compares the analytic potential, its spectral gradient and a closed formula along one axis at four radii, on one resolution; the error grows with $r$, and the example does not separate the resolution from the lattice anisotropy (the test `test_sink_force_vs_analytic.py` does that for 64, 128 and 256 cells). The second part tests the adjoint receiver for one Fourier mode and one position; it does not test a general force field, the momentum balance with $\psi$ (`test_sink_force_balance.py`), or the interpolation of a point receiver.

(sn-example-pair)=
## Example 2: acceleration of a sink pair

Two sinks of $3\times10^9$ and $10^9$ Msun in a $[-10,10]^3$ kpc box ($N_g=32$, $\sigma_\mathrm b=0.9375$ kpc, no reservoir). (1) `_pair_accelerations` for a pair across the periodic edge ($x=\mp9.8$, distance 0.4 kpc by the minimum image) against $G\,m_1\,[g(r;\sqrt2\sigma)-\tfrac{4\pi}3r/V]$ and against the same pair translated to the middle of the box; the momentum rate. (2) A reservoir of $5\times10^8$ Msun on sink 1 only: $\lvert M_0\mathbf a_0+M_1\mathbf a_1\rvert$ with point receivers and with extended receivers.

```python
import io, sys
from contextlib import redirect_stdout
import numpy as np, cupy as cp
from scipy.special import erf
sys.path.insert(0, ".")
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody

BOX, N = 10.0, 32
with redirect_stdout(io.StringIO()):
    sim = Simulation_Class(dim=3, boundaries=[(-BOX, BOX)] * 3, N=N, total_time=0.01, h=1e-4, output_root="<an ASCII path>")
G, L, V = float(sim.G), 2 * BOX, (2 * BOX) ** 3
m = np.array([3.0e9, 1.0e9])

def acc(x1, x2, smooth, res=None):
    s = SinkNBody(sim, 2, m, [x1, x2], np.zeros((2, 3)), smooth_force=smooth)
    if res is not None:
        s.mass_res = cp.asarray(res); s.masses = s.mass_bh + s.mass_res
    return s, cp.asnumpy(s._pair_accelerations())

def g(r, s):                                        # force per G m of a Gaussian source of width s at distance r
    x = r / s
    return (erf(x / np.sqrt(2)) - np.sqrt(2 / np.pi) * x * np.exp(-x * x / 2)) / r**2

# 1) a pair across the periodic edge (distance 0.4 kpc by the minimum image) and the same pair, translated, in the middle of the box
s, a_edge = acc([-9.8, 0.2, -0.1], [9.8, 0.2, -0.1], True)
_, a_mid = acc([0.2, 0.2, -0.1], [-0.2, 0.2, -0.1], True)
r, eps = 0.4, float(s.softening_bh)
expected = G * m[1] * (g(r, np.sqrt(2) * eps) - 4 * np.pi / 3 * r / V)            # acceleration of sink 0 towards sink 1 (smooth_force: s^2 = 2 eps^2)
print(f"1) |a_0| = {np.linalg.norm(a_edge[0]):.6e}, formula {expected:.6e}, relative difference {abs(np.linalg.norm(a_edge[0]) / expected - 1):.1e}")
print(f"   a_0 points to {np.sign(a_edge[0, 0]):+.0f} x (the neighbour is across the edge at x = -10.2); edge pair against middle pair: max |difference| / |a_0| = {np.abs(a_edge - a_mid).max() / np.linalg.norm(a_mid[0]):.1e}")
print(f"   momentum rate |m_0 a_0 + m_1 a_1| / |m_0 a_0| = {np.linalg.norm(m[0] * a_edge[0] + m[1] * a_edge[1]) / np.linalg.norm(m[0] * a_edge[0]):.1e}")

# 2) point receivers (smooth_force=False) with different profiles of the two sinks: the pair forces are not equal and opposite
_, a_pt = acc([-0.2, 0.2, -0.1], [0.2, 0.2, -0.1], False, res=[0.0, 5.0e8])
print(f"2) smooth_force=False, reservoir only on sink 1: |m_0 a_0 + m_1 a_1| / |m_0 a_0| = {np.linalg.norm(m[0] * a_pt[0] + (m[1] + 5.0e8) * a_pt[1]) / np.linalg.norm(m[0] * a_pt[0]):.2e}")
_, a_sm = acc([-0.2, 0.2, -0.1], [0.2, 0.2, -0.1], True, res=[0.0, 5.0e8])
print(f"   the same with smooth_force=True:                |m_0 a_0 + m_1 a_1| / |m_0 a_0| = {np.linalg.norm(m[0] * a_sm[0] + (m[1] + 5.0e8) * a_sm[1]) / np.linalg.norm(m[0] * a_sm[0]):.2e}")
```

Result (**[run]**):

| Check | Result |
|---|---|
| $\lvert\mathbf a_0\rvert$ across the edge against the formula | $198.8874$ kpc/Gyr², relative difference $8.4\times10^{-15}$ |
| direction | $-x$ (towards the neighbour at $x=-10.2$) |
| edge pair against the translated pair | maximum difference $1.0\times10^{-14}$ of $\lvert\mathbf a_0\rvert$ |
| $\lvert M_0\mathbf a_0+M_1\mathbf a_1\rvert/\lvert M_0\mathbf a_0\rvert$, equal profiles, `smooth_force=True` | 0 (exactly zero in this case) |
| the same with a reservoir on sink 1 only: `smooth_force=False`, `True` | 0.35, 0 |

The example tests the kernel, the periodic minimum image, the mean-density term and the third law for these two cases. It does not test the accuracy of the minimum-image approximation against the periodic Poisson field (`test_sink_pair_periodic.py`), distances beyond $L/4$, more than two sinks, or the energy.

(sn-example-particles)=
## Example 3: capture of particles

A sink of $10^9$ Msun at $(1,-0.5,0.3)$ kpc moving at $(3,0,0)$ kpc/Gyr; 150 particles of $2\times10^4$ Msun within 1 kpc with velocities $\mathbf V+\mathcal N(0,0.1^2)$ (slow relative to the sink, eligible for capture) and 50 fast particles ($\sigma_v=200$ kpc/Gyr) away from the sink. `accrete_from_baryons` once; mass, momentum and the energy increment are compared with independent computations in NumPy; the density cache; a second call.

```python
import io, sys
from contextlib import redirect_stdout
import numpy as np, cupy as cp
sys.path.insert(0, ".")
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons
from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody

with redirect_stdout(io.StringIO()):
    sim = Simulation_Class(dim=3, boundaries=[(-10.0, 10.0)] * 3, N=32, total_time=0.01, h=1e-4, output_root="<an ASCII path>")
M, V0, x0 = 1.0e9, np.array([3.0, 0.0, 0.0]), np.array([1.0, -0.5, 0.3])
sink = SinkNBody(sim, 1, [M], [x0], [V0])          # capture_radius = 2.5 dx = 1.5625 kpc
rng = np.random.default_rng(5)
n_in, n_out, m_p = 150, 50, 2.0e4                  # 150 slow particles inside 1 kpc of the sink, 50 far away and fast
dirs = rng.normal(size=(n_in, 3)); dirs /= np.linalg.norm(dirs, axis=1)[:, None]
pos_in = x0 + dirs * rng.uniform(0.1, 1.0, (n_in, 1)); vel_in = V0 + rng.normal(scale=0.1, size=(n_in, 3))
pos_out = rng.uniform(-9, 9, (n_out, 3)); pos_out[:, 0] += 8 * (np.abs(pos_out[:, 0] - x0[0]) < 3)     # keep them away from the sink
vel_out = rng.normal(scale=200.0, size=(n_out, 3))
parts = Baryons(sim, n_in + n_out, m_p * (n_in + n_out), init_profile="uniform")
parts.positions = cp.asarray(np.vstack([pos_in, pos_out])); parts.velocities = cp.asarray(np.vstack([vel_in, vel_out])); parts.invalidate_density_cache()
sim.add_baryons(parts); sim.add_baryons(sink)

P_before = M * V0 + m_p * vel_in.sum(axis=0) + m_p * vel_out.sum(axis=0)          # momentum of the sink + all particles
K_sink_part = 0.5 * M * V0 @ V0 + 0.5 * m_p * (vel_in**2).sum()                   # kinetic energy of the sink and of the particles it will take
V_new = (M * V0 + m_p * vel_in.sum(axis=0)) / (M + n_in * m_p)
dE_expected = K_sink_part - 0.5 * (M + n_in * m_p) * V_new @ V_new
rho_before = parts.deposit_to_grid()
n = sink.accrete_from_baryons([parts])
P_after = float(sink.masses[0]) * cp.asnumpy(sink.velocities)[0] + m_p * cp.asnumpy(parts.velocities).sum(axis=0)
print(f"accreted {n} of {n_in + n_out} (expected {n_in}); particles left N = {parts.N}, len(positions) = {parts.positions.shape[0]}")
print(f"mass_res = {float(sink.mass_res[0]):.6e} (expected {n_in * m_p:.6e}), mass_bh = {float(sink.mass_bh[0]):.6e}, masses = {float(sink.masses[0]):.6e}, total_accreted_mass = {sink.total_accreted_mass:.6e}")
print(f"momentum before/after: max |difference| / |P| = {np.abs(P_after - P_before).max() / np.linalg.norm(P_before):.1e}")
print(f"E_diss_kin_last = {sink.E_diss_kin_last:.6e}, independent K_before - K_after = {dE_expected:.6e}, relative difference {abs(sink.E_diss_kin_last / dE_expected - 1):.1e}")
print("deposit cache of the particles invalidated:", parts.deposit_to_grid() is not rho_before, "; a second call accretes", sink.accrete_from_baryons([parts]), "particles")
```

Result (**[run]**):

| Check | Result |
|---|---|
| particles accreted, particles left | 150 of 200 (expected 150), $N=50$, the arrays have 50 rows |
| `mass_res`, `mass_bh`, `masses`, `total_accreted_mass` | $3.0\times10^6$ (expected $3.0\times10^6$), $1.0\times10^9$, $1.003\times10^9$, $3.0\times10^6$ Msun |
| momentum of sink plus particles, before and after | difference 0 relative to $\lvert\mathbf P\rvert$ (rounding level not guaranteed in general) |
| `E_diss_kin_last` | $4.530796\times10^4$, the independently computed $K_\mathrm{before}-K_\mathrm{after}$ the same (relative difference 0) |
| deposit cache of the particles | invalidated; a second call accretes 0 particles |

The example tests the bookkeeping of one capture call (counts, mass, momentum, energy, removal of the arrays, the cache) for particles that are well inside all three criteria and for particles that are far outside. It does not test the boundary of the criteria (`test_sink_particle_accretion.py` tests $0.98$ and $1.02$ of the escape speed), several sinks, the pending arrays or the physics of a capture rate.

(sn-example-gas)=
## Example 4: Bondi accretion from uniform gas

A uniform gas of $10^3$ Msun/kpc³ with velocity $(2,-1,0.5)$ kpc/Gyr and $c_s=10$ on a $[0,20]^3$ kpc grid with $N_g=16$; a sink of $10^9$ Msun at rest at the sub-cell position $(10.3,10.2,10.1)$; $\mathrm dt=10^{-6}$ Gyr, once with `bondi_local=False` and once with `True`. For a uniform gas the sum of the CIC weights is 1, so the accreted mass is $\mathrm dt\,\cdot4\pi\lambda(GM)^2/c_s^3\cdot\rho$ (or with the local denominator).

```python
import io, sys
from contextlib import redirect_stdout
import numpy as np, cupy as cp
sys.path.insert(0, ".")
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Nbody_classes.Fluid import Fluid
from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody

with redirect_stdout(io.StringIO()):
    sim = Simulation_Class(dim=3, boundaries=[(0.0, 20.0)] * 3, N=16, total_time=0.01, h=1e-3, output_root="<an ASCII path>")
G, dV, M, dt, cs, lam = float(sim.G), float(sim.dV), 1.0e9, 1.0e-6, 10.0, float(np.exp(1.5) / 4)
shape = (16,) * 3
v_gas = np.array([2.0, -1.0, 0.5])

def run(local):
    gas = Fluid(simulation=sim, rho=1.0e3 * cp.ones(shape), vx=v_gas[0] * cp.ones(shape), vy=v_gas[1] * cp.ones(shape),
                   vz=v_gas[2] * cp.ones(shape), cs=cs, gamma=5.0 / 3.0)
    sink = SinkNBody(sim, 1, [M], [[10.3, 10.2, 10.1]], [[0.0, 0.0, 0.0]])
    sink.bondi_local = local                       # instance setting; the class default stays False
    rho0, E0 = gas.rho.copy(), gas.E.copy()
    dm = sink.accrete_from_gas(gas, dt)
    lost = float(rho0.sum() - gas.rho.sum()) * dV
    cs2 = float(5.0 / 3.0 * (2.0 / 3.0) * (E0 / rho0 - 0.5 * (v_gas @ v_gas)).mean())          # local c_s^2 = gamma (gamma - 1) (E / rho - v^2 / 2)
    rate = 4 * np.pi * lam * (G * M) ** 2 / ((cs2 + v_gas @ v_gas) ** 1.5 if local else cs ** 3)
    expected = dt * rate * 1.0e3                    # uniform gas: sum of the CIC weights is 1
    v_sink = cp.asnumpy(sink.velocities)[0]; v_exp = dm * v_gas / (M + dm)
    dE_gas = float(E0.sum() - gas.E.sum()) * dV; dK = 0.5 * float(sink.masses[0]) * v_sink @ v_sink
    print(f"bondi_local={local}: accreted {dm:.6e} Msun, rate formula {expected:.6e} (relative difference {abs(dm / expected - 1):.1e}); "
          f"gas lost {lost:.6e} (relative difference to the sink gain {abs(lost / dm - 1):.1e})")
    print(f"   sink velocity {v_sink}, expected dM v_gas / (M + dM) = {v_exp}, max relative difference {np.abs(v_sink / v_exp - 1).max():.1e}; "
          f"E_diss_kin_last = {sink.E_diss_kin_last:.6e}, gas energy lost - K_sink = {dE_gas - dK:.6e}; mass_res = {float(sink.mass_res[0]):.6e}, mass_bh = {float(sink.mass_bh[0]):.6e}")
    return sink

run(False)
run(True)
print("class attribute SinkNBody.bondi_local after both runs:", SinkNBody.bondi_local)
try:
    SinkNBody(sim, 1, [M], [[10.3, 10.2, 10.1]], [[0.0, 0.0, 0.0]]).accrete_from_gas(Fluid(simulation=sim, rho=1.0e3 * cp.ones(shape), cs=cs), -1.0)
except ValueError as error:
    print("dt = -1:", error)
```

Result (**[run]**):

| Check | `bondi_local=False` | `bondi_local=True` |
|---|---|---|
| accreted mass; relative difference to the rate formula | 284.9230 Msun; $2.2\times10^{-16}$ | 263.8726 Msun; $2.2\times10^{-16}$ |
| mass lost by the gas against the mass gained by the sink | relative difference $1.6\times10^{-14}$ | $1.0\times10^{-12}$ |
| sink velocity against $\Delta m\,\mathbf v_\mathrm{gas}/(M+\Delta m)$ | relative difference 0 | 0 |
| `E_diss_kin_last` against (gas energy lost) $-$ $K_\mathrm{sink}$ | $2.639099\times10^4$, equal | $2.444120\times10^4$, equal |
| `mass_res`, `mass_bh` | 284.9230, $10^9$ | 263.8726, $10^9$ |

`SinkNBody.bondi_local` stayed `False` on the class; `accrete_from_gas(..., -1.0)` raised `ValueError` ("dt must be finite and >= 0"). The example tests the rate, the transfer of mass and momentum and the energy bookkeeping for one geometry with every cell far above its floor and well above the mass requested. It does not test the cap by the cell mass or the shared-cell allocation (`test_sink_gas_accretion_conservation.py`), a non-uniform gas, the CIC interpolation of $c_{s,\mathrm{loc}}$ and $v_\mathrm{rel}$ (uniform here), or the gas evolution after the accretion.

(sn-example-checkpoint)=
## Example 5: checkpoint round trip of a sink system

A three-sink system with a reservoir, non-zero pending arrays, a history, non-default energy totals and settings (`uldm_model="hui"`, `bondi_local`, `uldm_to_reservoir`, a cross-section scale, counters) and an attribute that is not part of the class is written with `checkpointing._save_component`, the entry is passed through `json` (as the manifest is) and restored with `_restore_component`; the `__dict__` of both objects is compared attribute by attribute (CuPy arrays: shape, dtype and bitwise equality).

```python
import io, json, sys, tempfile
from contextlib import redirect_stdout
from pathlib import Path
import numpy as np, cupy as cp
sys.path.insert(0, ".")
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
from schronos.Functions import checkpointing as ck

with redirect_stdout(io.StringIO()):
    sim = Simulation_Class(dim=3, boundaries=[(-5.0, 5.0)] * 3, N=16, total_time=0.01, h=1e-3, output_root="<an ASCII path>")
sink = SinkNBody(sim, 3, [1e9, 2e9, 3e9], [[0, 0, 0], [1, 1, 1], [-2, 1, 0.5]], [[1, 0, 0], [0, 2, 0], [0, 0, -3]], reservoir_tau=7.0, smooth_force=False)
sink.mass_res = cp.asarray([1e6, 0.0, 2e6]); sink.masses = sink.mass_bh + sink.mass_res
sink.mass_bh_pending = cp.asarray([1e-8, 0.0, -2e-8]); sink.velocity_pending = cp.full((3, 3), 1e-17)
sink.accretion_history.append((0, 1e6)); sink.accretion_history.append(("gas_bondi", 1e-3, 2e6))
sink.total_accreted_mass = 3e6; sink.E_diss_kin_total = 1.5; sink.E_diss_formation_total = 2.5; sink.E_diss_merge_total = -0.5
sink.uldm_model, sink.uldm_cross_section_scale, sink.bondi_local, sink.uldm_to_reservoir = "hui", 1e-3, True, True
sink.E_diss_uldm_total = 0.25; sink.uldm_regularized_count = 4; sink.uldm_last_report = {"model": "hui", "dM": 1.0}
sink.deposit_to_grid(); sink._density_cache_valid = True; sink.some_user_attribute = 1                 # not a state of the class

with tempfile.TemporaryDirectory() as tmp:
    entry = json.loads(json.dumps(ck._save_component(Path(tmp), 0, sink)))              # the entry goes through the JSON manifest
    print("files:", sorted(p.name for p in Path(tmp).iterdir()), "; arrays:", sorted(np.load(Path(tmp) / entry["file"]).files))
    print("metadata keys:", sorted(entry["metadata"]))
    new = ck._restore_component(sim, Path(tmp), entry)

old, rest = vars(sink), vars(new)
print("attributes only in the original:", sorted(set(old) - set(rest)), "; only in the restored:", sorted(set(rest) - set(old)))
same, differ = [], []
for name in sorted(set(old) & set(rest)):
    a, b = old[name], rest[name]
    if isinstance(a, cp.ndarray):
        ok = isinstance(b, cp.ndarray) and a.dtype == b.dtype and a.shape == b.shape and bool(cp.array_equal(a, b))
    else:
        ok = type(a) is type(b) and a == b
    (same if ok else differ).append(name)
print("identical (value and type):", same)
print("different:", {n: (old[n], rest[n]) for n in differ if not isinstance(old[n], cp.ndarray)}, [n for n in differ if isinstance(old[n], cp.ndarray)])
print("class attributes unchanged:", SinkNBody.bondi_local, SinkNBody.uldm_model, SinkNBody.uldm_cross_section_scale)
```

In the recorded run, the checkpoint round trip preserved the saved arrays bitwise and restored the effective settings and counters. The current component file contains nine arrays, including `angular_momentum`. JSON converts history tuples to lists, and restore rebuilds the density cache. See `test_checkpoint_sink_state.py` for full checkpoint and restart coverage.

(sn-tests)=
## Initial GPU validation and timings

The table records the initial GPU runs of the listed tests from `tests/sink/` and `tests/other/`. Coverage ranges from small regression tests to analytic comparisons and measurement scripts.

| Test | Executed | Checks |
|---|---|---|
| `test_sink_validation.py` | **PASS**, 2.8 s | constructor shapes, finite and positive values, softening, capture radius, `reservoir_tau`; the sink owns its arrays; the irreversible-process guards (`dt` finite and non-negative before any change) |
| `test_sink_potential_position.py` | **PASS**, 0.5 s | the analytic sink potential is centred on the sink for any box boundaries |
| `test_sink_gravity_single_count.py` | **PASS**, 0.4 s | the wave function receives the analytic sink propagator exactly once, the sink potential is not also in the Poisson density |
| `test_sink_force_vs_analytic.py` | **PASS**, 1.6 s (8 s of the process) | the grid force of a sink against the analytic formula with the mean-density term, $N_g=64,128,256$, 200 directions per radius, for $r$ from 6 cells to $L/4$ (largest error $1.5\times10^{-2}$, mean $6.1\times10^{-4}$, tangential component $9.7\times10^{-3}$); the table also lists larger errors beyond $L/4$ |
| `test_sink_force_balance.py` | **PASS**, 4.1 s | the force on a sink with BH and reservoir is the discrete adjoint of its source; momentum balance with $\psi$ $3.5\times10^{-16}$ to $2.4\times10^{-15}$ for $N_g=32$, 33 and a moving sink |
| `test_sink_force_smoothing.py` | **PASS**, 1.4 s | action equals reaction between $\psi$ and a sink with `smooth_force` (error $8.3\times10^{-15}$ instead of $0.46$) |
| `test_sink_pair_kernel.py` | **PASS**, 1.3 s | the softened pair kernel (stable at small $x$, continuous at the switch), the third law, the force as the derivative of the energy |
| `test_sink_pair_smoothed.py` | **PASS**, 0.7 s | pair force and energy of smoothed sinks use $s^2=2\epsilon^2$ (energy change over one cell: grid against analytic $3.0\times10^{-5}$) |
| `test_sink_pair_periodic.py` | **PASS** (measurement), 1.5 s | the minimum-image plus mean-density approximation of the pair force against the periodic field of the analytic potential; asserts only the measured range ($2\times10^{-3}$ at $L/8$, $3\times10^{-2}$ at $L/4$) |
| `test_sink_pair_gravity_off.py` | **PASS** | with `use_gravity=False` two sinks have zero pair acceleration and pair energy, do not approach each other, and drain/merge book no pair energy (non-zero with gravity on) |
| `test_sink_binary_kepler.py` | **PASS**, 36 s (600 steps, $N_g=64$, 3 orbits of 200 steps) | a circular sink binary in the periodic box through `evolve`: separation error $2.5\times10^{-4}$, angular velocity error $3.3\times10^{-4}$, total momentum and centre of mass 0, angular momentum $2.9\times10^{-14}$; the reference acceleration is computed independently of the code |
| `test_sink_particle_accretion.py` | **PASS**, 0.8 s | minimum image outside the box, the choice among eligible sinks, the softened binding criterion, mass, momentum, energy bookkeeping, complete removal, cache invalidation |
| `test_sink_gas_accretion_conservation.py` | **PASS**, 2.0 s | the shared-cell allocation conserves mass and momentum of gas plus sinks |
| `test_sink_gas_accretion_energy.py` | **PASS**, 0.7 s | the specific energy of the touched cells is unchanged, gas loss equals sink gain |
| `test_sink_gas_accretion_invalid.py` | **PASS**, 1.9 s | invalid or overflowing gas states are rejected before any change; vacuum gives no accretion |
| `test_sink_bondi_local.py` | **PASS**, 0.8 s | the local Bondi-Hoyle rate; the default stays the constant $c_s$ |
| `test_sink_reservoir_pending.py` | **PASS**, 7.2 s | `drain_reservoir` moves the represented and the pending reservoir mass exactly |
| `test_sink_angular_momentum.py` | **PASS** | passive angular momentum of the sinks: capture, Bondi, ULDM, formation, merge against independent evaluations; checkpoint round trip |
| `test_sink_formation_uldm_consumption.py` | **PASS** | formation consumes gas and particles only: gas below the threshold stays untouched under a ULDM peak, the excess is measured on gas + particles |
| `test_sink_gas_eddington_cap.py` | **PASS** | optional Eddington cap: off = unchanged, on = at most $\Delta t\,\dot M_\mathrm{Edd}$ per sink, mass and momentum conserved, invalid use rejected |
| `test_sink_drain_energy_ledger.py` | **PASS** | the reservoir drain books $U_\mathrm{ss}$ into `E_diss_kin_total`, $K+W+E_\mathrm{diss}$ continuous; merge regression with different softenings |
| `test_sink_uldm_absorption_model.py` | **PASS**, 1.7 s | the numerical model of the ULDM absorption (summed rates, `expm1`, BH mass, normalised kernel, the `"hui"` closure); numerics only |
| `tests/sink/test_sink_default_cusp.py` | not timed | the default `softening_cusp` equals `softening_bh`; an explicit value is respected; equal widths book no potential energy at the drain |
| `tests/sink/test_sink_uldm_hui_resolution.py` | not timed | `"hui"` rate in a plane wave against $K_0S(\xi)\rho$ ($2\times10^{-4}$ for $N_g=32$ to 256, gravity off) and in a standing wave ($10^{-3}$ for $\sigma k\ge2$); see [ULDM kernel width](sn-uldm-kernel) |
| `tests/other/test_energy_log_synchronised.py` | not timed | the logged `E_total` is evaluated for $\psi$ synchronised with the end of the step (drift $O(h^2)$, not $O(h)$) |
| `test_sink_uldm_transaction.py` | **PASS**, 13.2 s | the absorption is a transaction; the sinks gain what $\psi$ lost (exact rational mass check, independent momentum), sub-resolution increments are kept in the pending mass |
| `test_sink_uldm_accretion.py` | **PASS**, 10.4 s | plane wave: $\Delta M=K\rho_0\,\Delta t$ to $10^{-5}$; mass of $\psi$ plus sink conserved in `evolve`; the energy is booked only with the flag on |
| `test_sink_merging_model.py` | **PASS**, 0.8 s | merging uses the same energy model as the diagnostics; mutual-energy binding criterion; conservation |
| `test_sink_merging.py` | **PASS**, 18.0 s | a pair across the periodic edge merges at the edge; the softened bound check; energy bookkeeping; the `sim.sink_merging` flag in a short `evolve` |
| `test_sink_single_system.py` | **PASS**, 2.9 s | exactly one `SinkNBody` per simulation; several sinks inside one |
| `test_sink_pending_accretion.py` | **PASS**, 0.7 s | compares compensated masses and momentum against rational arithmetic after particle capture, gas accretion and merging, using masses near $3\times10^9$ solar masses and an artificially large pending velocity of $10^{-3}$ |
| `test_sink_gas_accretion_overflow.py` | **PASS**, 0.6 s | four coincident sinks have finite individual requests whose per-cell sum overflows. The code raises `ValueError` before updating the state |
| `test_sink_source_operator.py` | **PASS**, 0.7 s | $\sum \rho_\mathrm{sink}\phi_w\,\mathrm dV$ and $\sum \rho_w\phi_\mathrm{sink}\,\mathrm dV$ agree to $10^{-10}$ for a BH with a reservoir over several sub-cell shifts and two Fourier modes |
| `test_sink_formation_candidates.py` | **PASS**, 1.1 s | a rejected higher candidate does not suppress a valid lower neighbour; no duplicates |
| `test_sink_formation_geometry.py` | **PASS**, 1.5 s | physical footprint (also anisotropic), gas-only, particle-only and mixed formation, conservation, floor, overlap, ULDM-only peaks, validation |
| `test_sink_formation.py` | **PASS**, 56 s | formation through `evolve` for particles and gas (threshold, one sink at the centre, conservation, default source) |
| `tests/other/test_checkpoint_sink_state.py` | **PASS**, 11.1 s | per-instance settings, pending arrays, counters, the formation tracker survive a checkpoint; legacy checkpoints are rejected or migrated explicitly; resumed run equals uninterrupted run (small grid) |
| `tests/other/test_checkpoint_extras.py` | **PASS**, 5.1 s | `Fluid.E_guard_injected` survives a checkpoint; this test does not involve sinks |
| `tests/other/test_static_potential_baryons.py` | **PASS**, 32.9 s | a particle, a sink and gas in a static periodic well: position against the analytic oscillation, conservation of $K+W$ including $W_\mathrm{static}$, resume bitwise |
| `tests/other/test_scribe_diagnostics_fixes.py` | **PASS**, 1.6 s | robustness fixes of Scribe and Diagnostics (not specific to sinks) |
| `tests/other/test_sink_config_validation.py` | **PASS**, 1.5 s | unknown `sink_formation` keys are rejected with a suggestion; a missing threshold prints a warning |
| `tests/other/test_energy_event_audit.py`, `..._merge.py` | **PASS**, 33.6 s and 1.4 s | the per-event energy audit does not change the physics; ledger increments against the mechanical change; formation followed by a merger gives two rows |
| `tests/other/test_propagator_sink_low_dim.py` | **PASS**, 0.7 s | the analytic sink potential works for `dim` 1, 2 and 3 (with a stand-in sink) |
| `tests/sink/test_sink_oscillation_in_soliton.py` | **not run** | a light sink released off-centre in a soliton oscillates (period against a frozen-force reference, amplitude), $N_g=64$, $h=5\times10^{-4}$ Gyr, two reference periods; the step count depends on the measured period, no time estimate |
| `tests/sink/test_boss_bodenheimer.py` | **not run** | the Boss-Bodenheimer collapse with sink formation, $N_g=64$, 300 steps with gas and gravity |
| `tests/sink/sink_grav1.py`, `sink_grav2.py` | **not run** | measurement scripts, two sinks falling together (4500 steps) and orbiting (7000 steps) at $N_g=64$; from the 0.06 s per step of the Kepler test about 5 and 7 minutes |
| `tests/sink/sink_energy_conservation.py` | **not run** | measurement script: energy conservation of a binary at 200 and 400 steps per orbit and of a sink in a medium at $N_g=128$; time not estimated |
| `tests/sink/tb_uldm_hui_resolution.py`, `tb_uldm_hui_energy.py` | measurement scripts | the `"hui"` rate and its energy bookkeeping against the grid resolution and the kernel width ([ULDM kernel width](sn-uldm-kernel)) |
| `tests/sink/sink_friction.py`, `sink_friction_scan.py` | **not run** | measurement scripts of the dynamical friction of a sink in $\psi$ (up to $N_g=256$, environment variables); minutes to hours, not estimated |
| `tests/sink/t2_aggregate.py`, `plot_boss_bodenheimer.py` | **not run** | post-processing and plot scripts |

The initial batch took about 4.5 minutes excluding process startup. A targeted rerun covered compensated accretion and merging, overflow checks, and the Fourier-space smoothed density.

## Follow-up validation of the current numerical implementation

Native RTX 3070 checks passed for the represented gas loss, atomic rejection of overflowing momentum, preservation of sub-ULP velocity corrections, the source operator and its energy gradient, and the audit of gas cooling across a checkpoint. The instantaneous sink–wave force residual was below $8\times10^{-15}$ over the tested off-grid positions. The analytic-force comparison also passed at $64^3$, $128^3$, and $256^3$. In the 215-step collapse regression, the event rows plus the between-event residual reproduced the change in the main energy diagnostic to $2.1\times10^{-16}$ relative. This measures agreement between the audit and the main diagnostic. Mechanical energy conservation over time, complete energy balances for sub-grid events, and the physical interpretation of the booked losses require separate validation.

On the existing RTX 3070 reference set, all four `compare` cases and all seven `diagnostics-check` cases were bitwise identical. The compatibility check passed and all twelve optimization cases were exact. The reference sink uses `smooth_force=False`. The dedicated force and accretion regressions exercise the updated paths. The full `run_all.py` suite was not repeated for this follow-up.

(sn-unverified)=
## Not verified

- The accuracy of the physical sink models: the capture criteria for particles, the Bondi and Bondi-Hoyle accretion rates, the ULDM absorption rates (`"area"` and the experimental `"hui"`) against any measurement or calculation outside the code; the references quoted in the docstrings (Bucciotti and Trincherini; Hui et al.; Federrath et al.; Truelove et al.) were not checked.
- Orders 4 and 6 and `baryon_time_centered_force` with sinks in a run; the time reversal of `drift` with a non-zero force; convergence with the step $h$ and with the grid for a sink in a medium (the friction and oscillation scripts were not run).
- Long runs with accretion, formation and merging together; a resumed run with formation, gas and particles compared with an uninterrupted one; the Boss-Bodenheimer result.
- The cost of `check_and_create_sinks`, of a run with many ($>50$) sinks beyond the single calls measured above, and the memory of the accretion from $10^6$ particles; the profile of the individual kernels.
- The accuracy of the pair energy against the grid integral beyond the cases of `test_sink_pair_smoothed.py`; the effect of the new `deposit_to_grid_smoothed` on the logged `W_self` of a long run (only the cross-energy identity was tested).
- 1D and 2D simulations with a sink system (the constructor requires a 3D simulation; the analytic sink potential alone was run for `dim` 1 and 2 with a stand-in object by `test_propagator_sink_low_dim.py`).
- Two simulations with sinks in one Python process were not compared beyond `test_checkpoint_sink_state.py` (item 5 of its docstring); GPU memory of the sink FFT arrays for large grids.
