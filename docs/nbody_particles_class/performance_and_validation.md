# Performance and validation

Measurements marked **[run]** were recorded on an RTX 3070 notebook on 2026-11-30. Historical convergence results identify the source revision.

Timings on a shared GPU are indicative.

(nb-cost)=
## Cost

Mean of 20 calls after warm-up, with `cp.cuda.Stream.null.synchronize()` before and after the loop, on a GPU shared with other processes **[run]**:

| Call | $N_g=32$ | $N_g=64$ |
|---|---|---|
| `deposit_to_grid` (cache invalidated), $10^3$, $10^5$, $10^6$ particles | 8.5, 7.5, 11.0 ms | 8.0, 9.6, 9.7 ms |
| `_interpolate_force_trilinear`, $10^3$, $10^5$, $10^6$ particles | 13.7, 14.9, 28.9 ms | 13.9, 17.3, 27.1 ms |
| `interpolate_force_from_grid` (four FFTs and the interpolation), $10^3$ particles | 19.5 ms | 18.3 ms |
| `drift`, $10^5$ particles, zero force, one substep | 39.0 ms | 43.3 ms |

The timings are scattered by tens of percent between repeats, depend little on the grid size between 32 and 64 and show no clear trend with $N$ below $10^5$; they are indicative only and were not profiled per kernel, so the cause (kernel launches, device-to-host transfers, the shared GPU) is **[unverified]**. A `drift` call needs $n+1$ force evaluations for $n$ substeps and two device-to-host transfers of the scalar maxima ([drift](nb-drift)), so its cost grows with the number of substeps (up to 50). Memory is described on [Particles](nb-state): $48N$ bytes persistent, grid-sized and particle-sized temporaries per call; it was not measured.

(nb-example-deposit)=
## Example 1: deposit and force interpolation against known values

`NBody.deposit_to_grid` and `interpolate_force_from_grid` on a 32³ grid on $[-1,1)^3$ ($\mathrm dx=1/16$), without evolving anything. (1) A particle of mass 2 at an offset $(0.25,0.5,0.75)$ cells from a node: the 8 node masses are compared with $m\,W^xW^yW^z$; a particle 0.25 cell below $x_\mathrm{max}$ shares two nodes across the periodic boundary. A particle at $x=-1.3$ is compared with its periodic image at $x=0.7$. (2) 1000 particles in $[-0.8,0.8]^3$: total mass and centre of mass. (3) A potential $\Phi=A\sum_d(1-\cos kx_d)$, $k=2\pi/L$: the force at 2000 random positions and at the grid nodes against $-A\,k\sin kx_d$. (4) Five deposits of the same $10^5$ positions are compared bit for bit.

```python
import io, sys
from contextlib import redirect_stdout
import numpy as np, cupy as cp
sys.path.insert(0, ".")
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons

N, L = 32, 2.0                                    # grid 32^3 on [-1, 1)^3, dx = 1/16
with redirect_stdout(io.StringIO()):
    sim = Simulation_Class(dim=3, boundaries=[(-1.0, 1.0)] * 3, N=N, total_time=0.1, h=1e-3, output_root="<an ASCII path>")
dx, dV = L / N, sim.dV
nodes = -1.0 + dx * np.arange(N)                  # node coordinates: x_i = x_min + i dx
X, Y, Z = np.meshgrid(nodes, nodes, nodes, indexing="ij")

def particles(n, total_mass, pos):
    b = Baryons(sim, n, total_mass, init_profile="uniform")
    b.positions = cp.asarray(pos, dtype=cp.float64); b.invalidate_density_cache()
    return b

# 1) one particle of mass 2 at a known position: offsets (0.25, 0.5, 0.75) cells from the node (5, 7, 9)
m = 2.0
rho = cp.asnumpy(particles(1, m, [[-1 + 5.25 * dx, -1 + 7.5 * dx, -1 + 9.75 * dx]]).deposit_to_grid())
expected = {(5 + i, 7 + j, 9 + k): m * wx * wy * wz for i, wx in ((0, .75), (1, .25)) for j, wy in ((0, .5), (1, .5)) for k, wz in ((0, .25), (1, .75))}
print("1) non-zero nodes:", int((rho > 0).sum()), " max |node mass - expected| / m:", max(abs(rho[c] * dV - v) for c, v in expected.items()) / m)
edge = cp.asnumpy(particles(1, m, [[1 - 0.25 * dx, 0.0, 0.0]]).deposit_to_grid()) * dV      # 0.25 cell below x_max: shares nodes 31 and 0
print("   periodic edge: mass in node 31 and node 0:", edge[31, 16, 16], edge[0, 16, 16], "(expected 0.5 and 1.5)")
outside = particles(1, m, [[-1.3, 0.3, 0.2]]).deposit_to_grid(); image = particles(1, m, [[0.7, 0.3, 0.2]]).deposit_to_grid()
print("   particle at x = -1.3 gives the same array as its image at x = 0.7:", bool(cp.array_equal(outside, image)))

# 2) 1000 particles away from the boundary: total mass, centre of mass and dipole
p = np.random.default_rng(1).uniform(-0.8, 0.8, (1000, 3)); M = 3.0
rho = cp.asnumpy(particles(1000, M, p).deposit_to_grid())
com = np.array([(rho * G).sum() * dV for G in (X, Y, Z)]) / (rho.sum() * dV)
print("2) mass error:", rho.sum() * dV / M - 1, " centre of mass, max |grid - particles|:", np.abs(com - p.mean(axis=0)).max())

# 3) force from a potential: Phi = A sum_i (1 - cos(k x_i)), F = -grad Phi = -A k sin(k x_i)
A, k = 1.0, 2 * np.pi / L
Phi = cp.asarray(A * sum(1 - np.cos(k * G) for G in (X, Y, Z)))
q = np.random.default_rng(2).uniform(-1, 1, (2000, 3))
F = cp.asnumpy(particles(2000, 1.0, q).interpolate_force_from_grid(Phi)); Fe = -A * k * np.sin(k * q)
print("3) force at 2000 random points: max |F - F_exact| / max |F_exact| =", np.abs(F - Fe).max() / np.abs(Fe).max(), " bound (k dx)^2 / 8 =", (k * dx) ** 2 / 8)
nd = particles(N, 1.0, np.stack([nodes, nodes[::-1], nodes], axis=1))
print("   at the grid nodes: max |F - F_exact| =", np.abs(cp.asnumpy(nd.interpolate_force_from_grid(Phi)) + A * k * np.sin(k * cp.asnumpy(nd.positions))).max())

# 4) repeatability of the deposit: five deposits of the same 10^5 positions
dense = particles(100000, 1.0, np.random.default_rng(3).uniform(-1, 1, (100000, 3)))
first = dense.deposit_to_grid().copy(); same = []
for _ in range(5):
    dense.invalidate_density_cache(); same.append(bool(cp.array_equal(first, dense.deposit_to_grid())))
print("4) five repeated deposits of 1e5 particles bitwise equal to the first:", same)
```

Result (**[run]**):

| Check | Result |
|---|---|
| non-zero nodes of one particle | 8, largest deviation of the node masses from $m\,W^xW^yW^z$: 0 |
| particle 0.25 cell below $x_\mathrm{max}$ | 0.5 in node 31, 1.5 in node 0 (expected 0.5 and 1.5) |
| particle at $x=-1.3$ against its image at $x=0.7$ | identical arrays |
| total mass of 1000 particles | relative error 0 (this case; a deposit sums weights that add to 1, so equality up to rounding is expected in general) |
| centre of mass, grid against particles | $1.5\times10^{-17}$ |
| force at 2000 random points | $4.79\times10^{-3}$ of the largest force (bound $(k\,\mathrm dx)^2/8=4.82\times10^{-3}$) |
| force at the grid nodes | $5.9\times10^{-14}$ (absolute, forces of order 1) |
| five deposits of the same $10^5$ positions | none of the five repeats equals the first bit for bit |

The last row is the order of the atomic additions of `scatter_add`, which the GPU decides: in a separate run of 20 deposits per size 1, 2 and 10 particles gave identical arrays every time, 1000 particles in 19 of 20, $10^5$ in none (largest relative difference $2\times10^{-17}$ and $3\times10^{-16}$) **[run]**. The density, and everything computed from it, is therefore reproducible only to rounding for runs with many particles.

The example tests the cloud-in-cell weights, the periodic wrap of the deposit, the mass and first-moment conservation of the deposit in these cases, the repeatability of the deposit and the accuracy of the FFT gradient plus the linear interpolation for one smooth mode. It does not test a density with strongly clustered particles, a node exactly on the boundary, or the Poisson solver.

(nb-example-oscillator)=
## Example 2: drift in a cosine well, convergence in $h$

One particle in the periodic cosine well $\Phi=V_p\,(1-\cos kx)$, $k=\pi$, $\omega^2=V_pk^2$ with $\omega=4$ (approximately harmonic near the minimum, where the small-oscillation frequency is $\omega$), started at rest at $x_0=0.05$ (kpc, Gyr). The force grid is the analytic $-V_pk\sin kx$ at the grid nodes, passed to `drift` as a tuple. The particle feels the force interpolated linearly between the nodes: a piecewise-linear approximation of the sine, so the field it moves in differs from the exact cosine well and the motion is not that of an exact harmonic oscillator. The reference is a classical RK4 integration (step $10^{-5}$) in **the same** piecewise-linear force, so only the time integration is measured, and the spatial interpolation error (which changes the period: $T=1.5759$ against $2\pi/\omega=1.5708$ for the linear oscillator) is not part of the error. The particle is integrated for one period in $20,40,80,160$ windows of length $h=T/\text{windows}$ with one substep per window (made certain by setting `sim.dx` to a large value in the script, which switches the step criteria off; the real value is restored), and then with the substeps chosen by `drift`. The energy is that of the interpolated force on the axis, $\tfrac12v^2+\Phi_\mathrm{grid}(x)$ with $\Phi_\mathrm{grid}$ the integral of that force (a one-dimensional force always has an antiderivative).

```python
import io, sys
from contextlib import redirect_stdout
import numpy as np, cupy as cp
sys.path.insert(0, ".")
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons

N, dx = 32, 2.0 / 32
with redirect_stdout(io.StringIO()):
    sim = Simulation_Class(dim=3, boundaries=[(-1.0, 1.0)] * 3, N=N, total_time=0.1, h=1e-3, output_root="<an ASCII path>")
nodes = -1.0 + dx * np.arange(N)
X = np.meshgrid(nodes, nodes, nodes, indexing="ij")[0]
k, omega, x0 = np.pi, 4.0, 0.05                    # periodic well Phi = Vp (1 - cos(k x)), omega^2 = Vp k^2
Vp = omega ** 2 / k ** 2
Fx = cp.asarray(-Vp * k * np.sin(k * X)); zero = cp.zeros_like(Fx)
forces = (Fx, zero, zero)                          # force grids for NBody.drift (tuple of three)

# reference: RK4 (step 1e-5) in the force the particle feels on the axis, i.e. the grid force interpolated linearly in x
xe = np.append(nodes, 1.0); Fe = np.append(cp.asnumpy(Fx[:, 16, 16]), cp.asnumpy(Fx[0, 16, 16]))
F = lambda x: np.interp(((x + 1) % 2) - 1, xe, Fe)
xs = np.linspace(-0.08, 0.08, 160001)
Phid = -np.concatenate([[0], np.cumsum(0.5 * (F(xs[1:]) + F(xs[:-1])) * np.diff(xs))]); Phid -= np.interp(0.0, xs, Phid)
E = lambda x, v: 0.5 * v * v + np.interp(x, xs, Phid)                  # energy of the interpolated field
dt, n = 1e-5, 200000; ref = np.empty((n + 1, 2)); x, v = x0, 0.0; ref[0] = x, v
for i in range(n):
    k1x, k1v = v, F(x); k2x, k2v = v + dt / 2 * k1v, F(x + dt / 2 * k1x); k3x, k3v = v + dt / 2 * k2v, F(x + dt / 2 * k2x); k4x, k4v = v + dt * k3v, F(x + dt * k3x)
    x += dt / 6 * (k1x + 2 * k2x + 2 * k3x + k4x); v += dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v); ref[i + 1] = x, v
i = np.where((ref[:-1, 1] < 0) & (ref[1:, 1] >= 0))[0][0]; T = 2 * (i - ref[i, 1] / (ref[i + 1, 1] - ref[i, 1])) * dt
print(f"period in the grid field T = {T:.5f}  (2 pi / omega = {2 * np.pi / omega:.5f})")

def run(windows, one_substep):
    b = Baryons(sim, 1, 1.0, init_profile="uniform")
    b.positions = cp.asarray([[x0, 0.0, 0.0]]); b.velocities = cp.zeros((1, 3)); b.invalidate_density_cache()
    real_dx = sim.dx
    if one_substep: sim.dx = [1.0e3] * 3           # makes the step criteria inactive: exactly one DKD step per window
    calls = [0]; trilinear = b._interpolate_force_trilinear
    def counted(*a): calls[0] += 1; return trilinear(*a)
    b._interpolate_force_trilinear = counted
    h, err, dE = T / windows, 0.0, 0.0
    for j in range(1, windows + 1):
        b.drift(h, forces); x, v = float(b.positions[0, 0]), float(b.velocities[0, 0])
        err = max(err, abs(x - np.interp(j * h / 1e-5, np.arange(n + 1), ref[:, 0])) / x0); dE = max(dE, abs(E(x, v) / E(x0, 0.0) - 1))
    sim.dx = real_dx
    return err, dE, calls[0] / windows

print("one substep per window:")
for w in (20, 40, 80, 160):
    err, dE, c = run(w, True); print(f"  h = T/{w}: max |x - x_ref| / x0 = {err:.2e}   max |dE/E| = {dE:.2e}")
print("substeps chosen by drift:")
for w in (10, 20, 40):
    err, dE, c = run(w, False); print(f"  h = T/{w}: max |x - x_ref| / x0 = {err:.2e}   max |dE/E| = {dE:.2e}   force evaluations per window = {c:.1f}")
```

Result (**[run]**; the largest position error over all windows of the period, relative to $x_0$, and the largest relative change of the energy):

| windows per period | $h$ | one substep: position error | one substep: energy | substeps chosen by `drift`: position error | energy | force evaluations per window |
|---|---|---|---|---|---|---|
| 10 | $T/10$ | | | $7.89\times10^{-3}$ | $1.57\times10^{-2}$ | 3.6 |
| 20 | $T/20$ | $1.98\times10^{-2}$ | $2.53\times10^{-2}$ | $2.93\times10^{-3}$ | $8.02\times10^{-3}$ | 2.8 |
| 40 | $T/40$ | $4.96\times10^{-3}$ | $6.21\times10^{-3}$ | $4.96\times10^{-3}$ | $6.21\times10^{-3}$ | 2.0 |
| 80 | $T/80$ | $1.24\times10^{-3}$ | $1.54\times10^{-3}$ | | | |
| 160 | $T/160$ | $3.09\times10^{-4}$ | $3.86\times10^{-4}$ | | | |

With one substep the error falls by a factor of 4.0 at every halving of $h$ (order 2.00) for the position and for the energy. With the criteria active the integrator takes 2 to 3 substeps for the larger windows (a window of $T/10$ needs 3.6 force evaluations on average, that is 2.6 substeps) and one substep from $T/40$ on (2 evaluations); the error then no longer follows a power of $h$ (it was smaller at $T/20$ than the one-substep value, and equal at $T/40$ where both use one substep).

The example tests the order of the DKD integration and the substep rule in a smooth static field in 1D on a grid axis. It does not test a field that changes in time (see the tests below), several particles, the 3D motion (where the interpolated force is not in general the gradient of an interpolated potential, [Conservation](nb-conservation)), a velocity-limited step other than the counted substeps, or the particles' own gravity.

(nb-example-hernquist)=
## Example 3: Hernquist sampling

$2\times10^5$ particles with `init_profile="hernquist"`, $a=0.5$, at the centre of the box, with `cp.random.seed(1)`. The radii are compared with the Hernquist cumulative mass $M(<r)/M=r^2/(r+a)^2$: the median and the mass in the **five** shells bounded by the six edges $0.1,0.25,0.5,1,2,4$ times $a$ (the shell masses are normalized by the total sample, so shells beyond $4a$ and inside $0.1a$ are not examined); then the velocities with a bulk velocity and a dispersion, the truncation, and the reproducibility with a fixed seed.

```python
import io, sys
from contextlib import redirect_stdout
import numpy as np, cupy as cp
sys.path.insert(0, ".")
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons

with redirect_stdout(io.StringIO()):
    sim = Simulation_Class(dim=3, boundaries=[(-1.0, 1.0)] * 3, N=32, total_time=0.1, h=1e-3, output_root="<an ASCII path>")
N, a = 200000, 0.5
cp.random.seed(1)
b = Baryons(sim, N, 1.0, init_profile="hernquist", scale_radius=a, center=(0.0, 0.0, 0.0))
r = cp.asnumpy(cp.linalg.norm(b.positions, axis=1))
print("median r / a:", np.median(r) / a, " Hernquist half-mass radius / a:", 1 / (np.sqrt(2) - 1))
edges = np.array([0.1, 0.25, 0.5, 1, 2, 4]) * a
measured = np.histogram(r, bins=edges)[0] / N
exact = (edges[1:] / (edges[1:] + a)) ** 2 - (edges[:-1] / (edges[:-1] + a)) ** 2         # M(<r)/M = r^2 / (r + a)^2
print("shell mass fraction, measured / exact:", np.round(measured / exact, 4), " Poisson 1-sigma:", np.round(1 / np.sqrt(measured * N), 4))
print("largest radius / a (untruncated):", r.max() / a, "  fraction with r > 1:", float((cp.asarray(r) > 1.0).mean()), " exact:", 1 - (1 / (1 + a)) ** 2)

hv = Baryons(sim, N, 1.0, init_profile="hernquist", scale_radius=a, velocity=(1.0, 2.0, 3.0), vel_sigma=0.3)
print("velocity mean:", np.round(cp.asnumpy(hv.velocities.mean(axis=0)), 4), " std:", np.round(cp.asnumpy(hv.velocities.std(axis=0)), 4), "(bulk (1, 2, 3), sigma 0.3)")
ht = Baryons(sim, N, 1.0, init_profile="hernquist", scale_radius=a, truncation_radius=1.0)
print("truncated at 1.0: largest radius =", float(cp.linalg.norm(ht.positions, axis=1).max()))
cp.random.seed(7); p1 = Baryons(sim, 1000, 1.0, init_profile="hernquist").positions.copy()
cp.random.seed(7); p2 = Baryons(sim, 1000, 1.0, init_profile="hernquist").positions.copy()
print("same cp.random.seed -> identical positions:", bool(cp.array_equal(p1, p2)))
print("shell z-scores (measured/exact - 1) / sigma:", np.round((measured / exact - 1) / (1 / np.sqrt(measured * N)), 2))
```

Fixed-seed measurements **[run]**.

| Check | Result |
|---|---|
| median of $r/a$ | 2.412 (exact $1/(\sqrt2-1)=2.414$, difference 0.08 %) |
| mass fraction in the five shells, measured / exact | 0.9968, 0.9981, 0.9989, 1.0022, 1.0023 (Poisson 1σ: 0.0126, 0.0084, 0.0060, 0.0051, 0.0051; deviations $-0.25,-0.23,-0.19,+0.43,+0.46\,\sigma$) |
| largest radius, untruncated | $8.5\times10^{5}\,a$; fraction with $r>1$: 0.5555 (exact 0.5556) |
| velocity with `velocity=(1,2,3)`, `vel_sigma=0.3` | mean 0.9986, 1.9996, 3.0004; std 0.2994, 0.2995, 0.3012 |
| `truncation_radius=1.0` | largest radius 0.999995 |
| same `cp.random.seed` | identical positions |

The example tests the radial sampling against the cumulative mass of the formula for one seed (all five shells within $0.5\,\sigma$, which is a statistical statement about one sample, not a proof), the bulk velocity and dispersion of the generated velocities, the truncation and the reproducibility with a seed. It does not test the isotropy of the directions, the density profile $\rho(r)$ pointwise, the Hernquist rotation (covered by the regression test below), or that the velocities are consistent with the potential of the sphere (they are not set from it).

(nb-example-disk)=
## Example 4: exponential disk sampling

$2\times10^5$ particles with `init_profile="disk"`, $R_d=0.2$, seed 1. The cylindrical radius is compared with the cumulative distribution $P(<R)=1-e^{-R/R_d}(1+R/R_d)$ of the surface density $\Sigma\propto e^{-R/R_d}$ (Kolmogorov–Smirnov distance) and its mean with $2R_d$.

```python
import io, sys
from contextlib import redirect_stdout
import numpy as np, cupy as cp
sys.path.insert(0, ".")
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons

with redirect_stdout(io.StringIO()):
    sim = Simulation_Class(dim=3, boundaries=[(-1.0, 1.0)] * 3, N=32, total_time=0.1, h=1e-3, output_root="<an ASCII path>")
N, Rd = 200000, 0.2
cp.random.seed(1)
d = Baryons(sim, N, 1.0, init_profile="disk", radius=Rd, center=(0.0, 0.0, 0.0))
x = np.sort(cp.asnumpy(cp.linalg.norm(d.positions[:, :2], axis=1)) / Rd)
cdf = 1 - np.exp(-x) * (1 + x)                                   # P(<R) of the surface density exp(-R/Rd)
ks = np.max(np.abs(cdf - np.arange(1, N + 1) / N))
print(f"mean R / Rd = {x.mean():.4f} (expected 2), Kolmogorov-Smirnov distance = {ks:.2e} (5% critical value {1.36 / np.sqrt(N):.2e})")
print("mean |z| =", float(cp.abs(d.positions[:, 2]).mean()), "(scale height 0.1);  mean v_phi =", float(cp.linalg.norm(d.velocities[:, :2], axis=1).mean()), "(200 * 1.0227 = 204.54)")
```

Result (**[run]**): $\langle R\rangle/R_d=2.0035$ (expected 2), Kolmogorov–Smirnov distance $1.57\times10^{-3}$ (5 % critical value $3.04\times10^{-3}$), $\langle\lvert z\rvert\rangle=0.0998$ (scale height 0.1), mean $v_\varphi=204.54$ ($200\times1.0227$). The regression test makes the same comparison for $2\times10^5$ particles, $R_d=0.07$ and the seed 11. The example tests the radial law of the sampling; it does not test the vertical profile beyond its mean, the isotropy of the azimuth, or any dynamical property (the disk is not in equilibrium).

(nb-example-selfforce)=
## Example 5: self-force and the momentum of a pair

(1) The acceleration a single particle receives from its own density (CIC, Gaussian shape, Poisson solver of the simulation, filtered spectral gradient, interpolation), compared with the acceleration of each of a pair at distance 0.39 kpc (6.3 $\mathrm dx$, nearly along $x$) and with the Ewald sum of the periodic box. The particles are registered with `sim.baryonic_matter` because the filtered force grids are built only for registered particles. (2) A pair of $10^6$ Msun particles integrated for $T=0.04$ Gyr with windows $h=2,1,0.5\times10^{-3}$ Gyr; the force grids are rebuilt from the deposited density before every window (the frozen force of `Evolution_Class` order 2), and $\lvert\mathbf v_1+\mathbf v_2\rvert/\lvert\mathbf v_1\rvert$ is the momentum that is not conserved.

```python
import io, sys
from contextlib import redirect_stdout
import numpy as np, cupy as cp
sys.path.insert(0, ".")
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons

with redirect_stdout(io.StringIO()):
    sim = Simulation_Class(dim=3, boundaries=[(-1.0, 1.0)] * 3, N=32, total_time=0.1, h=1e-3, output_root="<an ASCII path>")
    sim.initialize_simulation()                    # builds the Poisson solver and the force operator

def gravity_forces(b):
    """Force grids of the gravity of the particles alone: CIC deposit -> Gaussian shape -> Poisson -> spectral gradient."""
    sim.baryonic_matter = [b]                       # the particle filter is built only for registered particles
    phi = sim.propagator.compute_gravity_potential(sim.propagator.smooth_particle_density([b.deposit_to_grid()]))
    return sim.propagator.compute_force_grids_from_potential(phi)

# 1) instantaneous self-force: one particle of 1e9 Msun at an off-node position, and a pair at distance 0.4 kpc
M = 1e9
one = Baryons(sim, 1, M, init_profile="uniform"); one.positions = cp.asarray([[0.1234, -0.0777, 0.3011]]); one.invalidate_density_cache()
self_a = cp.asnumpy(one._interpolate_force_trilinear(*gravity_forces(one).for_particles()))[0]
pair = Baryons(sim, 2, 2 * M, init_profile="uniform"); pair.positions = cp.asarray([[-0.20, 0.01, 0.0], [0.19, -0.02, 0.03]]); pair.invalidate_density_cache()
a = cp.asnumpy(pair._interpolate_force_trilinear(*gravity_forces(pair).for_particles()))
print(f"1) |a_self| = {np.linalg.norm(self_a):.2e};  pair |a1| = {np.linalg.norm(a[0]):.2e}, |a1 + a2| = {np.linalg.norm(a.sum(axis=0)):.2e};  ratio self / pair = {np.linalg.norm(self_a) / np.linalg.norm(a[0]):.1e}")

# 2) momentum of the pair (1e6 Msun each) over T = 0.04 Gyr, the force rebuilt from the deposited density before every window
M = 1e6
for h in (2e-3, 1e-3, 5e-4):
    b = Baryons(sim, 2, 2 * M, init_profile="uniform"); b.positions = cp.asarray([[-0.20, 0.01, 0.0], [0.19, -0.02, 0.03]]); b.invalidate_density_cache()
    for _ in range(round(0.04 / h)):
        b.drift(h, gravity_forces(b))
    v1 = float(cp.linalg.norm(b.velocities[0]))
    print(f"2) h = {h}: |v1| = {v1:.4f}, |v1 + v2| / |v1| = {float(cp.linalg.norm(b.velocities.sum(axis=0))) / v1:.3e}")

# 3) the same pair, kick-drift-kick with the force grid rebuilt from the deposited density at EVERY force evaluation (no frozen force)
for h in (2e-3, 1e-3, 5e-4):
    b = Baryons(sim, 2, 2 * M, init_profile="uniform"); b.positions = cp.asarray([[-0.20, 0.01, 0.0], [0.19, -0.02, 0.03]]); b.invalidate_density_cache()
    for _ in range(round(0.04 / h)):
        b.velocities += 0.5 * h * b._interpolate_force_trilinear(*gravity_forces(b).for_particles())
        b.positions += h * b.velocities
        b.invalidate_density_cache()
        b.velocities += 0.5 * h * b._interpolate_force_trilinear(*gravity_forces(b).for_particles())
    v1 = float(cp.linalg.norm(b.velocities[0]))
    print(f"3) h = {h}: |v1 + v2| / |v1| = {float(cp.linalg.norm(b.velocities.sum(axis=0))) / v1:.3e}")
```

Result (**[run]**):

| Check | Result |
|---|---|
| acceleration of a single particle from its own density | $3.3\times10^{-11}$ kpc/Gyr² |
| acceleration of each of the pair; sum of the two | $2.79\times10^{4}$; $5.4\times10^{-11}$ kpc/Gyr² (ratio self / pair $1.2\times10^{-15}$) |
| the same pair, Ewald force of the periodic box / isolated Newton force | $2.82\times10^{4}$ / $2.92\times10^{4}$ kpc/Gyr² (measured / Ewald $=0.989$) |
| $\lvert\mathbf v_1+\mathbf v_2\rvert/\lvert\mathbf v_1\rvert$ after $T=0.04$ Gyr, $h=2,1,0.5\times10^{-3}$, force frozen over the window (loop 2) | $4.74\times10^{-3}$, $2.44\times10^{-3}$, $1.24\times10^{-3}$ (with $\lvert\mathbf v_1\rvert=1.167,1.193,1.206$) |
| the same, kick-drift-kick with the grid rebuilt at every force evaluation (loop 3) | $7.0\times10^{-16}$, $2.9\times10^{-16}$, $6.5\times10^{-16}$ |

The first row tests the instantaneous self-force cancellation for one off-node position and one pair geometry ([Numerical scheme](nb-selfforce)); it says nothing about the self-force of a particle that moved within a frozen field. The second shows that the momentum of the pair is not conserved and that the deviation halves with $h$ (first order). **Cause: the frozen force of the window, not the operator and not the diagnostic.** The grid is built from the positions at the start of the window but evaluated at the displaced positions, so the two forces of a pair are no longer equal and opposite (the instantaneous symmetry $10^{-15}$ holds only where the grid was built); loop 3, which rebuilds the grid before each of its two half kicks, conserves the momentum to rounding for every $h$. The time-centred force that `Evolution_Class` uses by default (`baryon_time_centered_force = True`) averages the start and the predicted end force and is second order in the production runs ([Energy and momentum of a bound pair](nb-gravity-energy)); loop 2 emulates the frozen option only; the pair now attracts with the Ewald force to 1.1 %, and the earlier version of this example (bare CIC point sources, spectral gradient) gave $2.6\times10^{3}$ kpc/Gyr², a factor 11 too small for this nearly axial pair, with $\lvert\mathbf v_1+\mathbf v_2\rvert/\lvert\mathbf v_1\rvert=0.131,0.069,0.036$ **[run]** ([Gravity of the particles](nb-gravity)); the share of the frozen force was not separated from other sources, and angular momentum and energy of the orbit were not measured.

(nb-gravity-energy)=
## Energy and momentum of a bound pair and of $\psi$ with particles

Measured with the production step (`tests/particle/study_particle_pair_energy.py`, `study_particle_energy_psi.py`; local RTX 3070, 2026-12-15). The discrete energy is the one belonging to the smoothing: $E=\sum\tfrac12mv^2+U$ with the interaction energy $U=\int\rho_{s1}\Phi[\rho_{s2}]\,\mathrm dV$ of the two Gaussian-shaped bodies (kernel $W^2$), evaluated at the synchronous points after each step. The self energies $\tfrac12\int\rho_{si}\Phi[\rho_{si}]$ depend on the position of the particle inside a cell ($\approx0.75\,\lvert U_0\rvert$ peak to peak for this pair, 9 to 13 $\lvert U_0\rvert$ for the bare CIC density) but do not enter the force (the self-force cancels), so they are excluded and reported separately.

*Bound pair.* Two $10^9$ Msun particles in a $64^3$ box of side 4 kpc, separation 0.5 kpc along $x$ ($8\,\mathrm dx$, the axial worst case), tangential relative speed $0.9\,v_\mathrm{circ}$ (eccentricity $\approx0.2$), 0.05 Gyr, windows $h=10^{-4},5\times10^{-5},2.5\times10^{-5}$ Gyr. With the time-centred force (production default) and the filter:

| $h$ (Gyr) | $\max\lvert\Delta E\rvert/\lvert U_0\rvert$ | rms oscillation | $\max\lvert\Delta L\rvert/L$ | $\lvert\mathbf P\rvert/\lvert\mathbf p_1\rvert$ at the end |
|---|---|---|---|---|
| $10^{-4}$ | $5.0\times10^{-2}$ | $7.1\times10^{-3}$ | $2.3\times10^{-2}$ | $4.3\times10^{-4}$ |
| $5\times10^{-5}$ | $3.7\times10^{-2}$ | $6.9\times10^{-3}$ | $7.1\times10^{-3}$ | $1.3\times10^{-4}$ |
| $2.5\times10^{-5}$ | $4.2\times10^{-2}$ | $7.0\times10^{-3}$ | $1.0\times10^{-2}$ | $1.0\times10^{-5}$ |

The energy error is a few per cent of $\lvert U_0\rvert$ and does not shrink with $h$: it is a spatial error of the particle–mesh force (the interpolated force is not the exact gradient of the discrete interaction energy, interpolation 2 to 3 %), not a time-stepping error; the least-squares trend changes sign between runs ($\pm1.5\times10^{-2}$ of $\lvert U_0\rvert$ per orbit) and the run is too short to establish a secular trend. The angular momentum is conserved to about 1 %, the total momentum falls with $h$ roughly as $h^{2}$ to $h^{3}$. Frozen force over the window (`baryon_time_centered_force = False`): energy errors of 3 to 5 $\lvert U_0\rvert$ and $\Delta L/L\approx0.6$ to 0.9 at the same $h$ (first order, large coefficient: the lag of the grid acts as a systematic torque). The previous operator (bare CIC, the same code with the filter off) gave $\Delta E/\lvert U_0\rvert=0.5$ to 4.8 and $\Delta L/L=0.06$ to 1.0 even with the centred force: the wrong axial force of this configuration spoils the orbit itself.

*$\psi$ + particles.* Soliton of $5\times10^7$ Msun with 2000 particles ($10^6$ Msun, Hernquist $a=1$ kpc), $N=32$, box $\pm5$ kpc, 0.1 Gyr, $E_\mathrm{total}$ of `energy.csv` at every step, windows $h=2,1,0.5\times10^{-3}$ Gyr. The logged $W$ uses the density that the solver itself uses ($\rho_\psi+W\rho_\mathrm{particles}$), so the energy is consistent with the smoothing. $\max\lvert\Delta E\rvert/\lvert W_0\rvert$: $\psi$ alone $5\times10^{-7},1.3\times10^{-7},3\times10^{-8}$ (second order); $\psi$ + particles $2.5\times10^{-5}$ with the filter, $8.3\times10^{-5}$ without it, independent of $h$ (a spatial error of the coupling, the linear trend $-2\times10^{-4}$ and $-5\times10^{-4}$ of $\lvert W_0\rvert$ per Gyr, oscillation $4\times10^{-6}$ and $1.2\times10^{-5}$). A combined test with gas was not run for energy; the gas path is unchanged (below).

(nb-gravity-studies)=
## Gravity studies and tests

The particle gravity was chosen and validated with the scripts below (standalone, CuPy and SciPy; each prints its tables and uses an Ewald sum of the periodic lattice as the reference).

| Script | Content |
|---|---|
| `tests/ULDM/study_particle_force_operators.py` | pair kernel against a direct FFT; $W(0)=1$ and mass after filtering; radial and transverse error for random, axial and diagonal pairs ($N=64$); self-force and pair symmetry; reciprocity of a particle with a smooth density and a sink-like blob; momentum balance of a $\psi$ kick; cost; compared operators: CIC with spectral gradient (the original), CIC with fourth-order differences, CIC with the isotropic Gaussian for $\sigma=0.4\dots1.0\,\mathrm dx$, TSC and PCS |
| `tests/ULDM/study_axial_ringing.py` | axial pairs exactly on the nodes and at sub-cell offsets for $N=64\dots1024$ (one-dimensional sum over the transverse Fourier modes), $\sigma=0\dots1.0\,\mathrm dx$ against the Ewald force |
| `tests/particle/study_particle_filter_cost.py` | cost of the filter in the production solver for $\psi$ only, particles only, $\psi$ + particles, + gas, + sink |
| `tests/particle/study_particle_pair_energy.py`, `study_particle_energy_psi.py` | energy, angular momentum and momentum of a bound pair; energy of $\psi$ with particles ([Energy and momentum](nb-gravity-energy)) |
| `tests/other/study_restart_reproducibility.py` | 10 uninterrupted runs and 10 restarts: serialization identity and scatter ([restart guarantees](restart-guarantees)) |
| `tests/other/test_cosmology_particle_convergence.py` | spatial convergence of the growth of the particle density to the unfiltered linear theory ([Cosmology](../cosmology.md)) |

The new regression test is `tests/particle/test_particle_filter_force.py`: axial and random pairs against the Ewald force (the unfiltered path must show the wrong sign), self-force, pair symmetry, a particle in a smooth density, reciprocity, normalisation of the filter and no filter without particles.

(nb-tests)=
## Tests

| Test | Recorded result | Coverage |
|---|---|---|
| `tests/particle/test_particle_nbody_baryons.py` | Pass, 2026-11-30 | CIC mass and periodic wrap, trilinear interpolation, leapfrog cache invalidation, signed and zero drift windows, substep cap and input validation, empty components, Baryons profile sampling, file loading and initializer cache invalidation |
| `tests/particle/test_particle_dim_agnostic.py` | Test coverage | Deposition, force interpolation, drift and supported profile initialization in 1D, 2D and 3D. A 2D evolution case couples particles to the wave field. |
| `tests/particle/test_particle_cic_force_balance.py` | Test coverage | CIC force balance |
| `tests/particle/test_particle_isolated_gravity.py` | Pass, 2026-12-15 | production isolated Poisson solver with particles: sign, radial and transverse error for 36 orientations at $r=2\dots24\,\mathrm dx$, self-force, pair symmetry |
| `tests/particle/test_particle_force_grids_lazy.py` | Pass, 2026-12-15 | unfiltered force grids built only when gas reads them (3 `irfftn` less per force evaluation, particle forces unchanged) |
| `tests/other/test_restart_particles.py` | Pass, 2026-12-15 | checkpoint round trip bitwise; restart with particles within the measured scatter of uninterrupted runs ([restart guarantees](restart-guarantees)) |
| `tests/particle/test_particle_filter_force.py` | Pass, 2026-12-15 | Gaussian-shaped particles: axial pairs against the Ewald force (the unfiltered path must fail), random and sub-cell pairs, self-force, pair symmetry, smooth density, reciprocity, filter normalisation |
| `tests/particle/test_cosmology_particles.py` | Test coverage | Comoving particle evolution |
| `tests/other/test_static_potential_baryons.py` | Pass, 2026-11-30 | Motion and energy in a static harmonic potential, including a checkpoint restart that matches the uninterrupted run bitwise |
| `tests/other/test_evolution_output_files.py` | Pass, 2026-11-30 | Single-particle trajectory, resumed output headers and radial-profile centre |
| `tests/particle/test_particle_breathing_soliton.py` | Historical pass at `d613b14` | Mean apparent convergence order of 1.41 with a frozen force |
| `tests/particle/test_particle_time_centered_force.py` | [Orbit test](particle-orbit-convergence) | Time refinement with a time-centred force |
| `tests/particle/test_particle_kepler_orbit.py` | Test coverage | Comparison with DKD and convergence of a circular orbit around a sink |

(nb-unverified)=
## Not verified

The measurements above leave open high-order evolution with particles, angular momentum conservation, self-gravitating systems with many massive particles coupled to the wave field, and behaviour when particles accelerate substantially inside a frozen-force window. Restart coverage is for a particle in a static potential. Performance measurements extend through $64^3$ grids.

## Particle filter timings

For one soliton and $10^5$ `Baryons` on an A100 (80 GB), `tests/particle/study_particle_filter_cost.py` measured the median of seven blocks of 20 steps after warm-up. The unfiltered run is a benchmark control.

| N | Filtered (ms/step) | Unfiltered (ms/step) |
|---|---|---|
| 64 | 5.9 | 5.4 |
| 128 | 6.0 | 5.5 |
| 256 | 28.5 | 24.2 |

The solver skips the plain force grids when no `Fluid` reads them. See [FFT counts](ev-cost).

(particle-orbit-convergence)=
## Particle convergence in a breathing soliton

The tracer starts at 1 kpc in a 10 kpc box with 64 cells per axis.
Five runs halve the step from 0.0004 to 0.000025 Gyr at fixed spatial resolution.
For each adjacent pair define $D_h$ as the maximum Euclidean position difference
on the common output times of the coarsest trajectory. The finest trajectory
also has integration error.

Within the first 0.01 Gyr the tracer stays in one interpolation cell in the
orbital plane. Here the test requires each $\log_2(D_h/D_{h/2})$ to lie
within 0.3 of two and consecutive estimates to agree within 0.15.

Across the full 0.2 Gyr, CIC forces are continuous but their spatial derivatives
can jump at cell boundaries. A crossing occurs at a different fraction of a
step after refinement. The test reports all adjacent orders, requires every
difference to decrease and checks both $\tfrac12\log_2(D_h/D_{h/4})$
estimates with the same order and consistency tolerances. The two estimates
overlap. This measures temporal convergence for one tracer at fixed grid
spacing. It sets no spatial accuracy bound.

Run `python tests/particle/study_cic_orbit_windows.py` to vary the radius and end time.
The full-orbit criterion is a regression check at this specific radius and
duration. Repeating it at initial radii 0.75, 1 and 1.25 kpc and endpoint times
0.05, 0.10, 0.15 and 0.20 Gyr gave 7 passes in 12 cases. All three radii failed
at 0.15 Gyr. These are correlated samples from three trajectories per resolution.
They do not support uniform second-order convergence across cell crossings.
