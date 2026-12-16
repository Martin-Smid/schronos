import warnings

import cupy as cp
import numpy as np


# CIC interpolation of the force grids and CIC deposit as CUDA kernels, generated for dim = 1, 2, 3 (2^dim corners). The arithmetic
# of every element is that of the CuPy expressions the kernels replace (periodic wrap like cp.mod, same order of operations:
# axis 0 first, weights multiplied in axis order); --fmad=false keeps every multiply and add rounded separately, as in the
# separate CuPy kernels, so the dim = 3 result is bitwise identical to the original fixed 3D kernels.
_CIC_PREP = r"""
__device__ void cic_prep(double pos, double lo, double hi, int N, int* i0, int* i1, double* t) {
  if (!isfinite(pos)) { *i0 = 0; *i1 = 0; *t = nan(""); return; }      // non-finite position: NaN force, no out-of-range read
  double L = hi - lo;
  double m = fmod(pos - lo, L);
  if (m != 0.0) { if ((L < 0) != (m < 0)) m += L; } else m = copysign(0.0, L);
  double r = (lo + m - lo) / L * N;
  int i = (int)floor(r);
  *t = r - i;
  *i1 = (i + 1) % N;
  *i0 = i % N;
}
"""


def _cic_source(d):
    """CUDA source of cic_interpolate and cic_deposit for d dimensions (d = 1, 2, 3)."""
    bounds = ", ".join(f"double lo{k}, double hi{k}" for k in range(d))
    prep = "\n".join(f"  cic_prep(pos[{d} * p + {k}], lo{k}, hi{k}, N, &i0[{k}], &i1[{k}], &t[{k}]);" for k in range(d))
    corners = range(1 << d)

    def cell(m):                                       # flat index of corner m (bit k set: axis k uses the upper cell)
        expr = f"(long){'i1' if m & 1 else 'i0'}[0]"
        for k in range(1, d):
            expr = f"({expr}) * N + {'i1' if (m >> k) & 1 else 'i0'}[{k}]"
        return expr

    lines = [f"    double c{m} = G[{cell(m)}];" for m in corners]
    vals, n_new = [f"c{m}" for m in corners], 0
    for k in range(d):                                  # linear reduction of axis k (axis 0 first)
        nxt = []
        for j in range(len(vals) // 2):
            lines.append(f"    double e{n_new} = {vals[2 * j]} * (1.0 - t[{k}]) + {vals[2 * j + 1]} * t[{k}];")
            nxt.append(f"e{n_new}")
            n_new += 1
        vals = nxt
    grids = ", ".join(f"const double* F{k}" for k in range(d))
    gather = "\n".join(lines)
    weights = "\n".join(f"  double w{k}[2] = {{1.0 - t[{k}], t[{k}]}};" for k in range(d))
    adds = "\n".join(f"  atomicAdd(&rho[{cell(m)}], mass_val * ({' * '.join(f'w{k}[{(m >> k) & 1}]' for k in range(d))}));"
                     for m in corners)
    return _CIC_PREP + f"""
extern "C" __global__ void cic_interpolate({grids}, const double* pos, double* out,
    {bounds}, int n, int N) {{
  int p = blockDim.x * blockIdx.x + threadIdx.x;
  if (p >= n) return;
  int i0[{d}], i1[{d}];
  double t[{d}];
{prep}
  const double* F[{d}] = {{{", ".join(f"F{k}" for k in range(d))}}};
  for (int c = 0; c < {d}; ++c) {{
    const double* G = F[c];
{gather}
    out[{d} * p + c] = {vals[0]};
  }}
}}
// CIC deposit: the same weights and wrap as the interpolation; atomicAdd like cupyx.scatter_add (the summation order of cells that
// receive several particles is not bitwise reproducible between runs, as the sum order is set by atomics; ~1e-16 relative.
// The old scatter_add version was reproducible for up to a few thousand particles on 64^3, from ~1e4 particles it was not either)
extern "C" __global__ void cic_deposit(double* rho, const double* pos, double mass_val,
    {bounds}, int n, int N) {{
  int p = blockDim.x * blockIdx.x + threadIdx.x;
  if (p >= n) return;
  int i0[{d}], i1[{d}];
  double t[{d}];
{prep}
{weights}
{adds}
}}
"""


_cic_modules = {}


def _cic_kernel(name, d=3):
    if d not in _cic_modules:
        _cic_modules[d] = cp.RawModule(code=_cic_source(d), options=("--fmad=false",))
    return _cic_modules[d].get_function(name)


class NBody:
    """
    Generic N-body base class: stores particle data and provides
    deposition, interpolation and leapfrog integration on the simulation grid.
    """

    def __init__(self, simulation, N_particles, total_mass):
        """
        Parameters
        ----------
        simulation : Simulation object
            The main simulation object containing grid info and boundaries.
        N_particles : int
            Number of particles to simulate.
        total_mass : float
            Total mass of all particles.
        """
        if isinstance(N_particles, (bool, np.bool_)) or not isinstance(N_particles, (int, np.integer)) or N_particles < 1:
            raise ValueError(f"N_particles must be a positive integer, got {N_particles!r}")
        if isinstance(total_mass, (bool, np.bool_)) or not np.isscalar(total_mass) or not np.isfinite(total_mass) \
                or total_mass <= 0:
            raise ValueError(f"total_mass must be a finite positive number, got {total_mass!r}")
        dim = getattr(simulation, "dim", None)
        if isinstance(dim, (bool, np.bool_)) or not isinstance(dim, (int, np.integer)) or dim not in (1, 2, 3):
            raise ValueError(f"NBody supports dim = 1, 2 or 3, got dim = {dim!r}")
        sim_N = getattr(simulation, "N", None)
        if isinstance(sim_N, (bool, np.bool_)) or not isinstance(sim_N, (int, np.integer)) or sim_N < 1:
            raise ValueError(f"simulation.N must be a positive integer, got {sim_N!r}")
        boundaries = getattr(simulation, "boundaries", None)
        if boundaries is None or len(boundaries) != dim or any(
                len(b) != 2 or not np.isfinite(b[0]) or not np.isfinite(b[1]) or not b[1] > b[0] for b in boundaries):
            raise ValueError(f"simulation.boundaries must be {dim} finite (low, high) pairs with high > low, got {boundaries!r}")

        self.simulation = simulation
        self.N = int(N_particles)
        self.m_particle = total_mass / self.N

        # Particle data (N_particles, dim) - stored on GPU with CuPy
        self.positions = cp.zeros((self.N, dim), dtype=cp.float64)
        self.velocities = cp.zeros((self.N, dim), dtype=cp.float64)
        self.name = "baryons"
        self._density_cache = None
        self._density_cache_valid = False

    @property
    def dim(self):
        """Number of space dimensions: the number of columns of the particle arrays (also valid for objects restored without __init__)."""
        return int(self.positions.shape[1])

    def invalidate_density_cache(self):
        """Mark the deposited particle density for recomputation."""
        self._density_cache_valid = False



    def _check_potential_grid(self, potential_grid):
        """The potential must be an array of shape (N,) * dim, the grid the indices of the interpolation refer to."""
        expected = (self.simulation.N,) * self.dim
        shape = getattr(potential_grid, "shape", None)
        if shape is None or tuple(shape) != expected:
            raise ValueError(f"potential grid must be an array of shape {expected}, got "
                             f"{type(potential_grid).__name__} with shape {shape}")

    def _check_force_grids(self, force_grids):
        """dim force arrays Fx, (Fy, Fz), each of shape (N,) * dim; three arrays are accepted for any dim (the propagator pads
        the missing components with zeros) and only the first dim are used. Without the check CuPy advanced indexing would
        silently wrap indices that are out of range for a wrongly sized grid. Only shapes are inspected (no data transfer)."""
        expected = (self.simulation.N,) * self.dim
        if len(force_grids) not in (self.dim, 3):
            raise ValueError(f"force grids must be a tuple/list of {self.dim} (or 3) arrays (Fx, Fy, Fz), got {len(force_grids)}")
        for name, grid in zip("xyz"[:self.dim], force_grids):
            shape = getattr(grid, "shape", None)
            if shape is None or tuple(shape) != expected:
                raise ValueError(f"force grid F{name} must have shape {expected}, got {shape}")

    def _warn_substep_cap(self, requested, window, cap):
        """Rate-limited warning: the first time and then every 100th time the criteria ask for more than `cap` substeps."""
        count = getattr(self, "_substep_cap_hits", 0)
        self._substep_cap_hits = count + 1
        if count % 100 == 0:
            warnings.warn(f"{self.name}: the time-step criteria ask for {requested:.0f} substeps in a window of {window:g}, "
                          f"limited to {cap}; the particles are advanced with a coarser step than requested "
                          f"(occurrence {count + 1}, repeated warnings are suppressed).", RuntimeWarning, stacklevel=3)

    def interpolate_force_from_grid(self, potential_grid):
        """
        Compute forces from a potential grid via FFT, then interpolate them
        to particle positions using trilinear interpolation (CIC style),
        in the same coordinate convention as deposit_to_grid.
        """
        sim = self.simulation
        self._check_potential_grid(potential_grid)

        # FFT of potential (cast to complex128 for better phase accuracy)
        Phi_k = cp.fft.fftn(potential_grid.astype(cp.complex128))

        grids = []
        for axis in range(self.dim):
            n_axis = potential_grid.shape[axis]
            low, high = sim.boundaries[axis]
            # k-vector (FFT frequencies) along this axis – double precision
            k = 2 * cp.pi * cp.fft.fftfreq(n_axis, d=(high - low) / n_axis)
            shape = [1] * self.dim
            shape[axis] = -1
            f_k = -1j * k.reshape(shape) * Phi_k
            grids.append(cp.real(cp.fft.ifftn(f_k)).astype(cp.float64))

        # Linear (CIC) interpolation of the dim components
        return self._interpolate_force_trilinear(*grids)

    def integrate_leapfrog(self, force_computer, dt):
        """
        Leapfrog integration with proper force evaluation.

        Parameters:
            force_computer: callable that returns forces (N_particles, 3)
            dt: time step
        """
        self.invalidate_density_cache()

        # Half kick with current forces
        forces = force_computer()
        self.velocities += forces * (dt / 2)

        # Full drift
        self.positions += self.velocities * dt

        # Apply periodic boundary conditions
        for dim in range(self.dim):
            low, high = self.simulation.boundaries[dim]
            width = high - low
            self.positions[:, dim] = ((self.positions[:, dim] - low) % width) + low

        # The positions changed: a density deposited by the first force evaluation is stale now
        self.invalidate_density_cache()

        # Half kick with NEW forces after drift
        forces = force_computer()
        self.velocities += forces * (dt / 2)

    def drift(self, dt, potential_grid, first_step=False, last_step=False):
        """
        Advance the particles over the window dt (a Python scalar or a 0-d CuPy array, may be negative) with DKD
        (Drift-Kick-Drift) substeps and one force evaluation per substep. The force is frozen on the grid for the whole window.

        potential_grid: tuple/list (Fx, Fy, Fz) of force grids of shape (N,) * dim (only the first dim are used), or a
        potential array of shape (N,) * dim.
        The number of substeps follows from the velocity and acceleration criteria evaluated once at the start of the window
        (state dependent, so it is not exactly time reversible), at most 50 (a RuntimeWarning is issued, rate limited,
        when more are requested). Non-finite dt, velocities or accelerations at the start of the window raise;
        values that turn non-finite inside the window are caught at the start of the next one (no reduction per substep).
        """
        dt = float(dt)
        if not np.isfinite(dt):
            raise ValueError(f"drift: dt must be finite, got {dt}")
        window = abs(dt)
        self.invalidate_density_cache()

        if hasattr(potential_grid, "for_particles"):         # ForceGrids of the propagator: the Gaussian-shaped particles use the filtered ones
            potential_grid = potential_grid.for_particles()
        if isinstance(potential_grid, (tuple, list)):
            self._check_force_grids(potential_grid)
            force_grids = tuple(potential_grid[:self.dim])

            def force_computer():
                return self._interpolate_force_trilinear(*force_grids)
        else:
            self._check_potential_grid(potential_grid)

            def force_computer():
                return self.interpolate_force_from_grid(potential_grid)

        # nothing to do: no time elapses, or the component is empty (e.g. all particles were accreted by sinks)
        if dt == 0.0 or self.positions.shape[0] == 0:
            return

        dx = np.asarray(self.simulation.dx, dtype=np.float64)
        if dx.shape != (self.dim,) or not np.all(np.isfinite(dx)) or np.any(dx <= 0.0):
            raise ValueError(f"drift: invalid grid spacing {self.simulation.dx}")
        min_dx = float(dx.min())

        # --- velocity-based criterion ---
        v_max_dev = cp.sqrt(cp.max(cp.sum(self.velocities ** 2, axis=1)))
        forces = force_computer()
        a_max_dev = cp.sqrt(cp.max(cp.sum(forces ** 2, axis=1)))
        v_max, a_max = (float(x) for x in cp.asnumpy(cp.stack([v_max_dev, a_max_dev])))     # one host transfer for both criteria
        if not np.isfinite(v_max):
            raise FloatingPointError(f"drift ({self.name}): non-finite particle velocity at the start of the window")
        v_max = max(v_max, 1e-10)
        dt_vel = 0.25 * (min_dx / v_max)

        # --- acceleration-based criterion ---
        if not np.isfinite(a_max):
            raise FloatingPointError(f"drift ({self.name}): non-finite particle acceleration at the start of the window")
        if a_max < 1e-15:
            dt_acc = window                                    # very weak acceleration: it does not limit the step
        else:
            dt_acc = 0.20 * np.sqrt(min_dx / a_max)

        # --- number of substeps (positive window, signed dt_sub) ---
        max_substeps = 50
        requested = max(np.ceil(window / dt_vel), np.ceil(window / dt_acc))
        if requested > max_substeps:
            self._warn_substep_cap(requested, window, max_substeps)
        num_substeps = max(1, int(min(requested, max_substeps)))
        dt_sub = dt / num_substeps

        # --- 6. DKD substep loop: ONLY ONE FORCE EVALUATION PER SUBSTEP ---
        for step_i in range(num_substeps):

            # SPECIAL CASE: First substep needs initial half-drift
            if step_i == 0:
                # Initial half-drift
                self.positions += self.velocities * (dt_sub / 2.0)

                # Periodic wrap
                for dim in range(self.dim):
                    low, high = self.simulation.boundaries[dim]
                    width = high - low
                    self.positions[:, dim] = ((self.positions[:, dim] - low) % width) + low

            # C. Full kick with forces at current position
            forces = force_computer()
            self.velocities += forces * dt_sub

            # D. Full drift (except last substep does half-drift)
            drift_time = dt_sub if step_i < num_substeps - 1 else (dt_sub / 2.0)
            self.positions += self.velocities * drift_time

            # Periodic wrap
            for dim in range(self.dim):
                low, high = self.simulation.boundaries[dim]
                width = high - low
                self.positions[:, dim] = ((self.positions[:, dim] - low) % width) + low

    def deposit_to_grid(self):
        """CIC mass density of the particles (one kernel with atomic adds, _cic_source)."""
        # reuse the CIC density until the particle positions change (users of the cache must invalidate it)
        if self._density_cache_valid and self._density_cache is not None:
            return self._density_cache

        sim = self.simulation
        N = sim.N
        rho_grid = cp.zeros((N,) * sim.dim, dtype=cp.float64)
        n, d = int(self.positions.shape[0]), int(self.positions.shape[1])
        if n:
            bounds = [float(v) for b in sim.boundaries[:d] for v in b]
            mass_val = float(self.m_particle / sim.dV)                       # mass per volume
            _cic_kernel("cic_deposit", d)(((n + 127) // 128,), (128,), (rho_grid, cp.ascontiguousarray(self.positions, dtype=cp.float64),
                                                                      mass_val, *bounds, n, N))

        self._density_cache = rho_grid
        self._density_cache_valid = True
        return self._density_cache

    def _interpolate_force_trilinear(self, *force_grids):
        """
        Interpolate forces using CIC (matching the deposition scheme): periodic wrap of the positions, (bi/tri)linear weights
        from the 2^dim surrounding cells, axis 0 first; one kernel for all components (_cic_source). force_grids: the dim
        force arrays Fx, (Fy, Fz), each of shape (N,) * dim; dim is the number of columns of self.positions.
        """
        sim = self.simulation
        n, d = int(self.positions.shape[0]), int(self.positions.shape[1])
        if len(force_grids) != d:
            raise ValueError(f"expected {d} force grids for dim = {d}, got {len(force_grids)}")
        forces = cp.empty((n, d), dtype=cp.float64)
        if n:
            bounds = [float(v) for b in sim.boundaries[:d] for v in b]
            grids = [cp.ascontiguousarray(g, dtype=cp.float64) for g in force_grids]
            _cic_kernel("cic_interpolate", d)(((n + 127) // 128,), (128,), (*grids, cp.ascontiguousarray(self.positions, dtype=cp.float64),
                                                                             forces, *bounds, n, sim.N))
        return forces

    def kinetic_energy(self):
        """
        Default: constant per-particle mass (Baryons-style).
        Override in subclasses with variable particle masses.
        """
        v2 = (self.velocities ** 2).sum(axis=1)  # |v|^2 per particle
        return 0.5 * self.m_particle * v2.sum()

    def compute_rotation_curve(self, nbins=40, center=None, zmax=None, rmax=None,
                               axis=None, mass_fraction=0.5):
        """Return a curve in the component's own frame; weights are masses by default."""
        from schronos.Classes.Rotation_Curve_Class import RotationCurves
        rotation = RotationCurves(self.simulation)
        data = rotation.baryon_data(self, center, axis)
        return rotation.calculate(data, nbins, rmax, zmax, mass_fraction)[:4]
