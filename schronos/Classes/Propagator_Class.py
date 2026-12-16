import cupy as cp
import numpy as np
#np.random.seed(1)
from astropy import units, constants

PARTICLE_FILTER_SIGMA = 0.85
"""Rms width of the Gaussian shape of the N-body particles (Baryons) in units of dx. The deposited particle density is convolved with it
and the particle force grids are filtered with the same Gaussian (a particle is an extended body, like a smooth_force sink). Chosen by
tests/ULDM/study_particle_force_operators.py and study_axial_ringing.py: the spectral gradient of a bare CIC point source rings at the
grid scale with an absolute amplitude that does not decay with distance (wrong sign of the force of axial pairs); with 0.85 dx the
ringing stays below the CIC interpolation error (2.4 %) up to L/4 for N <= 1024. Periodic gravity only."""


class ForceGrids(tuple):
    """Force grids (Fx, Fy, Fz) of a potential, for everything but the N-body particles (gas, sinks, wave functions).
    ``for_particles()`` gives the grids the particles must use: the same potential with the Gaussian receiver filter applied,
    computed on the first call only (no FFT and nothing stored when no particle component is attached) and cached. Behaves as a plain tuple otherwise.
    Built with ``plain=False`` (nothing but particles reads them) the unfiltered grids are not computed at all: the object is empty and
    iterating or indexing it raises."""

    def __new__(cls, grids, particle_grids=None, particle_only=False):
        obj = super().__new__(cls, () if particle_only else grids)
        obj._particle_grids = particle_grids      # None: the grids themselves; a callable: evaluated once; a tuple: the filtered grids
        obj._particle_only = particle_only
        return obj

    def _refuse(self):
        raise RuntimeError("these force grids were built for the N-body particles only (plain=False); use for_particles()")

    def __iter__(self):
        if self._particle_only:
            self._refuse()
        return super().__iter__()

    def __getitem__(self, index):
        if self._particle_only:
            self._refuse()
        return super().__getitem__(index)

    def for_particles(self):
        grids = self._particle_grids
        if callable(grids):
            grids = self._particle_grids = tuple(grids())
        return self if grids is None else grids

    def average(self, other):
        """Time average with another ForceGrids (also of the particle grids; the filter is linear)."""
        particles = (None if self._particle_grids is None
                     else lambda: tuple(0.5 * (a + b) for a, b in zip(self.for_particles(), other.for_particles())))
        if self._particle_only:
            return ForceGrids((), particles, particle_only=True)
        return ForceGrids(tuple(0.5 * (a + b) for a, b in zip(self, other)), particles)


class Propagator_Class:
    """
    Class to handle the creation and management of different types of propagators
    used in the Schrödinger equation evolution.
    """

    def __init__(self, simulation):
        """
        Initialize the propagator with references to the simulation parameters.

        Parameters:
            simulation: Simulation_Class instance containing necessary parameters
        """
        self.simulation = simulation
        self.dim = simulation.dim
        self.h = simulation.h  # Time step
        self.dx = simulation.dx
        self.N = simulation.N
        self.grids = simulation.grids
        self.k_space = simulation.k_space
        self.G = simulation.G
        self.h_bar = simulation.h_bar
        self.h_bar_tilde = self.simulation.h_bar_tilde
        # Real FFTs: only the half spectrum (last axis N // 2 + 1) is stored and transformed.
        half = self.N // 2 + 1
        k_half = [k[..., :half] for k in self.k_space]
        k_squared = sum(k ** 2 for k in k_half)
        self._poisson_zero = k_squared == 0
        zero = cp.argwhere(self._poisson_zero)      # the k = 0 mode: a single element, set by index (no mask => no host sync)
        self._poisson_zero_index = tuple(int(i) for i in zero[0]) if zero.shape[0] == 1 else None
        k_squared[self._poisson_zero] = 1.0
        self._poisson_denominator = k_squared
        # -1j k_j of the half spectrum for the force grids; the Nyquist wavenumber of the derivative axis is zero (even N),
        # as the real part of the full complex transform has it
        self._force_k = []
        for j in range(self.dim):
            minus_i_k = (-1j) * k_half[j]
            if self.N % 2 == 0:
                index = [slice(None)] * self.dim
                index[j] = self.N // 2
                minus_i_k[tuple(index)] = 0.0
            self._force_k.append(minus_i_k)
        if not self.simulation.use_units:
            self.h_bar_tilde = 1
            self.h_bar = 1
            self.G = 1
        self.poisson_boundary = getattr(simulation, "poisson_boundary", "periodic")
        self._particle_filter_k = None     # W(k) of the particles on the half spectrum, built when the first particles appear
        self._smoothed_density = None      # (raw particle densities, filtered sum) of the last call of smooth_particle_density
        self._isolated_green_k = None      # rfft of the free-space kernel on the padded grid, built on the first isolated solve
        if self.poisson_boundary not in ("periodic", "isolated"):
            raise ValueError(f"poisson_boundary must be 'periodic' or 'isolated', got {self.poisson_boundary!r}")
        if self.poisson_boundary == "isolated":
            self._check_isolated_supported()

    def compute_kinetic_propagator(self,time_factor=1):
        """
        Kinetic propagator exp(-i * h_bar_tilde * (h * time_factor / 2) * k^2) in k-space (split-step Fourier method).

        Parameters:
            time_factor: coefficient of the time step h (1 for order 2)

        Returns:
            cp.ndarray: complex128, shape (N,)*dim
        """
        # Calculate k_squared_sum for the Laplacian operator
        k_squared_sum = cp.zeros_like(self.k_space[0], dtype=cp.float64)
        for k in self.k_space:
            k_squared_sum += k ** 2


        return cp.exp(((-1j * ((self.h*time_factor) / 2) * k_squared_sum )*(self.h_bar_tilde)), dtype=cp.complex128)


    def compute_static_potential_propagator(self, potential_function,time_factor=1):
        """
        Static potential propagator exp(-i * h * time_factor * V / h_bar_tilde) in real space.

        Parameters:
            potential_function: function of the simulation returning V (array broadcastable to the grid, may be complex),
                or None (the result is then an array of ones)
            time_factor: coefficient of the time step h (includes the edge factor 0.5 of a half kick)

        Returns:
            cp.ndarray: complex128, shape of the grid
        """

        if potential_function is not None:
            potential_values = potential_function(self.simulation)
            exponent = -1j * self.h * time_factor * cp.asarray(potential_values) / self.h_bar_tilde
            return cp.exp(exponent, dtype=cp.complex128)
        return cp.ones(self.simulation.grids[0].shape, dtype=cp.complex128)


    def compute_gravity_potential(self, density, use_external=True):
        """Compute gravitational potential only (no propagator). use_external: see solve_poisson."""
        if not self.simulation.use_gravity:
            return cp.zeros_like(density, dtype=cp.float64)

        return self.solve_poisson(density, use_external)

    def compute_self_interaction_potential(self, psi):
        """
        Real potential of the diagonal self-interaction models (specific potential like Phi, used as exp(-i dt V / h_bar_tilde)):
        ``g |psi|^2`` (1, kerr) or ``g |psi|^2 + g5 |psi|^4`` (3, cubic_quintic), with the own density of psi only.
        """
        sim = self.simulation
        rho = cp.abs(psi).astype(cp.float64) ** 2
        if sim.self_int_model == 1:
            return sim.self_int_g * rho
        return sim.self_int_g * rho + sim.self_int_g5 * rho * rho

    def _ispin_kappa(self):
        """kappa = lambda h_bar_tilde^3 / (4 m c): V psi = -kappa [(psi.psi) psi^* + 2 (psi^*.psi) psi] (arXiv:2211.08433 eq. 2.4,
        psi = sqrt(m) Psi, divided by m)."""
        sim = self.simulation
        return sim.self_int_lambda * self.h_bar_tilde ** 3 / (4 * sim.mass_s * sim.c)

    def self_interaction_potential_max(self, psi):
        """Upper bound of the phase-rotating potential of one wave function (model 3: exact for the own density, model 2: ``3 |kappa| |psi|^2``)."""
        if self.simulation.self_int_model == 2:
            return 3 * abs(self._ispin_kappa()) * cp.max(cp.abs(psi) ** 2)
        return cp.max(cp.abs(self.compute_self_interaction_potential(psi)))

    def compute_self_interaction_energy(self, wave_functions):
        """
        Energy of the self-interaction [code energy units, as K and W]: the functional whose derivative with respect to psi_i^* is
        the potential term, so that K + W + U_self is conserved.
        kerr: ``(g/2) int |psi|^4``;  cubic_quintic: ``int (g/2 |psi|^4 + g5/3 |psi|^6)``;  ispin: ``-(kappa/2) int (|psi.psi|^2 + 2 rho^2)``,
        rho = sum_j ``|psi_j|^2`` (all wave functions together).
        """
        sim = self.simulation
        if sim.self_int_model == 2:
            rho = sum(cp.abs(wf.psi) ** 2 for wf in wave_functions)
            s = sum(wf.psi ** 2 for wf in wave_functions)
            return float(-0.5 * self._ispin_kappa() * cp.sum(cp.abs(s) ** 2 + 2 * rho ** 2) * sim.dV)
        total = 0.0
        for wf in wave_functions:
            rho = cp.abs(wf.psi).astype(cp.float64) ** 2
            total += 0.5 * sim.self_int_g * cp.sum(rho * rho) + (sim.self_int_g5 / 3.0 * cp.sum(rho ** 3) if sim.self_int_model == 3 else 0.0)
        return float(total * sim.dV)

    def apply_ispin_kick(self, wave_functions, dt):
        """
        Exact kick of model 2 for all wave functions at once (every grid point is an independent ODE of the vector psi):
            i hbt dpsi_i/dt = -kappa [ s psi_i^* + 2 rho psi_i ],  s = psi.psi (no conjugate), rho = psi^*.psi, lam = kappa / hbt.
        rho and ``|s|`` are conserved, s -> s exp(6 i lam rho t). With psi = exp(3 i lam rho t) exp(i arg(s)/2) (p + i q):
            ``p' = lam (rho + |s|) q,  q' = -lam (rho - |s|) p``  (rotation with ``omega = lam sqrt(rho^2 - |s|^2)``; omega = 0 for one component).
        """
        lam = self._ispin_kappa() / self.h_bar_tilde
        psis = [wf.psi for wf in wave_functions]
        rho = sum(cp.abs(p) ** 2 for p in psis)
        s = sum(p * p for p in psis)
        s_abs = cp.abs(s)
        half_phase = cp.exp(0.5j * cp.angle(s))
        omega_t = abs(lam) * dt * cp.sqrt(cp.maximum(rho * rho - s_abs * s_abs, 0.0))
        cos, sin_over = cp.cos(omega_t), dt * cp.sinc(omega_t / cp.pi)       # cos(w t), sin(w t) / w
        overall = cp.exp(3j * lam * rho * dt) * half_phase
        for wf, p in zip(wave_functions, psis):
            eta = p / half_phase
            p0, q0 = eta.real, eta.imag
            new_p = p0 * cos + lam * (rho + s_abs) * sin_over * q0
            new_q = q0 * cos - lam * (rho - s_abs) * sin_over * p0
            wf.psi = (overall * (new_p + 1j * new_q)).astype(p.dtype)

    def compute_sponge_potential(self):
        """Get sponge potential - computed in simulation class ."""
        if self.simulation.sponge_potential is not None:
            return self.simulation.sponge_potential
        return cp.zeros_like(self.grids[0], dtype=cp.complex128)

    def compute_total_potential(self, psi, density, include_static=False,
                                extra_potential=None, gravity_potential=None):
        """
        Combine all dynamic potentials into one.
        Static potential is handled separately via pre-computed propagators.

        Parameters:
            psi: Wave function
            density: Total density
            include_static: ignored (the static potential is handled separately)
            extra_potential: optional field added to the gravity potential
            gravity_potential: Optional precomputed shared gravity potential

        Returns:
            Total potential: float64 for gravity only (the same array object as gravity_potential when that is given),
            complex128 as soon as the self-interaction or the sponge is added
        """
        V_grav = (
            self.compute_gravity_potential(density)
            if gravity_potential is None
            else gravity_potential
        )

        if extra_potential is not None:
            V_grav = V_grav + extra_potential

        V_total = V_grav
        if psi is not None and getattr(self.simulation, "self_int_diagonal", False):
            V_total = V_total + self.compute_self_interaction_potential(psi)
        if self.simulation.sponge_potential is not None:
            V_total = V_total + self.compute_sponge_potential()
        return V_total

    def compute_total_propagator(self, density, psi=None, first_step=False,
                                 last_step=False, time_factor=1,
                                 extra_potential=None, gravity_potential=None):
        """
        Compute propagator from total DYNAMIC potential only.
        Static potential is applied separately via pre-computed propagators.

        Returns:
            Propagator exp(-i * dt * V_dynamic / hbar)
        """
        # Only compute dynamic potentials (gravity, self-int, sponge)
        # Static potential is handled separately
        V_total = self.compute_total_potential(
            psi,
            density,
            include_static=False,
            extra_potential=extra_potential,
            gravity_potential=gravity_potential,
        )

        if first_step or last_step:
            dt = (self.h * time_factor) / 2
        else:
            dt = self.h * time_factor

        propagator = cp.exp((-1j * dt * V_total) / self.h_bar_tilde, dtype=cp.complex128)
        return propagator

    def _check_isolated_supported(self):
        """Raise ValueError for the parts of the code that assume a periodic potential (sinks: Gaussian-smoothed periodic k-space fields)."""
        sim = self.simulation
        if getattr(sim, "_sink_cfg", None) is not None or any(type(b).__name__ == "SinkNBody" for b in (sim.baryonic_matter or [])):
            raise ValueError("poisson_boundary='isolated' does not support sinks / sink formation yet (their potential and "
                             "force are periodic k-space fields); use 'periodic'")
        if len(set(sim.dx)) != 1:
            raise ValueError("poisson_boundary='isolated' needs a cubic cell (the same dx in all directions)")

    @staticmethod
    def _fft_friendly_size(n):
        """Smallest m >= n with only the prime factors 2, 3, 5, 7 (fast cuFFT sizes), m even."""
        while True:
            m = n
            for p in (2, 3, 5, 7):
                while m % p == 0:
                    m //= p
            if m == 1 and n % 2 == 0:
                return n
            n += 1

    def _isolated_green(self):
        """
        Fourier transform (real, rfft layout) of the truncated free-space Green's function times G on the zero-padded grid, cached
        (Vico, Greengard, Ferrando 2016). The kernel g(r) is cut at R = sqrt(dim) (N - 1) dx, the largest distance of two grid
        points, so the cut changes nothing inside the box; the padded box P = M dx >= (N - 1) (1 + sqrt(dim)) dx keeps the periodic
        images of the sources farther than R. The result equals the periodic spectral solver (the same band-limited discretisation)
        for an isolated source, without the lattice images and the mean subtraction.
        Phi = 4 pi G lap^-1 rho:  3D g = -G / r:  g^(k) = -4 pi G (1 - cos kR) / k^2,
        2D g = 2 G ln r (Phi grows like ln r), 1D g = 2 pi G |x| (grows like |x|); their additive constants follow the length unit.
        """
        if self._isolated_green_k is None:
            n, dx, dim = self.N, float(self.dx[0]), self.dim
            R = np.sqrt(dim) * (n - 1) * dx
            M = self._fft_friendly_size(int(np.ceil((n - 1) * (1 + np.sqrt(dim)) * (1 + 1e-9))) + 1)
            self._isolated_padded_size = M
            ks = [2 * cp.pi * cp.fft.fftfreq(M, dx)] * (dim - 1) + [2 * cp.pi * cp.fft.rfftfreq(M, dx)]
            k2 = sum(k.reshape([-1 if a == axis else 1 for a in range(dim)]) ** 2 for axis, k in enumerate(ks))
            zero = (0,) * dim
            k2[zero] = 1.0
            k = cp.sqrt(k2)
            if dim == 3:
                green_k = -4 * cp.pi * self.G * (1 - cp.cos(R * k)) / k2
                green_k[zero] = -2 * cp.pi * self.G * R ** 2
            elif dim == 2:
                from cupyx.scipy.special import j0, j1
                green_k = 2 * self.G * 2 * cp.pi * (R * np.log(R) * j1(R * k) / k - (1 - j0(R * k)) / k2)
                green_k[zero] = 2 * self.G * 2 * cp.pi * (R ** 2 * np.log(R) / 2 - R ** 2 / 4)
            else:
                green_k = 2 * cp.pi * self.G * 2 * (R * cp.sin(R * k) / k + (cp.cos(R * k) - 1) / k2)
                green_k[zero] = 2 * cp.pi * self.G * R ** 2
            self._isolated_green_k = green_k
        return self._isolated_green_k

    def _solve_poisson_isolated(self, density):
        """Isolated Poisson solve: no mean subtraction, vacuum outside the box. Zero padding, FFT convolution with the cached kernel, crop."""
        n, dim = density.shape[0], self.dim
        green_k = self._isolated_green()
        M = self._isolated_padded_size
        padded = cp.zeros((M,) * dim, dtype=cp.float64)
        corner = (slice(0, n),) * dim
        padded[corner] = density
        potential_k = cp.fft.rfftn(padded)
        del padded
        potential_k *= green_k
        return cp.ascontiguousarray(cp.fft.irfftn(potential_k, s=(M,) * dim)[corner])

    def solve_poisson(self, density, use_external=True):
        """
        Periodic Poisson solver (real FFT): Phi_k = -4 pi G (rho - mean)_k / k^2, zero mode set to 0 (Phi has zero mean).

        Returns:
            cp.ndarray: float64, same shape as density. With overwrite_density (add_external_density) the argument is
            ignored and sim.external_density is used instead, unless use_external=False (then the argument is used).
        """
        if use_external and self.simulation.overwrite_density:
            density = self.simulation.external_density

        if self.poisson_boundary == "isolated":
            return self._solve_poisson_isolated(density)
        density_k = cp.fft.rfftn((density - cp.mean(density)).astype(cp.float64))
        potential_k = (-4 * cp.pi * self.G * density_k) / self._poisson_denominator
        potential_k[self._poisson_zero if self._poisson_zero_index is None else self._poisson_zero_index] = 0.0

        return cp.fft.irfftn(potential_k, s=density.shape)

    def compute_force_grids_from_potential(self, potential, plain=True):
        """
        Compute acceleration grids a = -∇Phi on the simulation grid by spectral differentiation
        (poisson_boundary='isolated': 4th-order finite differences with one-sided stencils at the edges, since the isolated
        potential is not periodic and the FFT derivative would ring at the box faces).

        plain=False: when N-body particles are attached, skip the unfiltered grids (3 inverse FFTs) because only for_particles() is read.

        Returns:
            tuple: (Fx, Fy, Fz) float64 grids; components with index >= dim are zero arrays
        """
        if self.poisson_boundary == "isolated":
            forces = [-self._derivative_fd4(potential.astype(cp.float64), axis) for axis in range(self.dim)]
            forces += [cp.zeros(potential.shape, dtype=cp.float64) for _ in range(3 - len(forces))]
            return ForceGrids(forces)
        Phi_k = cp.fft.rfftn(potential.astype(cp.float64))
        particles = self._has_particles()

        # Differentiate along the axes that exist; the remaining components are zero arrays
        forces = []
        if plain or not particles:
            forces = [cp.fft.irfftn(minus_i_k * Phi_k, s=potential.shape) for minus_i_k in self._force_k]
            forces += [cp.zeros(potential.shape, dtype=cp.float64) for _ in range(3 - len(forces))]
        if not particles:          # the closure would keep Phi_k alive: nothing is kept without particles
            return ForceGrids(forces)
        shape = potential.shape

        def filtered():
            W = self._particle_filter()
            out = [cp.fft.irfftn(minus_i_k * W * Phi_k, s=shape) for minus_i_k in self._force_k]
            return out + [cp.zeros(shape, dtype=cp.float64) for _ in range(3 - len(out))]
        return ForceGrids(forces, filtered, particle_only=not plain)       # lazy: the three inverse FFTs run only if for_particles() is called

    def _has_particles(self):
        """True when an N-body particle component (not gas, not a sink) is attached."""
        return any(type(b).__name__.lower() != "fluid" and not type(b).__name__.lower().startswith("sink")
                   for b in (getattr(self.simulation, "baryonic_matter", None) or []))

    def _particle_filter(self):
        """W(k) = exp(-sigma^2 |k|^2 / 2) with sigma = PARTICLE_FILTER_SIGMA dx_j along every axis, on the half spectrum; W(0) = 1 (true k)."""
        if self._particle_filter_k is None:
            half = self.N // 2 + 1
            exponent = sum((k[..., :half] * dx) ** 2 for k, dx in zip(self.k_space, self.dx))
            self._particle_filter_k = cp.exp(-0.5 * PARTICLE_FILTER_SIGMA ** 2 * exponent)
        return self._particle_filter_k

    def smooth_particle_density(self, densities):
        """Gaussian shape of the particles: the sum of the raw (CIC) densities of all particle components, convolved once with the Gaussian
        (one rfft and one irfft, whatever the number of components; the mass is conserved, W(0) = 1). The result is reused while the
        same raw arrays are passed again. Isolated gravity: the particles stay CIC (their gradient is a finite difference, no ringing)."""
        densities = list(densities)
        if self.poisson_boundary == "isolated" or not densities:
            return sum(densities[1:], densities[0]) if densities else None
        cached = self._smoothed_density
        if cached is not None and len(cached[0]) == len(densities) and all(a is b for a, b in zip(cached[0], densities)):
            return cached[1]
        raw = densities[0] if len(densities) == 1 else sum(densities[1:], densities[0])
        smooth = cp.fft.irfftn(cp.fft.rfftn(raw) * self._particle_filter(), s=raw.shape)
        self._smoothed_density = (densities, smooth)
        return smooth

    def _derivative_fd4(self, f, axis):
        """d f / d x_axis, 4th order: central stencil inside, one-sided 4th-order stencils in the two outer layers at each edge."""
        f = cp.moveaxis(f, axis, 0)
        d = cp.empty_like(f)
        d[2:-2] = (f[:-4] - 8 * f[1:-3] + 8 * f[3:-1] - f[4:]) / 12
        d[0] = (-25 * f[0] + 48 * f[1] - 36 * f[2] + 16 * f[3] - 3 * f[4]) / 12
        d[1] = (-3 * f[0] - 10 * f[1] + 18 * f[2] - 6 * f[3] + f[4]) / 12
        d[-1] = -(-25 * f[-1] + 48 * f[-2] - 36 * f[-3] + 16 * f[-4] - 3 * f[-5]) / 12
        d[-2] = -(-3 * f[-1] - 10 * f[-2] + 18 * f[-3] - 6 * f[-4] + f[-5]) / 12
        return cp.moveaxis(d, 0, axis) / float(self.dx[axis])
