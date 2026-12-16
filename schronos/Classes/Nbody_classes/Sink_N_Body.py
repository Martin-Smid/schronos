import warnings

import cupy as cp
import numpy as np
from schronos.Classes.Nbody_classes.NBody import NBody
from schronos.Classes.Nbody_classes.Fluid import Fluid


def _float_array(name, value, shape, positive=False):
    """Private float64 copy of `value` (CuPy, NumPy or nested lists) with the given shape; finite, optionally > 0."""
    try:
        array = cp.array(value, dtype=cp.float64, copy=True)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a numeric array of shape {shape}: {error}") from None
    if array.shape != tuple(shape):
        raise ValueError(f"{name} must have shape {tuple(shape)}, got {array.shape}")
    if not bool(cp.all(cp.isfinite(array))):
        raise ValueError(f"{name} must be finite")
    if positive and not bool(cp.all(array > 0.0)):
        raise ValueError(f"{name} must be strictly positive")
    return array


def _scalar(name, value, positive=True):
    """float(value), which must be finite and > 0 (positive=True) or >= 0 (positive=False). Booleans are rejected."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}") from None
    if not np.isfinite(number) or (number <= 0.0 if positive else number < 0.0):
        raise ValueError(f"{name} must be finite and {'> 0' if positive else '>= 0'}, got {number!r}")
    return number


def _check_dt(dt, what):
    """Timestep of an irreversible process: finite and >= 0 (checked before any state is changed)."""
    if isinstance(dt, (bool, np.bool_)):
        raise ValueError(f"{what}: dt must be a number, got {dt!r}")
    dt = float(dt)
    if not np.isfinite(dt) or dt < 0.0:
        raise ValueError(f"{what}: dt must be finite and >= 0 (irreversible process), got {dt!r}")
    return dt


def _two_sum(a, b):
    """Error-free transformation (Knuth): s = fl(a + b) and e with a + b = s + e EXACTLY (elementwise, any magnitudes)."""
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def _credit(value, pending, increment):
    """Add an increment to a compensated pair and renormalize it.

    The pair represents the mathematical sum of its two floats. The small
    correction is rounded when the previous pending value and the new remainder are added.
    """
    s, e = _two_sum(value, increment)
    return _two_sum(s, pending + e)


def _accretion_velocity(velocity, pending, mass_added, momentum_added, new_mass):
    """Apply the momentum update as a velocity increment, retaining its rounding remainder."""
    increment = ((momentum_added - mass_added * velocity) - mass_added * pending) / new_mass
    return _credit(velocity, pending, increment)


def extended_sink_spectrum(k2, sigma):
    """Gaussian filter on modes with a well-defined real continuous translation."""
    spectrum = cp.exp(-0.5 * k2 * sigma ** 2)
    for axis, size in enumerate(spectrum.shape):
        if size % 2 == 0:
            nyquist = [slice(None)] * spectrum.ndim
            nyquist[axis] = size // 2
            spectrum[tuple(nyquist)] = 0.0
    return spectrum


def _series_coefficients(n_terms=10):
    """Taylor coefficients of g(x) s^2 / sqrt(2/pi), g = [erf(x/sqrt2) - sqrt(2/pi) x exp(-x^2/2)] / r^2, r = s x:
    sum_n (a_n - b_n) x^(2n-1), a_n = (-1)^n / (2^n n! (2n+1)) from erf, b_n = (-1/2)^n / n! from x exp(-x^2/2)."""
    from math import factorial
    return [(-1.0) ** n / (2.0 ** n * factorial(n) * (2 * n + 1)) - (-0.5) ** n / factorial(n) for n in range(1, n_terms + 1)]


_G_SERIES = _series_coefficients()
_G_SERIES_X = 0.5      # below this x the closed form loses digits (relative error ~ 1e-16 / x^3); the series is converged to 1e-17


def softened_force_kernel(r, s):
    """g(r; s) = [erf(x/sqrt2) - sqrt(2/pi) x exp(-x^2/2)] / r^2, x = r/s: the force per unit G m of a Gaussian source of
    width s on a point at distance r is G m g(r; s). Accurate for r -> 0 (g -> sqrt(2/pi) / (3 s^2) x) because the
    cancelling closed form is replaced by its Taylor series for x < 0.5; r = 0 gives 0 (r_safe is not needed by callers)."""
    from cupyx.scipy.special import erf
    r = cp.asarray(r, dtype=cp.float64)
    x = r / s
    series = cp.zeros_like(x)
    for n in range(len(_G_SERIES) - 1, -1, -1):          # Horner in x^2
        series = series * x * x + _G_SERIES[n]
    series = series * x * np.sqrt(2.0 / np.pi) / (s * s)
    r_safe = cp.where(r > 0.0, r, 1.0)
    closed = (erf(x / np.sqrt(2.0)) - np.sqrt(2.0 / np.pi) * x * cp.exp(-0.5 * x * x)) / (r_safe * r_safe)
    return cp.where(x < _G_SERIES_X, series, closed)


# One thread per ordered pair. Keep the final CuPy reduction over sources.
_PAIR_FORCE = cp.ElementwiseKernel(
    "raw float64 pos, raw float64 bh, raw float64 res, raw float64 mass, "
    "int64 n, float64 lx, float64 ly, float64 lz, float64 eb, float64 ec, "
    "float64 grav, float64 mean, bool smooth",
    "float64 ax, float64 ay, float64 az",
    r"""
    const long long a = i / n, b = i % n;
    double x = pos[3*b] - pos[3*a];
    double y = pos[3*b+1] - pos[3*a+1];
    double z = pos[3*b+2] - pos[3*a+2];
    x -= lx * nearbyint(x/lx);
    y -= ly * nearbyint(y/ly);
    z -= lz * nearbyint(z/lz);
    const double r = sqrt(x*x + y*y + z*z);
    double f = 0.0;
    if (r > 0) {
        if (smooth) {
            double mixed = 0;
            if (res[a] != 0 || res[b] != 0)
                mixed = gauss_force(r, sqrt(eb*eb + ec*ec));
            f = bh[a]*bh[b]*gauss_force(r, sqrt(2*eb*eb))
                + (bh[a]*res[b] + res[a]*bh[b])*mixed;
            if (res[a] != 0 && res[b] != 0)
                f += res[a]*res[b]*gauss_force(r, sqrt(2*ec*ec));
            f /= mass[a] > 0 ? mass[a] : 1.0;
        } else {
            f = bh[b]*gauss_force(r, eb);
            if (res[b] != 0) f += res[b]*gauss_force(r, ec);
        }
        f = grav*f/r - mean*mass[b];
    }
    ax = x*f; ay = y*f; az = z*f;
    """,
    "sink_pair_force",
    preamble=r"""
    __device__ double gauss_force(double r, double s) {
        const double x = r/s, c = 0.79788456080286535588;
        if (x < CUTOFF) {
            double v = 0;
            SERIES
            return v*x*c/(s*s);
        }
        return (erf(x/sqrt(2.0)) - c*x*exp(-0.5*x*x))/(r*r);
    }
    """.replace("CUTOFF", str(_G_SERIES_X)).replace(
        "SERIES", " ".join(f"v = v*x*x + ({c!r});" for c in reversed(_G_SERIES))
    ),
)


def _periodic_kernel(simulation, positions, sigma):
    """Normalised periodic Gaussian W(x) of std sigma centred on `positions` (3,) on the simulation grid (minimum image),
    sum(W) dV = 1. Raises if the kernel underflows on the grid (sigma far below the cell size)."""
    r2 = 0.0
    for axis, (g, (a, b)) in enumerate(zip(simulation.grids, simulation.boundaries)):
        length = b - a
        r2 = r2 + ((cp.asarray(g) - positions[axis] + 0.5 * length) % length - 0.5 * length) ** 2
    W = cp.exp(-0.5 * r2 / sigma ** 2)
    total = float(cp.sum(W))
    if not total > 1.0e-300:
        raise ValueError(f"absorption kernel of width {sigma:g} is not resolved on the grid (it underflows on every cell)")
    return W / (total * float(simulation.dV))


def hui_enhancement(xi):
    """Sommerfeld-like enhancement S(xi) = xi / (1 - exp(-xi)) of the Hui et al. (2017) accretion rate, S(0) = 1, evaluated with
    expm1 (stable for small xi; S -> xi for large xi, inf if xi overflows)."""
    xi = float(xi)
    if np.isnan(xi) or xi < 0.0:
        raise ValueError(f"xi must be >= 0, got {xi!r}")
    return 1.0 if xi == 0.0 else xi / -np.expm1(-xi)


def effective_speed(W, psi, grad, hbar_tilde, velocity, dV):
    """Gradient closure of the "hui" ULDM absorption (a proposed numerical estimator, not from the cited papers):
    v_eff^2 = int W |hbar_tilde grad psi - i V psi|^2 dV / int W |psi|^2 dV, grad = list of d psi / d x_d, V the sink velocity.
    Returns (v_eff, rho_w) with rho_w = int W |psi|^2 dV (v_eff = 0 for rho_w = 0). The integrand is formed cell by cell, so
    a plane wave that moves with the sink gives (numerically) zero; a value below 1e-12 of the speeds that cancel is set to 0."""
    rho_w = float(cp.sum(W * cp.abs(psi) ** 2)) * dV
    if not rho_w > 0.0:
        return 0.0, rho_w
    integrand, own = 0.0, 0.0
    for d, g in enumerate(grad):
        integrand = integrand + cp.abs(hbar_tilde * g - 1j * float(velocity[d]) * psi) ** 2
        own = own + cp.abs(hbar_tilde * g) ** 2
    v2 = float(cp.sum(W * integrand)) * dV / rho_w
    # a result at the rounding level of the two terms that cancel (psi moving with the sink) is zero, not a tiny speed
    reference = float(cp.sum(W * own)) * dV / rho_w + float(np.sum(np.asarray(velocity, dtype=float) ** 2))
    return (0.0 if v2 <= 1.0e-24 * reference else float(np.sqrt(v2))), rho_w


def _interaction_matrix(xp, erf, G, r, mbh, mres, eps_bh, eps_res, smooth_force):
    """U[i, j] = sum_ab m_a,i m_b,j phi(r_ij; s_ab) of the Gaussian BH + reservoir model (phi = -G erf(r / (sqrt2 s)) / r, finite
    limit -G sqrt(2/pi) / s at r = 0); s_ab^2 = e_a^2 + e_b^2 for extended receivers (smooth_force), s = e_b for a point receiver
    (then a_i = total mass of sink i). Symmetric for extended receivers; not for point receivers with unequal profiles."""
    parts = ((mbh, eps_bh), (mres, eps_res))
    receivers = parts if smooth_force else ((mbh + mres, 0.0),)
    r_safe = xp.where(r > 0.0, r, 1.0)
    U = xp.zeros_like(r)
    for m_rec, e_rec in receivers:
        for m_src, e_src in parts:
            s = e_src if e_rec == 0.0 else float(np.sqrt(e_rec ** 2 + e_src ** 2))
            phi = xp.where(r > 0.0, -G * erf(r_safe / (np.sqrt(2.0) * s)) / r_safe, -G * np.sqrt(2.0 / np.pi) / s)
            U = U + m_rec[:, None] * m_src[None, :] * phi
    return U


def _sink_pair_energy(xp, erf, simulation, positions, mbh, mres, eps_bh, eps_res, smooth_force, periodic_mean=True):
    """Potential energy of a set of sinks: 1/2 sum_ij U_ij (self terms included) minus the periodic mean-density term
    (2 pi / 3) G / V * 1/2 sum_ij m_i m_j r_ij^2 when periodic_mean (minimum-image distances). xp / erf: numpy / scipy.special.erf
    or cupy / cupyx.scipy.special.erf. Zero with simulation.use_gravity False (no sink gravity, like the diagnostics)."""
    if not getattr(simulation, "use_gravity", True):
        return 0.0
    G = float(simulation.G)
    widths = [float(b[1] - b[0]) for b in simulation.boundaries]
    box = xp.asarray(widths)
    d = positions[None, :, :] - positions[:, None, :]
    d = d - box * xp.round(d / box)
    r = xp.sqrt(xp.sum(d * d, axis=2))
    energy = 0.5 * float(xp.sum(_interaction_matrix(xp, erf, G, r, mbh, mres, eps_bh, eps_res, smooth_force)))
    if periodic_mean:
        m = mbh + mres
        energy -= 0.5 * (2.0 * np.pi / 3.0) * G / float(np.prod(widths)) * float(xp.sum(m[:, None] * m[None, :] * r * r))
    return energy


class SinkNBody(NBody):
    """
    Supermassive black hole sink particle system (a BH plus a reservoir of recently accreted mass per sink).

    Units: all masses, lengths and times are the simulation units; h_bar_tilde = hbar / m is the same for every wave function
    (one boson mass per simulation); a wave function with multiplicity n contributes the density ``n^2 |psi|^2``.
    Accretion channels (all irreversible: dt must be >= 0): accrete_from_baryons (particles), accrete_from_gas (Bondi, mass
    conserving allocation between sinks), accrete_from_uldm (absorbing potential); drain_reservoir moves mass to the BH.
    """

    # False: Bondi accretion uses the constant gas.cs (default); True: local cs and relative velocity (see accrete_from_gas)
    bondi_local = False

    # Multiplies the ULDM absorption cross section 16 pi (G M_bh / c^2)^2 (accrete_from_uldm); 1 = the physical value.
    # Larger values are artificial accelerations for tests, not physical rates.
    uldm_cross_section_scale = 1.0

    # ULDM absorption model: "area" (default; rate K0 rho_W with K0 = 16 pi G^2 M_bh^2 / c^3, the weak-enhancement area rate
    # of Bucciotti & Trincherini) or "hui" (EXPERIMENTAL: K0 S(xi) rho_W, Hui et al. 2017 Eqs. 55-58, see accrete_from_uldm)
    uldm_model = "area"

    # Gaussian sigma [length] of the normalised kernel W that samples the density and distributes the absorption.
    # None: softening_bh for "area" (as before), 2 grid spacings for "hui". Fix it for convergence studies.
    # "hui" is resolution independent only for a kernel width fixed in physical units and >= 2 grid spacings; the default
    # (2 grid spacings) is not; the absolute rate depends on the width by a factor ~2 between 0.25 r_c and 0.5 r_c; there is no
    # independent resolved reference.
    uldm_kernel_sigma = None

    # "hui" only: minimum effective speed [velocity]; 0 = none (a vanishing v_eff then raises, the Hui rate is singular there).
    uldm_min_speed = 0.0

    # True: the absorbed mass goes to the reservoir (the old behaviour; drain_reservoir then moves it to the BH).
    # False (default): it is added to mass_bh directly, the absorption takes place at the horizon.
    uldm_to_reservoir = False

    # Energy taken off the grid by the ULDM absorption (booked by Evolution_Class._perform_sink_accretion, counted in E_diss)
    E_diss_uldm_total = 0.0

    # Diagnostics of the last / all "hui" evaluations: how often min speed was applied, and the last absorption report.
    uldm_regularized_count = 0
    uldm_last_report = None

    # The attributes above that configure the physics are INSTANCE settings: a class value is only the default, an instance may
    # override it (sink.uldm_model = "hui"), and checkpoints store the effective value of every instance (checkpointing.py).
    INSTANCE_SETTINGS = ("bondi_local", "uldm_cross_section_scale", "uldm_model", "uldm_kernel_sigma", "uldm_min_speed",
                         "uldm_to_reservoir")
    # Cumulative counters / reports that a resumed run must continue from.
    INSTANCE_COUNTERS = ("uldm_regularized_count", "uldm_last_report", "E_diss_uldm_total")

    # Sink motion follows Simulation_Class.baryon_time_centered_force (order 2): on = more precise, more computationally
    # heavy; off = less precise, the sink feels the force frozen at the start of the step.

    def __init__(self, simulation, N_sinks, initial_masses,
                 initial_positions, initial_velocities,
                 capture_radius=None, softening_bh=None, softening_cusp=None, softening_length=None,
                 reservoir_tau=10, smooth_force=True):
        """Initialize sink particle system.

        smooth_force: if True the force from the environment (psi, particles, gas) is smoothed before the sink feels it
        with the Gaussians of the sink potential: a_sink = (M_bh a_bh + M_res a_res) / M, a_bh / a_res the environment
        acceleration for each Gaussian width (softening_bh / softening_cusp). The extended receiver is the discrete adjoint
        of the Fourier-space sink source, giving instantaneous sink-wave force reciprocity up to floating-point rounding.
        The frozen environment force during a drift window can still cause momentum error over a full time step.
        With False the sink feels the interpolated force at a point and psi still feels the smoothed sink.

        softening_cusp: Gaussian width of the reservoir mass. Default (None): softening_bh (before 2026-12: capture_radius). With
        equal widths drain_reservoir changes no potential energy; with different widths every transfer changes the sink-sink
        energy (booked in E_diss_kin_total) and the cross energy with the grid (not booked). Pass the value explicitly for the old behaviour.

        reservoir_tau: reservoir -> BH time scale in simulation time units (default 10); None means 10 * simulation.h.
        Arrays are copied, shapes and values are validated (see _float_array)."""
        if getattr(simulation, "dim", None) != 3:
            raise ValueError(f"SinkNBody supports 3D simulations only, got dim = {getattr(simulation, 'dim', None)!r}")
        super().__init__(simulation, N_sinks, total_mass=1.0)
        self.smooth_force = bool(smooth_force)

        n = self.N
        self.mass_bh = _float_array("initial_masses", initial_masses, (n,), positive=True)
        self.positions = _float_array("initial_positions", initial_positions, (n, 3))
        self.velocities = _float_array("initial_velocities", initial_velocities, (n, 3))

        min_dx = min(simulation.dx)
        self.capture_radius = _scalar("capture_radius", capture_radius if capture_radius is not None else 2.5 * min_dx)
        self.softening_length = _scalar("softening_length", softening_length if softening_length is not None else 1.5 * min_dx)

        self.softening_bh = _scalar("softening_bh", softening_bh if softening_bh is not None else self.softening_length)
        self.softening_cusp = _scalar("softening_cusp", softening_cusp if softening_cusp is not None else self.softening_bh)

        self.mass_res = cp.zeros_like(self.mass_bh)
        self.masses = self.mass_bh + self.mass_res
        # compensated accumulators (see _credit): the exact mass is mass_bh + mass_bh_pending, the exact velocity is
        # velocities + velocity_pending; they hold only the part below the floating-point resolution of the main arrays
        self.mass_bh_pending = cp.zeros_like(self.mass_bh)
        self.mass_res_pending = cp.zeros_like(self.mass_bh)
        self.velocity_pending = cp.zeros_like(self.velocities)
        # orbital angular momentum of what the sink took, about the sink (passive bookkeeping, no feedback; see _ensure_pending)
        self.angular_momentum = cp.zeros_like(self.velocities)

        self.reservoir_tau = _scalar("reservoir_tau", reservoir_tau if reservoir_tau is not None else 10.0 * simulation.h,
                                     positive=False)

        self.E_diss_formation_total = 0.0
        self.total_accreted_mass = 0.0
        self.accretion_history = []
        self.E_diss_kin_total = 0.0
        self.E_diss_kin_last = 0.0
        self.E_diss_merge_total = 0.0

    # FFTs of the environment force grids of the current drift window (smooth_force), set by drift(); None: not needed
    _force_spectra = None
    _spectrum_cache = None      # {(eps, k grid): Gaussian spectrum}, built once (the k grid and the softenings do not change in a run)

    def _cached_spectrum(self, eps):
        """extended_sink_spectrum(k2, eps) of the simulation k grid, cached per softening length."""
        kx, ky, kz = self.simulation.k_space
        if self._spectrum_cache is None or len(self._spectrum_cache) > 8:
            self._spectrum_cache = {}
        key = (eps, id(kx), kx.shape)
        if key not in self._spectrum_cache:
            self._spectrum_cache[key] = extended_sink_spectrum(kx * kx + ky * ky + kz * kz, eps)
        return self._spectrum_cache[key]

    def _phase_batches(self):
        """Factor exp(-ik.x) into X and YZ, bounding each complex YZ buffer at 32 MiB."""
        kx, ky, kz = self.simulation.k_space
        axes = (kx[:, 0, 0], ky[0, :, 0], kz[0, 0, :])
        batch = max(1, (32 << 20) // (16 * ky.shape[1] * kz.shape[2]))
        for start in range(0, self.N, batch):
            sl = slice(start, min(start + batch, self.N))
            x, y, z = (
                cp.exp(-1j * (self.positions[sl, d, None] - float(bounds[0])) * k)
                for d, (k, bounds) in enumerate(zip(axes, self.simulation.boundaries))
            )
            yield sl, x, (y[:, :, None] * z[:, None, :]).reshape(len(x), -1)

    def _density_spectrum(self, g_bh, g_res):
        """Accumulate the two Gaussian profiles without a full phase grid per sink."""
        rho = cp.zeros(g_bh.shape, dtype=cp.complex128)
        profiles = [(self.mass_bh, g_bh)]
        if bool(cp.any(self.mass_res != 0)):
            profiles.append((self.mass_res, g_res))
        for sl, x, yz in self._phase_batches():
            for mass, g in profiles:
                modes = (x * (mass[sl, None] / float(self.simulation.dV))).T @ yz
                rho += modes.reshape(rho.shape) * g
                del modes
        return rho

    def _prepare_force_spectra(self, force_grids):
        """Forward FFT of the three environment force grids, once per drift window (not per substep)."""
        self._force_spectra = tuple(cp.fft.fftn(grid) for grid in force_grids)

    def _reciprocal_environment_acceleration(self):
        """Acceleration of every sink from the environment, the exact discrete adjoint of the sink SOURCE.

        The sink acts on psi through the real field rho_c(x_j) = m_c Re[(1/V) sum_k g_c(k) exp(ik (x_j - x_s))] (BH: g = exp(-k^2
        softening_bh^2 / 2), reservoir: softening_cusp; Evolution._compute_sink_potential_analytic_kspace; the real part is what
        the Poisson solve effectively uses). The force on the sink is therefore F_c = dV sum_j rho_c(x_j) F_env(x_j) with the SAME
        kernel K_c = rho_c / m_c on the SAME grid and the same spectral force grids: in k-space
        a_c = Re[(1/N_cells) sum_k g_c(k) exp(-ik x_s) conj(F_env,k)]. With this receiver the momentum that psi gains from the sink
        is minus what the sink gains from psi to rounding for any sub-cell position (the antisymmetry of the spectral gradient and
        the symmetry of the Green function carry over). Both sides omit even-grid Nyquist planes, whose real grid derivative
        would otherwise disagree with the derivative of the translated source energy.
        The sink is an extended body: a = (M_bh a_bh + M_res a_res) / M."""
        eps, cusp = float(self.softening_bh), float(self.softening_cusp)
        mixed = eps != cusp and bool(cp.any(self.mass_res > 0))
        out = cp.empty((self.N, 3), dtype=cp.float64)
        for sl, x, yz in self._phase_batches():
            # Re <F, phase> = Re sum(F * conj(phase)). Contract x first.
            xc, yzc = x.conj(), yz.conj()

            def receive(width):
                g = self._cached_spectrum(width)
                values = []
                for field in self._force_spectra:
                    projected = xc @ (field * g).reshape(len(g), -1)
                    values.append(cp.sum(projected * yzc, axis=1).real / field.size)
                return cp.stack(values, axis=1)

            acc = receive(eps)
            if mixed:
                weight = self.mass_res[sl, None] / self.masses[sl, None]
                acc += weight * (receive(cusp) - acc)
            out[sl] = acc
        return out

    def _force_grids_from_potential(self, potential_grid):
        """Force grids -grad(phi) of a potential array (the same spectral derivative as NBody.interpolate_force_from_grid)."""
        sim = self.simulation
        Phi_k = cp.fft.fftn(potential_grid.astype(cp.complex128))
        out = []
        for axis in range(3):
            k = 2 * cp.pi * cp.fft.fftfreq(potential_grid.shape[axis], d=sim.dx[axis])
            shape = [1, 1, 1]
            shape[axis] = -1
            out.append(cp.real(cp.fft.ifftn(-1j * k.reshape(shape) * Phi_k)).astype(cp.float64))
        return tuple(out)

    def drift(self, dt, potential_grid, first_step=False, last_step=False):
        """NBody.drift. With smooth_force the environment force is smoothed first, once per call (not per substep): both for
        force grids and for a potential array (converted to force grids here, so the two inputs behave alike). Shapes are
        checked before any FFT; a zero window, an empty system or a non-finite dt skip the FFTs."""
        self._force_spectra = None
        if self.smooth_force:
            if isinstance(potential_grid, (tuple, list)):
                self._check_force_grids(potential_grid)
            else:
                self._check_potential_grid(potential_grid)
            try:
                window = float(dt)
            except (TypeError, ValueError):
                window = float("nan")
            if np.isfinite(window) and window != 0.0 and self.positions.shape[0] > 0:
                if not isinstance(potential_grid, (tuple, list)):
                    potential_grid = self._force_grids_from_potential(potential_grid)
                self._prepare_force_spectra(potential_grid)
        try:
            return super().drift(dt, potential_grid, first_step=first_step, last_step=last_step)
        finally:
            self._force_spectra = None

    def _pair_accelerations(self):
        """Acceleration of every sink from all the other sinks (the grid forces leave the sink potential out, so a
        sink does not pull on itself, but then it does not feel the others either).

        Every sink is a Gaussian-smoothed source like in the analytic sink potential (BH part width softening_bh,
        reservoir part width softening_cusp). With smooth_force the receivers are extended too: component a of sink i
        feels component b of sink j with the effective width s_ab^2 = e_a^2 + e_b^2, weighted by m_a,i / m_i; then the force
        is minus the gradient of potential_energy_analytic and the pair forces obey Newton's third law exactly (s_ab is
        symmetric). Without smooth_force the receiver is a point. The pair forces are nonreciprocal for unequal source profiles
        and cannot both be gradients of the same pair energy. The distance is the periodic
        minimum image; the mean-density term -(4 pi / 3) G m r / V of the periodic Poisson solver is added as an
        approximation of the periodic images (no Ewald sum; its accuracy: tests/sink/test_sink_pair_periodic.py).
        Zero with simulation.use_gravity False."""
        if not getattr(self.simulation, "use_gravity", True):
            return cp.zeros_like(self.positions)
        G = float(self.simulation.G)
        widths = [float(b[1] - b[0]) for b in self.simulation.boundaries]
        volume = float(np.prod(widths))
        n = self.N
        if not n:
            return cp.zeros_like(self.positions)
        components = _PAIR_FORCE(
            cp.ascontiguousarray(self.positions), self.mass_bh, self.mass_res, self.masses,
            n, *widths, float(self.softening_bh), float(self.softening_cusp),
            G, (4.0 * np.pi / 3.0) * G / volume, self.smooth_force, size=n*n,
        )
        return cp.stack([v.reshape(n, n).sum(axis=1) for v in components], axis=1)

    def _interpolate_force_trilinear(self, Fx_grid, Fy_grid, Fz_grid):
        """Grid force (everything except the sinks) plus the pull of the other sinks. Inside a drift window with smooth_force
        the environment part is the reciprocal receiver of the sink source (_reciprocal_environment_acceleration, the grids
        are not interpolated); otherwise (point receiver) the force grids are interpolated trilinearly."""
        if self._force_spectra is not None:
            forces = self._reciprocal_environment_acceleration()
        else:
            forces = super()._interpolate_force_trilinear(Fx_grid, Fy_grid, Fz_grid)
        if self.N > 1:
            forces = forces + self._pair_accelerations()
        return forces

    def potential_energy_analytic(self):
        """Sink-sink potential energy, 1/2 sum_ij sum_ab m_a,i m_b,j phi(r_ij; s_ab) with the self terms (r = 0, finite limit)
        included, as the analytic counterpart of the grid integral in Diagnostics (which depends on the sub-cell position of
        a sink). Component widths e_a, e_b; s^2 = e_a^2 + e_b^2 with smooth_force, s = e_b for a point receiver.
        Minimum-image distance plus the periodic mean-density term -2 pi G m_i m_j r^2 / (3 V) of every pair (like
        _pair_accelerations). merge_close_sinks uses the same function (_sink_pair_energy), so the energies agree."""
        from cupyx.scipy.special import erf
        return _sink_pair_energy(cp, erf, self.simulation, self.positions, self.mass_bh, self.mass_res,
                                 float(self.softening_bh), float(self.softening_cusp), self.smooth_force)

    def deposit_to_grid_smoothed(self):
        """Density of the sinks as extended bodies (smooth_force): the periodic Gaussians of the analytic sink potential
        (BH part width softening_bh, reservoir part width softening_cusp) evaluated in Fourier space at the exact sink position,
        rho = Re F^-1[(m / dV) g(k) exp(-i k (x_s - x_low))], including the zero mode. This is the SAME source operator as
        Evolution._compute_sink_potential_analytic_kspace (no CIC window), so sum(rho_sink phi_w) dV equals sum(rho_w phi_sink) dV
        at any sub-cell position. Used by Diagnostics for the logged sink-psi energy."""
        rho_k = self._density_spectrum(
            self._cached_spectrum(float(self.softening_bh)),
            self._cached_spectrum(float(self.softening_cusp)),
        )
        return cp.fft.ifftn(rho_k).real.astype(cp.float64)

    def deposit_to_grid(self, masses=None):
        """Deposit sink masses (default: all of them) to grid using CIC."""
        import cupyx

        if masses is None:
            masses = self.masses

        sim = self.simulation
        N = sim.N
        dim = sim.dim
        shape = (N,) * dim
        rho_grid = cp.zeros(shape, dtype=cp.float64)

        (x_min, x_max) = sim.boundaries[0]
        (y_min, y_max) = sim.boundaries[1]
        (z_min, z_max) = sim.boundaries[2]

        Lx, Ly, Lz = x_max - x_min, y_max - y_min, z_max - z_min

        # Periodic wrap
        px = x_min + cp.mod(self.positions[:, 0] - x_min, Lx)
        py = y_min + cp.mod(self.positions[:, 1] - y_min, Ly)
        pz = z_min + cp.mod(self.positions[:, 2] - z_min, Lz)

        # Grid coordinates
        rx = (px - x_min) / Lx * N
        ry = (py - y_min) / Ly * N
        rz = (pz - z_min) / Lz * N

        i0 = cp.floor(rx).astype(cp.int32)
        j0 = cp.floor(ry).astype(cp.int32)
        k0 = cp.floor(rz).astype(cp.int32)

        tx, ty, tz = rx - i0, ry - j0, rz - k0
        wx0, wx1 = 1.0 - tx, tx
        wy0, wy1 = 1.0 - ty, ty
        wz0, wz1 = 1.0 - tz, tz

        i1, j1, k1 = (i0 + 1) % N, (j0 + 1) % N, (k0 + 1) % N
        i0, j0, k0 = i0 % N, j0 % N, k0 % N

        cell_volume = sim.cell_volume
        N_sq = N * N
        rho_flat = rho_grid.ravel()

        corners_weights = [
            (wx0 * wy0 * wz0, i0, j0, k0), (wx1 * wy0 * wz0, i1, j0, k0),
            (wx0 * wy1 * wz0, i0, j1, k0), (wx1 * wy1 * wz0, i1, j1, k0),
            (wx0 * wy0 * wz1, i0, j0, k1), (wx1 * wy0 * wz1, i1, j0, k1),
            (wx0 * wy1 * wz1, i0, j1, k1), (wx1 * wy1 * wz1, i1, j1, k1),
        ]

        for w, ii, jj, kk in corners_weights:
            flat_indices = ii * N_sq + jj * N + kk
            contribution = (masses / cell_volume) * w
            cupyx.scatter_add(rho_flat, flat_indices, contribution)

        return rho_grid

    def _softened_potential(self, r):
        """Potential of one sink (Gaussian BH of width softening_bh plus Gaussian reservoir of width softening_cusp) at distance r,
        -G [M_bh erf(r / (sqrt2 e_bh)) + ...] / r, with its finite limit -G sqrt(2/pi) [M_bh / e_bh + M_res / e_cusp] at r = 0.
        r has shape (n, N_sinks), the result the same."""
        from cupyx.scipy.special import erf
        G = float(self.simulation.G)
        r_safe = cp.where(r > 0.0, r, 1.0)
        phi = cp.zeros_like(r)
        for mass, eps in ((self.mass_bh, float(self.softening_bh)), (self.mass_res, float(self.softening_cusp))):
            phi += mass[None, :] * cp.where(r > 0.0, -G * erf(r_safe / (np.sqrt(2.0) * eps)) / r_safe,
                                            -G * np.sqrt(2.0 / np.pi) / eps)
        return phi

    def accrete_from_baryons(self, baryon_systems):
        """
        Capture collisionless particles (phenomenological prescription, not a validated stellar capture rate).

        A particle is eligible for a sink when (1) its minimum-image distance is below capture_radius, (2) it is bound in the
        softened BH + reservoir potential, v_rel^2 < -2 phi(r) (finite at r = 0), and (3) its specific angular momentum
        about the sink is low, L^2 < G M capture_radius (a heuristic circularisation criterion). Among the eligible sinks the
        closest one takes it; a particle is accreted at most once. Mass goes to the reservoir, linear momentum is
        conserved, the lost kinetic energy is added to E_diss_kin. Cost: O(N_particles x N_sinks) (a distance matrix).
        Systems that are not particle systems (gas, other sinks) are skipped.
        """
        if self.N == 0:
            return 0

        self._ensure_pending()
        total_accreted = 0
        self.E_diss_kin_last = 0.0
        dE_diss_total = 0.0
        G = float(self.simulation.G)
        box = cp.asarray([float(b[1] - b[0]) for b in self.simulation.boundaries])

        for baryons in baryon_systems:
            if isinstance(baryons, SinkNBody) or not isinstance(baryons, NBody) or baryons.N == 0:
                continue

            # displacement particle - sink, true minimum image (also for coordinates several boxes outside the box)
            dx = baryons.positions[:, None, :] - self.positions[None, :, :]               # (N_particles, N_sinks, 3)
            dx -= box * cp.round(dx / box)
            dist = cp.sqrt(cp.sum(dx ** 2, axis=2))

            rel_vel = baryons.velocities[:, None, :] - self.velocities[None, :, :]
            v2 = cp.sum(rel_vel ** 2, axis=2)
            ang = cp.cross(dx, rel_vel)
            L_sq = cp.sum(ang ** 2, axis=2)

            eligible = ((dist < self.capture_radius)
                        & (v2 < -2.0 * self._softened_potential(dist))
                        & (L_sq < G * self.masses[None, :] * self.capture_radius))
            closest = cp.argmin(cp.where(eligible, dist, cp.inf), axis=1)              # the closest ELIGIBLE sink
            accrete_mask = cp.any(eligible, axis=1)
            n_accrete = int(cp.sum(accrete_mask))
            if n_accrete == 0:
                continue

            accreted_sink_indices = closest[accrete_mask]
            accreted_vels = baryons.velocities[accrete_mask]
            accreted_dx = dx[cp.arange(dx.shape[0]), closest][accrete_mask]                 # minimum-image offset from the taking sink
            m_p = baryons.m_particle

            for sink_idx in range(self.N):
                particles_for_this_sink = accreted_sink_indices == sink_idx
                n_for_sink = int(cp.sum(particles_for_this_sink))
                if n_for_sink == 0:
                    continue
                vels_this_sink = accreted_vels[particles_for_this_sink]

                M_old = self.masses[sink_idx] + self.mass_bh_pending[sink_idx] + self.mass_res_pending[sink_idx]
                V_old = self.velocities[sink_idx] + self.velocity_pending[sink_idx]
                accreted_mass = m_p * n_for_sink
                mass_res, pending_res = _credit(self.mass_res[sink_idx], self.mass_res_pending[sink_idx], accreted_mass)
                M_new = self.mass_bh[sink_idx] + mass_res + self.mass_bh_pending[sink_idx] + pending_res
                velocity, pending_velocity = _accretion_velocity(
                    self.velocities[sink_idx], self.velocity_pending[sink_idx], accreted_mass,
                    cp.sum(vels_this_sink * m_p, axis=0), M_new)
                V_new = velocity + pending_velocity

                K_before = 0.5 * M_old * cp.sum(V_old * V_old) + 0.5 * m_p * cp.sum(vels_this_sink * vels_this_sink)
                K_after = 0.5 * M_new * cp.sum(V_new * V_new)
                dE_diss_total += float(K_before - K_after)

                self.angular_momentum[sink_idx] += m_p * cp.sum(cp.cross(accreted_dx[particles_for_this_sink],
                                                                         vels_this_sink - V_old[None, :]), axis=0)
                self.mass_res[sink_idx], self.mass_res_pending[sink_idx] = mass_res, pending_res
                self.masses[sink_idx] = self.mass_bh[sink_idx] + self.mass_res[sink_idx]
                self.velocities[sink_idx], self.velocity_pending[sink_idx] = velocity, pending_velocity

                self.total_accreted_mass += accreted_mass
                self.accretion_history.append((int(sink_idx), float(accreted_mass)))

            keep_mask = ~accrete_mask
            baryons.positions = baryons.positions[keep_mask]
            baryons.velocities = baryons.velocities[keep_mask]
            baryons.N = int(cp.sum(keep_mask))
            baryons.invalidate_density_cache()                 # the deposited density of the removed particles is stale
            total_accreted += n_accrete

        self.E_diss_kin_last = dE_diss_total
        self.E_diss_kin_total += dE_diss_total
        return total_accreted

    def accrete_from_gas(
            self,
            gas_system,
            dt,
            sound_speed=None,
            lam=None,
            rho_min_factor=2.0,
            conserve_momentum=True,
            use_reservoir=True,
            eddington_limit=False,
            eddington_efficiency=0.1,
    ):
        """
        Jaxion-like Bondi accretion of *grid* gas onto sink particles, with a conservative allocation between sinks.

        - Bondi rate per sink: dM_fac = dt * 4*pi*lambda*(G*M)^2 / c_s^3 (M = BH + reservoir mass: the total mass is the
          effective gravitating, unresolved accretor, a modelling choice). The default lambda exp(1.5)/4 ~ 1.12 is the
          ISOTHERMAL Bondi coefficient (Jaxion); it is not the adiabatic one.
        - bondi_local=True: Bondi-Hoyle-Lyttleton rate with c_s^2 = gamma P / rho and the gas velocity relative to the sink,
          both CIC-interpolated to the sink: rate ~ (G M)^2 rho / (c_s^2 + v_rel^2)^(3/2). The global sound speed is not
          used (an explicit `sound_speed` raises ValueError in this mode instead of being ignored silently). A vanishing
          denominator (cold gas at rest relative to the sink) is a singular rate and raises ValueError.
        - Every sink requests w_corner * dM_fac * rho_corner from each of its 2^dim CIC cells, all from the SAME unmodified gas
          state. The requests are summed per unique cell (overlapping stencils, coincident sinks, periodic aliases), each cell
          gives at most its mass above rho_floor (all of it when rho_floor = 0) and the allocation is proportional to the
          requests. The gas loses exactly what the sinks gain (up to rounding). A sink only accretes where the CIC-interpolated
          rho exceeds rho_min_factor * rho_floor. The velocity and the specific energy of the gas that stays are unchanged
          (E scales with rho in the touched cells); the sink gets the momentum of the mass it takes.
        - eddington_limit=True (default False): the requests of a sink are scaled by min(1, dt Mdot_Edd / request) with
          Mdot_Edd = 4 pi G M m_p / (eps sigma_T c), eps = eddington_efficiency (> 0, default 0.1), the same M (BH + reservoir) as
          in the Bondi rate, in code units (astropy constants; ValueError for use_units=False). The scaling acts on the requests,
          before the allocation, so the allocation between sinks and the conservation of mass and momentum are unchanged.
          Without the cap (default) the rate is unlimited: there is no radiative feedback in the code that would regulate it.
        - The energy leaving the grid minus the kinetic energy change of the sink (thermal + inelastic loss, >= 0) is added to
          E_diss_kin_total / E_diss_kin_last.

        dt must be finite and >= 0 (checked before any state changes; dt = 0 is a no-op). use_reservoir: add the mass to
        mass_res (drain_reservoir then moves it to the BH) instead of mass_bh. Returns the total mass accreted.
        """
        dt = _check_dt(dt, "accrete_from_gas")
        if not isinstance(eddington_limit, (bool, np.bool_)):
            raise ValueError(f"eddington_limit must be True or False, got {eddington_limit!r}")
        if eddington_limit:
            eddington_efficiency = _scalar("eddington_efficiency", eddington_efficiency)
            if not getattr(self.simulation, "use_units", True):
                raise ValueError("accrete_from_gas: the Eddington limit needs physical units (use_units=True)")
        if self.N == 0 or dt == 0.0:
            return 0.0
        self._ensure_pending()

        sim = self.simulation
        dim = int(sim.dim)
        N = int(sim.N)

        G = float(getattr(sim, "G", 0.0))
        if not np.isfinite(G) or G < 0.0:
            raise ValueError(f"accrete_from_gas: G must be finite and >= 0, got {G!r}")
        if G == 0.0:
            return 0.0
        lam = float(np.exp(1.5) / 4.0) if lam is None else _scalar("lam", lam)
        rho_min_factor = _scalar("rho_min_factor", rho_min_factor, positive=False)

        rho = gas_system.rho
        rho_floor = float(getattr(gas_system, "rho_floor", 0.0))
        cellV = float(getattr(sim, "dV", getattr(sim, "cell_volume", 1.0)))
        local = bool(self.bondi_local) and hasattr(gas_system, "E")
        if local and sound_speed is not None:
            raise ValueError("accrete_from_gas: sound_speed is not used when bondi_local is True (the local c_s is taken from "
                             "the gas); pass sound_speed=None")

        # --- constant sound speed (not needed in local mode) ---
        if not local:
            if sound_speed is None:
                if hasattr(gas_system, "cs"):
                    sound_speed = float(gas_system.cs)
                else:
                    # adiabatic estimate: cs^2 = gamma * P / rho, global maximum
                    gamma = float(getattr(gas_system, "gamma", 5.0 / 3.0))
                    if not hasattr(gas_system, "E"):
                        raise ValueError("sound_speed is None and gas_system has no `cs` and no `E` to estimate it.")
                    v2 = 0.0
                    for name in ("vx", "vy", "vz")[:dim]:
                        if hasattr(gas_system, name):
                            v2 = v2 + getattr(gas_system, name) ** 2
                    P = cp.maximum((gamma - 1.0) * (gas_system.E - 0.5 * rho * v2), 0.0)
                    cs2 = gamma * P / cp.maximum(rho, rho_floor if rho_floor > 0 else 1e-30)
                    sound_speed = float(cp.sqrt(cp.nanmax(cs2)).get())
            if not np.isfinite(sound_speed) or sound_speed <= 0:
                raise ValueError(f"accrete_from_gas: the Bondi rate is singular for sound_speed = {sound_speed!r}; "
                                 f"it must be finite and > 0")

        # --- CIC indices / weights per axis (periodic wrap) ---
        lows = [float(sim.boundaries[d][0]) for d in range(dim)]
        Ls = [float(sim.boundaries[d][1]) - lows[d] for d in range(dim)]
        idx0, idx1, w0, w1 = [], [], [], []
        for d in range(dim):
            p = lows[d] + cp.mod(self.positions[:, d] - lows[d], Ls[d])
            r = (p - lows[d]) / Ls[d] * N
            i0 = cp.floor(r).astype(cp.int32)
            t = (r - i0).astype(cp.float64)
            idx1.append((i0 + 1) % N)
            idx0.append(i0 % N)
            w0.append(1.0 - t)
            w1.append(t)

        from itertools import product
        corners = list(product([0, 1], repeat=dim))

        def corner(bits):
            inds, w = [], cp.ones(self.N, dtype=cp.float64)
            for d, b in enumerate(bits):
                inds.append(idx1[d] if b else idx0[d])
                w = w * (w1[d] if b else w0[d])
            return tuple(inds), w

        # --- the gas state in every touched cell must be valid BEFORE anything is computed or changed: a negative density would
        # turn a positive request into a negative one (the gas would GAIN mass), non-finite values would poison the allocation ---
        touched = tuple(corner(bits)[0] for bits in corners)
        for name, grid in (("rho", rho), ("E", getattr(gas_system, "E", None)),
                           *((n, getattr(gas_system, n, None)) for n in ("vx", "vy", "vz")[:dim])):
            if grid is None:
                continue
            for inds in touched:
                values = grid[inds]
                if not bool(cp.all(cp.isfinite(values))):
                    raise ValueError(f"accrete_from_gas: gas {name} is not finite in a cell touched by a sink (nothing was changed)")
        for inds in touched:
            if not bool(cp.all(rho[inds] >= 0.0)):
                raise ValueError("accrete_from_gas: negative gas density in a cell touched by a sink (nothing was changed)")

        # --- Bondi prefactor per sink ---
        M = self.masses
        if local:
            gamma = float(getattr(gas_system, "gamma", 5.0 / 3.0))
            velocity_grids = [getattr(gas_system, name, None) for name in ("vx", "vy", "vz")][:dim]
            cs2_local = cp.zeros(self.N, dtype=cp.float64)
            v_gas = cp.zeros((self.N, dim), dtype=cp.float64)
            has_gas = cp.zeros(self.N, dtype=bool)                  # some touched cell holds gas above the floor
            for bits in corners:
                inds, w = corner(bits)
                rho_c = rho[inds]
                has_gas |= rho_c > rho_floor
                v2_c = sum(v[inds] ** 2 for v in velocity_grids if v is not None)
                pressure = cp.maximum((gamma - 1.0) * (gas_system.E[inds] - 0.5 * rho_c * v2_c), 0.0)
                cs2_local += w * gamma * pressure / cp.maximum(rho_c, 1.0e-300)
                for d, v in enumerate(velocity_grids):
                    if v is not None:
                        v_gas[:, d] += w * v[inds]
            v_rel2 = cp.sum((v_gas - self.velocities[:, :dim]) ** 2, axis=1)
            denominator = (cs2_local + v_rel2) ** 1.5
            # a sink in vacuum has nothing to accrete whatever the rate: its request is zero, no singular expression is evaluated.
            # Cold gas at rest relative to a sink that DOES touch gas is a genuinely singular rate and still raises.
            if not bool(cp.all(cp.isfinite(denominator))) or not bool(cp.all((denominator > 0.0) | ~has_gas)):
                raise ValueError("accrete_from_gas (bondi_local): c_s^2 + v_rel^2 is zero or not finite at a sink that touches gas, "
                                 "the Bondi-Hoyle rate is singular there; use the constant sound speed (bondi_local=False) for such gas")
            dM_fac = cp.where(has_gas, dt * 4.0 * np.pi * lam * (G * M) ** 2 / cp.where(denominator > 0.0, denominator, 1.0), 0.0)
        else:
            dM_fac = dt * 4.0 * np.pi * lam * (G * M) ** 2 / float(sound_speed) ** 3
        if not bool(cp.all(cp.isfinite(dM_fac))):
            raise ValueError("accrete_from_gas: the accretion rate overflows (dt or the sink mass is too large for double precision); "
                             "nothing was changed, use a smaller dt")

        # --- requests: sink x corner, from the unmodified state ---
        strides = [N ** (dim - 1 - d) for d in range(dim)]
        rho_flat = cp.ascontiguousarray(rho).reshape(-1)
        flats, requests = [], []
        rho_interp = cp.zeros(self.N, dtype=cp.float64)
        for bits in corners:
            inds, w = corner(bits)
            flat = sum(inds[d].astype(cp.int64) * int(strides[d]) for d in range(dim))
            rho_c = rho_flat[flat]
            rho_interp += w * rho_c
            flats.append(flat)
            requests.append(w * dM_fac * rho_c)
        if rho_floor > 0:
            active = rho_interp > (rho_min_factor * rho_floor)         # no accretion from near-vacuum
            requests = [cp.where(active, q, 0.0) for q in requests]
        if eddington_limit:
            from astropy import constants
            m_p = constants.m_p.to(sim.mUnits).value
            sigma_T = constants.sigma_T.to(f"{sim.dUnits}2").value
            cap = dt * 4.0 * np.pi * G * M * m_p / (eddington_efficiency * sigma_T * float(sim.c))      # dt Mdot_Edd per sink
            total = sum(requests)
            factor = cp.where(total > cap, cap / cp.where(total > 0.0, total, 1.0), 1.0)
            requests = [q * factor for q in requests]
        if not all(bool(cp.all(cp.isfinite(q))) for q in requests):
            raise ValueError("accrete_from_gas: a request overflows double precision (dt too large); nothing was changed, "
                             "use a smaller dt. (A finite request above the cell mass is fine: the cell just gives all it has.)")

        flat_all = cp.concatenate(flats)
        request_all = cp.concatenate(requests)
        sink_all = cp.tile(cp.arange(self.N), len(corners))
        cells, inverse = cp.unique(flat_all, return_inverse=True)
        inverse = inverse.reshape(-1)
        total_request = cp.bincount(inverse, weights=request_all, minlength=cells.size)
        if not bool(cp.all(cp.isfinite(total_request))):
            raise ValueError("accrete_from_gas: the summed request of several sinks overflows double precision in a cell; nothing was "
                             "changed, use a smaller dt")
        rho_cells = rho_flat[cells]
        available = cp.maximum(rho_cells - rho_floor, 0.0) * cellV
        # Stage the new density in its storage dtype, then allocate only the represented loss.
        requested_removal = cp.minimum(total_request, available)
        drained = (available > 0.0) & (total_request >= available)
        rho_new_cells = cp.where(drained, rho_floor, rho_cells - requested_removal / cellV).astype(rho.dtype)
        cell_removed = (rho_cells.astype(cp.float64) - rho_new_cells.astype(cp.float64)) * cellV
        request_fraction = request_all / cp.where(total_request > 0.0, total_request, 1.0)[inverse]
        allocation = cell_removed[inverse] * request_fraction

        dM = cp.bincount(sink_all, weights=allocation, minlength=self.N)
        total_dm = float(cp.sum(dM))
        if not np.isfinite(total_dm):
            raise ValueError("accrete_from_gas: the mass transfer is not finite")
        if total_dm == 0.0:
            return 0.0

        dP = cp.zeros((self.N, 3), dtype=cp.float64)
        if conserve_momentum:
            for d, name in enumerate(("vx", "vy", "vz")[:dim]):
                v = getattr(gas_system, name, None)
                if v is not None:
                    v_flat = cp.ascontiguousarray(v).reshape(-1)
                    dP[:, d] = cp.bincount(sink_all, weights=allocation * v_flat[flat_all], minlength=self.N)

        # Stage energy changes as well. Contiguous arrays may alias the input, so write to them only at the commit.
        E_flat = None
        removed_energy = 0.0
        if hasattr(gas_system, "E"):
            E_flat = cp.ascontiguousarray(gas_system.E).reshape(-1)
            E_cells = E_flat[cells]
            positive = rho_cells > 0.0
            ratio = cp.where(positive, rho_new_cells / cp.where(positive, rho_cells, 1.0), 1.0)
            new_energy = (E_cells * ratio).astype(E_flat.dtype)
            removed_energy = float(cp.sum(E_cells - new_energy)) * cellV

        bh, res = self.mass_bh, self.mass_res
        bh_p = getattr(self, "mass_bh_pending", cp.zeros_like(bh))
        res_p = getattr(self, "mass_res_pending", cp.zeros_like(res))
        velocities = self.velocities
        v_p = getattr(self, "velocity_pending", cp.zeros_like(velocities))
        M_old = self.masses + bh_p + res_p
        V_old = velocities + v_p
        dL = cp.zeros((self.N, 3), dtype=cp.float64)                       # angular momentum of the taken gas about the sink (passive)
        velocity_grids = [getattr(gas_system, name, None) for name in ("vx", "vy", "vz")]
        if dim == 3 and all(v is not None for v in velocity_grids):
            offsets = []
            for bits in corners:
                inds, _ = corner(bits)
                off = cp.stack([lows[d] + inds[d] * (Ls[d] / N) - self.positions[:, d] for d in range(3)], axis=1)
                offsets.append(off - cp.asarray(Ls) * cp.round(off / cp.asarray(Ls)))
            offsets = cp.concatenate(offsets, axis=0)
            v_cells = cp.stack([cp.ascontiguousarray(v).reshape(-1)[flat_all] for v in velocity_grids], axis=1)
            contribution = allocation[:, None] * cp.cross(offsets, v_cells - V_old[sink_all])
            for d in range(3):
                dL[:, d] = cp.bincount(sink_all, weights=contribution[:, d], minlength=self.N)
        if use_reservoir:
            res, res_p = _credit(res, res_p, dM)
        else:
            bh, bh_p = _credit(bh, bh_p, dM)
        new_masses = bh + res
        M_new = new_masses + bh_p + res_p
        if conserve_momentum:
            v_new, v_p_new = _accretion_velocity(velocities, v_p, dM[:, None], dP, M_new[:, None])
            active = (dM > 0.0)[:, None]
            velocities = cp.where(active, v_new, velocities)
            v_p = cp.where(active, v_p_new, v_p)
        V_new = velocities + v_p
        dK_sink = 0.5 * float(cp.sum(M_new * cp.sum(V_new ** 2, axis=1))
                              - cp.sum(M_old * cp.sum(V_old ** 2, axis=1)))
        dE_diss = removed_energy - dK_sink
        new_ledger = self.E_diss_kin_total + dE_diss
        new_total = self.total_accreted_mass + total_dm
        arrays = (dP, rho_new_cells, bh, res, bh_p, res_p, new_masses, velocities, v_p, dL)
        if (not all(bool(cp.all(cp.isfinite(a))) for a in arrays) or
                not np.isfinite(new_ledger) or not np.isfinite(new_total)):
            raise ValueError("accrete_from_gas: the proposed mass, momentum or energy transfer is not finite")

        if E_flat is not None:
            E_flat[cells] = new_energy
            gas_system.E = E_flat.reshape(gas_system.E.shape)
        rho_flat[cells] = rho_new_cells
        gas_system.rho = rho_flat.reshape(rho.shape)
        self.mass_bh, self.mass_bh_pending = bh, bh_p
        self.mass_res, self.mass_res_pending = res, res_p
        self.masses = new_masses
        self.velocities, self.velocity_pending = velocities, v_p
        self.angular_momentum = self.angular_momentum + dL
        self.E_diss_kin_last = float(dE_diss)
        self.E_diss_kin_total = new_ledger
        self.total_accreted_mass = new_total
        self.accretion_history.append(("gas_bondi", float(dt), total_dm))
        return total_dm

    def _uldm_kernel_sigma(self):
        """Gaussian sigma of the absorption kernel: uldm_kernel_sigma, else softening_bh ("area") or 2 grid spacings ("hui")."""
        if self.uldm_kernel_sigma is not None:
            sigma = _scalar("uldm_kernel_sigma", self.uldm_kernel_sigma)
        elif self.uldm_model == "hui":
            sigma = 2.0 * float(min(self.simulation.dx))
        else:
            sigma = float(self.softening_bh)
        if sigma < 0.5 * float(min(self.simulation.dx)):
            warnings.warn(f"ULDM absorption kernel sigma = {sigma:g} is below half a grid spacing: the kernel is not resolved, "
                          f"the absorbed mass depends on the sub-cell position of the sink", RuntimeWarning, stacklevel=3)
        return sigma

    def _ensure_pending(self):
        """Objects built without __init__ (old checkpoints, tests) get zero pending accumulators."""
        for name, like in (("mass_bh_pending", self.mass_bh), ("mass_res_pending", self.mass_bh),
                           ("velocity_pending", self.velocities), ("angular_momentum", self.velocities)):
            if name not in self.__dict__:
                self.__dict__[name] = cp.zeros_like(like)

    def pending_mass_total(self):
        """Sum of the compensated residuals of BH and reservoir masses (see _credit): the part of the credited mass that is
        below the floating-point resolution of mass_bh / mass_res. The exact total sink mass is masses.sum() + this."""
        self._ensure_pending()
        return float(cp.sum(self.mass_bh_pending) + cp.sum(self.mass_res_pending))

    def _check_uldm_state(self):
        """Sink state that the absorption reads must be finite (checked before anything is computed or changed)."""
        self._ensure_pending()
        for name in ("mass_bh", "mass_res", "positions", "velocities", "masses"):
            if not bool(cp.all(cp.isfinite(getattr(self, name)))):
                raise ValueError(f"accrete_from_uldm: {name} is not finite")
        if not bool(cp.all(self.mass_bh > 0.0)):
            raise ValueError("accrete_from_uldm: mass_bh must be > 0")

    def accrete_from_uldm(self, wave_functions, dt):
        """
        Absorb ULDM into the sinks, as an absorbing (imaginary) potential. Enabled by Simulation_Class.sink_accretion_uldm.
        dt must be finite and >= 0 (checked first; dt = 0 is a no-op). Returns the mass credited to the sinks (float).

        TRANSACTION: everything (parameters, every wave function, every sink coefficient, the proposed new psi, the mass and
        momentum transfers, the new sink state) is computed and validated first; only then psi of all fields and the sink state
        are changed together. An exception anywhere (invalid parameter, non-finite psi, a singular Hui rate,
        ...) leaves psi, masses, pending residuals, velocities, counters and reports exactly as they were, so a retry is valid.

        Every sink s has a decay-rate field Gamma_s(x) = c_s W_s(x) >= 0, W_s the normalised periodic Gaussian kernel (sum W dV = 1,
        std uldm_kernel_sigma, see _uldm_kernel_sigma). The rates of all sinks ADD before exponentiation,
        Gamma = sum_s Gamma_s; then for every wave function psi -> psi exp(-Gamma dt / 2) (phase untouched, cast back to the dtype
        of psi). Several wave functions are independent fields of the same boson mass (the density of a field with multiplicity n
        is ``n^2 |psi|^2``), each with its own v_eff in the "hui" model.

        DISCRETE ACCOUNTING. The sinks are credited with what the stored psi ACTUALLY lost, not with the exponential law:
          ``delta_rho(x) = n^2 (|psi|^2 - |psi_new|^2)``, formed cell by cell as ``n^2 [(a - b)(a + b)]`` for the real and the imaginary
          part (a: old, b: new; no subtraction of two global totals, accurate to ~1e-16 of delta_rho itself), and
          dM_field = sum delta_rho dV. At very small optical depth this differs from the theoretical -expm1(-Gamma dt) rho
          because psi_new is rounded (reported as "quantization_error"); crediting the theoretical value would create mass.
          The mass of sink s is dM_s = int (Gamma_s / Gamma) delta_rho dV (safe where Gamma = 0, where nothing changes),
          so sum_s dM_s = dM_field to rounding for any number of overlapping or coincident sinks, in any order.

        MOMENTUM. The continuum allocation dP_s = int (Gamma_s / Gamma) f j dV (f = delta_rho / rho the removed fraction, j = n^2 hbar_tilde Im(psi* grad psi)) is NOT exactly what the spectral psi loses (the spectral derivative has no exact
        product rule after the damping). The total discrete change dP_psi = sum (j_before - j_after) dV is computed cell by cell
        from the spectral derivatives of the old and the new psi, and the difference dP_psi - sum_s dP_s is distributed over
        the sinks in proportion to dM_s. This split of the remainder is a NUMERICAL ALLOCATION CONVENTION (the continuum theory
        fixes only the total for overlapping kernels); it conserves the total momentum of psi + sinks, is independent of the sink
        order and treats coincident kernels identically.

        STORAGE. The credit goes to mass_bh (absorption at the horizon) unless uldm_to_reservoir is True. mass_bh (+ the pending residual mass_bh_pending) and the velocity (+ velocity_pending) are compensated pairs (_credit): increments below the
        resolution of a 1e9 Msun BH are neither lost nor counted twice, mass_bh is the correctly rounded exact total and the
        pending part (at most ulp / 2 in magnitude) is what gravity and the rates cannot resolve. v_new = v + (dP - dM v) / (M + dM).

        Models (uldm_model):

        - "area" (default): c_s = uldm_cross_section_scale * K0_s, K0_s = 16 pi G^2 M_bh,s^2 / c^3 = A_H c with the horizon area
          A_H = 16 pi (G M_bh / c^2)^2 (Bucciotti & Trincherini, JHEP 11 (2023) 193, arXiv:2309.02482, Eq. 3.25; Unruh 1976).
          Uses the BH mass, not BH + reservoir. rate = K0 rho_W with rho_W the density averaged with W: the horizon density
          is not resolved (the Sommerfeld enhancement below the Bohr radius is neglected, so the rate is underestimated).
        - "hui" (EXPERIMENTAL, a numerical closure, outside its validation regime for BH-dominated quasi-bound states and wherever
          the resolved density already contains the BH-induced compression, which would be counted twice): Hui, Ostriker,
          Tremaine & Witten (arXiv:1610.08297, Eqs. 55-58) plane-wave rate  Mdot = K0 S(xi) rho,  xi = 2 pi G M_bh /
          (hbar_tilde v_eff),  S = xi / (1 - exp(-xi)) (S(0) = 1; evaluated with expm1), with rho -> rho_W and
          Gamma_s = K0_s S(xi_s) W_s. No extra Sommerfeld factor. v_eff is the gradient closure (not from the cited papers),
          ``v_eff^2 = int W |hbar_tilde grad psi - i V_sink psi|^2 dV / int W |psi|^2 dV``,
          which equals the relative speed for a plane wave, includes amplitude gradients (a stationary soliton has v_eff > 0),
          is Galilean invariant and has no pointwise division by the density. Zero density in the kernel: no absorption.
          v_eff = 0 (e.g. a homogeneous field at a sink at rest) makes the rate singular: ValueError (nothing changed) unless
          uldm_min_speed > 0, which then replaces smaller v_eff (counted in uldm_regularized_count and reported in
          uldm_last_report; its value is not physically calibrated). No velocity floor is applied otherwise.

        uldm_cross_section_scale must be finite and >= 0; 1 is the physical value, larger values are artificial test accelerations.
        A cell whose factor exp(-Gamma dt / 2) rounds to exactly 1 loses nothing and credits nothing (reported as
        "unresolved_mass_fraction", RuntimeWarning). uldm_last_report: model, kernel_sigma, dM (credited), dM_field (psi lost,
        independent sum), dM_expected (theoretical, resolved cells), quantization_error = dM_field - dM_expected, dP_psi / dP_continuum
        (total momentum lost by psi, and the continuum allocation), pending_mass (compensated residual after the call).
        """
        dt = _check_dt(dt, "accrete_from_uldm")
        scale = _scalar("uldm_cross_section_scale", self.uldm_cross_section_scale, positive=False)
        if self.uldm_model not in ("area", "hui"):
            raise ValueError(f"uldm_model must be 'area' or 'hui', got {self.uldm_model!r}")
        min_speed = _scalar("uldm_min_speed", self.uldm_min_speed, positive=False)
        if self.N == 0 or not wave_functions or dt == 0.0:
            return 0.0
        self._check_uldm_state()

        sim = self.simulation
        dV = float(sim.dV)
        hbar = float(sim.h_bar_tilde)
        G, c = float(sim.G), float(sim.c)
        sigma = self._uldm_kernel_sigma()
        with np.errstate(over="ignore", invalid="ignore"):
            k0 = scale * 16.0 * np.pi * G ** 2 * cp.asnumpy(self.mass_bh) ** 2 / c ** 3             # K0_s, per sink
        if not np.all(np.isfinite(k0)):
            raise ValueError("accrete_from_uldm: the absorption coefficient is not finite (mass, G, c or scale)")
        positions = cp.asnumpy(self.positions)
        velocities = cp.asnumpy(self.velocities)
        hui = self.uldm_model == "hui"
        n_dim = len(sim.grids)
        grid_shape = tuple(cp.asarray(sim.grids[0]).shape)

        def current(psi_c, mult2):
            """(grad psi, momentum density n^2 hbar_tilde Im(psi* grad psi)) with the spectral derivative."""
            psi_k = cp.fft.fftn(psi_c)
            grad_c = [cp.fft.ifftn(1j * sim.k_space[d] * psi_k) for d in range(n_dim)]
            return grad_c, [mult2 * hbar * cp.imag(cp.conj(psi_c) * g) for g in grad_c]

        dM = cp.zeros(self.N, dtype=cp.float64)
        dP_continuum = cp.zeros((self.N, 3), dtype=cp.float64)
        dL_continuum = cp.zeros((self.N, 3), dtype=cp.float64)               # angular momentum about each sink (passive)
        dP_psi = np.zeros(3)
        regularized = 0
        field_loss, removed_expected, removed_unresolved = 0.0, 0.0, 0.0
        proposals = []                                                       # (wave function, proposed psi)

        for wf in wave_functions:
            psi = cp.asarray(wf.psi)
            multiplicity = float(getattr(wf, "multiplicity", 1))
            if not np.isfinite(multiplicity):
                raise ValueError(f"accrete_from_uldm: multiplicity {multiplicity!r} is not finite")
            mult2 = multiplicity ** 2
            if tuple(psi.shape) != grid_shape:
                raise ValueError(f"accrete_from_uldm: psi has shape {tuple(psi.shape)}, the grid is {grid_shape}")
            if not bool(cp.all(cp.isfinite(psi))):
                raise ValueError("accrete_from_uldm: psi contains NaN or inf")
            ra, ia = cp.real(psi).astype(cp.float64), cp.imag(psi).astype(cp.float64)
            rho_before = mult2 * (ra * ra + ia * ia)                         # density convention of Wave_function: |n psi|^2
            grad, j_before = current(psi, mult2)

            # pass 1: the rate coefficient of every sink (the "hui" one needs the kernel average) and Gamma = sum_s Gamma_s
            coefficient = np.array(k0, copy=True)
            gamma_total = cp.zeros(grid_shape, dtype=cp.float64)
            for s in range(self.N):
                if coefficient[s] == 0.0:
                    continue
                W = _periodic_kernel(sim, positions[s], sigma)
                if hui:
                    v_eff, rho_w = effective_speed(W, psi, grad, hbar, velocities[s], dV)
                    if not rho_w > 0.0:
                        coefficient[s] = 0.0                                         # nothing to absorb in the kernel
                        continue
                    if v_eff < min_speed:
                        v_eff = min_speed
                        regularized += 1
                    if not v_eff > 0.0 or not np.isfinite(v_eff):
                        raise ValueError(f"accrete_from_uldm (hui): effective speed v_eff = {v_eff!r} at sink {s}; the Hui rate "
                                         f"is singular for v_eff -> 0, set SinkNBody.uldm_min_speed > 0 to regularise it "
                                         f"(nothing was changed)")
                    xi = 2.0 * np.pi * G * float(self.mass_bh[s]) / (hbar * v_eff)
                    enhancement = hui_enhancement(xi)
                    if not np.isfinite(enhancement):
                        raise ValueError(f"accrete_from_uldm (hui): the enhancement S(xi) overflows (xi = {xi!r}, sink {s})")
                    coefficient[s] = coefficient[s] * enhancement
                    if not np.isfinite(coefficient[s]):
                        raise ValueError(f"accrete_from_uldm (hui): the rate coefficient of sink {s} is not finite")
                gamma_total += coefficient[s] * W
            if not bool(cp.any(gamma_total > 0.0)):
                continue
            optical_depth = gamma_total * dt
            if not bool(cp.all(cp.isfinite(optical_depth))):
                raise ValueError("accrete_from_uldm: the optical depth Gamma dt is not finite")

            # the proposed psi (not stored yet) and what it actually loses, cell by cell
            factor = cp.exp(-0.5 * optical_depth)
            new_psi = (psi * factor).astype(psi.dtype)
            rb, ib = cp.real(new_psi).astype(cp.float64), cp.imag(new_psi).astype(cp.float64)
            delta_rho = mult2 * ((ra - rb) * (ra + rb) + (ia - ib) * (ia + ib))
            if not bool(cp.all(cp.isfinite(delta_rho))):
                raise ValueError("accrete_from_uldm: the proposed psi is not finite")
            field_loss += float(cp.sum(delta_rho)) * dV

            removed_fraction = -cp.expm1(-optical_depth)
            unresolved = float(cp.sum(cp.where((optical_depth > 0.0) & (factor >= 1.0), removed_fraction * rho_before, 0.0))) * dV
            removed_unresolved += unresolved
            removed_expected += float(cp.sum(removed_fraction * rho_before)) * dV - unresolved

            # total discrete momentum change of psi (cellwise difference, spectral derivative of the old and of the new psi)
            _, j_after = current(new_psi, mult2)
            for d in range(n_dim):
                dP_psi[d] += float(cp.sum(j_before[d] - j_after[d])) * dV

            # pass 2: mass and continuum momentum of every sink (kernels recomputed: no N_sinks x N_grid^3 storage)
            safe_gamma = cp.where(gamma_total > 0.0, gamma_total, 1.0)
            f_removed = cp.where(rho_before > 0.0, delta_rho / cp.where(rho_before > 0.0, rho_before, 1.0), 0.0)
            for s in range(self.N):
                if coefficient[s] == 0.0:
                    continue
                weight = coefficient[s] * _periodic_kernel(sim, positions[s], sigma) / safe_gamma    # Gamma_s / Gamma
                dM[s] += cp.sum(weight * delta_rho) * dV
                for d in range(n_dim):
                    dP_continuum[s, d] += cp.sum(weight * f_removed * j_before[d]) * dV
                if n_dim == 3:
                    r = []
                    for d in range(3):
                        box_d = float(sim.boundaries[d][1] - sim.boundaries[d][0])
                        r_d = cp.asarray(sim.grids[d]) - float(positions[s][d])
                        r.append(r_d - box_d * cp.round(r_d / box_d))
                    # momentum density removed from the sink's frame: weight * (f_removed j - delta_rho V_s), V_s = velocity at the event
                    V_s = self.velocities[s] + self.velocity_pending[s]
                    j_rel = [weight * (f_removed * j_before[d] - delta_rho * V_s[d]) for d in range(3)]
                    for d in range(3):
                        dL_continuum[s, d] += cp.sum(r[(d + 1) % 3] * j_rel[(d + 2) % 3] - r[(d + 2) % 3] * j_rel[(d + 1) % 3]) * dV
            proposals.append((wf, psi, new_psi))

        total_dm = float(cp.sum(dM))
        dP = dP_continuum
        if total_dm > 0.0:
            remainder = cp.asarray(dP_psi) - cp.sum(dP_continuum, axis=0)             # numerical allocation convention
            dP = dP_continuum + remainder[None, :] * (dM / total_dm)[:, None]
        if not (np.isfinite(total_dm) and bool(cp.all(cp.isfinite(dP))) and bool(cp.all(cp.isfinite(dL_continuum)))):
            raise ValueError("accrete_from_uldm: the mass or momentum transfer is not finite")

        # proposed new sink state (nothing assigned yet)
        new_bh, new_bh_p, new_res, new_res_p = self.mass_bh, self.mass_bh_pending, self.mass_res, self.mass_res_pending
        new_v, new_v_p = self.velocities, self.velocity_pending
        if total_dm > 0.0:
            if self.uldm_to_reservoir:
                new_res, new_res_p = _credit(self.mass_res, self.mass_res_pending, dM)
            else:
                new_bh, new_bh_p = _credit(self.mass_bh, self.mass_bh_pending, dM)
            new_masses = new_bh + new_res
            total_mass = new_masses + new_bh_p + new_res_p
            new_v, new_v_p = _accretion_velocity(
                self.velocities, self.velocity_pending, dM[:, None], dP, total_mass[:, None])
            if not all(bool(cp.all(cp.isfinite(a))) for a in (new_bh, new_res, new_masses, new_v, new_bh_p, new_res_p, new_v_p)):
                raise ValueError("accrete_from_uldm: the proposed sink state is not finite")
        else:
            new_masses = self.masses

        unresolved_fraction = removed_unresolved / max(removed_unresolved + removed_expected, 1.0e-300)
        report = {
            "model": self.uldm_model, "kernel_sigma": sigma, "dM": total_dm, "dM_field": field_loss,
            "dM_expected": removed_expected, "dM_measured_from_psi": field_loss,
            "quantization_error": field_loss - removed_expected,
            "unresolved_mass_fraction": unresolved_fraction, "regularized_evaluations": regularized,
            "dP_psi": dP_psi.tolist(), "dP_continuum": cp.asnumpy(cp.sum(dP_continuum, axis=0)).tolist(),
            "pending_mass": float(cp.sum(new_bh_p) + cp.sum(new_res_p)),
        }

        # every warning is emitted BEFORE the commit: with warnings turned into errors it raises here and nothing was changed
        if removed_unresolved > 1.0e-6 * (removed_unresolved + removed_expected):         # tails far below the rounding of psi are harmless
            warnings.warn(f"ULDM absorption: part of the increment ({removed_unresolved:.3e} of mass) is below the floating-point "
                          f"resolution of psi; it is neither removed nor credited to the sinks", RuntimeWarning, stacklevel=2)
        new_total_accreted = self.total_accreted_mass + total_dm
        new_history = self.accretion_history + [("uldm_absorption", float(dt), total_dm)] if total_dm > 0.0 else self.accretion_history

        # ---- commit: plain assignments only, nothing below can raise on valid data ----
        for wf, old_psi, new_psi in proposals:
            if isinstance(wf.psi, cp.ndarray) and wf.psi.shape == new_psi.shape and wf.psi.dtype == new_psi.dtype:
                cp.copyto(wf.psi, new_psi)
            else:
                wf.psi = new_psi
        self.mass_bh, self.mass_bh_pending, self.mass_res, self.mass_res_pending = new_bh, new_bh_p, new_res, new_res_p
        self.masses = new_masses
        self.velocities, self.velocity_pending = new_v, new_v_p
        self.angular_momentum = self.angular_momentum + dL_continuum
        self.uldm_regularized_count += regularized
        self.uldm_last_report = report
        if not total_dm > 0.0:
            return 0.0
        self.total_accreted_mass = new_total_accreted
        self.accretion_history = new_history
        return total_dm

    def add_new_sink(self, mass, position, velocity, angular_momentum=None):
        """Add a new sink particle (BH of the given mass, empty reservoir; angular_momentum: its initial L, default zero).
        Inputs are validated and copied before any state changes."""
        mass = _scalar("mass", mass)
        position = _float_array("position", position, (3,))
        velocity = _float_array("velocity", velocity, (3,))
        angular_momentum = cp.zeros(3) if angular_momentum is None else _float_array("angular_momentum", angular_momentum, (3,))
        self._ensure_pending()
        self.positions = cp.vstack([self.positions, position[None, :]])
        self.velocities = cp.vstack([self.velocities, velocity[None, :]])
        self.mass_bh = cp.concatenate([self.mass_bh, cp.asarray([mass], dtype=cp.float64)])
        self.mass_res = cp.concatenate([self.mass_res, cp.asarray([0.0], dtype=cp.float64)])
        self.mass_bh_pending = cp.concatenate([self.mass_bh_pending, cp.zeros(1, dtype=cp.float64)])
        self.mass_res_pending = cp.concatenate([self.mass_res_pending, cp.zeros(1, dtype=cp.float64)])
        self.velocity_pending = cp.vstack([self.velocity_pending, cp.zeros((1, 3), dtype=cp.float64)])
        self.angular_momentum = cp.vstack([self.angular_momentum, angular_momentum[None, :]])
        self.masses = self.mass_bh + self.mass_res
        self.N += 1

    @staticmethod
    def merge_or_create(existing_sink_system, new_sinks_data, simulation):
        """Merge new sink data into existing system or create new one."""
        if new_sinks_data is None:
            return existing_sink_system

        formation_energy = new_sinks_data.get('E_diss_formation', 0.0)
        n_new = len(new_sinks_data['masses'])

        if existing_sink_system is None:
            new_sys = SinkNBody(
                simulation=simulation,
                N_sinks=n_new,
                initial_masses=new_sinks_data['masses'],
                initial_positions=new_sinks_data['positions'],
                initial_velocities=new_sinks_data['velocities']
            )
            new_sys.E_diss_formation_total = formation_energy
            if 'angular_momenta' in new_sinks_data:
                new_sys.angular_momentum = cp.asarray(new_sinks_data['angular_momenta'], dtype=cp.float64)
            for name, value in getattr(simulation, "_sink_instance_settings", {}).items():       # restored from a checkpoint
                setattr(new_sys, name, value)
            return new_sys
        else:
            for i in range(n_new):
                existing_sink_system.add_new_sink(
                    mass=new_sinks_data['masses'][i],
                    position=new_sinks_data['positions'][i],
                    velocity=new_sinks_data['velocities'][i],
                    angular_momentum=new_sinks_data['angular_momenta'][i] if 'angular_momenta' in new_sinks_data else None
                )
            existing_sink_system.E_diss_formation_total += formation_energy     # after the sinks were accepted
            return existing_sink_system


    def kinetic_energy(self):
        """Variable per-sink masses."""
        v2 = (self.velocities ** 2).sum(axis=1)
        return 0.5 * (self.masses * v2).sum()


    def drain_reservoir(self, dt, *, report_transfer=False):
        """Move mass from the reservoir to the BH, exponentially: the fraction -expm1(-dt / tau) per call (all of it for
        tau = 0 and dt > 0). dt must be finite and >= 0, checked before the state changes; dt = 0 moves nothing (also for
        tau = 0). The total mass does not change. Moving mass between the two Gaussians (widths softening_cusp and softening_bh)
        changes the sink-sink potential energy potential_energy_analytic(); the energy before minus the energy after is added to
        E_diss_kin_total (same sign as the other events), so that K + W + E_diss does not jump. Only the
        sink-sink part is booked: the change of the grid-sink cross energy (ULDM, gas) and of the static-potential term stays
        outside the ledger. The booking matches the logged W exactly with smooth_force=True (Diagnostics uses the same analytic energy); with
        smooth_force=False the logged W is a grid integral and only approximately agrees. Nothing is booked for softening_cusp == softening_bh. With report_transfer, return the mass transferred."""
        dt = _check_dt(dt, "drain_reservoir")
        if self.N == 0 or dt == 0.0:
            return 0.0 if report_transfer else None

        self._ensure_pending()
        tau = self.reservoir_tau
        if tau <= 0:
            fraction = 1.0
        else:
            fraction = -np.expm1(-dt / float(tau))
        # the reservoir is the compensated pair mass_res + mass_res_pending: both parts move (all of the pending residual for
        # tau = 0), each through _credit, so nothing below the resolution of mass_bh is lost or counted twice
        dM, dMp = self.mass_res * fraction, self.mass_res_pending * fraction
        new_res, new_res_p = _credit(self.mass_res, self.mass_res_pending, -dM)
        new_res, new_res_p = _credit(new_res, new_res_p, -dMp)
        new_bh, new_bh_p = _credit(self.mass_bh, self.mass_bh_pending, dM)
        new_bh, new_bh_p = _credit(new_bh, new_bh_p, dMp)
        book = float(self.softening_cusp) != float(self.softening_bh) and bool(cp.any(dM != 0.0) or cp.any(dMp != 0.0))
        U_before = float(self.potential_energy_analytic()) if book else 0.0
        self.mass_res, self.mass_res_pending = new_res, new_res_p
        self.mass_bh, self.mass_bh_pending = new_bh, new_bh_p
        self.masses = self.mass_bh + self.mass_res
        if book:
            self.E_diss_kin_total += U_before - float(self.potential_energy_analytic())
        if report_transfer:
            return float(cp.sum(dM) + cp.sum(dMp))


    def merge_close_sinks(
            self,
            r_merge=None,
            r_merge_cells=None,
            bound_check=True,
            v_factor=1.0,
            max_merges_per_call=None,
    ):
        """
        Merge sink particles that are closer than r_merge (periodic minimum-image), optionally only if they are bound.

        Parameters
        ----------
        r_merge : float or None
            Physical merge radius (finite, > 0). If None, uses r_merge_cells*dx or capture_radius.
        r_merge_cells : int or None
            Merge radius in grid cells (> 0). Used if r_merge is None.
        bound_check : bool
            If True, require the pair to be bound: 1/2 mu v_rel^2 < v_factor * (-U_pair), mu = m_i m_j / (m_i + m_j) and
            U_pair the mutual interaction energy of the two Gaussian BH + reservoir models (the self terms are excluded;
            symmetrised, 1/2 (U_ij + U_ji), for point receivers, where it is not exactly symmetric). It is a local
            isolated-pair test: no periodic images and no mean-density term. v_factor = 1 is E_rel = 1/2 mu v^2 + U_pair < 0.
            Finite for coincident sinks.
        v_factor : float
            Multiplier of the binding threshold (>= 0; 1 = strictly bound).
        max_merges_per_call : int or None
            Limit merges per call; 0 is a no-op.

        Notes
        -----
        The merged sink sits at the centre of mass along the minimum-image displacement; mass (BH and reservoir separately) and
        linear momentum are conserved. The orbital angular momentum of the pair is not tracked after the merge (it is
        dissipated with the unresolved orbit); no BH spin is evolved.

        Returns
        -------
        n_merged : int
        dE_diss : float
            Energy lost in the merges: kinetic energy plus the change of the sink potential energy, with the same model
            (potential_energy_analytic: Gaussian pair sums and periodic mean-density term) as Diagnostics; it is added to
            E_diss_merge_total.
        """
        if r_merge is not None:
            r_merge = _scalar("r_merge", r_merge)
        if r_merge_cells is not None:
            r_merge_cells = _scalar("r_merge_cells", r_merge_cells)
        v_factor = _scalar("v_factor", v_factor, positive=False)
        if max_merges_per_call is not None:
            if isinstance(max_merges_per_call, (bool, np.bool_)) or int(max_merges_per_call) != max_merges_per_call \
                    or max_merges_per_call < 0:
                raise ValueError(f"max_merges_per_call must be None or an integer >= 0, got {max_merges_per_call!r}")
            max_merges_per_call = int(max_merges_per_call)
        if self.N < 2 or max_merges_per_call == 0:
            return 0, 0.0

        sim = self.simulation
        G = float(getattr(sim, "G", 0.0))
        dx = float(min(sim.dx))

        if r_merge is None:
            if r_merge_cells is not None:
                r_merge = float(r_merge_cells) * dx
            else:
                r_merge = float(getattr(self, "capture_radius", 2.5 * dx))

        # periodic box lengths (assumes periodic boundaries like your CIC deposit does)
        L = np.array([sim.boundaries[0][1] - sim.boundaries[0][0],
                      sim.boundaries[1][1] - sim.boundaries[1][0],
                      sim.boundaries[2][1] - sim.boundaries[2][0]], dtype=np.float64)

        # work on CPU numpy (N_sinks is usually small; this is fine and simpler)
        pos = cp.asnumpy(self.positions).astype(np.float64, copy=True)
        vel = cp.asnumpy(self.velocities).astype(np.float64, copy=True)
        mbh = cp.asnumpy(self.mass_bh).astype(np.float64, copy=True)
        mres = cp.asnumpy(self.mass_res).astype(np.float64, copy=True)
        self._ensure_pending()
        pbh = cp.asnumpy(self.mass_bh_pending).astype(np.float64, copy=True)
        pres = cp.asnumpy(self.mass_res_pending).astype(np.float64, copy=True)
        vpend = cp.asnumpy(self.velocity_pending).astype(np.float64, copy=True)
        ang = cp.asnumpy(self.angular_momentum).astype(np.float64, copy=True)

        if not hasattr(self, "E_diss_merge_total"):
            self.E_diss_merge_total = 0.0

        n_merged = 0
        dE_diss_total = 0.0

        from scipy.special import erf
        eps_bh = float(self.softening_bh)
        eps_cusp = float(self.softening_cusp)
        lower = np.array([sim.boundaries[k][0] for k in range(3)], dtype=np.float64)

        def min_image(d):
            out = d.copy()
            for k in range(3):
                if L[k] > 0:
                    out[..., k] -= L[k] * np.round(out[..., k] / L[k])
            return out

        def sink_energy():
            """Kinetic + potential energy of the sinks with the model of potential_energy_analytic (shared function)."""
            m = mbh + mres
            K = 0.5 * float(np.sum(m * np.sum(vel * vel, axis=1)))
            return K + _sink_pair_energy(np, erf, sim, pos, mbh, mres, eps_bh, eps_cusp, self.smooth_force)

        while True:
            N = mbh.size
            if N < 2:
                break

            d = min_image(pos[:, None, :] - pos[None, :, :])
            r_true = np.sqrt(np.sum(d * d, axis=-1))
            dist = r_true.copy()
            np.fill_diagonal(dist, np.inf)                                      # ignore self-pairs

            cand = dist < r_merge
            if not np.any(cand):
                break

            if bound_check:
                dv = vel[:, None, :] - vel[None, :, :]
                v2 = np.sum(dv * dv, axis=-1)
                mtot = mbh + mres
                U = _interaction_matrix(np, erf, G, r_true, mbh, mres, eps_bh, eps_cusp, self.smooth_force)
                U_pair = 0.5 * (U + U.T)                                         # mutual energy of the pair (negative)
                mu = mtot[:, None] * mtot[None, :] / (mtot[:, None] + mtot[None, :])
                cand &= 0.5 * mu * v2 < v_factor * (-U_pair)
                if not np.any(cand):
                    break

            # choose closest candidate pair (i,j)
            dist_c = np.where(cand, dist, np.inf)
            i, j = np.unravel_index(np.argmin(dist_c), dist_c.shape)
            if not np.isfinite(dist_c[i, j]):
                break

            # choose to keep the more massive sink as i
            mtot = mbh + mres
            if mtot[j] > mtot[i]:
                i, j = j, i

            m1 = mtot[i]
            m2 = mtot[j]
            mnew = m1 + m2

            E_before = sink_energy()

            # merge state (mass + momentum conserved); the centre of mass is taken along the minimum-image
            # displacement, so a pair across the box edge merges at the edge, not in the middle of the box
            d_ij = min_image(pos[j] - pos[i])
            v_i0, v_j0 = vel[i].copy(), vel[j].copy()
            pos[i] = pos[i] + (m2 / mnew) * d_ij
            pos[i] = lower + np.mod(pos[i] - lower, L)
            m1x, m2x = m1 + pbh[i] + pres[i], m2 + pbh[j] + pres[j]
            w1, w2 = m1x / (m1x + m2x), m2x / (m1x + m2x)
            vel[i], vpend[i] = _credit(vel[i], w1 * vpend[i] + w2 * vpend[j], w2 * (vel[j] - vel[i]))
            # L about the new centre: both spins plus the orbital angular momentum of the pair (r_i - X = -m2/M d, r_j - X = m1/M d)
            ang[i] = ang[i] + ang[j] + m1x * np.cross(-(m2 / mnew) * d_ij, v_i0 - vel[i]) + m2x * np.cross((m1 / mnew) * d_ij, v_j0 - vel[i])
            for big, pend in ((mbh, pbh), (mres, pres)):                                # compensated sum: the rounding is kept
                s, e = _two_sum(big[i], big[j])
                big[i], pend[i] = _two_sum(s, pend[i] + pend[j] + e)

            pos = np.delete(pos, j, axis=0)
            vel = np.delete(vel, j, axis=0)
            vpend = np.delete(vpend, j, axis=0)
            ang = np.delete(ang, j, axis=0)
            mbh = np.delete(mbh, j)
            mres = np.delete(mres, j)
            pbh = np.delete(pbh, j)
            pres = np.delete(pres, j)

            dE_diss_total += E_before - sink_energy()

            n_merged += 1
            if (max_merges_per_call is not None) and (n_merged >= max_merges_per_call):
                break

        # write back to GPU
        self.positions = cp.asarray(pos, dtype=cp.float64)
        self.velocities = cp.asarray(vel, dtype=cp.float64)
        self.mass_bh = cp.asarray(mbh, dtype=cp.float64)
        self.mass_res = cp.asarray(mres, dtype=cp.float64)
        self.mass_bh_pending = cp.asarray(pbh, dtype=cp.float64)
        self.mass_res_pending = cp.asarray(pres, dtype=cp.float64)
        self.velocity_pending = cp.asarray(vpend, dtype=cp.float64)
        self.angular_momentum = cp.asarray(ang, dtype=cp.float64)
        self.masses = self.mass_bh + self.mass_res
        self.N = int(self.masses.size)

        self.E_diss_merge_total += float(dE_diss_total)

        return n_merged, float(dE_diss_total)


class SinkFormationTracker:
    """Tracks density threshold violations for sink formation."""

    def __init__(self, grid_shape, consecutive_steps_required=5):
        shape = tuple(grid_shape)
        if len(shape) == 0 or any(isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 1 for n in shape):
            raise ValueError(f"grid_shape must be a tuple of positive integers, got {grid_shape!r}")
        steps = consecutive_steps_required
        if isinstance(steps, (bool, np.bool_)) or not isinstance(steps, (int, np.integer)) or steps < 1:
            raise ValueError(f"consecutive_steps_required must be an integer >= 1, got {steps!r}")
        self.grid_shape = shape
        self.consecutive_steps_required = int(steps)
        self.threshold_counter = cp.zeros(shape, dtype=cp.int32)

    def update_and_check(self, density, threshold):
        """Update counters and return cells ready for sink formation."""
        if threshold is None:
            return None
        if tuple(density.shape) != self.grid_shape:
            raise ValueError(f"density has shape {tuple(density.shape)}, the tracker was built for {self.grid_shape}")

        exceeds = density > threshold
        self.threshold_counter = cp.where(exceeds, self.threshold_counter + 1, 0)
        ready_for_sink = self.threshold_counter >= self.consecutive_steps_required

        if not cp.any(ready_for_sink):
            return None

        return cp.argwhere(ready_for_sink)

    def reset_cell(self, ix, iy, iz):
        """Start counting again in a cell where a sink was just created (a skipped cell keeps its count and may form later)."""
        self.threshold_counter[ix, iy, iz] = 0


def _footprint_offsets(dx, radius):
    """Integer cell offsets (K, 3) of the cells whose centres lie within `radius` PHYSICALLY: sum((o_d dx_d)^2) < radius^2, the
    same strict criterion as for particles (distance < radius), also for anisotropic spacings. Returns (offsets, cells per
    axis that the footprint reaches)."""
    dx = np.asarray(dx, dtype=np.float64)
    reach = [int(np.ceil(radius / d)) for d in dx]
    axes = [np.arange(-r, r + 1) for r in reach]
    offsets = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(axes))
    return offsets[np.sum((offsets * dx) ** 2, axis=1) < radius ** 2], reach


def _is_collapsing(simulation, cell_pos, radius, particle_systems, gas_systems, cells, gas_offsets, box, cell_volume,
                   thermal_factor=None):
    """Federrath et al. (2010) checks on the BARYONS around a seed: converging flow and gravitationally bound (see
    check_and_create_sinks). False when the region holds no baryonic mass (e.g. an ULDM-only density peak).
    thermal_factor: None = thermal energy P / (gamma - 1) per volume (ideal gas, the default); a number f = f * P is an explicit
    HEURISTIC proxy for pressure support in gas that emulates an isothermal flow with gamma -> 1 (where P / (gamma - 1) is not a
    thermal energy); 3/2 is the value used in the Boss & Bodenheimer regression test. It is not Federrath et al.'s expression."""
    masses, positions, velocities, e_thermal = [], [], [], 0.0
    for baryons in particle_systems:
        if baryons.N == 0:
            continue
        off = baryons.positions - cell_pos[None, :]
        for d in range(3):
            off[:, d] -= box[d] * cp.round(off[:, d] / box[d])
        inside = cp.sqrt(cp.sum(off ** 2, axis=1)) < radius
        masses.append(cp.full(int(cp.sum(inside)), baryons.m_particle, dtype=cp.float64))
        positions.append(off[inside])
        velocities.append(baryons.velocities[inside])
    for gas in gas_systems:
        rho = gas.rho[cells]
        vel = cp.stack([gas.vx[cells], gas.vy[cells], gas.vz[cells]], axis=1)
        pressure = (gas.gamma - 1.0) * (gas.E[cells] - 0.5 * rho * cp.sum(vel ** 2, axis=1))
        factor = 1.0 / (float(gas.gamma) - 1.0) if thermal_factor is None else float(thermal_factor)
        e_thermal += float(cp.sum(cp.maximum(pressure, 0.0))) * cell_volume * factor
        masses.append(rho * cell_volume)
        positions.append(cp.asarray(gas_offsets))
        velocities.append(vel)
    if not masses:
        return False
    m, x, v = cp.concatenate(masses), cp.concatenate(positions), cp.concatenate(velocities)
    mass = float(m.sum())
    if not mass > 0.0:
        return False
    v_cm = cp.sum(m[:, None] * v, axis=0) / mass
    x_cm = cp.sum(m[:, None] * x, axis=0) / mass
    converging = float(cp.sum(m * cp.sum((v - v_cm) * (x - x_cm), axis=1))) < 0.0
    e_kinetic = 0.5 * float(cp.sum(m * cp.sum((v - v_cm) ** 2, axis=1)))
    e_gravity = -0.6 * float(simulation.G) * mass ** 2 / radius          # self-binding of the baryons only (no ULDM)
    return converging and (e_thermal + e_kinetic + e_gravity < 0.0)


def check_and_create_sinks(simulation, sink_tracker, density_threshold, aggregation_radius=None, source='both',
                           extra_density=None, federrath=False, federrath_thermal_factor=None):
    """
    Create sinks where the total density (particles + gas + extra_density, e.g. ULDM) stays above density_threshold.
    A simple density-threshold seeding; it is not a complete Federrath et al. sink algorithm nor a validated model of SMBH
    formation. Component types are decided by class (Fluid = gas, other NBody = particles; sinks are never a source).

    - density_threshold is a positive number or a grid (dynamic threshold); source is 'both', 'baryons' (particles only) or 'gas';
    - candidates: cells ready in the tracker that are the density maximum within the aggregation footprint (found on the GPU),
      taken densest first, none within the aggregation radius of an existing sink or of a sink created in this call (only
      SUCCESSFULLY formed sinks block later candidates). A candidate that FAILS THE COLLAPSE CHECKS (federrath=True) stops
      suppressing its neighbours: the peaks are re-evaluated among the remaining ready cells until no new peak appears (every round
      evaluates at least one new cell, so it terminates), so a valid lower peak next to a higher one that fails (e.g. a gas peak next
      to a diverging / ULDM-dominated peak) is still considered. Cells that were skipped for another reason (blocked by a sink, seed
      density below the threshold after an earlier formation) and cells under a formed sink keep suppressing their neighbours, like
      any local maximum: releasing them lets cells next to an existing sink form spurious sinks (the Boss & Bodenheimer regression
      test shows 6 instead of 2 sinks);
    - the footprint is physical: cells with sum((offset_d dx_d)^2) < aggregation_radius^2, used for the local-maximum filter,
      the gas aggregation and the collapse checks (particles: distance < aggregation_radius); a footprint that would wrap
      onto itself on the periodic grid raises ValueError;
    - a sink consumes ALL particles within the aggregation radius of its cell and the gas excess above the threshold in the
      cells of the footprint (at most the gas above its density floor; the cell energy scales with its mass; velocity stays).
      The excess is measured on the consumable density only (gas + particles, without extra_density): a cell whose gas is below
      the threshold keeps it even where the ULDM lifts the total density above the threshold (the seed and the candidate
      selection still use the total density);
      The density is recomputed after every formation, so overlapping regions never take the same material twice and a
      candidate whose cell fell below the threshold is skipped;
    - with federrath=True a seed must also pass two of the Federrath et al. (2010) checks on the baryons of the region
      (relative to their centre of mass): converging flow, sum m (v - V).(x - X) < 0, and bound, E_th + E_kin + E_grav < 0
      with E_th = sum P / (gamma - 1) dV (gas only; federrath_thermal_factor f replaces 1 / (gamma - 1): an explicit heuristic
      pressure-support proxy f P for gas that emulates an isothermal flow with gamma -> 1, not the Federrath expression), E_kin the kinetic energy relative to the centre of mass,
      E_grav = -3/5 G M_b^2 / r with M_b the BARYONIC mass only. The ULDM does not enter (its self-binding must not
      be attributed to the baryons; a baryon-ULDM binding term is not estimated, so the criterion is conservative about the
      ULDM). The potential-minimum check is replaced by the density-maximum condition above. An ULDM-only peak never forms a sink;
    - it appears at the centre of mass of what it consumed, with its total mass and momentum; the energy lost (kinetic energy
      relative to the new sink plus the thermal energy of the removed gas) is returned as E_diss_formation.
      Returns None if nothing formed.
    """
    from cupyx.scipy.ndimage import maximum_filter

    if source not in ('both', 'baryons', 'gas'):
        raise ValueError(f"source must be 'both', 'baryons' or 'gas', got {source!r}")
    if federrath_thermal_factor is not None:
        federrath_thermal_factor = _scalar('federrath_thermal_factor', federrath_thermal_factor)
    if getattr(simulation, "dim", None) != 3:
        raise ValueError("sink formation needs a 3D simulation")
    N = simulation.N
    shape = (N,) * 3
    dx_vec = np.array(simulation.dx, dtype=np.float64)
    min_dx = float(dx_vec.min())
    aggregation_radius = 2.0 * min_dx if aggregation_radius is None else _scalar("aggregation_radius", aggregation_radius)
    if density_threshold is not None:
        if isinstance(density_threshold, cp.ndarray) and density_threshold.ndim > 0:
            if density_threshold.shape != shape or not bool(cp.all(density_threshold > 0.0)):      # inf (= never) is allowed
                raise ValueError(f"a density threshold grid must have shape {shape} and be > 0 (no NaN)")
        else:
            density_threshold = _scalar("density_threshold", density_threshold)
    offsets, reach = _footprint_offsets(dx_vec, aggregation_radius)
    if any(2 * r + 1 > N for r in reach):
        raise ValueError(f"aggregation_radius = {aggregation_radius:g} reaches {reach} cells: the footprint would wrap onto itself "
                         f"on the {N}-cell periodic grid, use a smaller radius")

    particle_systems, gas_systems = [], []
    for baryons in simulation.baryonic_matter:
        if isinstance(baryons, SinkNBody):
            continue
        if isinstance(baryons, Fluid):
            is_gas = True
        elif isinstance(baryons, NBody):
            is_gas = False
        else:
            continue                                   # an unknown component type is not a source
        if (is_gas and source == 'baryons') or (not is_gas and source == 'gas'):
            continue
        if is_gas:
            gas_systems.append(baryons)
        elif baryons.N > 0:
            particle_systems.append(baryons)

    def total_density():
        density = cp.zeros(shape, dtype=cp.float64)
        for system in particle_systems + gas_systems:
            density += system.deposit_to_grid()
        if extra_density is not None:
            density += extra_density
        return density

    density = total_density()
    ready = sink_tracker.update_and_check(density, density_threshold)
    if ready is None:
        return None

    footprint = cp.zeros(tuple(2 * r + 1 for r in reach), dtype=bool)
    footprint[tuple((offsets + np.array(reach)).T)] = True
    ready_mask = cp.zeros(shape, dtype=bool)
    ready_mask[tuple(ready.T)] = True
    handled = cp.zeros(shape, dtype=bool)               # cells that cannot be a seed any more: evaluated, or under a formed sink
    rejected = cp.zeros(shape, dtype=bool)              # evaluated and NOT formed: these stop suppressing their neighbours
    density_start = density.copy()                      # the filter uses the densities of the start of the call (as a single pass did)

    box = np.array([b[1] - b[0] for b in simulation.boundaries], dtype=np.float64)
    low = np.array([b[0] for b in simulation.boundaries], dtype=np.float64)
    placed = [cp.asnumpy(e.positions[n]) for e in simulation.baryonic_matter if isinstance(e, SinkNBody) for n in range(e.N)]
    cell_volume = float(simulation.dV)
    gas_offsets = offsets * dx_vec
    new_masses, new_positions, new_velocities, new_angular_momenta = [], [], [], []
    total_dissipated_energy = 0.0

    while True:
        # local density maxima among the cells not handled yet (a handled cell does not suppress its neighbours), densest first
        candidates = ready_mask & ~handled
        if not bool(cp.any(candidates)):
            break
        masked = cp.where(rejected, -cp.inf, density_start)
        peaks = candidates & (density >= maximum_filter(masked, footprint=footprint, mode='wrap'))
        ready = cp.argwhere(peaks)
        if ready.shape[0] == 0:
            break                                        # the remaining ready cells all lie below a not-ready denser cell
        ready = ready[cp.argsort(-density[tuple(ready.T)])]
        ready_cpu = cp.asnumpy(ready)
        node_pos = np.stack([cp.asnumpy(cp.asarray(g)[tuple(ready.T)]) for g in simulation.grids], axis=1)
        handled[tuple(ready.T)] = True                   # every peak of this round is evaluated exactly once

        for n in range(len(ready_cpu)):
            if placed:
                d = np.asarray(placed) - node_pos[n]
                d -= box * np.round(d / box)
                if np.sqrt((d ** 2).sum(axis=1)).min() < aggregation_radius:
                    continue
            ix, iy, iz = (int(c) for c in ready_cpu[n])
            if new_masses:                                  # density changed by earlier formations: the seed must still qualify
                threshold_seed = float(density_threshold[ix, iy, iz]) if isinstance(density_threshold, cp.ndarray) \
                    and density_threshold.ndim > 0 else density_threshold
                if not float(density[ix, iy, iz]) > threshold_seed:
                    continue
            cell_pos = cp.asarray(node_pos[n])
            cells = ((ix + offsets[:, 0]) % N, (iy + offsets[:, 1]) % N, (iz + offsets[:, 2]) % N)
            if federrath and not _is_collapsing(simulation, cell_pos, aggregation_radius, particle_systems, gas_systems, cells,
                                                gas_offsets, box, cell_volume, federrath_thermal_factor):
                rejected[ix, iy, iz] = True                     # failed the collapse checks: it stops suppressing its neighbours
                continue
            total_mass = 0.0
            total_momentum = cp.zeros(3, dtype=cp.float64)
            mass_offset = cp.zeros(3, dtype=cp.float64)         # sum of m * (minimum-image offset from the cell)
            L_cell = cp.zeros(3, dtype=cp.float64)              # sum of m * offset x v (about the cell; moved to the centre of mass below)
            KE_before = 0.0
            thermal_removed = 0.0                               # internal energy leaving with the gas (not kinetic)

            removed_particles = False
            for baryons in particle_systems:
                if baryons.N == 0:
                    continue
                off = baryons.positions - cell_pos[None, :]
                for d in range(3):
                    off[:, d] -= box[d] * cp.round(off[:, d] / box[d])
                nearby = cp.sqrt(cp.sum(off ** 2, axis=1)) < aggregation_radius
                n_nearby = int(cp.sum(nearby))
                if n_nearby == 0:
                    continue
                m = baryons.m_particle
                v = baryons.velocities[nearby]
                KE_before += float(0.5 * m * cp.sum(v ** 2))
                total_mass += m * n_nearby
                total_momentum += cp.sum(v * m, axis=0)
                mass_offset += m * cp.sum(off[nearby], axis=0)
                L_cell += m * cp.sum(cp.cross(off[nearby], v), axis=0)
                keep = ~nearby
                baryons.positions = baryons.positions[keep]
                baryons.velocities = baryons.velocities[keep]
                baryons.N = int(cp.sum(keep))
                baryons.invalidate_density_cache()
                removed_particles = True
            if removed_particles:
                density = total_density()                       # the gas excess must not count the particles just removed

            for gas in gas_systems:
                rho_gas = gas.rho[cells]
                threshold_here = density_threshold[cells] if isinstance(density_threshold, cp.ndarray) and density_threshold.ndim > 0 \
                    else density_threshold
                removable = cp.maximum(rho_gas - float(getattr(gas, "rho_floor", 0.0)), 0.0)
                excess = cp.minimum(cp.maximum(density[cells] - threshold_here, 0.0), removable)   # density includes extra_density (include_uldm=True)
                dm = excess * cell_volume
                if not float(dm.sum()) > 0.0:
                    continue
                vel = cp.stack([gas.vx[cells], gas.vy[cells], gas.vz[cells]], axis=1)
                total_mass += float(dm.sum())
                total_momentum += cp.sum(dm[:, None] * vel, axis=0)
                mass_offset += cp.sum(dm[:, None] * cp.asarray(gas_offsets), axis=0)
                L_cell += cp.sum(dm[:, None] * cp.cross(cp.asarray(gas_offsets), vel), axis=0)
                KE_before += float(0.5 * cp.sum(dm * cp.sum(vel ** 2, axis=1)))
                rho_safe = cp.where(rho_gas > 0.0, rho_gas, 1.0)
                thermal_removed += float(cp.sum(excess * (gas.E[cells] / rho_safe - 0.5 * cp.sum(vel ** 2, axis=1)))) * cell_volume
                gas.E[cells] = gas.E[cells] * (rho_gas - excess) / rho_safe        # energy leaves with the mass
                gas.rho[cells] = rho_gas - excess
                density[cells] -= excess

            if total_mass > 0:
                v_sink = total_momentum / total_mass
                total_dissipated_energy += KE_before - float(0.5 * total_mass * cp.sum(v_sink ** 2)) + thermal_removed
                sink_pos = cell_pos + mass_offset / total_mass
                for d in range(3):
                    sink_pos[d] = (sink_pos[d] - low[d]) % box[d] + low[d]
                new_masses.append(total_mass)
                new_positions.append(sink_pos)
                new_velocities.append(v_sink)
                new_angular_momenta.append(L_cell - cp.cross(mass_offset, v_sink))      # sum m (r - X) x (v - V) about the centre of mass
                placed.append(cp.asnumpy(sink_pos))             # only a sink that really formed blocks later candidates
                sink_tracker.reset_cell(ix, iy, iz)
                handled[cells] = True                           # the footprint of a formed sink: no second seed in it
                density = total_density()

    if len(new_masses) == 0:
        return None

    return {
        'masses': cp.array(new_masses, dtype=cp.float64),
        'positions': cp.stack(new_positions, axis=0),
        'velocities': cp.stack(new_velocities, axis=0),
        'angular_momenta': cp.stack(new_angular_momenta, axis=0),
        'E_diss_formation': float(total_dissipated_energy)
    }
