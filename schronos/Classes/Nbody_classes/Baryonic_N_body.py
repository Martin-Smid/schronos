import os

import cupy as cp
import numpy as np
from schronos.Classes.Nbody_classes.NBody import NBody


def _vec3(name, value, dim=3):
    """Finite dim-component vector (default three) as a float64 NumPy array, otherwise ValueError."""
    if isinstance(value, cp.ndarray):
        value = cp.asnumpy(value)
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be {dim} finite numbers, got {value!r}") from None
    if arr.shape != (dim,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be {dim} finite numbers, got {value!r}")
    return arr


def _number(name, value, positive=False, non_negative=False):
    """Finite scalar as a Python float (optionally > 0 or >= 0), otherwise ValueError."""
    if isinstance(value, cp.ndarray):
        value = cp.asnumpy(value)
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite number, got {value!r}") from None
    if arr.ndim != 0 or not np.isfinite(arr):
        raise ValueError(f"{name} must be a finite scalar, got {value!r}")
    x = float(arr)
    if positive and not x > 0.0:
        raise ValueError(f"{name} must be positive, got {x}")
    if non_negative and x < 0.0:
        raise ValueError(f"{name} must be non-negative, got {x}")
    return x


def _unit_axis(axis):
    """Normalised rotation axis (default z); a zero, non-finite or non-3-component axis raises ValueError."""
    if axis is None:
        axis = (0.0, 0.0, 1.0)
    axis = _vec3("rotation_axis", axis)
    norm = float(np.linalg.norm(axis))
    if not norm > 0.0:
        raise ValueError("rotation_axis must be non-zero")
    return axis / norm


class Baryons(NBody):
    """
    Baryonic N-body system: inherits generic NBody mechanics and adds
    profile-specific initialization (Hernquist, clumps, rings, disks, ...).

    All particles have the same mass. The initial velocity distributions are prescriptions, not equilibrium
    distribution functions.
    """

    def __init__(self, simulation, N_particles, total_mass,
                 init_profile="hernquist",
                 scale_radius=0.5,
                 center=None,
                 velocity=None,
                 momenta=None,
                 radius=None,
                 truncation_radius=None,
                 vel_sigma=0.0,
                 pos_sigma=None,
                 **kwargs):
        """
        Initialize N-body baryon particles. The core functionality uses CuPy
        for GPU acceleration.

        Parameters
        ----------
        simulation : Simulation object
            The main simulation object containing grid info and boundaries
        N_particles : int
            Number of particles to simulate
        total_mass : float
            Total mass of all particles
        init_profile : str
            Profile type: "hernquist", "uniform", "cold_clump", "ring", "spherical_clump", "disk", "from_file"
        scale_radius : float
            Scale radius for Hernquist profile (default: 0.5)
        center : tuple of 3 floats, optional
            Center position for clump/ring profiles. If None, uses box center.
        velocity : tuple of 3 floats, optional
            Bulk velocity vector of the particles (default: zero). For the "ring" profile it is instead a SCALAR
            tangential speed (default 0.0).
        momenta : tuple of 3 floats, optional
            Momentum vector (alternative to velocity). Divided by the particle mass exactly once, here. Not supported
            by the "ring" profile, and cannot be combined with as_momenta=True of the "cold_clump" profile.
        radius : float, optional
            Radius for clump/ring profiles. For Hernquist, acts as truncation_radius if specified.
        truncation_radius : float, optional
            Maximum radius for truncated Hernquist. Overrides radius if both specified.
        vel_sigma : float
            Velocity dispersion (1-sigma) for random velocities (default: 0.0)
        pos_sigma : float, optional
            Position dispersion for clump profiles. If None, auto-computed.
        **kwargs : dict
            Additional profile-specific parameters; any other keyword raises ValueError. cold_clump: "frac_main",
            "as_momenta"; ring: "plane"; from_file: "file_path", "apply_center_offset", "dist_factor", "vel_factor";
            the other profiles take none.
        """
        # Initialize generic N-body state (validates N_particles, total_mass and the simulation)
        super().__init__(simulation, N_particles, total_mass)

        self.scale_radius = scale_radius
        self.truncation_radius = truncation_radius if truncation_radius is not None else radius

        # Set default center to box center if not specified
        if center is None:
            center = tuple(
                0.5 * (self.simulation.boundaries[i][0] + self.simulation.boundaries[i][1])
                for i in range(self.dim)
            )
        center = _vec3("center", center, self.dim)

        # Handle velocity vs momenta
        if momenta is not None and velocity is not None:
            raise ValueError("Cannot specify both 'velocity' and 'momenta'. Choose one.")

        if init_profile == "ring":
            # the ring takes a scalar tangential speed (None = 0.0): a momentum vector cannot be interpreted
            if momenta is not None:
                raise ValueError("init_profile='ring' does not support 'momenta'; pass a scalar tangential 'velocity'.")
        else:
            if momenta is not None:
                velocity = _vec3("momenta", momenta, self.dim) / self.m_particle      # the only momentum -> velocity conversion
            # Default velocity is zero
            velocity = (0.0,) * self.dim if velocity is None else _vec3("velocity", velocity, self.dim)

        allowed = {"cold_clump": {"frac_main", "as_momenta"}, "ring": {"plane"},
                   "from_file": {"file_path", "apply_center_offset", "dist_factor", "vel_factor"}}
        if init_profile in ("hernquist", "uniform", "cold_clump", "ring", "spherical_clump", "disk", "from_file"):
            unknown = set(kwargs) - allowed.get(init_profile, set())
            if unknown:
                raise ValueError(f"Unknown keyword argument(s) {sorted(unknown)} for init_profile='{init_profile}' "
                                 f"(accepted: {sorted(allowed.get(init_profile, set())) or 'none'})")

        as_momenta = bool(kwargs.get('as_momenta', False))
        if init_profile == "cold_clump" and as_momenta and momenta is not None:
            raise ValueError("Ambiguous input: 'momenta' is already converted to a velocity, so it cannot be combined "
                             "with as_momenta=True (which divides 'velocity' by the particle mass).")

        # Default radius for profiles that need it
        if radius is None:
            radius = self._get_default_radius(init_profile)

        # Route to appropriate initialization method
        if init_profile == "hernquist":
            self.initialize_hernquist(
                center=center,
                velocity=velocity,
                vel_sigma=vel_sigma
            )

        elif init_profile == "uniform":
            self.initialize_uniform(velocity=velocity, vel_sigma=vel_sigma)

        elif init_profile == "cold_clump":
            frac_main = kwargs.get('frac_main', 0.9)
            self.initialize_cold_clump(
                center=center,
                velocity=velocity,
                frac_main=frac_main,
                pos_sigma=pos_sigma,
                vel_sigma=vel_sigma,
                as_momenta=as_momenta
            )

        elif init_profile == "ring":
            plane = kwargs.get('plane', 'xy')
            self.initialize_circular_ring(
                center=center,
                radius=radius,
                plane=plane,
                velocity=velocity,
                vel_sigma=vel_sigma
            )

        elif init_profile == "spherical_clump":
            self.initialize_spherical_clump(
                center=center,
                radius=radius,
                velocity=velocity,
                vel_sigma=vel_sigma
            )

        elif init_profile == "disk":
            self.initialize_exponential_disk(
                center=center,
                radius=radius,
                velocity=velocity,
                vel_sigma=vel_sigma
            )
        elif init_profile == "from_file":
            file_path = kwargs.get('file_path')

            # Check if user wants to offset (Default to True usually for external files)
            apply_center_offset = kwargs.get('apply_center_offset', True)

            # Get scaling factors
            dist_factor = kwargs.get('dist_factor', 1.0)
            vel_factor = kwargs.get('vel_factor', 1.0)

            if file_path is None:
                raise ValueError("init_profile='from_file' requires a 'file_path' argument.")

            self.initialize_from_file(
                file_path,
                center,
                apply_center_offset,
                dist_factor=dist_factor,
                vel_factor=vel_factor
            )

        else:
            raise ValueError(f"Unknown init_profile: {init_profile}")

    def _get_default_radius(self, init_profile):
        """Get default radius for each profile type."""
        defaults = {
            "ring": 0.05,
            "spherical_clump": 0.1,
            "disk": 0.1
        }
        return defaults.get(init_profile, 1.0)

    def _rotation_velocity(self, rel_pos, specific_j, axis, eps=1e-10):
        """
        Rigid-sense rotation about `axis` for positions rel_pos (N, 3) relative to the centre:
            r_perp = r - (r.n) n,    v = j (n x r_perp) / (R + eps)^2,    R = norm of r_perp,
        i.e. the speed approaches j / R for R >> eps (circulation, not solid-body), and the prescribed specific angular
        momentum j is recovered only approximately, as j R^2 / (R + eps)^2 about n.
        eps = 1e-10 (length units) only regularises particles on the axis, which get v = 0 (their r_perp is 0);
        it is not a physical softening (a particle at R ~ eps would get a huge speed).
        """
        n = cp.asarray(_unit_axis(axis))
        r_perp = rel_pos - (rel_pos @ n)[:, None] * n[None, :]
        R = cp.sqrt(cp.sum(r_perp ** 2, axis=1))
        return specific_j * cp.cross(cp.broadcast_to(n, r_perp.shape), r_perp) / ((R + eps) ** 2)[:, None]

    def initialize_hernquist(self, center, velocity, vel_sigma=0.0, angular_momentum=None,
                             rotation_axis=None):
        """
        Sample particle positions from Hernquist profile (GPU: CuPy).
        Optionally truncates at self.truncation_radius. Only the positions follow the Hernquist profile; the
        velocities are a bulk velocity plus optional isotropic Gaussian noise and optional rotation, not a Hernquist
        distribution function (the particles are not in equilibrium). An untruncated profile is cut by the periodic box
        only through the wrapping done by the density/force routines.

        Parameters:
        -----------
        center : tuple
            (x, y, z) coordinates for the center of the clump.
        velocity : tuple
            (vx, vy, vz) bulk velocity of the clump.
        vel_sigma : float
            Velocity dispersion to add random velocities.
        angular_momentum : float, optional
            SPECIFIC angular momentum j (length^2 / time, angular momentum per unit mass) about rotation_axis. If
            provided, adds the velocity ``v = j (n x r_perp) / R**2`` with R the distance from the axis (speed j / R, see
            _rotation_velocity).
        rotation_axis : tuple, optional
            Axis of rotation n (any non-zero length, normalised here; default: z-axis).
        """
        center = _vec3("center", center, self.dim)
        velocity = _vec3("velocity", velocity, self.dim)
        vel_sigma = _number("vel_sigma", vel_sigma, non_negative=True)
        a = _number("scale_radius", self.scale_radius, positive=True)
        r_max = None if self.truncation_radius is None else _number("truncation_radius", self.truncation_radius,
                                                                    positive=True)
        if angular_momentum is not None:
            if self.dim != 3:
                raise ValueError("angular_momentum (rotation about an axis) needs a 3D simulation")
            angular_momentum = _number("angular_momentum", angular_momentum)
            _unit_axis(rotation_axis)                                        # validate before anything is changed

        self.invalidate_density_cache()

        if r_max is None:
            # Standard Hernquist sampling (GPU)
            u = cp.random.uniform(0, 1, self.N)
            r = a * cp.sqrt(u) / (1 - cp.sqrt(u))
        else:
            # Maximum of cumulative mass at truncation
            M_trunc = r_max ** 2 / (r_max + a) ** 2

            # Sample from truncated distribution (GPU)
            u = cp.random.uniform(0, M_trunc, self.N)
            r = a * cp.sqrt(u) / (1 - cp.sqrt(u))

            # Double check truncation (GPU)
            r = cp.minimum(r, r_max)

        if self.dim == 3:
            # Random directions (spherical coordinates) (GPU)
            theta = cp.arccos(2 * cp.random.uniform(0, 1, self.N) - 1)
            phi = 2 * cp.pi * cp.random.uniform(0, 1, self.N)

            # Convert to Cartesian (centered at origin initially) (GPU)
            self.positions[:, 0] = r * cp.sin(theta) * cp.cos(phi)
            self.positions[:, 1] = r * cp.sin(theta) * cp.sin(phi)
            self.positions[:, 2] = r * cp.cos(theta)
        else:
            # dim < 3: isotropic directions (normalised Gaussian vectors; +-1 in 1D) with the radii of the 3D profile
            dirs = cp.random.normal(size=(self.N, self.dim))
            self.positions[:] = r[:, None] * dirs / cp.linalg.norm(dirs, axis=1, keepdims=True)

        # Apply center offset (GPU)
        self.positions += cp.asarray(center)

        # Set bulk velocity (GPU)
        self.velocities[:] = cp.asarray(velocity)

        # Add rotation if requested (GPU)
        if angular_momentum is not None:
            rel_pos = self.positions - cp.asarray(center)
            self.velocities += self._rotation_velocity(rel_pos, angular_momentum, rotation_axis)

        # Add velocity dispersion if requested (GPU)
        if vel_sigma > 0:
            self.velocities += cp.random.normal(0, vel_sigma, (self.N, self.dim))

    def initialize_uniform(self, velocity=None, vel_sigma=0.0):
        """
        Uniform random distribution in simulation box (GPU: CuPy).

        velocity : tuple, optional
            Bulk velocity (default: zero).
        vel_sigma : float
            Isotropic Gaussian velocity dispersion (default: 0.0; there is no implicit dispersion).
        """
        velocity = _vec3("velocity", (0.0,) * self.dim if velocity is None else velocity, self.dim)
        vel_sigma = _number("vel_sigma", vel_sigma, non_negative=True)

        self.invalidate_density_cache()

        for dim in range(self.dim):
            low, high = self.simulation.boundaries[dim]
            self.positions[:, dim] = cp.random.uniform(low, high, self.N)

        self.velocities[:] = cp.asarray(velocity, dtype=cp.float64)
        if vel_sigma > 0:
            self.velocities += cp.random.normal(0, vel_sigma, (self.N, self.dim))

    def initialize_cold_clump(self, center, velocity, frac_main=0.9, pos_sigma=None,
                              vel_sigma=0.0, as_momenta=False):
        """
        Place most particles in a tight Gaussian around `center` (GPU: CuPy).

        Parameters:
        -----------
        center : tuple
            (x, y, z) coordinates for the center of the clump.
        velocity : tuple
            (vx, vy, vz) bulk velocity (or momentum if as_momenta=True).
        frac_main : float
            Fraction of particles in the main clump (rest are background), in [0, 1]. The main clump keeps at least
            one particle, so frac_main = 0 gives one main-clump particle.
        pos_sigma : float, optional
            Position dispersion. If None, auto-computed from grid spacing.
        vel_sigma : float
            Velocity dispersion.
        as_momenta : bool
            If True, interpret velocity as momentum (divided by the particle mass here). Do not pass momenta that were
            already converted by the constructor (the constructor rejects that combination).
        """
        center = _vec3("center", center, self.dim)
        velocity = _vec3("velocity", velocity, self.dim)
        frac_main = _number("frac_main", frac_main, non_negative=True)
        if frac_main > 1.0:
            raise ValueError(f"frac_main must be in [0, 1], got {frac_main}")
        if pos_sigma is not None:
            pos_sigma = _number("pos_sigma", pos_sigma, non_negative=True)
        vel_sigma = _number("vel_sigma", vel_sigma, non_negative=True)

        sim = self.simulation
        N = self.N

        self.invalidate_density_cache()

        # Grid metrics
        x_axis = sim.grids[0][(slice(None),) + (0,) * (self.dim - 1)]
        dx = float(x_axis[1] - x_axis[0])
        if pos_sigma is None:
            pos_sigma = 0.2 * dx

        cen = cp.asarray(center, dtype=cp.float64)
        bulk = cp.asarray(velocity, dtype=cp.float64)
        if as_momenta:
            bulk = bulk / cp.float64(self.m_particle)

        N_main = int(max(1, round(frac_main * N)))
        N_bg = N - N_main

        # Main clump positions (GPU)
        self.positions[:N_main, :] = cen + pos_sigma * cp.random.standard_normal((N_main, self.dim), dtype=cp.float64)

        # Periodic wrap (GPU)
        for d in range(self.dim):
            low, high = sim.boundaries[d]
            L = (high - low)
            self.positions[:N_main, d] = ((self.positions[:N_main, d] - low) % L) + low

        # Background (GPU)
        if N_bg > 0:
            for d in range(self.dim):
                low, high = sim.boundaries[d]
                self.positions[N_main:, d] = cp.random.uniform(low, high, size=(N_bg,), dtype=cp.float64)

        # Velocities (GPU)
        if vel_sigma > 0.0:
            self.velocities[:] = bulk + vel_sigma * cp.random.standard_normal((N, self.dim), dtype=cp.float64)
        else:
            self.velocities[:] = bulk

    def initialize_circular_ring(self, center, radius, plane="xy", velocity=0.0, vel_sigma=0.0):
        """
        Deterministic ring of N particles at fixed radius (GPU: CuPy).

        Parameters:
        -----------
        center : tuple
            (x, y, z) coordinates for the center of the ring.
        radius : float
            Radius of the ring.
        plane : str
            Plane of the ring: 'xy', 'xz', or 'yz'.
        velocity : float
            SCALAR tangential speed of every particle (counter-clockwise in the axis order of the plane); default 0.0
            (None is the same). A vector is rejected. There is no automatic circular speed: a ring with zero tangential
            velocity is just a stationary initial configuration, not an equilibrium circular orbit.
        vel_sigma : float
            Isotropic Gaussian velocity dispersion added to the tangential velocity.
        """
        N = self.N

        center = _vec3("center", center, self.dim)
        radius = _number("radius", radius, positive=True)
        if plane not in ("xy", "xz", "yz"):
            raise ValueError("plane must be 'xy', 'xz', or 'yz'")
        if self.dim < 3 and (self.dim == 1 or plane != "xy"):
            raise ValueError(f"a ring needs dim = 2 (plane 'xy') or dim = 3, got dim = {self.dim} and plane '{plane}'")
        if velocity is None:
            velocity = 0.0
        if np.ndim(velocity) != 0:
            raise ValueError("ring 'velocity' must be a scalar tangential speed, got a vector/array "
                             "(a bulk velocity or momentum vector is not supported for rings)")
        speed = _number("velocity", velocity)
        vel_sigma = _number("vel_sigma", vel_sigma, non_negative=True)

        self.invalidate_density_cache()

        cen = cp.asarray(center, dtype=cp.float64)
        theta = cp.linspace(0, 2 * cp.pi, N, endpoint=False, dtype=cp.float64)

        if plane == "xy":
            ex = cp.stack((cp.cos(theta), cp.sin(theta), cp.zeros_like(theta)), axis=1)
            tang = cp.stack((-cp.sin(theta), cp.cos(theta), cp.zeros_like(theta)), axis=1)
        elif plane == "xz":
            ex = cp.stack((cp.cos(theta), cp.zeros_like(theta), cp.sin(theta)), axis=1)
            tang = cp.stack((-cp.sin(theta), cp.zeros_like(theta), cp.cos(theta)), axis=1)
        else:  # "yz"
            ex = cp.stack((cp.zeros_like(theta), cp.cos(theta), cp.sin(theta)), axis=1)
            tang = cp.stack((cp.zeros_like(theta), -cp.sin(theta), cp.cos(theta)), axis=1)

        if self.dim == 2:
            ex, tang = ex[:, :2], tang[:, :2]
        self.positions = cen[None, :] + radius * ex  # (GPU)

        # Velocity assignment (GPU)
        self.velocities = speed * tang
        if vel_sigma > 0.0:
            self.velocities = self.velocities + vel_sigma * cp.random.standard_normal((N, self.dim), dtype=cp.float64)

    def initialize_spherical_clump(self, center, radius, velocity, vel_sigma=0.0):
        """
        3D spherically symmetric clump around center (GPU: CuPy).

        Parameters:
        -----------
        center : tuple
            (x, y, z) coordinates for the center of the clump.
        radius : float
            Radius of the spherical clump.
        velocity : tuple
            (vx, vy, vz) bulk velocity of the clump.
        vel_sigma : float
            Velocity dispersion (applied only in x,y directions).
        """
        center = _vec3("center", center, self.dim)
        radius = _number("radius", radius, positive=True)
        velocity = _vec3("velocity", velocity, self.dim)
        vel_sigma = _number("vel_sigma", vel_sigma, non_negative=True)

        sim = self.simulation
        N = self.N

        self.invalidate_density_cache()

        cen = cp.asarray(center, dtype=cp.float64)

        # Uniform in sphere (GPU)
        dirs = cp.random.normal(size=(N, self.dim)).astype(cp.float64)
        norms = cp.linalg.norm(dirs, axis=1, keepdims=True)
        dirs /= cp.maximum(norms, 1e-6)

        u = cp.random.uniform(0.0, 1.0, size=(N, 1)).astype(cp.float64)
        radii = radius * u ** (1.0 / self.dim)

        offsets = dirs * radii
        self.positions = cen[None, :] + offsets  # (GPU)

        # Periodic wrap (GPU)
        for d in range(self.dim):
            low, high = sim.boundaries[d]
            L = (high - low)
            self.positions[:, d] = ((self.positions[:, d] - low) % L) + low

        # Velocities (GPU)
        base_v = cp.asarray(velocity, dtype=cp.float64)
        v = cp.tile(base_v[None, :], (N, 1))

        if vel_sigma > 0.0:
            noise = vel_sigma * cp.random.standard_normal((N, self.dim), dtype=cp.float64)
            if self.dim == 3:
                noise[:, 2] = 0.0
            v += noise

        self.velocities = v

    def initialize_exponential_disk(self, center, velocity, radius=1.0, height=0.1,
                                    circular_velocity=200.0, vel_sigma=0.0):
        """
        Create an exponential disk with rotation (GPU: CuPy).

        The surface density is Sigma(R) ~ exp(-R / Rd), so the radial probability density is
        p(R) = R / Rd^2 exp(-R / Rd), i.e. R ~ Gamma(shape 2, scale Rd) (mean 2 Rd). The velocities are a flat
        rotation curve that does NOT depend on the gravitational potential: the disk is not in dynamical equilibrium.

        Units: circular_velocity and vel_sigma are in km/s and are multiplied by the fixed factor 1.0227
        (1 km/s = 1.0227 kpc/Gyr). This is right only for a kpc / Gyr unit system; the factor is applied
        regardless of the simulation's unit settings.

        Parameters:
        -----------
        center : tuple
            (x, y, z) coordinates for the center of the disk.
        velocity : tuple
            (vx, vy, vz) bulk velocity of the disk.
        radius : float
            Scale radius Rd of the exponential disk (must be positive).
        height : float
            Scale height of the disk.
        circular_velocity : float
            Circular velocity in km/s (will be converted to kpc/Gyr).
        vel_sigma : float
            Vertical velocity dispersion in km/s.
        """
        if self.dim < 2:
            raise ValueError("an exponential disk needs dim = 2 or 3")
        center = _vec3("center", center, self.dim)
        velocity = _vec3("velocity", velocity, self.dim)
        radius = _number("radius", radius, positive=True)
        height = _number("height", height, non_negative=True)
        circular_velocity = _number("circular_velocity", circular_velocity)
        vel_sigma = _number("vel_sigma", vel_sigma, non_negative=True)

        self.invalidate_density_cache()

        # Sample radial positions: Sigma ~ exp(-R/Rd)  <=>  R ~ Gamma(2, Rd) (GPU)
        R = cp.random.gamma(shape=2.0, scale=radius, size=self.N)

        if self.dim == 3:
            # Sample vertical positions (exponential) (GPU)
            z_sign = cp.random.choice([-1, 1], self.N)
            z = z_sign * height * cp.random.exponential(1.0, self.N)

        # Random angles (GPU)
        phi = 2 * cp.pi * cp.random.uniform(0, 1, self.N)

        # Cartesian positions (GPU)
        self.positions[:, 0] = R * cp.cos(phi) + center[0]
        self.positions[:, 1] = R * cp.sin(phi) + center[1]
        if self.dim == 3:
            self.positions[:, 2] = z + center[2]

        # Circular velocities (simplified flat rotation curve) (GPU)
        v_circ = cp.full(self.N, circular_velocity * 1.0227, dtype=cp.float64)  # Convert km/s → kpc/Gyr

        # Tangential velocities (GPU)
        self.velocities[:, 0] = -v_circ * cp.sin(phi)
        self.velocities[:, 1] = v_circ * cp.cos(phi)
        if self.dim == 3:
            self.velocities[:, 2] = 0.0

        # Add bulk COM velocity (GPU)
        self.velocities += cp.asarray(velocity)

        # Small **vertical** dispersion (GPU; only in 3D)
        sigma = vel_sigma * 1.0227  # km/s → kpc/Gyr
        if self.dim == 3:
            self.velocities[:, 2] += cp.random.normal(0, sigma, self.N)

    def initialize_from_file(self, file_path, center, apply_center_offset=False, dist_factor=1.0, vel_factor=1.0):
        """
        Load particle data from a binary file (float64: particle mass, then six blocks of n values
        x, y, z, vx, vy, vz; the first self.N particles are used).

        The positions are multiplied by dist_factor and the velocities by vel_factor (independently). No other unit
        conversion is done: the numbers in the file are used as they are, in the units of the simulation. The particle
        mass stored in the file replaces self.m_particle. The file is validated before the object is modified.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Binary file not found: {file_path}")

        dist_factor = _number("dist_factor", dist_factor, positive=True)
        vel_factor = _number("vel_factor", vel_factor)
        if apply_center_offset:
            center = _vec3("center", center, self.dim)

        if os.path.getsize(file_path) % np.dtype(np.float64).itemsize:
            raise ValueError(f"{file_path}: size is not a multiple of 8 bytes (truncated float64 at the end)")
        raw_data = np.fromfile(file_path, dtype=np.float64)
        n_blocks = 2 * self.dim                                    # positions and velocities, dim components each
        if raw_data.size < n_blocks + 1 or (raw_data.size - 1) % n_blocks != 0:
            raise ValueError(f"{file_path}: invalid layout, expected 1 + {n_blocks} n float64 values (mass, then {n_blocks} "
                             f"blocks x, y, z, vx, vy, vz restricted to dim = {self.dim}), got {raw_data.size} values")

        # 1. Particle mass
        mass = float(raw_data[0])
        if not np.isfinite(mass) or mass <= 0.0:
            raise ValueError(f"{file_path}: particle mass must be finite and positive, got {mass}")

        # 2. Six blocks of n values, the first self.N of each
        data = raw_data[1:]
        N_in_file = data.size // n_blocks
        if N_in_file < self.N:
            raise ValueError(f"Simulation requires {self.N} particles, but file only contains {N_in_file}.")

        def block(k):
            return data[k * N_in_file: k * N_in_file + self.N]

        positions = np.stack([block(k) for k in range(self.dim)], axis=1) * dist_factor
        velocities = np.stack([block(self.dim + k) for k in range(self.dim)], axis=1) * vel_factor
        if not (np.all(np.isfinite(positions)) and np.all(np.isfinite(velocities))):
            raise ValueError(f"{file_path}: the particle data contain non-finite values")

        # --- validated: from here on the object is modified ---
        self.invalidate_density_cache()
        print(f"Loading N-body data from: {file_path}")
        print(f"  -> Particle Mass: {mass} (file units, no conversion applied)")
        print(f"  -> Distance Factor: {dist_factor} (positions), Velocity Factor: {vel_factor} (velocities)")
        self.m_particle = mass

        self.positions[:, :] = cp.asarray(positions)
        self.velocities[:, :] = cp.asarray(velocities)

        # 3. Apply Center Offset
        # This fixes the "Corners" bug by moving (0,0,0) to (Box/2, Box/2, Box/2)
        if apply_center_offset:
            print(f"  -> Shifting particles by center: {center}")
            self.positions += cp.asarray(center)

        # 4. Periodic Wrap (Safety check)
        sim = self.simulation
        for dim in range(self.dim):
            low, high = sim.boundaries[dim]
            L = high - low
            # The wrap ensures particles are strictly inside [low, high]
            self.positions[:, dim] = ((self.positions[:, dim] - low) % L) + low
