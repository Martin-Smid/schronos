from schronos.Errors.Errors import *
import cupy as cp
from schronos.Functions.Schrodinger_eq_functions import *
from schronos.Classes.Propagator_Class import Propagator_Class
from schronos.Classes.Evolution_Class import Evolution_Class
from schronos.Functions.adaptive_steps import AdaptiveSteps
#from schronos.Classes.Baryonic_liquid_Class import BaryonicMatter_Class
from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons
from schronos.Classes.Nbody_classes.Fluid import Fluid
from schronos.Classes.Nbody_classes.Sink_N_Body import SinkNBody
import functools
import sys
import warnings
import inspect
from itertools import chain
import numpy as np
from astropy import units, constants
import math
import json
import os



#np.random.seed(1)

# accepted for m_s, sponge_V0 and a_s (converted to float in __init__)
_NUMBER = (int, float, np.integer, np.floating)


def parameter_check(*types):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            sig = inspect.signature(func)
            parameters = list(sig.parameters.keys())

            # Check if it's a method by looking for 'self'
            is_method = parameters[0] == "self"

            # Get parameter names to check (excluding 'self' if it's a method)
            params_to_check = parameters[1:] if is_method else parameters

            # Make sure we don't try to check more parameters than types provided
            params_to_check = params_to_check[:len(types)]

            try:
                # Try to bind arguments
                bound_args = sig.bind(*args, **kwargs)
                bound_args.apply_defaults()
                arg_dict = bound_args.arguments
            except TypeError as e:
                # Find the missing argument
                error_msg = str(e)
                if "missing a required argument" in error_msg:
                    # Extract the argument name from the error message
                    arg_name = error_msg.split("'")[1]
                    raise MissingArgumentError(arg_name, func.__name__)
                raise  # Re-raise if it's a different TypeError

            # Skip 'self' in type checking if it's a method
            start_idx = 1 if is_method else 0

            # Check each parameter against its expected type
            for i, param_name in enumerate(params_to_check):
                if param_name not in arg_dict:
                    raise MissingArgumentError(param_name, func.__name__)

                param_value = arg_dict[param_name]
                expected_type = types[i]

                if not isinstance(param_value, expected_type):
                    raise TypeMismatchError(
                        param_name,
                        expected_type,
                        type(param_value),
                        func.__name__
                    )

            return func(*args, **kwargs)

        return wrapper

    return decorator


class Simulation_Class:
    """
    A class to manage simulation parameters and coordinate the wave function evolution.
    This class has been refactored to delegate evolution and propagator handling to
    separate classes.
    """

    # Set to True before evolve() to let sinks accrete baryons and gas (Bondi) before every step.
    sink_accretion = False

    # Set to True (together with sink_accretion) to let sinks absorb psi, see SinkNBody.accrete_from_uldm.
    sink_accretion_uldm = False

    # Set to True before evolve() to merge sinks that come closer than sink_merge_radius [kpc] (None = the capture
    # radius of the sink system) and are gravitationally bound. Mass, momentum and centre of mass are conserved.
    sink_merging = False
    sink_merge_radius = None

    # True (default): particles and sinks (order_of_evolution 2 only) feel the force averaged over the step (start and
    # predicted end): second order in h for a time-varying source, but one extra baryon drift, one Poisson solve and one
    # density deposit per step (~1.7x per step with many particles and a sink).
    # False: cheaper, less precise. The force stays frozen at the start of the step (first order in h);
    # set the flag before evolve().
    baryon_time_centered_force = True

    # 'periodic' (default): FFT Poisson solver of the periodic box, zero-mean potential. 'isolated': free-space solver (zero padding to
    # ~(1 + sqrt(dim)) N points per axis, FFT convolution with the truncated Green's function, no mean subtraction), see
    # Propagator_Class.solve_poisson. Set before initialize_simulation(); not supported with sinks (ValueError).
    poisson_boundary = "periodic"

    @parameter_check(int, list, int, (int, float, type(None)), (int, float, type(None)),int, _NUMBER, _NUMBER,bool, bool, object, (str, type(None)), bool,(type(None),dict), dict,bool,bool,(type(None),) + _NUMBER,str,
                     (int, str, np.integer), _NUMBER, _NUMBER, _NUMBER)
    def __init__(self, dim, boundaries, N, total_time=None, h=None,order_of_evolution = 2, m_s=2.5e-22, sponge_V0 =0.6 ,use_sponge=False, use_gravity=True,
                 static_potential=None, baryonic_model = None, save_max_vals=False, sink_formation=None,
                 sim_units={"dUnits": "kpc", "tUnits": "Gyr", "mUnits": "Msun", "eUnits": "eV"},use_units=True,self_int=False,a_s=None,output_root="schronos_output",
                 self_int_model=0, self_int_g=0.0, self_int_lambda=0.0, self_int_g5=0.0, *, cosmology=None, adaptive=None):
        """
        Initialize the simulation parameters and setup.

        Self-interaction models (self_int_model; int or alias; the equation is i hbt dpsi/dt = [-hbt^2/2 lap + Phi + V_self] psi
        in code units, hbt = hbar / m, |psi|^2 is the mass density; each term is a kick exp(-i dt V / hbt)):
            0 / 'none'          off (default).
            1 / 'kerr'          V = g |psi|^2, g = self_int_g, own density of each wave function only (not baryons).
                                g = 4 pi a_s hbt^2 / m_code for the scattering length a_s (self_int_g_from_scattering_length).
            2 / 'ispin'         arXiv:2211.08433 eq. 2.4, all wave functions together form the vector Psi = (psi_1..psi_n)
                                (Cartesian components): V_i psi = -kappa [(psi.psi) psi_i^* + 2 (psi^*.psi) psi_i],
                                psi.psi = sum_j psi_j^2 (no conjugate), kappa = self_int_lambda hbt^3 / (4 m_code c).
                                Scalar field: V = -3 kappa |psi|^2 (Kerr with g = -3 kappa). lambda > 0 attractive.
            3 / 'cubic_quintic' V = g |psi|^2 + g5 |psi|^4 (self_int_g, self_int_g5).
        Logged W includes the self-interaction energy U_self (see :doc:`/self_interaction`). Without use_units: hbt = m = c = 1.

        Parameters:
            dim (int): Number of dimensions
            boundaries (list[tuple]): List of tuples specifying the min and max for each dimension
            N (int): Number of spatial points for each dimension
            total_time (float): Total simulation time
            h (float): Time step size for propagation
            order_of_evolution (int): Order of evolution, possible values are 2, 4 and 6 (use 2 with baryons)
            m_s (float): Mass parameter
            use_gravity (bool): Whether to include gravitational effects
            static_potential (callable): Function that returns static potential values
            save_max_vals (bool): Whether to save maximum values during evolution
            sim_units (dict): Simulation units configuration
            self_int_model (int or str): self-interaction of the wave functions, see the table below (default 0 = off).
            self_int_g (float): coupling g of models 1 and 3 in CODE units (see below), real.
            self_int_lambda (float): dimensionless coupling lambda of model 2 (eq. 2.4 of arXiv:2211.08433).
            self_int_g5 (float): quintic coupling g5 of model 3 [g / density].
            self_int (bool): DEPRECATED. True selects model 2 and needs self_int_lambda; the old a_s is no longer used
                (the old term was wrong, see :doc:`/self_interaction`).
            a_s: Deprecated. When supplied with self_int=True, raises ValueError. Otherwise ignored with a DeprecationWarning. Use self_int_g, see self_int_g_from_scattering_length.
            output_root (str): Folder that holds the simulation_<timestamp> output folders (default "schronos_output");
                stored in checkpoints, so from_checkpoint() and start_new_segment() keep it. Set it before initialize_simulation().
        """
        self.cosmology = cosmology
        self.adaptive = adaptive
        if adaptive is not None:
            if not isinstance(adaptive, AdaptiveSteps) or cosmology is None or total_time is not None or h is not None:
                raise ValueError("Use adaptive=AdaptiveSteps(...) with cosmology and omit h and total_time")
        elif total_time is None or h is None:
            raise MissingArgumentError("total_time" if total_time is None else "h", "__init__")
        if cosmology is not None:
            if (use_sponge or static_potential is not None or baryonic_model is not None
                    or sink_formation is not None or order_of_evolution != 2 or not use_units
                    or sim_units["tUnits"] != "Gyr" or self_int or self_int_model not in (0, "none")):
                unsupported = [name for name, bad in (
                    ("use_sponge=True", use_sponge), ("static_potential", static_potential is not None),
                    ("baryonic_model", baryonic_model is not None), ("sink_formation", sink_formation is not None),
                    (f"order_of_evolution={order_of_evolution}", order_of_evolution != 2), ("use_units=False", not use_units),
                    (f"tUnits={sim_units['tUnits']!r}", sim_units["tUnits"] != "Gyr"),
                    ("self_int=True", bool(self_int)), (f"self_int_model={self_int_model!r}", self_int_model not in (0, "none"))) if bad]
                raise UnsupportedCombinationError(
                    "cosmology + " + ", ".join(unsupported),
                    "supported: periodic, order 2, Gyr units, no sponge/static potential/gas/sinks/self-interaction")
            background, ai, af = cosmology
            self.tau_i = float(background.tau(ai))
            span = float(background.tau(af)) - self.tau_i
            if adaptive is not None:
                h = span  # Positive nominal value for existing wave metadata; never used to advance adaptive runs.
                self.adaptive_tau = self.tau_i
                self.adaptive_scale_time = (ai, float(background.t(ai)))
                self.adaptive_history = []
            elif not span > 0 or not np.isclose(total_time, span, rtol=1e-13, atol=0) or not 0 < h <= span or not np.isclose(
                    span / h, round(span / h), rtol=0, atol=1e-10):
                raise ValueError("Use total_time=tau(af)-tau(ai) and h=total_time/steps")
            total_time = span
        if dim <= 0 or N <= 0:
            raise ValueError("dim and N must be positive")
        if not h > 0 or not total_time > 0:         # 'not >' also rejects NaN
            raise ValueError("h and total_time must be positive")

        # Setup parameters
        self.output_root = output_root
        self.dim = dim
        self.boundaries = boundaries
        self.N = N
        self.total_time = total_time
        self.h = h
        steps_float = self.total_time / self.h
        self.num_steps = int(round(steps_float))
        if not np.isclose(steps_float, self.num_steps, rtol=0.0, atol=1e-10):
            self.num_steps = int(steps_float)  # not a multiple of h: truncate as before, but say so
            warnings.warn(f"total_time is not a multiple of h (total_time / h = {steps_float}): the run will have {self.num_steps} steps "
                          f"and end at t = {self.num_steps * self.h}, before total_time = {self.total_time}")
        if adaptive is not None:
            self.num_steps = 0  # Determined by the accepted steps, not by the nominal metadata value.
        self.order_of_evolution = order_of_evolution

        if order_of_evolution not in (2, 4, 6):
            raise ValueError("order_of_evolution must be either 2, 4, 6. Raised while initializing Simulation_Class")

        # Gravity and potential settings
        self.use_gravity = use_gravity
        self.static_potential = static_potential

        self.save_max_vals = save_max_vals
        # if True (default), a time step above the stability limit raises ValueError instead of printing a warning
        self.strict_time_step = True

        # Initialize spatial grids
        self.dx = []
        self.grids = []
        self.dx, self.grids = self.unpack_boundaries()

        # initialize sponge potential
        self._use_sponge = use_sponge       # properties below: assigning later rebuilds the sponge potential
        self._sponge_V0 = float(sponge_V0)
        self.sponge_potential = self._build_sponge_potential()
        self.E_diss_sponge_total = 0.0  # energy removed from psi by the sponge (Evolution_Class._book_sponge_energy)

        # Initialize k-space for Fourier methods
        self.k_space = self.create_k_space()

        # Initialize wave functions storage
        self.wave_vectors = {}
        self.wave_functions = []  # List to store Wave_function instances
        self.wave_masses = []
        self.wave_momenta = []
        self.wave_omegas = []
        self.wave_vector_seeds = []
        self.total_omega = 0
        self.combined_psi = None

        # Setup physical units
        self.use_units = use_units
        self.setup_units(sim_units, m_s)

        # Initialize helper classes
        self.propagator = None
        self.evolution = None
        self._evolution_used = False    # True after a run or an unfinished initialization: evolve() then builds a new Evolution_Class
        self.snapshot_directory = None
        self.accessible_times = []
        self.wave_values = []
        self.num_of_w_vects_in_sim = 0


        self._set_self_interaction(self_int_model, self_int_g, self_int_lambda, self_int_g5, self_int, a_s)

        self.baryonic_matter = []

        #I think this should make sim class backwards compatible (I aint testing that)
        self.baryonic_model = baryonic_model
        if self.baryonic_model is not None:
            self.add_baryons(
                Baryons(
                    self,
                    N_particles=5000,
                    total_mass=53090,
                    init_profile=self.baryonic_model,
                )
            )

        self.external_density = None
        self.overwrite_density = False

        if sink_formation is not None:
            self._validate_sink_config(sink_formation)
        self._sink_cfg = None if sink_formation is None else dict(sink_formation) #configuration for sink particles
        self.is_restart = False
        self.current_step = 0
        self.current_time = 0.0
        self._run_id = None
        self._run_mode = "new"
        self._source_checkpoint = None
        self._source_step = None
        self._source_time = None
        self._run_parameter_changes = {}
        
    @property
    def use_sponge(self):
        return self._use_sponge

    @use_sponge.setter
    def use_sponge(self, value):
        if value and getattr(self, "cosmology", None) is not None:
            raise UnsupportedCombinationError("cosmology + use_sponge=True", "periodic box only (no sponge)")
        self._use_sponge = bool(value)
        self.sponge_potential = self._build_sponge_potential()

    @property
    def sponge_V0(self):
        return self._sponge_V0

    @sponge_V0.setter
    def sponge_V0(self, value):
        self._sponge_V0 = float(value)
        self.sponge_potential = self._build_sponge_potential()

    def setup_units(self, sim_units, m_s):
        """
        Setup physical units for the simulation.

        Parameters:
            sim_units (dict): Dictionary with unit specifications
            m_s (float): Mass parameter
        """
        # Unpack the simulation units
        for key, value in sim_units.items():
            # Set the string value (like "kpc")
            setattr(self, key, value)

            # Create astropy unit objects (an unknown name raises ValueError here)
            setattr(self, f"{key}_unit", units.Unit(value))

        # Mass of the particle


        self.m_s = float(m_s)
        self.mass_s = (m_s * self.eUnits_unit / constants.c ** 2).to(f"{self.mUnits}").value
        self.c = constants.c.to(f"{self.dUnits}/{self.tUnits}").value
        self.G = constants.G.to(f"{self.dUnits}3/({self.mUnits} {self.tUnits}2)").value
        self.h_bar = constants.hbar.to(f"{self.dUnits}2 {self.mUnits}/{self.tUnits}").value
        self.h_bar_tilde = (self.h_bar / self.mass_s)
        print(f"hbartilde {self.h_bar_tilde}")
        if not self.use_units:
            self.h_bar_tilde = 1
            self.h_bar = 1
            self.G = 1
            self.mass_s = 1
            self.c = 1

    def unpack_boundaries(self):
        """
        Validates the format of the boundaries and unpacks them into dx and multidimensional grids.

        Returns:
            tuple: (dx_values, grids)

        Raises:
            BoundaryFormatError: If boundaries are invalid
        """
        if len(self.boundaries) != self.dim:
            raise BoundaryFormatError(
                message=f"Expected boundaries for {self.dim} dimensions but got {len(self.boundaries)}",
                tag="boundaries"
            )
        dx_values = []
        grids = []


        for i, (a, b) in enumerate(self.boundaries):
            if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
                raise BoundaryFormatError(
                    message=f"Boundary {i} must be a tuple of two numbers, but got {(a, b)}",
                    tag=f"boundary_{i}"
                )
            if a >= b:
                raise BoundaryFormatError(
                    message=f"Boundary {i} values are invalid: {a} must be less than {b}",
                    tag=f"boundary_{i}"
                )

            dx_dim = (b - a) / (self.N )
            dx_values.append(dx_dim)
            grids.append(np.linspace(a, b, self.N, endpoint=False))

        # Generate multidimensional grids
        self.dx = dx_values
        self.dV = np.prod(dx_values)
        self.cell_volume = self.dV

        # built with NumPy (same values as before), then moved to the GPU once
        mesh = [cp.asarray(g) for g in np.meshgrid(*grids, indexing="ij")]
        return dx_values, mesh

    def create_k_space(self):
        """
        Creates the k-space (wave vector space) for the simulation.

        Returns:
            list: List of cupy arrays representing k-space components
        """
        # Create k-space components with single-precision floats
        k_components = [
            2 * np.pi * cp.fft.fftfreq(self.N, d=self.dx[i]).astype(cp.float64)
            for i in range(self.dim)
        ]
        # Create multidimensional k-space
        k_space = np.meshgrid(*k_components, indexing='ij')
        return k_space

    _SELF_INT_MODELS = {0: 0, "none": 0, 1: 1, "kerr": 1, 2: 2, "ispin": 2, 3: 3, "cubic_quintic": 3}

    def _set_self_interaction(self, model, g, lam, g5, self_int=False, a_s=None):
        """Validate and store the self-interaction settings (see the table in __init__); also used by start_new_segment."""
        if a_s is not None:
            if self_int:
                raise ValueError("a_s cannot be used any more: the old self-interaction term was wrong (non-conjugated psi, mixed powers, "
                                 "missing hbar/m). Use self_int_model=1 with self_int_g (g = 4 pi a_s hbt^2 / m, see "
                                 "self_int_g_from_scattering_length) or self_int_model=2 with self_int_lambda.")
            warnings.warn("a_s is deprecated and ignored", DeprecationWarning, stacklevel=3)
        if self_int:
            if model not in (0, "none", 2, "ispin"):
                raise ValueError("self_int=True (deprecated, model 2) conflicts with self_int_model")
            if not lam:
                raise ValueError("self_int=True is deprecated and selects self_int_model=2 ('ispin'); the old a_s cannot be mapped to the "
                                 "dimensionless lambda of arXiv:2211.08433 (the old formula was wrong), pass self_int_lambda explicitly")
            warnings.warn("self_int=True is deprecated: the old term was wrong; it now selects self_int_model=2 ('ispin') with "
                          "self_int_lambda", DeprecationWarning, stacklevel=3)
            model = 2
        key = model.lower() if isinstance(model, str) else int(model)
        if isinstance(model, (bool, np.bool_)) or key not in self._SELF_INT_MODELS:
            raise ValueError(f"unknown self_int_model {model!r}; use 0/'none', 1/'kerr', 2/'ispin' or 3/'cubic_quintic'")
        self.self_int_model = self._SELF_INT_MODELS[key]
        self.self_int_g, self.self_int_lambda, self.self_int_g5 = float(g), float(lam), float(g5)

    @property
    def use_self_int(self):
        """True when any self-interaction model is on."""
        return self.self_int_model != 0

    @property
    def self_int_diagonal(self):
        """True for the models that are a real potential of the own psi (1, 3): the kick of every wave function is its own."""
        return self.self_int_model in (1, 3)

    def self_int_g_from_scattering_length(self, a_s):
        """g = 4 pi a_s hbt^2 / m_code for a scattering length a_s in code length units (the GPE g_phys = 4 pi hbar^2 a_s / m with
        ``|psi|^2`` the mass density; code units because psi carries the mass, hbt = hbar / m)."""
        return 4 * np.pi * a_s * self.h_bar_tilde ** 2 / self.mass_s

    def add_wave_vector(self, wave_vector):
        """
        Add a wave function to the simulation.

        Parameters:
            wave_vector: A wave function object with psi, mass, and momenta attributes
        """
        if isinstance(wave_vector, list):
            for wave_function in wave_vector:
                self.wave_functions.append(wave_function)
                #print("nebo jdu sem")
        else:
            try:
                spin = wave_vector.spin
                wave_funcs = wave_vector.wave_vector[:]

                if spin not in self.wave_vectors:
                    self.wave_vectors[spin] = wave_funcs
                    #print("existuju někdy tady?")
                    #print(self.wave_vectors)
                else:
                    #print("nebo dokonce sem")
                    for i, w_vect_component in enumerate(wave_funcs):
                        self.wave_vectors[spin][i].psi += w_vect_component.psi

                        #print(f" i je {i}")
                        #print(f"component {w_vect_component}")
                        #print(self.wave_vectors)

                #print(f"tohle končím s len {len(wave_vector.wave_vector)} {wave_vector}")
                #print(f"a nejspíš bych měl pracovat s len {len(self.wave_vectors)} {self.wave_vectors}")
                #self.wave_functions.append(wave_vector.wave_vector)
                self.num_of_w_vects_in_sim +=1
                self.spin = wave_vector.spin
                self.wave_vector_seeds.append({
                    "spin": int(wave_vector.spin),
                    "seed": getattr(wave_vector, "random_seed", None),
                })

            except Exception as e:
                raise ValueError(f"Tried adding either a Wave_vector.wave_vector, list of Wave_functions or Wave_function but failed \n"
                                 f"got the error: {e}"
                                 f"try adding Wave_vector.wave_vector")

    def initialize_simulation(self):
        """
        Initialize the combined wave function and propagators before evolution.
        Sets up the Propagator and Evolution helper classes.
        """

        self._evolution_used = True     # becomes False only when the initialization below has finished

        # Extract wave functions from the dictionary storage (used for Wave_vector_class)
        if not self.is_restart:
            vlnky = []
            for spin in self.wave_vectors:
                vlnky.append(self.wave_vectors[spin])
        
            wave_vectors_flat = list(chain.from_iterable(vlnky))
            self.wave_functions.extend(wave_vectors_flat)
            self.wave_vectors = {}

        if self.self_int_model == 2 and any(getattr(wave, "spherical_spin_basis", False) for wave in self.wave_functions):
            raise UnsupportedCombinationError(
                "self_int_model='ispin' with a Wave_vector_class of spin >= 1",
                "its fields are amplitudes in the spherical basis ordered by m, while the i-SPin invariant psi.psi = sum_j psi_j^2 "
                "(no complex conjugate) holds for Cartesian components only (in the spherical basis it is psi_0^2 - 2 psi_+ psi_- for "
                "spin 1). Pass the Cartesian components as separate Wave_function objects, or set wave.spherical_spin_basis = False on fields "
                "whose amplitudes you fill with Cartesian components yourself")
        #print(f"pracuji s len {len(self.wave_functions)} functions: {self.wave_functions}")

        # TODO: make it so that its possible to use sim without units
        if self.use_units:
            self.calculate_physical_units()

        if self.cosmology is not None:
            if self.poisson_boundary != "periodic":
                raise UnsupportedCombinationError("cosmology + poisson_boundary='isolated'", "only periodic gravity")
            for wf in self.wave_functions:
                wf.psi = cp.asarray(wf.psi)
        self.propagator = Propagator_Class(self)
        self.evolution = Evolution_Class(self, self.propagator, order=self.order_of_evolution)
        if self.cosmology is not None:
            bg = self.cosmology[0]
            expected = 3 * bg.Omega_m * bg.H0**2 / (8 * np.pi * self.G) * self.dV * self.N**self.dim
            actual = float(self.evolution._compute_total_density(self.wave_functions).sum()) * self.dV
            if not np.isclose(actual, expected, rtol=1e-8, atol=0):
                raise ValueError(f"Comoving mass {actual:g}, expected {expected:.12g} {self.mUnits}")
        if not self.wave_functions:
            # the check protects the propagation of psi; gas has its own CFL substeps and particles are not checked
            print("No wave function: the psi time-step check is skipped.")
        elif self.adaptive is None and not self.check_time_step_restriction():    # needs the propagator: it includes the gravity of the initial state
            return
        if self._sink_cfg is not None:
            try:
                # --- NEW: resolve auto-thresholds before passing to Evolution
                self._sink_cfg = self._resolve_sink_thresholds(dict(self._sink_cfg))
                self._warn_if_no_sink_threshold(self._sink_cfg)
                self.evolution.enable_sink_particle_formation(**self._sink_cfg)
            except TypeError as e:
                raise TypeError(
                    f"Invalid sink_formation config keys/values: {self._sink_cfg}. "
                    f"Expected keys: density_threshold, consecutive_steps, check_interval."
                ) from e
        self._evolution_used = False








    def evolve(self, save_every=None, start_step=0, diagnostics_every=3):
        """
        Start the evolution process.

        Parameters:
            save_every (int): Snapshot every this many steps; None (default) = max(1, num_steps // 5), about 5 snapshots
            diagnostics_every (int): How often to compute and log energies
        """
        if self.adaptive is not None and save_every is None:
            save_every = 20
        if self.cosmology is not None and self.adaptive is None and start_step:
            raise UnsupportedCombinationError("cosmology + start_step > 0", "fixed-step run cannot resume, use adaptive=AdaptiveSteps(...)")
        if save_every is None:
            save_every = max(1, self.num_steps // 5)
        if self.evolution is None or self._evolution_used:      # initialize_simulation() called before evolve() is not repeated
            self.initialize_simulation()

        final_wave_functions = self.evolution.evolve(
            self.wave_functions,
            save_every,
            start_step=start_step,
            diagnostics_every=diagnostics_every
        )

        # Update simulation state
        self.combined_psi = final_wave_functions
        self.wave_values = self.evolution.scribe.wave_values
        self.accessible_times = self.evolution.scribe.accessible_times
        self.snapshot_directory = self.evolution.scribe.snapshot_directory
        self.current_step = self.num_steps
        self.current_time = (self.num_steps * self.h if self.adaptive is None else self.adaptive_tau - self.tau_i)
        self._evolution_used = True     # a second evolve() builds a new Evolution_Class (the old one remembers its last checkpoint)

        return final_wave_functions

    @classmethod
    def from_checkpoint(cls, path, static_potential=None, output_directory=None, accept_legacy_uldm_model=False):
        """Reconstruct a simulation from a versioned checkpoint. accept_legacy_uldm_model: see checkpointing.load_checkpoint
        (an older checkpoint with the ULDM absorption on is rejected unless this is True; then the current model is used)."""
        from schronos.Functions.checkpointing import load_checkpoint

        return load_checkpoint(
            simulation_class=cls,
            path=path,
            static_potential=static_potential,
            output_directory=output_directory,
            accept_legacy_uldm_model=accept_legacy_uldm_model,
        )

    def resume(self, until=None, save_every=None, diagnostics_every=None):
        """Continue a loaded checkpoint to its configured or supplied end time."""
        if self.adaptive is not None:
            if not self.is_restart or self.adaptive_tau >= float(self.cosmology[0].tau(self.cosmology[2])):
                raise ValueError("Resume requires an adaptive checkpoint before the original endpoint")
            if until is not None and until != self.total_time:
                raise ValueError("Adaptive cosmology must resume to its original endpoint")
            return self.evolve(save_every=self._restart_save_every if save_every is None else save_every,
                               start_step=self.current_step,
                               diagnostics_every=(self._restart_diagnostics_every if diagnostics_every is None
                                                  else diagnostics_every))
        if getattr(self, "cosmology", None) is not None:
            raise UnsupportedCombinationError("cosmology + resume()", "only adaptive runs can resume, use adaptive=AdaptiveSteps(...)")
        if not self.is_restart:
            raise ValueError("resume() requires a simulation loaded with from_checkpoint()")

        target_time = self.total_time if until is None else float(until)
        target_steps_float = target_time / self.h
        target_steps = int(round(target_steps_float))
        if not np.isclose(target_steps_float, target_steps, rtol=0.0, atol=1e-10):
            raise ValueError("The resume target must be an integer multiple of h")
        configured_final_step = self.num_steps
        if (
            self.current_step >= configured_final_step
            and target_steps > configured_final_step
        ):
            raise ValueError(
                "A final-step checkpoint cannot be extended exactly because the "
                "integrator has already applied its closing half-step. Resume from "
                "an earlier checkpoint instead."
            )
        if target_steps <= self.current_step:
            raise ValueError(
                f"Resume target step {target_steps} must be after checkpoint step "
                f"{self.current_step}"
            )

        previous_total_time = self.total_time
        self.total_time = target_steps * self.h
        self.num_steps = target_steps
        if not np.isclose(previous_total_time, self.total_time):
            self._run_parameter_changes["total_time"] = {
                "from": previous_total_time,
                "to": self.total_time,
            }
        for wave in self.wave_functions:
            wave.total_time = self.total_time
            wave.num_steps = self.num_steps

        effective_save_every = (
            self._restart_save_every if save_every is None else int(save_every)
        )
        effective_diagnostics_every = (
            self._restart_diagnostics_every
            if diagnostics_every is None
            else int(diagnostics_every)
        )
        return self.evolve(
            save_every=effective_save_every,
            start_step=self.current_step,
            diagnostics_every=effective_diagnostics_every,
        )

    def start_new_segment(self, total_time, **changes):
        """Use the current state as initial data for a new simulation segment.

        Unlike ``resume()``, this deliberately starts a fresh integrator interval
        and output directory. It is intended for endpoint experiments such as
        adding a sink after a system has relaxed or changing selected physics.
        With unchanged physics, the closing and opening half-kicks compose like
        one uninterrupted run up to floating-point roundoff. Grid/domain changes
        require explicit remapping and are therefore rejected.
        """
        if getattr(self, "cosmology", None) is not None:
            raise UnsupportedCombinationError("cosmology + start_new_segment", "one interval a_i -> a_f only")
        if self.is_restart and self.current_step < self.num_steps:
            raise ValueError(
                "start_new_segment() requires a completed endpoint checkpoint. "
                "Use resume() for an intermediate checkpoint."
            )

        source_checkpoint = (
            self._source_checkpoint if self.is_restart else self.snapshot_directory
        )
        source_step = self.current_step
        source_time = self.current_time
        requested_changes = dict(changes)
        previous_values = {
            "total_time": self.total_time,
            "h": self.h,
            "order_of_evolution": self.order_of_evolution,
            "use_gravity": self.use_gravity,
            "static_potential": self.static_potential,
            "use_sponge": self.use_sponge,
            "sponge_V0": self.sponge_V0,
            "save_max_vals": self.save_max_vals,
            "self_int_model": self.self_int_model,
            "self_int_g": self.self_int_g,
            "self_int_lambda": self.self_int_lambda,
            "self_int_g5": self.self_int_g5,
            "sink_formation": self._sink_cfg,
        }

        allowed = {
            "h",
            "order_of_evolution",
            "use_gravity",
            "static_potential",
            "use_sponge",
            "sponge_V0",
            "save_max_vals",
            "self_int_model",
            "self_int_g",
            "self_int_lambda",
            "self_int_g5",
            "sink_formation",
        }
        unknown = set(changes) - allowed
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(
                f"Unsupported new-segment parameter(s): {names}. "
                "Changing dim, N, boundaries, or units requires state remapping."
            )

        new_h = float(changes.pop("h", self.h))
        new_total_time = float(total_time)
        if new_h <= 0 or new_total_time <= 0:
            raise ValueError("h and total_time must be positive")
        steps_float = new_total_time / new_h
        new_num_steps = int(round(steps_float))
        if not np.isclose(steps_float, new_num_steps, rtol=0.0, atol=1e-10):
            raise ValueError("total_time must be an integer multiple of h")

        if "order_of_evolution" in changes:
            order = int(changes.pop("order_of_evolution"))
            if order not in (2, 4, 6):
                raise ValueError("order_of_evolution must be 2, 4, or 6")
            self.order_of_evolution = order

        attribute_names = {
            "use_gravity": "use_gravity",
            "static_potential": "static_potential",
            "use_sponge": "_use_sponge",         # private names: the sponge is rebuilt once below
            "sponge_V0": "_sponge_V0",
            "save_max_vals": "save_max_vals",
            "sink_formation": "_sink_cfg",
        }
        for public_name, attribute_name in attribute_names.items():
            if public_name in changes:
                value = changes.pop(public_name)
                if public_name == "sink_formation" and value is not None:
                    self._validate_sink_config(value)
                    value = dict(value)
                setattr(self, attribute_name, value)

        if any(name.startswith("self_int") for name in requested_changes):
            self._set_self_interaction(*(changes.pop(name, getattr(self, name)) for name in
                                         ("self_int_model", "self_int_g", "self_int_lambda", "self_int_g5")))

        self.h = new_h
        self.total_time = new_num_steps * new_h
        self.num_steps = new_num_steps
        self._sponge_V0 = float(self._sponge_V0)
        self.sponge_potential = self._build_sponge_potential()
        for wave in self.wave_functions:
            wave.h = self.h
            wave.total_time = self.total_time
            wave.num_steps = self.num_steps

        self.is_restart = False
        self.current_step = 0
        self.current_time = 0.0
        self.propagator = None
        self.evolution = None
        self.combined_psi = None
        self.snapshot_directory = None
        self.accessible_times = []
        self.wave_values = []
        current_values = {
            "total_time": self.total_time,
            "h": self.h,
            "order_of_evolution": self.order_of_evolution,
            "use_gravity": self.use_gravity,
            "static_potential": self.static_potential,
            "use_sponge": self.use_sponge,
            "sponge_V0": self.sponge_V0,
            "save_max_vals": self.save_max_vals,
            "self_int_model": self.self_int_model,
            "self_int_g": self.self_int_g,
            "self_int_lambda": self.self_int_lambda,
            "self_int_g5": self.self_int_g5,
            "sink_formation": self._sink_cfg,
        }
        changed_names = {"total_time", *requested_changes}
        self._run_parameter_changes = {
            name: {"from": previous_values[name], "to": current_values[name]}
            for name in changed_names
        }
        self._run_id = None
        self._run_mode = "endpoint_segment"
        self._source_checkpoint = source_checkpoint
        self._source_step = source_step
        self._source_time = source_time
        return self

    def get_wave_function_at_time(self, time):
        """
        Retrieve the wave function at a specific time.

        Parameters:
            time (float): Time at which to retrieve the wave function

        Returns:
            cp.ndarray: Wave function at the specified time
        """
        if self.evolution is None:
            raise ValueError("Evolution has not been performed yet")

        return self.evolution.get_wave_function_at_time(time)

    def _phase_step_limit(self, phi_max):
        """Potential limit on the time step, 2 pi h_bar_tilde / max|phi| (the allowed step is half of it); shared with the runtime check in Evolution."""
        return 2 * np.pi * self.h_bar_tilde * (1 / max(phi_max, 1e-10))

    def check_time_step_restriction(self):
        """
        Check if the time step satisfies the stability criteria.

        Returns:
            bool: True if the step is accepted. With strict_time_step=False an oversized step prints a warning.

        Raises:
            ValueError: If the step exceeds the stability limit and strict_time_step=True (default).
            The potential term uses the initial state: max|gravity + static potential| once the evolution exists (initialize_simulation),
            only the static potential when called before.
        """
        # Get the minimum Δx (most restrictive)
        min_dx = min(self.dx)

        first_constraint = ((4) / (3 * cp.pi) * (1/self.h_bar_tilde)* min_dx ** 2)

        # Calculate second constraint based on potential
        if self.static_potential is not None:
            potential_values = self.static_potential(self)
            phi_max = np.abs(potential_values).max()
        else:
            phi_max = 1e-10  # Small value if no potential is set

        if self.evolution is not None and self.use_gravity:
            # initial state only (the potential grows during a collapse): gravity of psi and baryons (not the sinks) + static potential
            for wf in self.wave_functions:
                wf.psi = cp.asarray(wf.psi)      # as Evolution_Class.evolve does anyway; the density needs a CuPy psi
            # the analytic sink potential is left out: its softened peak is huge and does not limit the psi step
            phi_total = self.evolution.propagator.compute_gravity_potential(
                self.evolution._compute_total_density(self.wave_functions))
            if self.evolution.static_potential_field is not None:
                phi_total = phi_total + self.evolution.static_potential_field
            phi_max = max(float(cp.abs(phi_total).max()), float(phi_max))

        if self.self_int_model and self.wave_functions:      # phase of the self-interaction of the initial state (|V| <= 3 kappa rho for model 2)
            prop = self.evolution.propagator if self.evolution is not None else Propagator_Class(self)
            phi_max = max(phi_max, max(float(prop.self_interaction_potential_max(cp.asarray(wf.psi))) for wf in self.wave_functions))

        # Avoid division by zero
        if phi_max < 1e-10:
            phi_max = 1e-10

        second_constraint = self._phase_step_limit(phi_max)

        # Maximum allowed time step
        max_allowed_dt = 0.5 * min(float(first_constraint), float(second_constraint))

        # Check if current time step exceeds maximum allowed
        if self.h > max_allowed_dt:
            print(f"\nWARNING: Current time step h = {self.h} exceeds the stability criterion.")
            print(f"Maximum allowed time step: {max_allowed_dt}")
            print(f"  - From dispersion relation: {float(first_constraint)}")
            print(f"  - From potential term: {float(second_constraint)}")

            if self.strict_time_step:
                raise ValueError(f"time step h = {self.h} exceeds the stability limit {max_allowed_dt}; "
                                 f"use h <= {max_allowed_dt} or set sim.strict_time_step = False")
            print(f"WARNING: time step is too large, advised time step is {max_allowed_dt}. "
                  f"Continuing with the given h = {self.h}.")

        else:
            print(f"Time step h = {self.h} satisfies stability criterion (max allowed: {max_allowed_dt}).")

        return True

    def calculate_physical_units(self):
        """
        Convert the numerical wave function to physical units.
        """

        scaling_lambda = 1

    def _build_sponge_potential(self):
        """ Builds spherical "sponge" potential as done in:PHYSICAL REVIEW D 94, 043513 (2016)
        V_s(r) = -i/2 * V0 * [ 2 + tanh((r - rs)/δ) - tanh(rs/δ) ] * Θ(r - rp).
        used to avoid spurious reheating from reflected waves emitted by soliton mergers
        carrying mass and energy toward box boundaries """
        if not self._use_sponge:
            return None



        grids_cpu = [cp.asnumpy(g) for g in self.grids]

        centers = []
        half_lengths = []
        for (a, b) in self.boundaries:
            c = 0.5 * (a + b)
            L = (b - a)
            centers.append(c)
            half_lengths.append(0.5 * L)


        r2 = np.zeros_like(grids_cpu[0], dtype=np.float64)
        for g, c in zip(grids_cpu, centers):
            r2 += (g - np.float64(c)) ** 2
        r = np.sqrt(r2, dtype=np.float64)

        #sponge params (paper values)
        rN = float(max(half_lengths))
        rp = (7.0 / 8.0) * rN
        rs = 0.5 * (rN + rp)
        delta = (rN - rp)
        V0 = np.float64(self.sponge_V0)

        # calar profile
        theta = (r > rp)
        S = 2.0 + np.tanh((r - rs) / delta) - np.tanh(rs / delta)
        Vs_cpu = (-0.5j * V0 * S * theta).astype(np.complex64)

        # freeing space
        del r2, r, S, theta

        # going to  GPU
        Vs_gpu = cp.asarray(Vs_cpu)

        return Vs_gpu

    def add_baryons(self, baryonic_system):
        """
        Attach one or more N-body baryonic components to this simulation.

        Parameters
        ----------
        baryonic_system : Baryons, SinkNBody, Fluid or a list of them
            Instance or list of components of schronos.Classes.Nbody_classes
            constructed with this Simulation_Class as the `simulation` argument.
        """
        from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons

        if getattr(self, "cosmology", None) is not None:
            from schronos.Classes.Nbody_classes.NBody import NBody
            if (not isinstance(baryonic_system, (list, NBody)) or isinstance(baryonic_system, (Fluid, SinkNBody))
                    or isinstance(baryonic_system, list) and not baryonic_system):
                raise UnsupportedCombinationError("cosmology + gas or sink particles (or a non-NBody object)", "only collisionless NBody particles")
            if isinstance(baryonic_system, NBody):
                if baryonic_system.simulation is not self:
                    raise ValueError("Particle system belongs to another simulation")
                self.baryonic_matter.append(baryonic_system)
                return
        # Handle list of baryonic systems
        if isinstance(baryonic_system, list):
            for baryon_sys in baryonic_system:
                self.add_baryons(baryon_sys)  # Recursive call for each
            return

        if not isinstance(baryonic_system, (Baryons, Fluid, SinkNBody)):
            raise TypeError(f"Expected Baryons, Fluid, or SinkNBody instance, got {type(baryonic_system)}")

        if baryonic_system.simulation is not self:
            raise ValueError(
                "Baryonic system was constructed with a different Simulation_Class "
                "instance. Construct the component with this simulation first."
            )

        if isinstance(baryonic_system, SinkNBody) and self.poisson_boundary == "isolated":
            raise ValueError("poisson_boundary='isolated' does not support sinks yet")

        # One SinkNBody per simulation: sink-sink gravity, the accretion channels and the energy diagnostics are defined within one
        # system (several black holes are several sinks of ONE SinkNBody), so a second system would be silently incomplete
        if isinstance(baryonic_system, SinkNBody) and any(isinstance(b, SinkNBody) for b in self.baryonic_matter):
            raise ValueError("A simulation holds exactly one SinkNBody: put several black holes into one SinkNBody "
                             "(N_sinks > 1, or SinkNBody.add_new_sink) instead of adding a second sink system.")

        # Append to list
        self.baryonic_matter.append(baryonic_system)



    def add_external_density(self, external_density):
        if getattr(self, "cosmology", None) is not None:
            raise UnsupportedCombinationError("cosmology + add_external_density", "comoving mode has no external density")
        self.external_density = external_density
        self.overwrite_density = True

    def enable_sink_particle_formation(self, **cfg):
        """
        Store sink formation config and apply immediately if Evolution exists.

        use 'source' parameter for flexible sink creation.

        Parameters
        ----------
        **cfg : dict
            Configuration parameters including:

            - density_threshold : float
            - consecutive_steps : int
            - check_interval : int
            - source : str ('baryons', 'gas', or 'both')

        Example
        -------
        ::

            sim.enable_sink_particle_formation(
                density_threshold=1e5,
                consecutive_steps=5,
                source='baryons'  # Only create sinks from baryonic particles
            )
        """
        if self.poisson_boundary == "isolated":
            raise ValueError("poisson_boundary='isolated' does not support sink formation yet")
        if getattr(self, "cosmology", None) is not None:
            raise UnsupportedCombinationError("cosmology + enable_sink_particle_formation", "comoving mode has no sinks")
        self._validate_sink_config(cfg)
        if getattr(self, "_sink_cfg", None) is None:
            self._sink_cfg = dict(cfg)
        else:
            self._sink_cfg.update(cfg)

        self._sink_cfg = self._resolve_sink_thresholds(dict(self._sink_cfg))


        if getattr(self, "evolution", None) is not None:
            try:
                self.evolution.enable_sink_particle_formation(**self._sink_cfg)
            except TypeError as e:
                raise TypeError(
                    f"Invalid sink_formation config keys/values: {self._sink_cfg}. "
                    f"Expected keys: density_threshold, consecutive_steps, check_interval, source. "
                    f"Update Evolution_Class.enable_sink_particle_formation signature accordingly."
                ) from e

    # sink_formation keys that Evolution_Class.enable_sink_particle_formation reads from **kwargs or Simulation_Class reads itself
    _SINK_EXTRA_KEYS = ("baryon_sigma_floor", "baryon_NJ", "gas_NJ", "gas_cs_floor", "gas_cs_truelove", "gas_mode",
                        "merge_r_cells", "merge_interval")

    @classmethod
    def _validate_sink_config(cls, cfg):
        """Raise ValueError for a key that sink formation does not know (a typo would otherwise be ignored silently)."""
        import difflib
        parameters = inspect.signature(Evolution_Class.enable_sink_particle_formation).parameters
        allowed = [name for name, p in parameters.items() if name != "self" and p.kind is not inspect.Parameter.VAR_KEYWORD]
        allowed += list(cls._SINK_EXTRA_KEYS)
        for key in cfg:
            if key not in allowed:
                close = difflib.get_close_matches(str(key), allowed, n=1)
                hint = f" Did you mean '{close[0]}'?" if close else ""
                raise ValueError(f"Unknown sink_formation key '{key}'.{hint} Valid keys: {', '.join(sorted(allowed))}")

    def _warn_if_no_sink_threshold(self, cfg):
        """Print a loud warning when no density threshold was given or could be resolved (sinks would never form)."""
        if cfg.get("density_threshold") is not None or cfg.get("gas_density_threshold") is not None or cfg.get("dynamic_threshold"):
            return
        source = cfg.get("source", "both")
        reasons = []
        if source in ("gas", "both") and self._get_first_gas_system() is None:
            reasons.append("source includes gas but no Fluid was added")
        if source in ("baryons", "both") and cfg.get("baryon_sigma_floor") is None:
            reasons.append("the baryon threshold needs baryon_sigma_floor (or density_threshold)")
        print("!" * 78)
        print("WARNING: sink_formation has no density threshold: sinks will never form. "
              + "; ".join(reasons) + ". Set density_threshold or dynamic_threshold=True.")
        print("!" * 78)

    def _min_dx(self) -> float:
        return float(min(self.dx))

    def _truelove_rho_threshold(self, cs_eff: float, NJ: int) -> float:
        dx = self._min_dx()
        G = float(self.G)
        return cp.pi * (cs_eff ** 2) / (G * (NJ * dx) ** 2)

    def _get_first_gas_system(self):
        for b in self.baryonic_matter:
            if isinstance(b, Fluid):
                return b
        return None

    def _estimate_gas_cs_eff(self, gas, cs_floor=None) -> float:
        # gas.cs může být scalar nebo pole; fallback na floor.
        cs = getattr(gas, "cs", None)
        cs_eff = None
        if cs is not None:
            try:
                cs_eff = float(cs)
            except TypeError:
                # pole -> vezmeme průměr (první rozumný default)
                cs_eff = float(cp.asnumpy(cp.mean(cs)))

        if cs_floor is not None:
            cs_eff = float(cs_eff) if cs_eff is not None else float(cs_floor)
            cs_eff = max(cs_eff, float(cs_floor))

        if cs_eff is None:
            raise ValueError("Cannot infer gas sound speed: gas.cs is missing and gas_cs_floor is None.")
        return cs_eff

    def _estimate_baryon_sigma_1d(self):
        # vezmeme všechny particle baryon systémy, co mají velocities
        systems = []
        for b in self.baryonic_matter:
            if b.__class__.__name__.lower().endswith("sink"):
                continue
            if hasattr(b, "N") and getattr(b, "N", 0) > 0 and hasattr(b, "velocities"):
                systems.append(b)

        if not systems:
            return None

        v = cp.concatenate([s.velocities for s in systems], axis=0)  # (Ntot,3)
        v_mean = cp.mean(v, axis=0)
        dv = v - v_mean[None, :]
        dv2 = cp.mean(cp.sum(dv * dv, axis=1))
        sigma_1d = cp.sqrt(dv2 / 3.0)
        return float(cp.asnumpy(sigma_1d))

    def _resolve_sink_thresholds(self, cfg: dict) -> dict:
        """
        Fill missing density thresholds from physics-based criteria.
        Gas:
          - if enable_gas_sinks and gas_density_threshold is None and gas_mode=='truelove':
              rho_thr = pi cs_eff^2 / [G (NJ dx)^2]
        Baryon particles:
          - if density_threshold is None and source includes baryons:
              use sigma_1d as cs_eff (pressure support ~ velocity dispersion)
              rho_thr = pi sigma_1d^2 / [G (NJ dx)^2]
        """
        source = cfg.get("source", "both")

        # --- GAS AUTO THRESHOLD
        if source in ("gas", "both"):
            if cfg.get("gas_density_threshold", None) is None and cfg.get("gas_mode", "truelove") == "truelove":
                gas = self._get_first_gas_system()
                if gas is None:
                    pass
                else:
                    NJ = int(cfg.get("gas_NJ", 4))

                    cs_truelove = cfg.get("gas_cs_truelove", None)
                    cs_floor = cfg.get("gas_cs_floor", None)

                    if cs_truelove is not None:
                        cs_eff = float(cs_truelove)
                        if cs_floor is not None:
                            cs_eff = max(cs_eff, float(cs_floor))
                    else:
                        cs_eff = self._estimate_gas_cs_eff(gas, cs_floor=cs_floor)

                    cfg["gas_density_threshold"] = self._truelove_rho_threshold(cs_eff, NJ)


        if cfg.get("density_threshold", None) is None and source in ("baryons", "both") and not cfg.get("dynamic_threshold", False):
            sigma_1d = self._estimate_baryon_sigma_1d()
            if sigma_1d is None:
                pass
            else:
                NJ_b = int(cfg.get("baryon_NJ", cfg.get("gas_NJ", 4)))
                sigma_floor = cfg.get("baryon_sigma_floor", None)
                if sigma_floor is not None:
                    cfg["density_threshold"] = self._truelove_rho_threshold(max(float(sigma_1d), float(sigma_floor)), NJ_b)

        return cfg

