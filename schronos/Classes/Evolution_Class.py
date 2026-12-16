import cupy as cp
import numpy as np
from schronos.Classes.Nbody_classes.Sink_N_Body import check_and_create_sinks, extended_sink_spectrum, SinkNBody
from schronos.Classes.Nbody_classes.NBody import NBody
from schronos.Classes.Nbody_classes.Fluid import Fluid
from schronos.Classes.Scribe_Class import Scribe
from schronos.Errors.Errors import UnsupportedCombinationError
from schronos.Classes.Diagnostics_Class import Diagnostics
from schronos.Functions.checkpointing import save_checkpoint
import os
from tqdm import tqdm

#np.random.seed(1)

class Evolution_Class:
    """
    Class to handle the time evolution of multiple wave functions in the simulation.
    Uses the split-step Fourier method for propagation with orders 2, 4, or 6.
    Each wave function should have a .psi attribute containing the wave data.
    """

    def __init__(self, simulation, propagator,  order=2):
        """
        Initialize the evolution handler.

        Parameters:
            simulation: Simulation_Class instance
            propagator: Propagator_Class instance
            scribe: Scribe instance for handling data writing
            order: Order of the split-step method (2, 4, or 6)
        """
        self.simulation = simulation
        self.propagator = propagator
        self.log_extra_diagnostics = False   # True: every energy record also appends centre of mass, momentum, angular momentum to extra_diagnostics.csv
        self.scribe = Scribe(self.simulation)
        self.diagnostics = Diagnostics(simulation, propagator, self._compute_sink_potential_analytic_kspace)
        self.h = simulation.h
        self.num_steps = simulation.num_steps
        self.total_time = simulation.total_time
        self.save_max_vals = simulation.save_max_vals
        self.order = order
        self.num_wave_functions = 0

        # static_potential is time independent: evaluated once. psi gets it through static_propagators (kick), baryons through
        # _baryon_environment (added to the environment potential their forces are made from).
        self.static_potential_field = None
        self._static_potential_source = simulation.static_potential   # Diagnostics uses the field only while this is still the function
        if simulation.static_potential is not None:
            self.static_potential_field = cp.real(cp.asarray(simulation.static_potential(simulation)))

        # Energy tracking (computation, not storage)
        self.last_kinetic_energy = 0
        self.last_potential_energy = 0

        # Pre-compute propagators and coefficients
        if getattr(simulation, "adaptive", None) is None:
            self._calculate_coefficients_and_propagators()

        self.track_particle = False

        #sink particle params
        self.enable_sink_formation = False
        self.sink_density_threshold = None
        self.sink_consecutive_steps = 5
        self.sink_tracker = None
        self.sink_system = None
        self.sink_check_interval = 1
        self.sink_source = 'both'  #  'baryons', 'gas', or 'both'
        self._sink_k_cache = None  # (k2, k, safe denominator): fixed by the grid
        self._sink_soft_cache = {}  # Gaussian smoothing factors by width and receiver mode
        self._sponge_k2 = None  # |k|^2 on the grid, for the sponge energy bookkeeping

        self._last_checkpoint_step = None
        self._step = 0                 # current step, for the runtime phase-step check in _compute_gravity_fields
        self._phase_warned = False

    PHASE_CHECK_EVERY = 10             # steps between the runtime phase-step checks (one max reduction each)
    _step = 0                          # class defaults: objects built without __init__ (tests) still work
    _phase_warned = False

    def evolve(self, wave_functions, save_every=1, start_step=0, diagnostics_every=3):
        """
        Perform the full time evolution for multiple wave functions.

        Parameters:
            wave_functions (list): List of wave function instances, each with .psi attribute
            save_every (int): Frequency of saving the wave function values
            diagnostics_every (int): Frequency of computing and logging energies

        Returns:
            list: List of wave function instances with evolved .psi attributes
        """
        if getattr(self.simulation, "adaptive", None) is not None:
            from schronos.Functions.adaptive_cosmology import evolve_adaptive
            return evolve_adaptive(self, wave_functions, save_every, start_step, diagnostics_every)
        cosmology = getattr(self.simulation, "cosmology", None)
        if cosmology is not None and (start_step or self.simulation.is_restart
                                      or any(isinstance(b, (Fluid, SinkNBody)) for b in self.simulation.baryonic_matter)
                                      or self.order != 2 or self.simulation.use_sponge
                                      or self.simulation.static_potential is not None or self.simulation.use_self_int):
            raise UnsupportedCombinationError("cosmology + restart, gas/sinks, order != 2, sponge, static potential or self-interaction", "fixed-step comoving run is fresh, periodic, order 2, collisionless only")
        if self.order != 2 and any(isinstance(sys, Fluid) for sys in self.simulation.baryonic_matter):
            raise ValueError("Gas supports order_of_evolution=2 only; orders 4 and 6 contain negative substeps.")
        save_every = max(1, save_every)
        diagnostics_every = max(1, int(diagnostics_every))
        self.simulation._run_schedule = {
            "start_step": int(start_step),
            "save_every": int(save_every),
            "diagnostics_every": diagnostics_every,
        }
        self.num_wave_functions = len(wave_functions)

        sink_systems = [b for b in (getattr(self.simulation, "baryonic_matter", None) or []) if self._is_sink_system(b)]
        if len(sink_systems) > 1:
            raise ValueError(f"The simulation holds {len(sink_systems)} SinkNBody systems; exactly one is supported "
                             f"(use several sinks inside one SinkNBody).")
        if self.sink_system is None and sink_systems:
            self.sink_system = sink_systems[0]

        if (hasattr(self.simulation, 'baryonic_matter') and
                self.simulation.baryonic_matter and
                len(self.simulation.baryonic_matter) == 1 and
                hasattr(self.simulation.baryonic_matter[0], "N") and
                self.simulation.baryonic_matter[0].N == 1):
            self.track_particle = True
            print("Single particle detected: Trajectory tracking enabled.")

        # Convert to CuPy arrays
        for wf in wave_functions:
            wf.psi = cp.asarray(wf.psi)



        # Setup directories and save initial state
        if start_step == 0:
            self.scribe.setup_directories(self.num_wave_functions)
        else:
            current_time = start_step * self.h
            self.scribe.snapshot_directory = getattr(self.simulation, "snapshot_directory", None)
            if self.scribe.snapshot_directory is None:
                raise ValueError("Restart mode requires simulation.snapshot_directory to be set.")
        
            self.scribe.energy_path = os.path.join(self.scribe.snapshot_directory, "energy.csv")
            self.scribe.trajectory_path = os.path.join(self.scribe.snapshot_directory, "particle_trajectory.csv")
            self.scribe.max_locations_path = os.path.join(self.scribe.snapshot_directory, "max_locations.txt")
            self.scribe.rotation_curve_path = os.path.join(self.scribe.snapshot_directory, "rotational_velocity.dat")
            self.scribe.write_missing_headers()

            restart_scribe = getattr(self.simulation, "_restart_scribe_state", {})
            self.scribe.accessible_times = list(restart_scribe.get("accessible_times", []))
            self.scribe.wave_values = list(restart_scribe.get("wave_values", []))
            self.scribe.energy_log = list(restart_scribe.get("energy_log", []))
            self.scribe.max_wave_vals_during_evolution = {
                int(key): value
                for key, value in restart_scribe.get("max_wave_values", {}).items()
            }
            self.scribe.max_vals_filename = os.path.join(
                self.scribe.snapshot_directory,
                "max_values.csv",
            )

            if not self.scribe.wave_values or len(self.scribe.wave_values) != self.num_wave_functions:
                self.scribe.wave_values = [[] for _ in range(self.num_wave_functions)]

        self.scribe.save_run_config(status="running", current_step=start_step)


        # Initial diagnostics
        if start_step == 0:
            
            total_density = self._compute_total_density(wave_functions)

            initial_density_to_save = total_density
            if hasattr(self.simulation, 'baryonic_matter') and self.simulation.baryonic_matter:
                for sys in self.simulation.baryonic_matter:
                    if self._is_sink_system(sys):
                        initial_density_to_save = initial_density_to_save + sys.deposit_to_grid()

            self.scribe.save_initial_states(
                wave_functions,
                total_density=initial_density_to_save
            )
        
            mass_total = float(cp.sum(total_density) * self.simulation.dV)
            print(f"Mass on the grid (waves + baryons): {mass_total:.6e}")

            current_time = start_step * self.h
            max_loc = self._density_max_location(total_density)
            self._compute_and_save_radial_profile(total_density, current_time, *max_loc)
        
            self.compute_total_energy(wave_functions, total_density, current_time)

            if self.save_max_vals:
                self.scribe.track_max_value(0, float(abs(total_density).max()))
        
            if wave_functions:
                wave_mass = sum(float(cp.sum(cp.abs(cp.asarray(wf.psi)) ** 2)) for wf in wave_functions) * self.simulation.dV
                print(f"Mass of the wave functions: {wave_mass:.6e}")
                # a profile read from a file is rescaled to desired_soliton_mass (scaling_lambda exists only then); the mass on the grid
                # differs from it when the grid does not resolve the profile
                requested = getattr(wave_functions[0], "desired_soliton_mass", None) if (
                    len(wave_functions) == 1 and hasattr(wave_functions[0], "scaling_lambda")) else None
                if requested:
                    deviation = wave_mass / requested - 1.0
                    note = "  (more than 1 %, the grid may be too coarse for this profile)" if abs(deviation) > 1e-2 else ""
                    print(f"Requested soliton mass {requested:.6e}, deviation {100 * deviation:+.4f} %{note}")
            else:
                print("no wave functions detected")
        else:
            total_density = self._compute_total_density(wave_functions)
            if getattr(self.simulation, "audit_energy_events", False):
                self._audit_last_sample = None
                self._audit_sample(self.diagnostics.compute_energy(wave_functions, total_density), start_step * self.h)
                self._audit_write(dict(step=start_step, order=0, event="audit_restart",
                                       ledger_kind="new audit interval starts at the checkpoint state"))
            max_loc = self._density_max_location(total_density)

        # Main evolution loop
        if cosmology is not None:
            background, ai, af = cosmology
            clock = os.path.join(self.scribe.snapshot_directory, "cosmology.csv")
            with open(clock, "w") as log:
                log.write("step,tau,a,t\n")
                log.write(f"0,{self.simulation.tau_i},{ai},{background.t(ai)}\n")
        for step in tqdm(range(start_step, self.num_steps), desc="Simulation Progress", unit="step"):
            if step == 0:
                print("starting evolution")
            save_step = False
            current_time = step * self.h
            self._audit_cache, self._audit_step = None, step           # per-event energy audit (sim.audit_energy_events)

            if self.track_particle:
                # Get position from GPU to CPU
                baryons = self.simulation.baryonic_matter[0]
                pos_gpu = baryons.positions[0]
                pos_cpu = cp.asnumpy(pos_gpu)

                # Log to scribe
                self.scribe.log_single_particle(current_time, pos_cpu)

            # Track max location (of total_density at the start of this step, found at the end of the previous one)
            self.scribe.record_max_location(*max_loc, float(current_time))

            if (step + 1) % save_every == 0:
                save_step = True

            if getattr(self.simulation, "sink_accretion", False):
                self._perform_sink_accretion(wave_functions)
                total_density = self._compute_total_density(wave_functions)  # accretion changed the gas density

            if getattr(self.simulation, "sink_merging", False):
                self._audit_event("merging", self._perform_sink_merging, wave_functions)

            #checking if BH appeared (does nothing unless enable_sink_particle_formation / sink_formation was set)
            new_sink = self._check_and_form_sinks(step, wave_functions)
            if new_sink:
                print("New sink formed at step", step)
                total_density = self._compute_total_density(wave_functions)
            # Perform evolution step
            wave_functions = self._perform_evolution_step(wave_functions, total_density, step, save_step)

            total_density = self._compute_total_density(wave_functions)
            max_loc = self._density_max_location(total_density)
            current_time = (step + 1) * self.h
            if cosmology is not None and ((step + 1) % diagnostics_every == 0 or
                                          (step + 1) % save_every == 0 or step + 1 == self.num_steps):
                tau = self.simulation.tau_i + current_time
                a = af if step + 1 == self.num_steps else background.a_tau(tau)
                with open(clock, "a") as log:
                    log.write(f"{step + 1},{tau},{a},{background.t(a)}\n")
            if (step + 1) % diagnostics_every == 0:
                self._log_energy_synchronised(wave_functions, total_density, current_time, step)

            # Save snapshots and profiles
            if (step + 1) % save_every == 0:


                self._compute_and_save_radial_profile(total_density, current_time, *max_loc)

                baryon_density_to_save = None
                total_density_to_save = total_density 

                if hasattr(self.simulation, 'baryonic_matter') and self.simulation.baryonic_matter:
                    shape = (self.simulation.N,) * self.simulation.dim
                    rho_baryons_all = cp.zeros(shape, dtype=cp.float64)
                    rho_sinks_only = cp.zeros(shape, dtype=cp.float64)

                    for sys in self.simulation.baryonic_matter:
                        dens = sys.deposit_to_grid()
                        rho_baryons_all += dens
                        
                        if self._is_sink_system(sys):
                            rho_sinks_only += dens

                    baryon_density_to_save = rho_baryons_all
                    total_density_to_save = total_density + rho_sinks_only
                self.scribe.save_snapshots(
                    wave_functions,
                    current_time=current_time,
                    total_density=total_density_to_save,
                    baryon_density=baryon_density_to_save
                )
                if cosmology is None:
                    save_checkpoint(
                        simulation=self.simulation,
                        wave_functions=wave_functions,
                        scribe=self.scribe,
                        current_step=step + 1,
                        current_time=current_time,
                        save_every=save_every,
                        diagnostics_every=diagnostics_every,
                        wave_snapshot_files=self.scribe.latest_wave_snapshot_files(),
                    )
                    self._last_checkpoint_step = step + 1
                                                
                self.scribe.flush_trajectory_buffer()
                self.scribe.flush_max_locations()

                # Save rotation curves for baryonic components
                self._compute_and_save_rotation_curves(
                    current_time=current_time,
                    nbins=40,
                    rmax=None,
                    zmax_gas=1.0,
                    zmax_stars=2.0
                )

            # Memory cleanup
            # cp.get_default_memory_pool().free_all_blocks()

        # Final state
        total_density = self._compute_total_density(wave_functions)
        final_density_to_save = total_density
        if hasattr(self.simulation, 'baryonic_matter') and self.simulation.baryonic_matter:
            for sys in self.simulation.baryonic_matter:
                if self._is_sink_system(sys):
                    final_density_to_save = final_density_to_save + sys.deposit_to_grid()

        self.scribe.record_max_location(*max_loc, float(current_time))
        self._compute_and_save_radial_profile(total_density, current_time, *max_loc)
        if self.track_particle:
            self.scribe.log_single_particle(current_time, cp.asnumpy(self.simulation.baryonic_matter[0].positions[0]))
        self.scribe.flush_trajectory_buffer()
        self.scribe.flush_max_locations()
        cp.get_default_memory_pool().free_all_blocks()

        # Save final state and finalize
        self.scribe.save_final_state(
            wave_functions,
            self.num_steps,
            save_every,
            total_time=self.total_time,
            total_density=final_density_to_save
        )
        if cosmology is None and self._last_checkpoint_step != self.num_steps:
            save_checkpoint(
                simulation=self.simulation,
                wave_functions=wave_functions,
                scribe=self.scribe,
                current_step=self.num_steps,
                current_time=self.total_time,
                save_every=save_every,
                diagnostics_every=diagnostics_every,
                wave_snapshot_files=self.scribe.latest_wave_snapshot_files(),
            )
            self._last_checkpoint_step = self.num_steps
        self._finalize_evolution()

        return wave_functions

    def _perform_evolution_step(self, wave_functions, total_density, step, save_step):
        """Perform a single evolution step based on the order."""
        evolution_methods = {
            2: self._evolve_order_2,
            4: self._evolve_order_4,
            6: self._evolve_order_6
        }

        if self.order not in evolution_methods:
            raise ValueError(f"Order {self.order} is not supported. Use 2, 4, or 6.")

        self._step = step
        is_first = (step == 0)
        if is_first:
            print("is first")
        is_last = (step == self.num_steps - 1)

        wave_functions = evolution_methods[self.order](wave_functions, total_density, is_first, is_last, save_step)

        # Track the state after the completed step, including the final state.
        if self.save_max_vals:
            completed_density = self._compute_total_density(wave_functions)
            max_val = float(abs(completed_density).max())
            self.scribe.track_max_value(step + 1, max_val)

        return wave_functions

    def _evolve_order_2(self, wave_functions, total_density, is_first, is_last, save_step):
        """Second-order split-step evolution."""

        if getattr(self.simulation, "cosmology", None) is not None and self.simulation.baryonic_matter:
            # A frozen force window cannot represent two distinct K intervals.
            # Synchronize every species at both ends of a fixed KDK step.
            for closing in (False, True):
                if closing:
                    total_density = self._compute_total_density(wave_functions)
                phi, _ = self._kick_all_wave_functions(wave_functions, total_density, not closing, closing)
                grids = self.propagator.compute_force_grids_from_potential(phi, plain=False)
                for system in self.simulation.baryonic_matter:
                    system.velocities += (self.h / 2) * system._interpolate_force_trilinear(*grids.for_particles()[:system.dim])
                    if not closing:
                        system.positions += self.h * system.velocities
                        for axis, (lo, hi) in enumerate(self.simulation.boundaries):
                            system.positions[:, axis] = (system.positions[:, axis] - lo) % (hi - lo) + lo
                        system.invalidate_density_cache()
                if not closing and wave_functions:
                    self._drift_all_wave_functions(wave_functions)
            return wave_functions

        psi_drifted = False
        gravity_fields = None
        if wave_functions:
            # Interior kick pairs are combined into one full kick. Only the
            # opening kick of the first step is halved here; the closing half
            # kick is applied explicitly after the final drift below.
            gravity_fields = self._kick_all_wave_functions(wave_functions, total_density, is_first, False)

        # is there baryonic matter in the sim?
        if self.simulation.baryonic_matter:
            if gravity_fields is None:
                gravity_fields = self._compute_gravity_fields(total_density)
            phi_environment, phi_sink = gravity_fields
            phi_environment = self._baryon_environment(phi_environment)
            phi_total = phi_environment + phi_sink

            forces_environment = self._sink_environment_forces(phi_environment)
            forces_total = self._total_force_grids(phi_total)
            centered = None
            gases = [b for b in self.simulation.baryonic_matter if self._is_gas_system(b)]
            particle_systems = [b for b in self.simulation.baryonic_matter if not self._is_gas_system(b)]
            predict = (getattr(self.simulation, "baryon_time_centered_force", False)
                       and particle_systems and self.simulation.use_gravity)
            # With no particle predictor, preserve the explicit frozen-source option.
            # A wave-only source can still drift before the gas closes its window.
            if predict or (gases and self.simulation.use_gravity and not particle_systems):
                for gas in gases:
                    gas.phi_total = phi_total
                    gas.potential_update = None
                centered = self._time_centered_forces(wave_functions, particle_systems, forces_total, forces_environment,
                                                      is_first, is_last)
                psi_drifted = True
            elif gases:
                self._set_gas_potential(phi_total, total_density, phi_sink)

            for baryons in self.simulation.baryonic_matter:
                if centered is not None and self._is_gas_system(baryons):
                    continue  # gas has already completed both kicks
                if isinstance(baryons, SinkNBody):
                    baryons.drift(
                        dt=self.h * 1.0,
                        potential_grid=forces_environment if centered is None else centered[1],
                        first_step=is_first,
                        last_step=is_last
                    )
                else:
                    baryons.drift(
                        dt=self.h * 1.0,
                        potential_grid=forces_total if centered is None else centered[0],
                        first_step=is_first,
                        last_step=is_last
                    )


        # Drift step (for wave functions if present)
        if wave_functions and not psi_drifted:
            self._drift_all_wave_functions(wave_functions)

        # Final kick for last step
        if is_last and wave_functions:
            total_density = self._compute_total_density(wave_functions)
            self._kick_all_wave_functions(wave_functions, total_density, False, True)
            print("is last")

        return wave_functions

    def _time_centered_forces(self, wave_functions, systems, forces_total, forces_environment, is_first, is_last):
        """Forces for particles and sinks averaged over the step: (force at the start + force at the predicted end) / 2.

        The end force comes from a trial drift with the start force: psi drifts (its density does not depend on the
        baryons, so it can drift first) and the particles move to their trial positions, the gravity fields are rebuilt
        from that density and the particles are put back. Gas and waves advance once. All gas densities are updated before rebuilding gravity.
        Returns (forces for particles, forces for sinks without the sink potential or None)."""
        # With only sinks, the end environment depends solely on the drifted
        # waves. Retain the trial positions when checking the total phase.
        check_phase = not self._phase_warned and self._step % self.PHASE_CHECK_EVERY == 0
        if wave_functions and forces_total is None and forces_environment is not None and not check_phase:
            self._drift_all_wave_functions(wave_functions)
            density = self._compute_total_density(wave_functions)
            phi = self.propagator.compute_gravity_potential(density)
            end_environment = self._sink_environment_forces(self._baryon_environment(phi))
            return None, tuple(0.5 * (a + b) for a, b in zip(forces_environment, end_environment))

        saved = [(s.positions.copy(), s.velocities.copy()) for s in systems]
        try:
            for s in systems:
                s.drift(
                    dt=self.h * 1.0,
                    potential_grid=forces_environment if isinstance(s, SinkNBody) else forces_total,
                    first_step=is_first,
                    last_step=is_last
                )
            if wave_functions:
                self._drift_all_wave_functions(wave_functions)
            windows = [(g, g._begin_gravity_window(self.h, forces_total))
                       for g in self.simulation.baryonic_matter if self._is_gas_system(g)]
            phi_environment, phi_sink = self._compute_gravity_fields(self._compute_total_density(wave_functions))
            phi_environment = self._baryon_environment(phi_environment)
            phi_end = phi_environment + phi_sink
            end_total = self._total_force_grids(phi_end)
            for gas, state in windows:
                gas._finish_gravity_window(self.h, state, end_total, phi_end)
            if not systems:
                return end_total, None
            end_environment = self._sink_environment_forces(phi_environment)
        finally:
            for s, (positions, velocities) in zip(systems, saved):
                s.positions, s.velocities = positions, velocities
                s.invalidate_density_cache()

        centered_total = forces_total.average(end_total) if forces_total is not None else None
        centered_environment = None if forces_environment is None else tuple(
            0.5 * (a + b) for a, b in zip(forces_environment, end_environment))
        return centered_total, centered_environment

    def _evolve_order_4(self, wave_functions, total_density, is_first, is_last, save_step):
        """Fourth-order split-step evolution."""
        steps = [
            ('kick', 'v2'), ('drift', 't2'), ('kick', 'v1'), ('drift', 't1'),
            ('kick', 'v0'), ('drift', 't1'), ('kick', 'v1'), ('drift', 't2'),
            ('kick', 'v2')
        ]

        for i, (operation, coeff_key) in enumerate(steps):
            if operation == 'kick':
                total_density = self._compute_total_density(wave_functions)
                # This composition already contains its complete boundary
                # coefficients, so global first/last-step halving is incorrect.
                first_op = False
                last_op = False

                gravity_fields = None
                if wave_functions:
                    gravity_fields = self._kick_all_wave_functions(wave_functions, total_density, first_op, last_op, coeff_key)

                # Evolve baryons at appropriate kick steps
                if self.simulation.baryonic_matter:
                    time_factor = self.coefficients[coeff_key]

                    if gravity_fields is None:
                        gravity_fields = self._compute_gravity_fields(total_density)
                    phi_environment, phi_sink = gravity_fields
                    phi_environment = self._baryon_environment(phi_environment)
                    phi_total = phi_environment + phi_sink

                    forces_environment = self._sink_environment_forces(phi_environment)
                    forces_total = self._total_force_grids(phi_total)
                    self._set_gas_potential(phi_total, total_density, phi_sink)

                    for baryons in self.simulation.baryonic_matter:
                        if isinstance(baryons, SinkNBody):
                            baryons.drift(
                                dt = self.h * time_factor,
                                potential_grid=forces_environment,
                                first_step = first_op,
                                last_step = last_op
                            )
                        else:
                            baryons.drift(
                                dt = self.h * time_factor,
                                potential_grid=forces_total,
                                first_step = first_op,
                                last_step = last_op
                            )
            else:  # drift
                if wave_functions:
                    self._drift_all_wave_functions(wave_functions, time_factor_key=coeff_key)

        return wave_functions

    def _evolve_order_6(self, wave_functions, total_density, is_first, is_last, save_step):
        """Sixth-order split-step evolution."""
        steps = [
            ('drift', 'v1'), ('kick', 't1'), ('drift', 'v2'), ('kick', 't2'),
            ('drift', 'v3'), ('kick', 't3'), ('drift', 'v4'), ('kick', 't4'),
            ('drift', 'v4'), ('kick', 't3'), ('drift', 'v3'), ('kick', 't2'),
            ('drift', 'v2'), ('kick', 't1'), ('drift', 'v1')
        ]

        kick_indices = [i for i, (op, _) in enumerate(steps) if op == 'kick']

        for i, (operation, coeff_key) in enumerate(steps):
            if operation == 'kick':
                total_density = self._compute_total_density(wave_functions)
                first_op = False
                last_op = False

                gravity_fields = None
                if wave_functions:
                    gravity_fields = self._kick_all_wave_functions(wave_functions, total_density, first_op, last_op, coeff_key)

                # Evolve baryons at appropriate kick steps
                if self.simulation.baryonic_matter:
                    time_factor = self.coefficients[coeff_key]

                    if gravity_fields is None:
                        gravity_fields = self._compute_gravity_fields(total_density)
                    phi_environment, phi_sink = gravity_fields
                    phi_environment = self._baryon_environment(phi_environment)
                    phi_total = phi_environment + phi_sink

                    forces_environment = self._sink_environment_forces(phi_environment)
                    forces_total = self._total_force_grids(phi_total)
                    self._set_gas_potential(phi_total, total_density, phi_sink)

                    for baryons in self.simulation.baryonic_matter:
                        if isinstance(baryons, SinkNBody):
                            baryons.drift(
                                dt=self.h * time_factor,
                                potential_grid=forces_environment,
                                first_step=first_op,
                                last_step=last_op
                            )
                        else:
                            baryons.drift(
                                dt=self.h * time_factor,
                                potential_grid=forces_total,
                                first_step=first_op,
                                last_step=last_op
                            )
            else:  # drift
                if wave_functions:
                    self._drift_all_wave_functions(wave_functions, time_factor_key=coeff_key)

        return wave_functions



    def _total_force_grids(self, phi):
        # Sinks read only the environment. Avoid a forward and three inverse FFTs.
        if all(isinstance(b, SinkNBody) for b in self.simulation.baryonic_matter):
            return None
        return self.propagator.compute_force_grids_from_potential(phi, plain=self._plain_forces_needed())

    def _plain_forces_needed(self):
        """The unfiltered force grids are read by gas only (particles use the filtered ones, sinks the environment grids)."""
        return any(self._is_gas_system(b) for b in self.simulation.baryonic_matter)

    def _sink_environment_forces(self, phi_environment):
        """Forces without the sink potential; only sinks use them, so skip the FFTs otherwise."""
        if not any(isinstance(b, SinkNBody) for b in self.simulation.baryonic_matter):
            return None
        return self.propagator.compute_force_grids_from_potential(phi_environment)

    def _baryon_environment(self, phi_environment):
        """Environment potential for the forces on baryons: gravity + static_potential (psi gets the latter separately)."""
        if self.static_potential_field is None:
            return phi_environment
        return phi_environment + self.static_potential_field

    def _compute_gravity_fields(self, total_density):
        """Fresh fields for one stage; never cached across drifts or accretion."""
        phi_gravity, phi_sink = (self.propagator.compute_gravity_potential(total_density),
                                 self._compute_sink_potential_analytic_kspace())
        if not self._phase_warned and self._step % self.PHASE_CHECK_EVERY == 0 and getattr(self.simulation, "use_gravity", True) \
                and hasattr(self.simulation, "_phase_step_limit") and any(self._is_sink_system(b) for b in (self.simulation.baryonic_matter or [])):
            # check_time_step_restriction sees only the initial state without the sinks: warn once when the phase step gets too large
            phi_total = phi_gravity + phi_sink
            if getattr(self, "static_potential_field", None) is not None:
                phi_total = phi_total + self.static_potential_field
            phi_max = float(cp.abs(phi_total).max())
            limit = 0.5 * self.simulation._phase_step_limit(phi_max)
            if self.h > limit:
                self._phase_warned = True
                print(f"\nWARNING: step {self._step}: the phase step is too large with the sink potential: h = {self.h} > {limit} "
                      f"(max|phi_sink + phi_grav + static| = {phi_max:.3e}); use a smaller h or a larger sink softening.")
        return phi_gravity, phi_sink

    def _kick_all_wave_functions(self, wave_functions, total_density, is_first_step, is_last_step, time_factor_key='full'):
        """Apply kick step to all wave functions with shared density."""
        time_factor = self.coefficients[time_factor_key]
        edge_factor = 0.5 if (is_first_step or is_last_step) else 1.0

        gravity_potential, phi_sink = self._compute_gravity_fields(total_density)
        

        cosmology = getattr(self.simulation, "cosmology", None)
        if cosmology is not None and gravity_potential is not None:
            # Fused interior kicks straddle the drift boundary. Diagnostic
            # closing kicks use the same cursor as a final closing kick.
            left = self._step + (0.5 if is_last_step else -0.5)
            tau0 = self.simulation.tau_i + (self._step if is_first_step else left) * self.h
            width = edge_factor * self.h
            gravity_potential = gravity_potential * float(cosmology[0].K(tau0, tau0 + width) / width)
        dt_step = self.h * time_factor * edge_factor
        has_sinks = any(self._is_sink_system(b) for b in (getattr(self.simulation, "baryonic_matter", None) or []))
        bh_propagator = cp.exp(-1j * phi_sink * dt_step / self.simulation.h_bar_tilde) if has_sinks else None

        # Phase kicks preserve the interaction functional, including the
        # i-SPin invariants. Sample it before damping to avoid dividing by d.
        sponge = getattr(self.simulation, "sponge_potential", None) is not None
        u_before = None
        if sponge and not has_sinks and getattr(self.simulation, "self_int_model", 0):
            u_before = self.propagator.compute_self_interaction_energy(wave_functions)

        dynamic_propagator = None
        for wf in wave_functions:
            # psi enters the dynamic propagator only through the self-interaction: otherwise one array serves all wave functions
            if dynamic_propagator is None or getattr(self.simulation, "self_int_diagonal", False):
                dynamic_propagator = self.propagator.compute_total_propagator(
                    density=total_density, psi=wf.psi,
                    first_step=is_first_step,
                    last_step=is_last_step,
                    time_factor=time_factor,
                    gravity_potential=gravity_potential
                )

            static_key = (time_factor_key, edge_factor)
            if static_key in self.static_propagators:
                static_propagator = self.static_propagators[static_key]
                full_propagator = dynamic_propagator * static_propagator
            else:
                full_propagator = dynamic_propagator

            wf.psi *= full_propagator if bh_propagator is None else full_propagator * bh_propagator

        if getattr(self.simulation, "self_int_model", 0) == 2:       # the vector kick needs all components at once
            self.propagator.apply_ispin_kick(wave_functions, dt_step)

        if sponge:
            self._book_sponge_energy(wave_functions, dt_step, total_density, gravity_potential, u_before)

        return gravity_potential, phi_sink

    def _book_sponge_energy(self, wave_functions, dt, total_density, gravity_potential, u_before=None):
        """Add the energy that the sponge removed from psi in this kick to simulation.E_diss_sponge_total.

        The sponge is the factor d = exp(dt Im(V_s) / h_bar_tilde) <= 1 inside the kick propagator; psi / d reverses only the amplitude damping
        at the final phases (the i-SPin rotation uses the damped density) and the booked energy is E(psi / d) - E(psi), with E = K + W as
        logged in E_total. psi is not changed. Without sinks, include the change in self-interaction energy and evaluate K by one FFT pair per wave
        function, W = 1/2 int rho phi[rho] (+ cross terms) from the density change delta = rho(psi / d) - rho(psi) with
        W(rho_u) - W(rho_p) = int delta phi[rho_u] - 1/2 int delta phi[delta] (rho_u is the density before the damping)."""
        sim = self.simulation
        damping = cp.exp(dt * cp.imag(sim.sponge_potential).astype(cp.float64) / sim.h_bar_tilde)
        if any(self.diagnostics._is_sink_system(b) for b in sim.baryonic_matter):
            e_after = self._grid_energy(wave_functions)
            damped = [wf.psi for wf in wave_functions]
            for wf in wave_functions:
                wf.psi = wf.psi / damping
            e_before = self._grid_energy(wave_functions)
            for wf, psi in zip(wave_functions, damped):
                wf.psi = psi
            sim.E_diss_sponge_total += e_before - e_after
            return

        if self._sponge_k2 is None:
            self._sponge_k2 = sum(k * k for k in sim.k_space)
        dV = float(sim.dV)
        delta = cp.zeros_like(total_density)
        dK = 0.0
        for wf in wave_functions:
            mult2 = float(getattr(wf, "multiplicity", 1)) ** 2             # density is |multiplicity * psi|^2 (as in Diagnostics)
            rho = mult2 * cp.abs(wf.psi) ** 2
            delta += rho / damping ** 2 - rho
            k_after = cp.sum(self._sponge_k2 * cp.abs(cp.fft.fftn(wf.psi)) ** 2)
            k_before = cp.sum(self._sponge_k2 * cp.abs(cp.fft.fftn(wf.psi / damping)) ** 2)
            dK += mult2 * float(k_before - k_after) * 0.5 * sim.h_bar_tilde ** 2 * dV / self._sponge_k2.size
        dW = cp.sum(delta * gravity_potential) - 0.5 * cp.sum(delta * self.propagator.compute_gravity_potential(delta, use_external=False))
        if self.static_potential_field is not None:
            dW = dW + cp.sum(delta * self.static_potential_field)
        loss = dK + float(dW) * dV
        if u_before is not None:
            loss += u_before - self.propagator.compute_self_interaction_energy(wave_functions)
        sim.E_diss_sponge_total += loss

    def _drift_all_wave_functions(self, wave_functions, time_factor_key='full'):
        """Apply drift step to all wave functions."""
        kinetic_propagator = self.kinetic_propagators[time_factor_key]

        for wf in wave_functions:
            wf.drift(kinetic_propagator)
            #wf._dealias_initial_psi(frac=2/3)

    def _compute_total_density(self, wave_functions):
        """Calculate the total density ρ = Σ|ψᵢ|² from all wave functions."""
        shape = (self.simulation.N,) * self.simulation.dim
        total_density = cp.zeros(shape, dtype=cp.float64)

        for wf in wave_functions:
            density_i = wf.calculate_density()
            total_density += density_i

        if hasattr(self.simulation, 'baryonic_matter') and self.simulation.baryonic_matter:

            particle_densities = []
            for baryon_sys in self.simulation.baryonic_matter:
                if self._is_sink_system(baryon_sys):
                    continue  # sinks handled analytically
                if isinstance(baryon_sys, NBody):
                    particle_densities.append(baryon_sys.deposit_to_grid())
                else:
                    total_density += baryon_sys.deposit_to_grid()
            if particle_densities:   # the N-body particles are Gaussian-shaped bodies: filtered once for all components
                total_density += self.propagator.smooth_particle_density(particle_densities)

        return total_density

    @staticmethod
    def _density_max_location(total_density):
        flat_index = int(cp.argmax(total_density).get())
        return tuple(
            int(index)
            for index in np.unravel_index(flat_index, total_density.shape)
        )

    def _log_energy_synchronised(self, wave_functions, total_density, current_time, step):
        """Log the energy for a psi synchronised with the end of the step.

        The order-2 scheme fuses the interior half kicks, so the stored psi lacks the closing half kick; K depends on that phase
        (error O(h) for a flowing state, W does not). The closing half kick is applied to a copy for the logged energy and the stored
        psi is restored, so the evolution is unchanged. Not done after the last step (it already has the closing kick), for orders
        4 and 6, and with a sponge (the kick would damp psi and book sponge energy)."""
        sponge = getattr(self.simulation, "sponge_potential", None) is not None
        if (self.order != 2 or step + 1 >= self.num_steps or not wave_functions or sponge
                or (getattr(self.simulation, "cosmology", None) is not None and self.simulation.baryonic_matter)):
            self.compute_total_energy(wave_functions, total_density, current_time)
            return
        stored = [wf.psi.copy() for wf in wave_functions]
        try:
            self._kick_all_wave_functions(wave_functions, total_density, False, True)
            self.compute_total_energy(wave_functions, total_density, current_time)
        finally:
            for wf, psi in zip(wave_functions, stored):
                wf.psi = psi

    def compute_total_energy(self, wave_functions, total_density, current_time):
        """Calculate diagnostics and keep the existing logging/return interface."""
        values = self.diagnostics.compute_energy(wave_functions, total_density)
        if getattr(self.simulation, "audit_energy_events", False):
            self._audit_sample(values, current_time)
        self.K_flow, self.U_quantum, self.K_baryons = (
            values["K_flow"], values["U_quantum"], values["K_baryons"]
        )
        self.W_self, self.W_static = values["W_self"], values["W_static"]
        self.last_kinetic_energy = self.diagnostics.last_kinetic_energy
        self.scribe.log_energy_detailed(current_time, **{key: float(value) for key, value in values.items() if key != "U_self"})
        if self.log_extra_diagnostics:
            self.scribe.log_extra_diagnostics(float(current_time), self.diagnostics.extra_diagnostics(wave_functions, total_density))
        if self.save_max_vals:                                  # max values go to disk with every energy record, not only at the end
            self.scribe.flush_max_values(
                resolution=int(self.simulation.N),
                spin=self.simulation.spin if getattr(self.simulation, "spin", None) else None,
            )
        return tuple(values[key] for key in
                     ("K_total", "W", "K_flow", "U_quantum", "K_baryons", "W_self", "W_static"))

    def _compute_potential_energy(self, wave_functions, total_density, current_time=None):   # current_time unused
        values = self.diagnostics._compute_potential_energy(wave_functions, total_density)
        self.W_self, self.W_static = values[:2]
        return values

    def _compute_kinetic_energy(self, wave_functions):
        values = self.diagnostics._compute_kinetic_energy(wave_functions)
        self.K_flow, self.U_quantum, self.K_baryons = values
        self.last_kinetic_energy = self.diagnostics.last_kinetic_energy
        return values

    def _compute_and_save_radial_profile(self, total_density, current_time, *center, Nbins=250):
        """center = grid indices of the profile centre, one per dimension."""
        bin_centers, rho_avg = self.diagnostics.compute_radial_profile(total_density, *center, Nbins=Nbins)
        self.scribe.save_radial_density_profile(bin_centers, rho_avg, current_time)

    def _calculate_coefficients_and_propagators(self):
        """Calculate coefficients and pre-compute static propagators."""
        if self.order == 2:
            self.coefficients = {'full': 1.0}
            potential_coeffs = [('full', 1.0)]
            kinetic_coeffs = [('full', 1.0)]

        elif self.order == 4:
            v1 = (121.0 / 3924.0) * (12.0 - cp.sqrt(471.0))
            w = cp.sqrt(3.0 - 12.0 * v1 + 9 * v1 * v1)
            t2 = 0.25 * (1.0 - cp.sqrt((9.0 * v1 - 4.0 + 2 * w) / (3.0 * v1)))
            t1 = 0.5 - t2
            v2 = (1.0 / 6.0) - 4 * v1 * t1 * t1
            v0 = 1.0 - 2.0 * (v1 + v2)

            self.coefficients = {'v0': v0, 'v1': v1, 'v2': v2, 't1': t1, 't2': t2}
            potential_coeffs = [('v0', v0), ('v1', v1), ('v2', v2)]
            kinetic_coeffs = [('t1', t1), ('t2', t2)]

        elif self.order == 6:
            w1, w2, w3 = -0.117767998417887e1, 0.235573213359357e0, 0.784513610477560e0
            w0 = 1 - 2 * (w1 + w2 + w3)

            v1, v2, v3, v4 = w3 / 2, (w2 + w3) / 2, (w1 + w2) / 2, (w0 + w1) / 2
            t1, t2, t3, t4 = w3, w2, w1, w0

            self.coefficients = {
                'v1': v1, 'v2': v2, 'v3': v3, 'v4': v4,
                't1': t1, 't2': t2, 't3': t3, 't4': t4
            }
            potential_coeffs = [('t1', t1), ('t2', t2), ('t3', t3), ('t4', t4)]
            kinetic_coeffs = [('v1', v1), ('v2', v2), ('v3', v3), ('v4', v4)]

        else:
            raise ValueError(f"Order {self.order} not supported. Use 2, 4, or 6.")

        # Pre-calculate static propagators (the half kick of the edge factor 0.5 exists only in order 2)
        self.static_propagators = {}
        if self.simulation.static_potential is not None:
            for label, factor in potential_coeffs:
                for edge_factor in ((1.0, 0.5) if self.order == 2 else (1.0,)):
                    self.static_propagators[(label, edge_factor)] = (
                        self.propagator.compute_static_potential_propagator(
                            self.simulation.static_potential,
                            time_factor=factor * edge_factor,
                        )
                    )


        # Pre-calculate kinetic propagators
        self.kinetic_propagators = {}
        for label, factor in kinetic_coeffs:
            self.kinetic_propagators[label] = self.propagator.compute_kinetic_propagator(
                time_factor=factor
            )

    def _finalize_evolution(self):
        """Cleanup and finalize evolution process."""
        # Save metadata
        self.scribe.save_metadata(
            self.num_steps,
            self.h,
            self.total_time,
            self.order,
            self.num_wave_functions,
        )

        # Save energy log
        self.scribe.save_energy_log()

        # Handle max values if enabled
        if self.save_max_vals:
            self.scribe.save_max_values(
                resolution=int(self.simulation.N),
                spin=self.simulation.spin if getattr(self.simulation, "spin", None) else None
            )

        self.scribe.save_run_config(status="completed", current_step=self.num_steps)

        failed = self.scribe.write_errors + self.diagnostics.rotation_errors
        if failed:
            print(f"WARNING: {failed} write/diagnostic error(s) were skipped during this run (energy.csv, snapshots or rotation curves may be incomplete); see the [Scribe]/[Diagnostics] messages above")
        print("Evolution completed successfully")
        print(f"Saved times are {self.scribe.accessible_times}")
        cp.get_default_memory_pool().free_all_blocks()

    def get_wave_function_at_time(self, time, wf_index=None):
        """
        Retrieve wave function(s) at a given time.

        Parameters:
            time (float): The time at which to retrieve the wave function values
            wf_index (int, optional): Index of specific wave function.
                                    If None, returns sum of all wave functions.

        Returns:
            cp.ndarray: The wave function (or sum) at the given time
        """
        return self.scribe.get_wave_function_at_time(
            time,
            wf_index=wf_index,
            num_wave_functions=self.num_wave_functions
        )


    def enable_sink_particle_formation(
            self,
            density_threshold=None,
            consecutive_steps=1,
            check_interval=10,
            source="both",
            enable_gas_sinks=False,
            gas_density_threshold=None,
            gas_consecutive_steps=1,
            gas_check_interval=10,
            gas_r_acc_cells=2,
            include_uldm=False,
            federrath_checks=False,
            dynamic_threshold=False,
            federrath_thermal_factor=None,
            **kwargs
    ):
        """
        Enable dynamic sink formation during evolution (one criterion for particles, gas and ULDM together).

        A sink forms in a cell where the total density (particles and/or gas according to `source`, plus the ULDM density if
        include_uldm, default False: ULDM density then also counts in the gas that the sink consumes) stays above the threshold
        for `consecutive_steps` checks. The threshold is density_threshold; if it is
        None, gas_density_threshold (the automatic Truelove value from Simulation_Class._resolve_sink_thresholds, or a value
        given by the user). The sink consumes the particles and the gas within gas_r_acc_cells cells (see
        check_and_create_sinks). enable_gas_sinks, gas_consecutive_steps and gas_check_interval are kept only so that old
        configurations still load; they are ignored.
        """
        if getattr(self.simulation, "cosmology", None) is not None:
            raise UnsupportedCombinationError("cosmology + sinks", "comoving mode has no sinks")
        from schronos.Classes.Nbody_classes.Sink_N_Body import SinkFormationTracker

        if self.simulation.dim != 3:
            raise ValueError("Sink formation is implemented only for dim = 3")
        grid_shape = (self.simulation.N,) * self.simulation.dim

        if source not in ["baryons", "gas", "both"]:
            raise ValueError(f"source must be 'baryons', 'gas', or 'both', got '{source}'")

        self.sink_density_threshold = density_threshold if density_threshold is not None else gas_density_threshold
        self.sink_tracker = SinkFormationTracker(grid_shape, consecutive_steps_required=consecutive_steps)
        self.enable_sink_formation = True
        self.sink_consecutive_steps = consecutive_steps
        self.sink_check_interval = check_interval
        self.sink_source = source
        self.sink_include_uldm = bool(include_uldm)
        self.sink_federrath = bool(federrath_checks)
        # thermal term of the bound check: None = ideal gas P / (gamma - 1) per volume (default); a number f = f * P is an explicit
        # heuristic pressure-support proxy for gas that emulates an isothermal flow (f = 3/2 in the Boss & Bodenheimer regression test),
        # not Federrath et al.'s expression
        self.sink_federrath_thermal_factor = federrath_thermal_factor
        # dynamic Truelove threshold: recomputed at every check from the local gas sound speed and the particle velocity
        # dispersion (an explicit density_threshold always wins)
        self.sink_dynamic_threshold = bool(dynamic_threshold) and density_threshold is None
        self.sink_NJ = int(kwargs.get("baryon_NJ", kwargs.get("gas_NJ", 4)))
        self.sink_speed_floor = max(float(kwargs.get("baryon_sigma_floor") or 0.0), float(kwargs.get("gas_cs_floor") or 0.0))
        self.gas_r_acc_cells = gas_r_acc_cells

        restored = getattr(self.simulation, "_restart_sink_tracker", None)       # counters of a resumed run (checkpointing.py)
        if restored is not None and tuple(restored.shape) == tuple(grid_shape):
            self.sink_tracker.threshold_counter = cp.asarray(restored, dtype=cp.int32)

        print("Sink formation enabled:")
        print(f"  - Source: {source}" + (" + ULDM density" if self.sink_include_uldm else ""))
        print(f"  - Density threshold: {self.sink_density_threshold}")
        print(f"  - Consecutive steps required: {consecutive_steps}")
        print(f"  - Check interval: {check_interval} steps")
        print(f"  - Accretion radius: {gas_r_acc_cells} cells")

    def _dynamic_sink_threshold(self):
        """Truelove threshold grid pi c^2 / (G (N_J dx)^2) with c^2 = max(local gas gamma P / rho, particle sigma^2, floor^2);
        infinite where there is neither gas nor particles. None if no speed is known (the static threshold is used then)."""
        sim = self.simulation
        shape = (sim.N,) * sim.dim
        c2 = cp.zeros(shape, dtype=cp.float64)
        for system in sim.baryonic_matter:
            if self._is_gas_system(system):
                v2 = system.vx ** 2 + system.vy ** 2 + system.vz ** 2
                pressure = cp.maximum((system.gamma - 1.0) * (system.E - 0.5 * system.rho * v2), 0.0)
                c2 = cp.maximum(c2, system.gamma * pressure / cp.maximum(system.rho, 1.0e-300))
        sigma = sim._estimate_baryon_sigma_1d()
        has_matter = c2 > 0.0
        if sigma is not None or self.sink_speed_floor > 0.0:
            has_matter = cp.ones(shape, dtype=bool)
        if sigma is not None:
            c2 = cp.maximum(c2, sigma ** 2)
        c2 = cp.maximum(c2, self.sink_speed_floor ** 2)
        if not float(c2.max()) > 0.0:
            return None
        threshold = cp.pi * c2 / (float(sim.G) * (self.sink_NJ * float(min(sim.dx))) ** 2)
        return cp.where(has_matter, threshold, cp.inf)

    def _check_and_form_sinks(self, step, wave_functions=None):
        """
        Check for sink formation conditions and create sinks if needed (check_and_create_sinks; the new sinks are merged
        into a single SinkNBody system via SinkNBody.merge_or_create).
        """
        if not getattr(self, "enable_sink_formation", False):
            return False

        if step % getattr(self, "sink_check_interval", 1) != 0:
            return False

        # two audit events (sim.audit_energy_events): the formation, then the merging that follows it (snapshot in between)
        if not self._audit_event("formation", lambda: self._form_sinks(wave_functions), wave_functions):
            return False

        # Merge close sinks after formation (optional)
        merge_cells = self.simulation._sink_cfg.get("merge_r_cells", 2)
        merge_interval = self.simulation._sink_cfg.get("merge_interval", 10)
        if (step % merge_interval) == 0 and self.sink_system.N > 1:
            n_merge, dE = self._audit_event("merging_after_formation", lambda: self.sink_system.merge_close_sinks(
                r_merge_cells=merge_cells, bound_check=True, v_factor=1.0), wave_functions, changed=lambda result: result[0])
            if n_merge > 0:
                print(f"  [SINK MERGE] merged {n_merge} pairs, dE_diss={dE:.3e}")

        return True

    def _form_sinks(self, wave_functions=None):
        """The formation part of _check_and_form_sinks (density criterion, new sinks, merge_or_create). True if sinks were created."""
        uldm_density = None
        if self.sink_include_uldm and wave_functions:
            uldm_density = sum(wf.calculate_density() for wf in wave_functions)

        threshold = self.sink_density_threshold
        if self.sink_dynamic_threshold:
            dynamic = self._dynamic_sink_threshold()
            if dynamic is not None:
                threshold = dynamic

        new_sinks_data = check_and_create_sinks(
            simulation=self.simulation,
            sink_tracker=self.sink_tracker,
            density_threshold=threshold,
            aggregation_radius=float(self.gas_r_acc_cells) * float(min(self.simulation.dx)),
            source=self.sink_source,
            extra_density=uldm_density,
            federrath=self.sink_federrath,
            federrath_thermal_factor=self.sink_federrath_thermal_factor,
        )
        if new_sinks_data is None:
            return False

        self.sink_system = SinkNBody.merge_or_create(
            existing_sink_system=getattr(self, "sink_system", None),
            new_sinks_data=new_sinks_data,
            simulation=self.simulation,
        )
        if self.sink_system not in self.simulation.baryonic_matter:
            self.simulation.baryonic_matter.append(self.sink_system)
        print(f"  Total sinks now: {self.sink_system.N}")
        return True

    def _perform_sink_merging(self):
        """Merge bound sinks closer than sim.sink_merge_radius (sinks are not in the density, nothing else changes)."""
        r_merge = getattr(self.simulation, "sink_merge_radius", None)
        for system in self.simulation.baryonic_matter:
            if isinstance(system, SinkNBody) and system.N > 1:
                n_merged, dE = system.merge_close_sinks(r_merge=r_merge)
                if n_merged:
                    print(f"  [SINK MERGE] merged {n_merged} pair(s), {system.N} sink(s) left, E_diss = {dE:.3e}")
                return n_merged
        return 0

    def _perform_sink_accretion(self, wave_functions=None):
        """
        Perform sink accretion on all baryonic systems.
        wave_functions: used only by the ULDM absorption (sim.sink_accretion_uldm), see SinkNBody.accrete_from_uldm.
        CHANGE: Added detailed logging for both baryon and gas accretion.
        """
        if self.sink_system is None or self.sink_system.N == 0:
            return

        # Separate baryonic and gas systems
        baryon_systems = []
        gas_systems = []

        for b in self.simulation.baryonic_matter:
            if isinstance(b, type(self.sink_system)):  # Skip sinks
                continue
            if self._is_gas_system(b):
                gas_systems.append(b)
            elif isinstance(b, NBody):  # Particle-based baryons (by class, not by having an attribute N)
                baryon_systems.append(b)
        
        # === ACCRETE FROM BARYONS ===
        if baryon_systems:
            # Track initial state
            initial_baryon_count = sum(b.N for b in baryon_systems)
            initial_baryon_mass = sum(b.N * b.m_particle for b in baryon_systems)

            n_accreted = self._audit_event("capture_particles", lambda: self.sink_system.accrete_from_baryons(baryon_systems), wave_functions)

            if n_accreted > 0:
                final_baryon_count = sum(b.N for b in baryon_systems)
                final_baryon_mass = sum(b.N * b.m_particle for b in baryon_systems)

                mass_accreted = initial_baryon_mass - final_baryon_mass

                '''
                print(f"  [BARYON ACCRETION]")
                print(f"    Particles accreted: {n_accreted}")
                print(f"    Mass accreted: {mass_accreted:.6e} Msun")
                print(f"    ΔE_diss,kin: {self.sink_system.E_diss_kin_last:.6e}")
                print(f"    E_diss,kin_total: {self.sink_system.E_diss_kin_total:.6e}")
                print(f"    Remaining baryons: {final_baryon_count}")
                '''



        # === ACCRETE FROM GAS ===
        if gas_systems:
            for gas in gas_systems:
                # Track initial state

                initial_gas_mass = float(cp.sum(gas.rho) * self.simulation.dV)
                initial_gas_momentum = gas.total_momentum()

                # Perform gas accretion
                mass_accreted_gas = self._audit_event("capture_gas", lambda: self.sink_system.accrete_from_gas(
                    gas, dt=self.h,
                    sound_speed=None if self.sink_system.bondi_local else getattr(gas, "cs", None)   # local mode takes c_s from the gas
                ), wave_functions)

                if mass_accreted_gas > 0:
                    final_gas_mass = float(cp.sum(gas.rho) * self.simulation.dV)
                    final_gas_momentum = gas.total_momentum()

                    delta_mass = initial_gas_mass - final_gas_mass
                    delta_momentum = tuple(i - f for i, f in zip(initial_gas_momentum, final_gas_momentum))

                    '''
                    print(f"  [GAS ACCRETION]")
                    print(f"    Mass accreted: {delta_mass:.6e} Msun")
                    print(
                        f"    Δ Momentum: ({delta_momentum[0]:.3e}, {delta_momentum[1]:.3e}, {delta_momentum[2]:.3e})")
                    print(f"    Remaining gas mass: {final_gas_mass:.6e} Msun")
                    '''
                    

        # === ACCRETE ULDM (only with sim.sink_accretion_uldm) ===
        if getattr(self.simulation, "sink_accretion_uldm", False) and wave_functions:
            def absorb():
                e_before = self._grid_energy(wave_functions)
                absorbed = self.sink_system.accrete_from_uldm(wave_functions, dt=self.h)
                self.sink_system.E_diss_uldm_total += e_before - self._grid_energy(wave_functions)   # booked as dissipated
                return absorbed

            self._audit_event("uldm_absorption", absorb, wave_functions, ledger_kind="measured_prepost_diagnostic_change")

        # Drain reservoir (common for all sources)
        audit = getattr(self.simulation, "audit_energy_events", False)
        self._audit_event("reservoir_drain", lambda: self.sink_system.drain_reservoir(self.h, report_transfer=audit), wave_functions)

    # ---- optional per-event energy audit (sim.audit_energy_events = True; default off, nothing is computed or written then) ----
    AUDIT_COLUMNS = ["step", "order", "event", "ledger_kind", "dN_particles", "dM_particles", "dM_gas", "dM_bh", "dM_res", "dM_pending",
                     "dM_psi", "dK_sink", "dK_nonsink_baryons", "dK_waves", "dW_grid_self", "dW_sink_self", "dW_cross", "dW_static", "dU_self", "dU_iso",
                     "dE_mech", "dE_ledger", "sum", "dL_form", "dL_kin", "dL_merge", "dL_uldm", "dL_sponge",
                     "dE_gas_radiated", "dE_gas_guard"]

    def _audit_snapshot(self, wave_functions):
        """Mechanical energy (K + W + U_iso with W = grid self + sink self + cross + static + U_self, split into its parts), masses and ledger entries
        of the whole simulation right now (the parts add up to what compute_energy reports as K_total + W + U_iso)."""
        wfs = wave_functions or []
        values = self.diagnostics.compute_energy(wfs, self._compute_total_density(wfs))
        W_grid, W_sink_self, W_cross = (float(w) for w in self.diagnostics.W_parts)
        sink = self.sink_system
        has = sink is not None and sink.N > 0
        K_sink = float(sink.kinetic_energy()) if has else 0.0
        particles = [b for b in self.simulation.baryonic_matter
                     if not isinstance(b, SinkNBody) and not self._is_gas_system(b) and isinstance(b, NBody)]
        gases = [b for b in self.simulation.baryonic_matter if self._is_gas_system(b)]
        pend = lambda name: float(cp.sum(getattr(sink, name))) if has and hasattr(sink, name) else 0.0
        led = lambda name: float(getattr(sink, name, 0.0)) if has else 0.0
        return dict(N_particles=sum(b.N for b in particles), M_particles=sum(b.N * b.m_particle for b in particles),
                    M_gas=sum(float(cp.sum(g.rho)) * float(self.simulation.dV) for g in gases),
                    M_bh=float(cp.sum(sink.mass_bh)) if has else 0.0, M_res=float(cp.sum(sink.mass_res)) if has else 0.0,
                    M_pending=pend("mass_bh_pending") + pend("mass_res_pending"),
                    M_psi=sum(float(cp.sum(w.calculate_density())) * float(self.simulation.dV) for w in wfs),
                    K_sink=K_sink, K_nonsink_baryons=float(values["K_baryons"]) - K_sink, K_waves=float(values["K_flow"] + values["U_quantum"]),
                    W_grid_self=W_grid, W_sink_self=W_sink_self, W_cross=W_cross, W_static=float(values["W_static"]), U_self=float(values["U_self"]), U_iso=float(values["U_iso"]),
                    L_form=led("E_diss_formation_total"), L_kin=led("E_diss_kin_total"), L_merge=led("E_diss_merge_total"),
                    L_uldm=led("E_diss_uldm_total"), L_sponge=float(getattr(self.simulation, "E_diss_sponge_total", 0.0)))

    def _audit_path(self):
        """energy_events.csv, or energy_events_2.csv, _3, ... when the existing file has another header (a resumed run whose file was
        written by an older column layout): an existing file is never appended to under a header that does not match its columns."""
        import csv
        path = getattr(self, "_audit_file", None)
        if path is not None:
            return path
        directory, index = self.scribe.snapshot_directory, 1
        while True:
            path = os.path.join(directory, "energy_events.csv" if index == 1 else f"energy_events_{index}.csv")
            if not os.path.exists(path) or os.path.getsize(path) == 0:
                break
            with open(path, newline="") as handle:
                if next(csv.reader(handle), None) == self.AUDIT_COLUMNS:
                    break
            index += 1
        self._audit_file = path
        return path

    def _audit_write(self, row):
        import csv
        path = self._audit_path()
        new = not os.path.exists(path) or os.path.getsize(path) == 0
        with open(path, "a", newline="") as handle:
            writer = csv.writer(handle)
            if new:
                writer.writerow(self.AUDIT_COLUMNS)
            writer.writerow([format(row.get(c, ""), ".17g") if isinstance(row.get(c, ""), float) else row.get(c, "") for c in self.AUDIT_COLUMNS])

    def _audit_event(self, label, call, wave_functions=None, ledger_kind="modeled", changed=bool):
        """Run call() and log a row if its result indicates a transfer, formation or merger: the signed change
        of every mechanical-energy part and of every ledger entry caused by this call (dE_mech, dE_ledger and their sum). Physics and
        the ledger are untouched; the energy change of time stepping between the events is not here (see _audit_sample)."""
        if not getattr(self.simulation, "audit_energy_events", False):
            return call()
        before = getattr(self, "_audit_cache", None)
        if before is None:
            before = self._audit_snapshot(wave_functions)
        result = call()
        if not changed(result):
            self._audit_cache = before
            return result
        after = self._audit_snapshot(wave_functions)
        self._audit_cache = after
        row = {c: after[k] - before[k] for c, k in (("dN_particles", "N_particles"), ("dM_particles", "M_particles"), ("dM_gas", "M_gas"),
               ("dM_bh", "M_bh"), ("dM_res", "M_res"), ("dM_pending", "M_pending"), ("dM_psi", "M_psi"), ("dK_sink", "K_sink"),
               ("dK_nonsink_baryons", "K_nonsink_baryons"), ("dK_waves", "K_waves"), ("dW_grid_self", "W_grid_self"),
               ("dW_sink_self", "W_sink_self"), ("dW_cross", "W_cross"), ("dW_static", "W_static"), ("dU_self", "U_self"), ("dU_iso", "U_iso"), ("dL_form", "L_form"), ("dL_kin", "L_kin"),
               ("dL_merge", "L_merge"), ("dL_uldm", "L_uldm"), ("dL_sponge", "L_sponge"))}
        # These transfers already measure a cellwise loss, which can disappear in a difference of global totals.
        if label == "capture_gas":
            row["dM_gas"] = -float(result)
        if label == "uldm_absorption":
            row["dM_psi"] = -self.sink_system.uldm_last_report["dM_field"]
        row["dE_mech"] = sum(row[c] for c in ("dK_sink", "dK_nonsink_baryons", "dK_waves", "dW_grid_self", "dW_sink_self", "dW_cross", "dW_static", "dU_self", "dU_iso"))
        row["dE_ledger"] = sum(row[c] for c in ("dL_form", "dL_kin", "dL_merge", "dL_uldm", "dL_sponge"))
        row["sum"] = row["dE_mech"] + row["dE_ledger"]
        self._audit_order = getattr(self, "_audit_order", 0) + 1
        row.update(step=getattr(self, "_audit_step", -1), order=self._audit_order, event=label, ledger_kind=ledger_kind)
        acc = getattr(self, "_audit_acc", (0.0, 0.0))
        self._audit_acc = (acc[0] + row["dE_mech"], acc[1] + row["dE_ledger"])
        self._audit_write(row)
        return result

    def _audit_sample(self, values, current_time):
        """At every logged energy sample: the change of K + W + U_iso and of E_diss since the previous sample that the logged events
        do not account for (row "between_events"). Report known sponge and gas terms alongside the residual without adjusting it."""
        mech, ledger = float(values["K_total"] + values["W"] + values["U_iso"]), float(values["E_diss"])
        gas = [b for b in self.simulation.baryonic_matter if self._is_gas_system(b)]
        sponge = float(getattr(self.simulation, "E_diss_sponge_total", 0.0))
        radiated = sum(float(b.E_radiated) for b in gas)
        guard = sum(float(b.E_guard_injected) for b in gas)
        last = getattr(self, "_audit_last_sample", None)
        acc = getattr(self, "_audit_acc", (0.0, 0.0))
        self._audit_last_sample, self._audit_acc = (mech, ledger, sponge, radiated, guard), (0.0, 0.0)
        if last is None:
            return
        row = dict(step=int(round(current_time / self.h)), order=0, event="between_events", ledger_kind="residual since the previous energy sample",
                   dE_mech=mech - last[0] - acc[0], dE_ledger=ledger - last[1] - acc[1],
                   dL_sponge=sponge - last[2], dE_gas_radiated=radiated - last[3], dE_gas_guard=guard - last[4])
        row["sum"] = row["dE_mech"] + row["dE_ledger"]
        self._audit_write(row)

    def _grid_energy(self, wave_functions):
        """K + W + U_iso of everything on the grid (what E_total logs), for the energy bookkeeping of the ULDM absorption."""
        values = self.diagnostics.compute_energy(wave_functions, self._compute_total_density(wave_functions))
        return float(values["K_total"] + values["W"] + values["U_iso"])

    def _is_sink_system(self, sys):
        return sys.__class__.__name__.lower().startswith("sink")

    def _compute_sink_potential_analytic_kspace(self):
        """
        Periodic analytic sink potential via k-space phase factors.
        Returns phi_sink(x) on the grid (cupy array).
        """
        # collect sink systems
        sink_systems = []
        if getattr(self.simulation, "baryonic_matter", None):
            for sys in self.simulation.baryonic_matter:
                if self._is_sink_system(sys):
                    sink_systems.append(sys)

        if not sink_systems or not getattr(self.simulation, "use_gravity", True):     # use_gravity=False: no gravity of the sinks either
            shape = (self.simulation.N,) * self.simulation.dim
            return cp.zeros(shape, dtype=cp.float64)

        # k-space grids from simulation (already used in your FFT Poisson)
        kx, ky, kz = (list(self.propagator.k_space) + [0.0, 0.0])[:3]  # cupy arrays from Simulation.create_k_space(); 0 for missing axes (dim < 3)
        if self._sink_k_cache is None:
            k2 = kx*kx + ky*ky + kz*kz
            self._sink_k_cache = (k2, cp.sqrt(k2), cp.where(k2 == 0, 1.0, k2))
        k2, k, denominator = self._sink_k_cache

        # cell volume for scaling: your density grid integrates with sum(rho)*dV
        #dV = float(np.prod(self.simulation.dx))

        phi_k_total = cp.zeros_like(k2, dtype=cp.complex128)

        for sink_sys in sink_systems:
            eps_bh = float(getattr(sink_sys, "softening_bh", min(self.simulation.dx)))
            eps_cusp = float(
                getattr(sink_sys, "softening_cusp", getattr(sink_sys, "capture_radius", 3.0 * min(self.simulation.dx))))

            extended = getattr(sink_sys, "smooth_force", False)
            for eps in (eps_bh, eps_cusp):
                key = (eps, extended)
                if key not in self._sink_soft_cache:
                    self._sink_soft_cache[key] = (extended_sink_spectrum(k2, eps) if extended
                                                  else cp.exp(-0.5 * (k * eps) ** 2))
            soft_bh = self._sink_soft_cache[eps_bh, extended]
            soft_cusp = self._sink_soft_cache[eps_cusp, extended]

            if isinstance(sink_sys, SinkNBody) and self.simulation.dim == 3:
                density = sink_sys._density_spectrum(soft_bh, soft_cusp)
            else:
                # Generic sink sources may have fewer axes and no batched 3D operator.
                density = cp.zeros_like(phi_k_total)
                for pos, mb, mr in zip(sink_sys.positions, sink_sys.mass_bh, sink_sys.mass_res):
                    angle = sum(kd * (pos[d] - float(bounds[0])) for d, (kd, bounds) in
                                enumerate(zip(self.propagator.k_space, self.simulation.boundaries)))
                    density += cp.exp(-1j * angle) * (mb * soft_bh + mr * soft_cusp) / self.simulation.dV
            # Zero mode is removed below. Avoid dividing by zero at the origin.
            phi_k_total += (-4.0 * cp.pi * self.propagator.G) * density / denominator

        phi_k_total[(0,) * phi_k_total.ndim] = 0.0 + 0.0j       # k = 0 is the single zero of k2 on the full FFT grid
        phi_sink = cp.fft.ifftn(phi_k_total).real.astype(cp.float64)
        return phi_sink

    def _compute_and_save_rotation_curves(self, current_time, nbins=40, rmax=None, zmax_gas=1.0, zmax_stars=2.0):
        if self.simulation.dim != 3:   # rotation curves are defined only in 3D (see RotationCurves)
            return
        for values in self.diagnostics.compute_rotation_curves(nbins, rmax, zmax_gas, zmax_stars):
            self.scribe.save_rotation_curve(time=current_time, **values)

    def _is_gas_system(self, sys):
        """Check if a baryonic system is a gas system."""
        return sys.__class__.__name__.lower() == "fluid"

    def _set_gas_potential(self, phi_total, total_density, phi_sink):
        """Give gas the potential its drift uses (so its gravity work matches its mass flux) and a
        way to refresh it after the gas density has changed (so the potential is not frozen)."""
        def potential_update(d_rho):
            phi = self._baryon_environment(self.propagator.compute_gravity_potential(total_density + d_rho)) + phi_sink
            return self.propagator.compute_force_grids_from_potential(phi), phi

        for sys in self.simulation.baryonic_matter:
            if self._is_gas_system(sys):
                sys.phi_total = phi_total
                sys.potential_update = potential_update
