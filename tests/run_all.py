"""Run the registered regression and physical validation checks without pytest."""

import argparse
import importlib.util
import os
import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent

# Keep the original execution order for the no-argument runner used by SLURM.
CHECKS = (
    ('regression', 'other/test_diagnostics_gas_internal_energy_once.py',
     'gas internal energy counted once'),
    ('validation', 'gas/test_gas_gravity_energy.py',
     'gas gravity energy'),
    ('validation', 'gas/test_gas_gravity_work_conservation.py',
     'gas gravity work balances dW'),
    ('validation', 'gas/test_gas_gravity_centering.py',
     'gas gravity time convergence, energy and restart'),
    ('regression', 'gas/test_gas_internal_energy_positive.py',
     'gas internal energy stays positive'),
    ('regression', 'gas/test_gas_multidim_timestep.py',
     'multidimensional gas timestep'),
    ('regression', 'gas/test_gas_vacuum_cell_velocity.py',
     'emptied cells keep no momentum'),
    ('regression', 'gas/test_gas_vacuum_hole_between_flows.py',
     'vacuum hole between diverging flows'),
    ('regression', 'gas/test_gas_adaptive_substeps.py',
     'gas substeps follow the CFL estimate'),
    ('regression', 'gas/test_gas_constructor_inputs.py',
     'Fluid constructor: input copies, validation, isinstance, rotation-curve signature'),
    ('validation', 'gas/test_gas_sod_shock_tube.py',
     'Sod shock tube vs exact solution'),
    ('validation', 'gas/test_gas_free_fall_collapse.py',
     'cold sphere free-fall collapse'),
    ('validation', 'gas/test_gas_jeans_instability.py',
     'Jeans instability vs linear theory'),
    ('validation', 'gas/test_gas_hydro_sod_multidim.py',
     'Sod 2D along axes and diagonal'),
    ('validation', 'gas/test_gas_hydro_sedov.py',
     'Sedov-Taylor blast wave 2D/3D'),
    ('validation', 'gas/test_gas_hydro_isotropy_3d.py',
     '3D isotropy, spherical Sod'),
    ('regression', 'gas/test_gas_numerics_options.py',
     'gas numerics switches (old scheme bitwise, HLLC contact, alternation)'),
    ('validation', 'ULDM/optics/test_optics_gaussian_beam.py',
     'Gaussian beam diffraction vs the exact beam (1D slab, 2D)'),
    ('validation', 'ULDM/optics/test_optics_thin_lens.py',
     'Thin lens: focus position and waist vs ABCD'),
    ('validation', 'ULDM/optics/test_optics_talbot.py',
     'Talbot self-imaging of a grating'),
    ('validation', 'ULDM/optics/test_optics_fresnel_slit.py',
     'Fresnel diffraction of a smooth slit vs Fresnel integrals'),
    ('validation', 'ULDM/optics/test_optics_coupler.py',
     'Directional coupler power transfer vs supermode splitting'),
    ('validation', 'ULDM/optics/test_optics_kerr_soliton.py',
     'Kerr bright spatial soliton propagates unchanged'),
    ('validation', 'ULDM/test_poisson_isolated.py',
     'Isolated Poisson: analytic potentials, periodic-image error removed'),
    ('validation', 'ULDM/test_isolated_gravity_dynamics.py',
     'Isolated gravity: stationary soliton and pair attraction'),
    ('regression', 'sink/test_sink_gravity_single_count.py',
     'single-count sink gravity'),
    ('regression', 'sink/test_sink_potential_position.py',
     'sink potential centred on the sink'),
    ('regression', 'sink/test_sink_gas_accretion_energy.py',
     'accretion removes energy with mass'),
    ('validation', 'particle/test_particle_kepler_orbit.py',
     'particle integrator on a circular orbit around a sink'),
    ('regression', 'particle/test_particle_nbody_baryons.py',
     'NBody / Baryons: drift, cache, validation, initial conditions'),
    ('regression', 'particle/test_particle_dim_agnostic.py',
     'NBody / Baryons for dim = 1, 2, 3 (CIC, drift, initial conditions, 2D with a wave function)'),
    ('validation', 'sink/test_sink_force_vs_analytic.py',
     'sink force on the grid vs analytic formula'),
    ('validation', 'particle/test_particle_breathing_soliton.py',
     'particle in a breathing soliton converges in h (frozen force)'),
    ('validation', 'particle/test_particle_time_centered_force.py',
     'time-centred force: second order in h in a breathing soliton'),
    ('validation', 'sink/test_sink_oscillation_in_soliton.py',
     'sink oscillates through a soliton'),
    ('validation', 'sink/test_sink_binary_kepler.py',
     'two sinks attract each other (circular binary)'),
    ('regression', 'sink/test_sink_merging.py',
     'sink merging (periodic edge, softened bound check, energy, flag)'),
    ('regression', 'sink/test_sink_formation.py',
     'automatic sink formation (particles and gas)'),
    ('validation', 'sink/test_boss_bodenheimer.py',
     'Boss & Bodenheimer: m = 2 collapse forms two sinks'),
    ('regression', 'sink/test_sink_bondi_local.py',
     'Bondi-Hoyle accretion with local cs and v_rel'),
    ('regression', 'sink/test_sink_force_smoothing.py',
     'sink force smoothing gives action = reaction with psi'),
    ('validation', 'sink/test_sink_pair_smoothed.py',
     'smoothed sinks attract with s^2 = 2 eps^2 (force and energy)'),
    ('regression', 'sink/test_sink_validation.py',
     'sink input validation, array ownership, irreversible-process guards'),
    ('regression', 'sink/test_sink_gas_accretion_conservation.py',
     'gas accretion allocates shared cells conservatively'),
    ('regression', 'sink/test_sink_pair_kernel.py',
     'softened pair force: stable kernel, third law, energy derivative'),
    ('validation', 'sink/test_sink_pair_periodic.py',
     'periodic mean-density approximation of the pair force (measured)'),
    ('validation', 'sink/test_sink_force_balance.py',
     'reservoir-aware force smoothing and momentum balance'),
    ('regression', 'sink/test_sink_merging_model.py',
     'merging: shared energy model, binding criterion, limits'),
    ('regression', 'sink/test_sink_particle_accretion.py',
     'particle accretion: minimum image, eligible sink, conservation'),
    ('regression', 'sink/test_sink_uldm_accretion.py',
     'ULDM absorption into sinks (plane wave, energy booking, evolve)'),
    ('regression', 'sink/test_sink_uldm_absorption_model.py',
     'ULDM absorption model: summed rates, Hui closure, kernel, fields'),
    ('regression', 'sink/test_sink_formation_geometry.py',
     'sink formation geometry, floor, overlap, validation'),
    ('regression', 'sink/test_sink_uldm_transaction.py',
     'ULDM absorption: transaction, exact mass / momentum accounting, pending mass'),
    ('regression', 'sink/test_sink_reservoir_pending.py',
     'reservoir drain moves represented and pending mass'),
    ('regression', 'sink/test_sink_default_cusp.py',
     'default reservoir width equals BH width; explicit value and checkpoint kept'),
    ('regression', 'other/test_sponge_multiplicity.py',
     'sponge energy uses the multiplicity convention'),
    ('regression', 'other/test_energy_event_audit.py',
     'per-event energy audit (energy_events.csv)'),
    ('regression', 'other/test_energy_event_audit_merge.py',
     'energy audit: formation and the following merger are two rows'),
    ('regression', 'sink/test_sink_gas_accretion_invalid.py',
     'gas accretion: invalid cells, overflow, vacuum'),
    ('regression', 'sink/test_sink_gas_accretion_overflow.py',
     'gas accretion: aggregated and post-allocation overflow, represented loss'),
    ('regression', 'sink/test_sink_pending_accretion.py',
     'sink accretion and merger preserve compensated state'),
    ('regression', 'sink/test_sink_source_operator.py',
     'sink gravity: source operator and energy gradient'),
    ('regression', 'sink/test_sink_formation_candidates.py',
     'sink formation: a rejected candidate does not hide a valid neighbour'),
    ('regression', 'sink/test_sink_single_system.py',
     'exactly one SinkNBody per simulation'),
    ('regression', 'other/test_checkpoint_sink_state.py',
     'sink state in checkpoints: per-instance settings, pending, tracker, legacy, resume'),
    ('regression', 'particle/test_particle_force_grids_lazy.py',
     'unfiltered force grids are built only when gas reads them'),
    ('regression', 'particle/test_particle_isolated_gravity.py',
     'isolated Poisson solver with particles: sign, radial / transverse error, self-force, pair symmetry'),
    ('regression', 'other/test_restart_bitwise.py',
     'restart of a deterministic configuration (psi + sink) is bitwise identical to the uninterrupted run'),
    ('regression', 'other/test_restart_particles.py',
     'checkpoint round trip bitwise; restart with N-body particles within the scatter of uninterrupted runs'),
    ('regression', 'gas/test_gas_checkpoint_restart.py',
     'gas checkpoint and restart'),
    ('regression', 'gas/test_gas_legacy_checkpoint_name.py',
     'legacy NBodyGas checkpoint loads as Fluid'),
    ('regression', 'other/test_max_values_during_run.py',
     'max_values.csv is written during the run'),
    ('regression', 'other/test_time_step_strict.py',
     'strict_time_step raises above the stability limit'),
    ('validation', 'other/test_cosmology_friedmann.py',
     'Cosmology: Friedmann clocks and growth'),
    ('validation', 'particle/test_cosmology_particles.py',
     'Cosmology: particle and mixed growth'),
    ('validation', 'ULDM/test_cosmology_wave.py',
     'Cosmology: homogeneous box and linear wave growth'),
    ('regression', 'other/test_cosmology_adaptive.py',
     'Cosmology: adaptive step, restart and limits'),
    ('validation', 'other/test_cosmology_particle_convergence.py',
     'Cosmology: particle growth converges to the unfiltered linear theory as N^-2'),
    ('validation', 'ULDM/test_lho_analytic.py',
     'LHO 1D/2D/3D against the exact oscillator, analytic helpers vs textbook'),
    ('regression', 'other/test_self_int_default.py',
     'self_int is off by default'),
    ('regression', 'ULDM/test_selfint_models.py',
     'self-interaction switch: models, aliases, deprecated interface, units'),
    ('validation', 'ULDM/test_selfint_kerr.py',
     'self-interaction kerr: phase, Bogoliubov, soliton, collision'),
    ('regression', 'ULDM/test_selfint_ispin.py',
     'self-interaction ispin: exact vector kick, scalar reduction, symmetries'),
    ('validation', 'ULDM/test_selfint_conservation.py',
     'self-interaction: conservation, energy ledger, convergence orders'),
    ('regression', 'other/test_output_root.py',
     'output_root, checkpoint, resume, new segment'),
    ('regression', 'other/test_checkpoint_snapshot_reuse.py',
     'checkpoint refers to the psi snapshot (no second copy)'),
    ('regression', 'other/test_sim_class_inputs.py',
     'Simulation_Class inputs: errors, int params, num_steps, sponge default, CuPy grids, gaussian'),
    ('regression', 'other/test_sim_class_validation.py',
     'Simulation_Class validation: positive parameters, boundaries, units, current_time'),
    ('validation', 'other/test_sponge_energy.py',
     'sponge energy is booked in E_diss (E_tot_cons holds, resume keeps it)'),
    ('validation', 'other/test_energy_log_synchronised.py',
     'logged E_total is evaluated for the synchronised psi (O(h^2) drift)'),
    ('regression', 'other/test_diagnostics_kinetic_multiplicity.py',
     'kinetic energy scales as multiplicity^2'),
    ('regression', 'other/test_diagnostics_kinetic_parseval.py',
     'kinetic energy by Parseval equals the gradient form'),
    ('regression', 'other/test_diagnostics_dim_agnostic.py',
     'evolution loop and diagnostics in 1D, 2D, 3D (energy, momentum, centre of mass, profile, gas)'),
    ('regression', 'other/test_opt_host_sync.py',
     'Poisson zero mode by index, sink potential without host syncs'),
    ('regression', 'particle/test_particle_interpolation_equivalence.py',
     'force interpolation kernel equals the original'),
    ('regression', 'particle/test_particle_cic_force_balance.py',
     'periodic CIC self-force and total internal force'),
    ('regression', 'particle/test_particle_filter_force.py',
     'Gaussian-shaped particles: no wrong-sign axial pair force, symmetry, reciprocity'),
    ('regression', 'particle/test_particle_deposit_equivalence.py',
     'CIC deposit kernel equals scatter_add'),
    ('regression', 'sink/test_sink_reciprocal_cache.py',
     'sink environment acceleration with cached spectra'),
    ('regression', 'sink/test_sink_trial_drift_skip.py',
     'psi + sinks: skipped trial drift of the sinks equals the full predictor bitwise'),
    ('regression', 'sink/test_sink_zero_mass_no_warning.py',
     'sink environment acceleration of a zero-mass sink raises no warning'),
    ('regression', 'other/test_static_potential_baryons.py',
     'static_potential acts on particles, sinks, gas and is stored in checkpoints'),
    ('regression', 'other/test_checkpoint_switches.py',
     'class-level switches are stored in checkpoints'),
    ('regression', 'other/test_soliton_profile_cwd.py',
     'soliton profile is rescaled independently of the working directory'),
    ('regression', 'other/test_ispin_basis_guard.py',
     'i-SPin refused for spherical-basis spin >= 1 fields'),
    ('regression', 'other/test_checkpoint_extras.py',
     'static_potential stored once per run, E_diss_uldm_total stored'),
    ('regression', 'other/test_sink_config_validation.py',
     'sink_formation keys are validated, missing threshold warns'),
    ('regression', 'other/test_time_step_gravity.py',
     'time-step check includes gravity of the initial state'),
    ('regression', 'other/test_evolution_output_files.py',
     'evolve output files: trajectory, max_locations, headers after resume, profile centre'),
)

# These checks report explicit completion; a missing result is not a pass.
REQUIRED = {
    "other/test_sponge_nonlinear.py": "Sponge energy including nonlinear interactions",
    "sink/test_absorption_integral.py": "Integrated absorption versus SI flux and scheduled time",
    "other/test_propagator_rfft.py": "Real FFT gravity versus analytic and full FFT fields",
    "other/test_gravity_couplings.py": "Absolute gravity and coupled response matrix",
    "ULDM/test_sp_refinement.py": "Complex field and density convergence in time and space",
    "sink/test_independent_energy.py": "Independent event energy and closed oscillator drift",
    "sink/test_periodic_sink_vector.py": "Periodic sink force magnitude and direction",
    "ULDM/test_uldm_jeans.py": "Quantum Jeans growth and oscillation rates",
    "gas/test_gas_hydro_advection.py": "Hydro advection and conservation in 1D to 3D",
    "sink/test_sink_uldm_hui_vs_analytic.py": "Hui absorption versus analytic rates in SI",
}

CHECKS += tuple(("validation", path, label) for path, label in REQUIRED.items())
ADAPTIVE = "other/test_cosmology_adaptive.py"
CASES = ("limits", "wave", "particles", "fixed", "wave-restart", "particle-restart", "mixed-restart")


def run_case(path, check, case=None):
    result = check(case) if case is not None else check()
    if result in ("SKIP", "INCONCLUSIVE", "BENCHMARK") or result is False:
        raise RuntimeError(f"{path} {case or ''}: {result}")
    if case is not None and result != "PASS":
        raise RuntimeError(f"INCONCLUSIVE: no result for {path} {case}")
    if path in REQUIRED or path in {"sink/test_sink_force_balance.py", "sink/test_sink_pair_kernel.py",
                                    "other/test_restart_particles.py"}:
        if result is not True:
            raise RuntimeError(f"INCONCLUSIVE: missing completion from {path}")


def load_check(relative_path):
    path = TESTS_DIR / relative_path
    # The ULDM and other directories both have a test_lho_analytic.py.
    name = "test_lho_analytic_nd" if relative_path == "ULDM/test_lho_analytic.py" else path.stem
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name].main


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("all", "regression", "validation"), default="all")
    parser.add_argument("--list", action="store_true", help="list selected checks without loading CuPy")
    args = parser.parse_args()
    checks = [entry for entry in CHECKS if args.suite in ("all", entry[0])]

    if args.list:
        for suite, path, label in checks:
            print(f"{suite:10} tests/{path} - {label}")
        return

    if not __debug__:
        parser.error("Tests require assertions. Disable -O and PYTHONOPTIMIZE.")
    if args.suite != "regression":
        missing = REQUIRED.keys() - {path for _, path, _ in checks}
        if missing:
            parser.error(f"Missing required checks: {sorted(missing)}")
    expected = sum(len(CASES) if path == ADAPTIVE else 1 for _, path, _ in checks)
    print(f"Expected {expected} cases in {len(checks)} scripts")
    completed = 0

    # Tests use data paths relative to the repository and import helpers by name.
    os.chdir(TESTS_DIR.parent)
    for directory in sorted(TESTS_DIR.iterdir()):
        if directory.is_dir() and directory.name != "spin":
            sys.path.insert(0, str(directory))
    sys.path.insert(0, str(TESTS_DIR / "ULDM" / "optics"))

    for _, path, label in checks:
        print(f"\n--- {label} ---")
        check = load_check(path)
        for case in CASES if path == ADAPTIVE else (None,):
            try:
                run_case(path, check, case)
            except Exception:
                print(f"FAILED {path} {case or ''} after {completed}/{expected} completed cases")
                raise
            completed += 1

    print(f"Completed {completed}/{expected} cases in {len(checks)} scripts")
    if completed != expected:
        raise RuntimeError("INCONCLUSIVE: incomplete suite")
    if args.suite == "all":
        print("\nALL TESTS PASSED")
    else:
        print(f"\nALL {args.suite.upper()} TESTS PASSED")


if __name__ == "__main__":
    main()
