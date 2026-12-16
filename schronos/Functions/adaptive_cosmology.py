"""Adaptive comoving KDK and its step-boundary checkpoint loop."""
import csv
from pathlib import Path

import cupy as cp
from tqdm import tqdm

from schronos.Errors.Errors import UnsupportedCombinationError
from schronos.Functions.checkpointing import save_checkpoint


def _particle_forces(prop, phi, particles):
    grids = prop.compute_force_grids_from_potential(phi, plain=False).for_particles()
    return [body._interpolate_force_trilinear(*grids[:body.dim]) for body in particles]


def _max_norm(vectors):
    return max((float(cp.max(cp.linalg.norm(v, axis=1))) for v in vectors if len(v)), default=0.)


def evolve_adaptive(ev, waves, save_every, start_step, diagnostics_every):
    sim, prop, scribe = ev.simulation, ev.propagator, ev.scribe
    particles = sim.baryonic_matter
    if (sim.order_of_evolution != 2 or sim.poisson_boundary != "periodic" or sim.use_sponge
            or sim.static_potential is not None or sim.use_self_int
            or any(ev._is_gas_system(body) or ev._is_sink_system(body) for body in particles)):
        raise UnsupportedCombinationError("adaptive cosmology + order != 2, isolated gravity, sponge, static potential, self-interaction, gas or sinks", "only periodic order-2 waves and collisionless particles")
    if start_step != len(sim.adaptive_history) or bool(start_step) != sim.is_restart:
        raise ValueError("Adaptive evolution must start fresh or at its loaded checkpoint")
    bg, ai, af = sim.cosmology
    tau = sim.adaptive_tau
    target = float(bg.tau(af))
    save_every, diagnostics_every = max(1, int(save_every)), max(1, int(diagnostics_every))
    ev.num_wave_functions = len(waves)
    sim._run_schedule = {"start_step": start_step, "save_every": save_every,
                         "diagnostics_every": diagnostics_every}
    if getattr(sim, "_adaptive_output_directory", None) is None:
        scribe.setup_directories(len(waves))
    else:
        folder = Path(sim._adaptive_output_directory)
        if any(folder.iterdir()):
            raise ValueError("Adaptive restart output directory must be empty")
        scribe.snapshot_directory = str(folder)
        scribe.wave_values = [[] for _ in waves]
        scribe.energy_path = str(folder / "energy.csv")
        scribe.max_locations_path = str(folder / "max_locations.txt")
        scribe.trajectory_path = str(folder / "particle_trajectory.csv")
        scribe.rotation_curve_path = str(folder / "rotational_velocity.dat")
        scribe.max_vals_filename = str(folder / "max_values.csv")
        scribe.write_missing_headers()
    scribe.save_run_config(status="running", current_step=start_step)

    density = ev._compute_total_density(waves)
    phi = prop.compute_gravity_potential(density)
    forces = _particle_forces(prop, phi, particles) if particles else []
    t0 = tau - sim.tau_i
    if start_step:
        scribe.accessible_times.clear()
        scribe.save_snapshots(waves, t0, total_density=density, step=start_step)
    else:
        scribe.save_initial_states(waves, total_density=density)
    ev.compute_total_energy(waves, density, t0)
    if sim.save_max_vals:
        scribe.track_max_value(start_step, float(cp.max(density)))

    dx = min(sim.dx)
    hbt = sim.h_bar_tilde if waves else None
    # Keep one spatial exponent and build one complex128 array per step.
    kinetic_exponent = -0.5j * hbt * sum(k**2 for k in sim.k_space) if waves else None
    step = start_step
    with (Path(scribe.snapshot_directory) / "cosmology.csv").open("w", newline="") as stream:
        clock = csv.writer(stream)
        clock.writerow(("step", "tau", "a", "t", "h", "limiter"))
        initial_a = float(bg.a_tau(tau)) if start_step else ai
        clock.writerow((step, tau, initial_a, bg.t(initial_a), "", ""))
        bar = tqdm(desc="Adaptive comoving run", unit="step", initial=start_step)   # total step count is not known in advance
        while tau < target:
            end, limiter = sim.adaptive.next_step(
                bg, tau, target, af, dx, hbt=hbt, phi=float(cp.max(cp.abs(phi))) if waves else 0.,
                speed=_max_norm(body.velocities for body in particles), acceleration=_max_norm(forces),
            )
            h = end - tau
            midpoint = tau + h / 2
            opening, closing = float(bg.K(tau, midpoint)), float(bg.K(midpoint, end))
            if waves:
                kick = cp.exp((-1j * opening / hbt) * phi)
                drift = cp.exp(kinetic_exponent * h)
                for wave in waves:
                    wave.psi *= kick
                    wave.drift(drift)
            for body, force in zip(particles, forces):
                body.velocities += opening * force
                body.positions += h * body.velocities
                for axis, (lo, hi) in enumerate(sim.boundaries):
                    body.positions[:, axis] = (body.positions[:, axis] - lo) % (hi - lo) + lo
                body.invalidate_density_cache()
            density = ev._compute_total_density(waves)
            phi = prop.compute_gravity_potential(density)
            forces = _particle_forces(prop, phi, particles) if particles else []
            for body, force in zip(particles, forces):
                body.velocities += closing * force
            if waves:
                kick = cp.exp((-1j * closing / hbt) * phi)
                for wave in waves:
                    wave.psi *= kick
                # A restart reconstructs phi from the synchronized psi. Do the
                # same in the uninterrupted run to retain its exact roundoff.
                density = ev._compute_total_density(waves)
                phi = prop.compute_gravity_potential(density)
                forces = _particle_forces(prop, phi, particles) if particles else []

            step += 1
            tau = end
            sim.adaptive_tau = tau
            sim.adaptive_history.append(h)
            a = af if tau == target else float(bg.a_tau(tau))
            sim.adaptive_scale_time = (a, float(bg.t(a)))
            elapsed = tau - sim.tau_i
            clock.writerow((step, tau, *sim.adaptive_scale_time, h, limiter))
            bar.update(1)
            bar.set_postfix(a=f"{a:.4f}", target_a=af, limit=limiter)
            if sim.save_max_vals:
                scribe.track_max_value(step, float(cp.max(density)))
            if step % diagnostics_every == 0 or tau == target:
                ev.compute_total_energy(waves, density, elapsed)
            if step % save_every == 0 or tau == target:
                scribe.save_snapshots(waves, elapsed, total_density=density, step=step,
                                      baryon_density=sum(b.deposit_to_grid() for b in particles) if particles else None)
                stream.flush()
                save_checkpoint(sim, waves, scribe, step, elapsed, save_every, diagnostics_every,
                                wave_snapshot_files=scribe.latest_wave_snapshot_files())

    bar.close()
    sim.num_steps = ev.num_steps = step
    ev.h = "adaptive"
    ev._finalize_evolution()
    return waves
