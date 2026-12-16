"""Diagnostics calculated from the current simulation state; writing stays in Scribe."""

import cupy as cp
import numpy as np
from schronos.Classes.Rotation_Curve_Class import RotationCurves

# Lower edge of the first non-zero radial bin [simulation length units]; fixed, not scaled with the grid spacing.
RADIAL_PROFILE_R_MIN = 0.003

class Diagnostics:
    def __init__(self, simulation, propagator, sink_potential):
        """Keep live state references and a provider for the current sink potential."""
        self.simulation = simulation
        self.propagator = propagator
        self.sink_potential = sink_potential
        self.last_kinetic_energy = 0
        # True: the sink-sink energy W_s_self is the analytic Gaussian pair sum (SinkNBody.potential_energy_analytic) instead of
        # the grid integral, which depends on the sub-cell position of the sinks (CIC deposit). Always used with smooth_force.
        self.analytic_sink_energy = False
        self.rotation_curves = RotationCurves(simulation)
        self.rotation_errors = 0   # rotation curves that failed and were skipped (the run continues)

    def compute_energy(self, wave_functions, total_density, current_time=None):   # current_time is unused, kept for old callers
        """Return energy components; Evolution passes them to Scribe.

        What E_diss and E_tot_cons = K + W + U_iso + E_diss are (and are not): E_diss is the SIGNED sum of the energy jumps that the
        irreversible processes book, not only physically radiated energy. Sponge: energy removed from psi. Gas / particle capture and
        sink formation: kinetic energy lost in the inelastic merge plus the thermal energy of the removed gas. Sink merging: the
        change of kinetic + analytic sink-sink potential energy. ULDM absorption: the whole change of K + W + U_iso (includes the
        kinetic energy of the sinks and the gravitational energy of the moved mass), so E_tot_cons is conserved across it by
        construction and is not a test of energy conservation of the absorption; the booked value may be negative.
        Reservoir draining books the change of the sink-sink analytic potential energy (only if softening_cusp != softening_bh);
        its grid and static-potential parts, and the gravitational energy changes of gas / particle capture and formation, stay
        outside the ledger. Merging books the analytic gravitational energy change within the sink system. Its changes in interaction with the grid and
        the static potential remain outside the ledger. Gas cooling and energy-floor injection have their own gas counters.
        E_tot_cons can therefore jump at these events and drift between them."""
        K_flow, U_quantum, K_baryons = self._compute_kinetic_energy(wave_functions)
        K_total = K_flow + U_quantum + K_baryons

        W_self, W_static, W_total = self._compute_potential_energy(wave_functions, total_density)
        U_self = 0.0
        if getattr(self.simulation, "self_int_model", 0):    # logged W then contains U_self (W_self and W_static stay as they are)
            U_self = self.propagator.compute_self_interaction_energy(wave_functions)
            W_total = W_total + U_self

        U_iso_total = 0.0
        E_diss_total = float(getattr(self.simulation, 'E_diss_sponge_total', 0.0))

        if hasattr(self.simulation, 'baryonic_matter') and self.simulation.baryonic_matter:
            for sys in self.simulation.baryonic_matter:
                if self._is_sink_system(sys):
                    # assume these are cumulative totals
                    E_diss_total += float(getattr(sys, 'E_diss_kin_total', 0.0))
                    E_diss_total += float(getattr(sys, 'E_diss_formation_total', 0.0))
                    E_diss_total += float(getattr(sys, 'E_diss_merge_total', 0.0))
                    E_diss_total += float(getattr(sys, 'E_diss_uldm_total', 0.0))

            for sys in self.simulation.baryonic_matter:
                if self._is_gas_system(sys):
                    if hasattr(sys, "internal_energy"):
                        U_iso_total += float(sys.internal_energy())

        return {
            "K_total": K_total, "W": W_total, "U_iso": U_iso_total,
            "K_flow": K_flow, "U_quantum": U_quantum, "K_baryons": K_baryons,
            "W_self": W_self, "W_static": W_static, "U_self": U_self, "E_diss": E_diss_total,
        }

    def _compute_potential_energy(self, wave_functions, total_density, current_time=None):   # wave_functions, current_time unused (old callers)
        """
        Compute potential energy with the existing normalization and cross-terms.
        rho_w denotes all supplied non-sink density; rho_s is deposited sink density.

        W = 1/2 ∫ rho_w * phi_w dV
          + 1/2 ∫ rho_s * phi_s dV
          + 1/2 ∫ (rho_w * phi_s + rho_s * phi_w) dV
          +     ∫ (rho_w + rho_s) * phi_static dV  (if any)
        """
        dV = float(self.simulation.dV)

        rho_w = total_density  # Waves and non-sink baryons, as supplied by Evolution.
        phi_w = self.propagator.compute_gravity_potential(rho_w, use_external=False)  # W of the supplied density, not of an external one
        sink_systems = [s for s in (getattr(self.simulation, "baryonic_matter", None) or []) if self._is_sink_system(s)]
        W_w_self = 0.5 * cp.sum(rho_w * phi_w) * dV
        if sink_systems:
            phi_s = self.sink_potential()  # analytic sinks (all sinks)

            # sinks deposited on grid (for energy integrals)
            rho_s = cp.zeros_like(rho_w)
            for sys in sink_systems:
                # The extended density matches the Fourier source for the grid-sink term.
                # The analytic sink-sink term below uses the convolution of the two Gaussian profiles.
                if getattr(sys, "smooth_force", False):
                    rho_s += sys.deposit_to_grid_smoothed()
                else:
                    rho_s += sys.deposit_to_grid()

            if self.analytic_sink_energy or any(getattr(s, "smooth_force", False) for s in sink_systems):
                W_s_self = sum(s.potential_energy_analytic() for s in sink_systems)
            else:
                W_s_self = 0.5 * cp.sum(rho_s * phi_s) * dV
            W_cross = 0.5 * (cp.sum(rho_w * phi_s) + cp.sum(rho_s * phi_w)) * dV
            rho_all = rho_w + rho_s
            if not self.simulation.use_gravity:  # no gravity: no sink self or cross energy (rho_s still feels the static potential)
                W_s_self = W_cross = 0.0
        else:  # no sinks: W_s_self and W_cross are exactly 0
            W_s_self = W_cross = 0.0
            rho_all = rho_w

        W_static = 0.0
        if self.simulation.static_potential is not None:
            # time independent: Evolution evaluates it once (the real part of the same call)
            evolution = getattr(self.simulation, "evolution", None)
            phi_static = None
            if getattr(evolution, "_static_potential_source", None) is self.simulation.static_potential:   # not replaced since Evolution made the field
                phi_static = getattr(evolution, "static_potential_field", None)
            if phi_static is None:
                phi_static = cp.real(self.simulation.static_potential(self.simulation))
            W_static = cp.sum(rho_all * phi_static) * dV

        W_total = cp.real(W_w_self + W_s_self + W_cross + W_static)

        self.W_parts = (W_w_self, W_s_self, W_cross)  # grid self-energy, sink-sink energy, grid-sink cross energy (per-event energy audit)
        self.W_self = cp.real(W_w_self + W_s_self + W_cross)  # pokud chceš mít "self" jako všechno bez static
        self.W_static = cp.real(W_static)

        return self.W_self, self.W_static, W_total

    def _compute_kinetic_energy(self, wave_functions):
        """Compute kinetic energy: flow + quantum (waves) + baryons."""
        dx = np.prod(self.simulation.dx)
        k_space = self.simulation.k_space

        K_flow_total = 0.0
        U_quantum_total = 0.0

        # --- wavefunctions ---
        for wf in wave_functions:
            rho = wf.calculate_density()  # |ψ|²
            sqrt_rho = cp.sqrt(rho + 1e-30)  # Add small value to avoid division by zero

            # sum_x |grad f|^2 = sum_k k^2 |FFT f|^2 / N_cells (Parseval, grad f = iFFT(ik FFT f)): 2 FFTs instead of 8
            psi_k = cp.fft.fftn(getattr(wf, 'multiplicity', 1) * wf.psi)   # density is |multiplicity*psi|^2, so K carries multiplicity^2
            sqrt_rho_k = cp.fft.fftn(sqrt_rho)
            k2 = sum(k_space[dim] ** 2 for dim in range(self.simulation.dim))
            n_cells = float(rho.size)
            grad_psi_sum = cp.sum(k2 * cp.abs(psi_k) ** 2) / n_cells
            grad_sqrt_rho_sum = cp.sum(k2 * cp.abs(sqrt_rho_k) ** 2) / n_cells

            # U_quantum = (ℏ²/2m) ∫ |∇√ρ|² dV
            U_quantum = 0.5 * self.simulation.h_bar_tilde ** 2 * grad_sqrt_rho_sum * dx

            # K_total_this_wf = (ℏ²/2m) ∫ |∇ψ|² dV
            K_total_this_wf = 0.5 * self.simulation.h_bar_tilde ** 2 * grad_psi_sum * dx
            K_flow = K_total_this_wf - U_quantum

            K_flow_total += K_flow
            U_quantum_total += U_quantum

        # --- baryons: ½ m v² summed over ALL particles in ALL systems ---
        K_baryons = 0.0
        if getattr(self.simulation, 'baryonic_matter', None):
            for baryons in self.simulation.baryonic_matter:
                if hasattr(baryons, "kinetic_energy"):
                    K_baryons += baryons.kinetic_energy()

        # Store for possible simple logging
        self.K_flow = K_flow_total
        self.U_quantum = U_quantum_total
        self.K_baryons = K_baryons
        self.last_kinetic_energy = K_flow_total + U_quantum_total + K_baryons

        return K_flow_total, U_quantum_total, K_baryons

    def compute_radial_profile(self, total_density, *center, Nbins=250):
        """Return (bin_centers, rho_avg): the radially averaged density profile around the cell `center` (one grid index per
        dimension; spherical average in 3D, circular in 2D, |x| in 1D). Does not save."""
        BoxSize = [b[1] - b[0] for b in self.simulation.boundaries]
        rho = total_density

        r_squared = None
        for axis, grid in enumerate(self.simulation.grids):
            grid = cp.asarray(grid)
            # Compute shifted periodic coordinates
            Delta = grid - grid[tuple(center)]
            Delta -= cp.copysign(BoxSize[axis], Delta) * (cp.abs(Delta) > BoxSize[axis] / 2)
            r_squared = Delta ** 2 if r_squared is None else r_squared + Delta ** 2   # left to right: Dx^2 + Dy^2 + Dz^2 in 3D

        r = cp.sqrt(r_squared)

        # Transfer to CPU
        r_cpu = cp.asnumpy(r).ravel()
        rho_cpu = cp.asnumpy(rho).ravel()

        # Create radial bins
        max_radius = 0.95 * 0.5 * min(BoxSize)
        bins = np.concatenate(([0.0], np.geomspace(RADIAL_PROFILE_R_MIN, max_radius, Nbins)))

        # Compute mean density per bin in one pass: bin i holds bins[i] < r <= bins[i + 1]
        index = np.searchsorted(bins, r_cpu) - 1
        index[r_cpu == 0.0] = 0   # the centre cell itself (r = 0) belongs to the first bin
        inside = (index >= 0) & (index < Nbins)
        counts = np.bincount(index[inside], minlength=Nbins)
        sums = np.bincount(index[inside], weights=rho_cpu[inside], minlength=Nbins)
        filled = counts > 0
        bin_centers = (0.5 * (bins[:-1] + bins[1:]))[filled]
        rho_avg = sums[filled] / counts[filled]

        return bin_centers, rho_avg

    # --- optional diagnostics (not part of compute_energy; called on request or by Evolution.log_extra_diagnostics) ---

    def center_of_mass(self, density):
        """Centre of mass of a density grid, one coordinate per dimension (list of floats), in the periodic box.

        The periodic image is found with a circular mean per axis, then the offsets from it are unwrapped (as in RotationCurves),
        so a body that crosses the box edge keeps a sensible centre. Meaningful for a compact density (smaller than half a box)."""
        total = cp.sum(density)
        centre = []
        for axis, grid in enumerate(self.simulation.grids):
            lower, box = self.simulation.boundaries[axis][0], self.simulation.boundaries[axis][1] - self.simulation.boundaries[axis][0]
            grid = cp.asarray(grid)
            moment = cp.sum(density * cp.exp(2j * cp.pi * (grid - lower) / box)) / total
            seed = lower + cp.mod(cp.angle(moment), 2 * cp.pi) * box / (2 * cp.pi)
            offset = cp.mod(grid - seed + box / 2, box) - box / 2
            centre.append(float(lower + cp.mod(seed + cp.sum(density * offset) / total - lower, box)))
        return centre

    def momentum_wave(self, wave_functions):
        """Total momentum P_d = h_bar_tilde * integral Im(conj(psi) d_d psi) dV (mass x velocity; mass density |psi|^2), summed over
        the wave functions, list of dim floats. Evaluated spectrally: P_d = h_bar_tilde dV / N_cells * sum_k k_d |psi_k|^2 (Parseval)."""
        momentum = [0.0] * self.simulation.dim
        for wf in wave_functions:
            psi_k = cp.fft.fftn(getattr(wf, 'multiplicity', 1) * cp.asarray(wf.psi))   # density is |multiplicity*psi|^2 (as in the kinetic energy)
            weight = cp.abs(psi_k) ** 2
            for axis in range(self.simulation.dim):
                momentum[axis] += float(cp.sum(self.simulation.k_space[axis] * weight)) / weight.size
        return [self.simulation.h_bar_tilde * float(self.simulation.dV) * p for p in momentum]

    def angular_momentum_wave(self, wave_functions, origin=None):
        """Angular momentum L = integral r x j dV of the wave functions about `origin` (default: coordinate origin), j = h_bar_tilde
        Im(conj(psi) grad psi). dim = 2: the scalar L_z = integral (x j_y - y j_x) dV; dim = 3: list [L_x, L_y, L_z]. The periodic box
        has no true angular momentum: meaningful only for a compact body that stays away from the box edge."""
        dim = self.simulation.dim
        if dim not in (2, 3):
            raise ValueError("angular momentum is defined for dim = 2 or 3")
        origin = [0.0] * dim if origin is None else origin
        r = [cp.asarray(g) - origin[axis] for axis, g in enumerate(self.simulation.grids)]
        L = [0.0] * 3
        for wf in wave_functions:
            psi = getattr(wf, 'multiplicity', 1) * cp.asarray(wf.psi)
            psi_k = cp.fft.fftn(psi)
            j = [self.simulation.h_bar_tilde * cp.imag(cp.conj(psi) * cp.fft.ifftn(1j * self.simulation.k_space[axis] * psi_k))
                 for axis in range(dim)]
            if dim == 2:
                L[2] += float(cp.sum(r[0] * j[1] - r[1] * j[0]))
            else:
                L[0] += float(cp.sum(r[1] * j[2] - r[2] * j[1]))
                L[1] += float(cp.sum(r[2] * j[0] - r[0] * j[2]))
                L[2] += float(cp.sum(r[0] * j[1] - r[1] * j[0]))
        dV = float(self.simulation.dV)
        return L[2] * dV if dim == 2 else [component * dV for component in L]

    def extra_diagnostics(self, wave_functions, total_density):
        """Flat dict of the optional diagnostics for the log file: centre of mass of total_density (com_x, ...), wave momentum
        (P_x, ...) and, for dim >= 2, the angular momentum (L_z in 2D; L_x, L_y, L_z in 3D)."""
        dim = self.simulation.dim
        axes = "xyz"[:dim]
        values = {f"com_{a}": c for a, c in zip(axes, self.center_of_mass(total_density))}
        values.update({f"P_{a}": p for a, p in zip(axes, self.momentum_wave(wave_functions))})
        if dim == 2:
            values["L_z"] = self.angular_momentum_wave(wave_functions)
        elif dim == 3:
            values.update(dict(zip(("L_x", "L_y", "L_z"), self.angular_momentum_wave(wave_functions))))
        return values

    def compute_rotation_curves(self, nbins=40, rmax=None, zmax_gas=1.0, zmax_stars=2.0,
                                mass_fraction=0.5):
        """Find each component's own frame and yield its GPU-computed rotation curve."""
        components = self.simulation.baryonic_matter
        names = [getattr(component, "name", f"baryons_{i}") for i, component in enumerate(components)]
        for i, component in enumerate(components):
            if self._is_sink_system(component):
                continue
            name = names[i] if names.count(names[i]) == 1 else f"{names[i]}_{i}"
            try:
                if self._is_gas_system(component):
                    data = self.rotation_curves.gas_data(component)
                    zmax = zmax_gas
                elif hasattr(component, "positions") and hasattr(component, "m_particle"):
                    data = self.rotation_curves.baryon_data(component)
                    zmax = zmax_stars
                else:
                    continue
                R, vphi, sigma, weights, frame = self.rotation_curves.calculate(
                    data, nbins, rmax, zmax, mass_fraction
                )
                yield dict(component_name=name, R_centers=R, vphi_mean=vphi,
                           vphi_std=sigma, weights=weights, frame=frame)
            except Exception as error:
                self.rotation_errors += 1
                print(f"[Diagnostics] Warning: rotation curve for {name}: {error}")

    @staticmethod
    def _is_sink_system(component):
        return component.__class__.__name__.lower().startswith("sink")

    @staticmethod
    def _is_gas_system(component):
        return component.__class__.__name__.lower() == "fluid"
