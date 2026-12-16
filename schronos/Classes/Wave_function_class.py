
from scipy.constants import gravitational_constant
from scipy.integrate import trapezoid
from scipy.interpolate import interp1d
from schronos.Functions.Schrodinger_eq_functions import *
from schronos.Classes.Simulation_Class import Simulation_Class
from schronos.Classes.Wave_Packet_Class import Packet
from schronos.Errors.Errors import InitWaveParamsError, SolitonScalingError
import warnings
from astropy import units, constants
import os

#-----------------------------------------------------------------------------------------------------------------------


class Wave_function():  
    def __init__(self,simulation,packet_type="gaussian", momenta=None, means=None, st_deviations=None,
                 potential=None, gravity_potential=None, mass=1, omega=1,desired_soliton_mass=1e6, **kwargs):
        """
        Initialize a wave function with optional gravitational potential.

        Parameters:
            momenta, means, st_deviations (list, optional): One value per dimension. None gives [0], [0] and [0.1], which
                fit dim == 1 only; for dim > 1 pass all three (means and st_deviations are checked by the packet creator,
                momenta here: InitWaveParamsError with the tag "momenta").
            potential (callable, optional): A user-defined potential function.
            gravity_potential (bool or None, optional): Whether to include dynamic gravitational potential. Defaults to None (no gravity).
            **kwargs: Additional keyword arguments.
        """
        momenta = [0] if momenta is None else momenta
        means = [0] if means is None else means
        st_deviations = [0.1] if st_deviations is None else st_deviations
        self.simulation = simulation
        self.dim = simulation.dim
        self.boundaries = simulation.boundaries
        self.multiplicity = 1
        self.N = simulation.N
        self.means = means
        self.total_time = simulation.total_time
        self.h = simulation.h
        self.num_steps = simulation.num_steps
        self.dx = simulation.dx
        self.grids = simulation.grids
        self.momenta = momenta

        self.mass = self.simulation.mass_s
        self.h_bar_tilde = self.simulation.h_bar_tilde

        self.omega = omega
        self.st_deviations = st_deviations
        self.packet_type = packet_type
        self.packet_creator = Packet(
            packet_type=self.packet_type,
            momenta=self.momenta,
            means=self.means,
            st_deviations=self.st_deviations,
            grids=self.grids,
            dx=self.dx,
            h_bar_tilde=self.h_bar_tilde,
            mass=self.mass,
            omega=self.omega,
            dim=self.dim, )


        self.psi = self.packet_creator.create_psi_0()
        if len(self.momenta) != self.dim:
            raise InitWaveParamsError(
                message=f"Expected {self.dim} momenta, but got {len(self.momenta)}",
                tag="momenta"
            )
        self.desired_soliton_mass = desired_soliton_mass
        

        if self.simulation.use_units and self.packet_creator.profile_path is not None:
            if not (np.isfinite(self.desired_soliton_mass) and self.desired_soliton_mass > 0):
                raise SolitonScalingError(
                    message=f"desired_soliton_mass must be finite and positive, got {self.desired_soliton_mass}",
                    tag="desired_soliton_mass"
                )
            self.soliton_mass = self.calculate_soliton_mass_from_spherical_data()
            if not (np.isfinite(self.soliton_mass) and self.soliton_mass > 0):
                raise SolitonScalingError(
                    message=f"the mass of the profile in '{self.packet_type}' must be finite and positive, got {self.soliton_mass}",
                    tag="profile mass"
                )
            self.scaling_lambda = self.desired_soliton_mass / self.soliton_mass
            self.psi = self._rescale_psi_to_new_scale_based_on_mass()
            if not np.all(np.isfinite(self.psi)):
                raise SolitonScalingError(
                    message=f"the wave function of '{self.packet_type}' is not finite after the scaling "
                            f"(desired_soliton_mass {self.desired_soliton_mass}, scaling_lambda {self.scaling_lambda})",
                    tag="scaled psi"
                )

        self.soliton_radius, self.soliton_mass_radius, self.soliton_dynamic_mass = self._soliton_diagnostics()

    def calculate_soliton_mass(self):
        density = np.abs(self.psi) ** 2
        volume_element = np.prod(self.dx)
        mass = np.sum(density)*volume_element
        return mass

    calclulate_soliton_mass = calculate_soliton_mass  # old misspelt name, kept for backward compatibility

    def calculate_soliton_mass_from_spherical_data(self):
        if self.dim != 3:
            warnings.warn(f"The soliton profile mass is a 3D spherical integral; for dim = {self.dim} "
                          f"desired_soliton_mass is not reached on the grid.")
        data = self.packet_creator.read_ground_state_data(self.packet_creator.profile_path)
        r_values = data[:, 0]
        phi_values = data[:, 1]
        phi_values *= self.simulation.h_bar_tilde / np.sqrt(self.simulation.G)

        density = np.abs(phi_values) ** 2  # rho(r) = |psi(r)|^2

        # Use trapezoidal integration for M = ∫ rho(r) * 4πr² dr
        integrand = 4 * np.pi * r_values ** 2 * density
        mass = trapezoid(integrand, r_values)

        return mass

    def _sorted_cells(self):
        """Cells sorted by the distance from means: (r_sorted, density_sorted) as flat NumPy arrays (one argsort).
        Works with a NumPy and with a CuPy psi."""
        psi_cpu = self.psi.get() if hasattr(self.psi, 'get') else self.psi
        density = np.abs(psi_cpu) ** 2
        grids = [cp.asnumpy(g) for g in self.grids]  # grids are CuPy arrays
        r_distance = np.zeros_like(grids[0])
        for d in range(self.dim):
            r_distance += (grids[d] - self.means[d]) ** 2
        r_flat = np.sqrt(r_distance).flatten()
        order = np.argsort(r_flat)
        return r_flat[order], density.flatten()[order]

    @staticmethod
    def _half_density_radius(r_sorted, density_sorted):
        hits = np.flatnonzero(density_sorted <= np.max(density_sorted) / 2.0)
        return r_sorted[hits[0]] if hits.size else None

    def _mass_fraction_radius(self, r_sorted, density_sorted, mass_fraction):
        cumulative_mass = np.cumsum(density_sorted * np.prod(self.dx))
        total_mass = cumulative_mass[-1]
        if not (np.isfinite(total_mass) and total_mass > 0):
            return None
        return r_sorted[np.argmax(cumulative_mass >= total_mass * mass_fraction)]

    def _core_mass(self, density_sorted):
        below_threshold = np.flatnonzero(density_sorted < density_sorted[0] * 1e-3)
        cutoff_idx = below_threshold[0] if below_threshold.size > 0 else len(density_sorted)
        return np.sum(density_sorted[:cutoff_idx]) * np.prod(self.dx)

    def _soliton_diagnostics(self, mass_fraction=0.5):
        """(soliton_radius, soliton_mass_radius, soliton_dynamic_mass) from one sort of the cells."""
        r_sorted, density_sorted = self._sorted_cells()
        return (self._half_density_radius(r_sorted, density_sorted),
                self._mass_fraction_radius(r_sorted, density_sorted, mass_fraction),
                self._core_mass(density_sorted))

    def calculate_dynamic_core_mass(self):
        """
        Optimalizovaný výpočet hmotnosti centrálního solitonu.
        Využívá vektorizaci místo pomalých Python cyklů.

        The mass is the sum of |psi|^2 dV over the cells, ordered by the distance from means, up to the first cell whose
        density is below 1e-3 of the density of the cell nearest to means (the first cell of that order).
        """
        return self._core_mass(self._sorted_cells()[1])

    def calculate_density(self):

        return cp.abs(self.multiplicity*self.psi).astype(cp.float64) ** 2

    def _rescale_psi_to_new_scale_based_on_mass(self):
        data = self.packet_creator.read_ground_state_data(self.packet_creator.profile_path)

        r_values = data[:, 0]
        r_values /= self.scaling_lambda
        phi_values = data[:, 1]
        phi_values *=  self.simulation.h_bar_tilde / np.sqrt(self.simulation.G)
        phi_values *= self.scaling_lambda**2

        interp_phi = interp1d(r_values, phi_values, kind='linear',
                              bounds_error=False, fill_value=0.0)

        # Compute r at each grid point
        grids = [cp.asnumpy(g) for g in self.grids]  # grids are CuPy arrays, psi is NumPy here
        r_distance = np.zeros_like(grids[0])
        for dim in range(self.dim):
            r_distance += (grids[dim] - self.means[dim]) ** 2
        r_distance = np.sqrt(r_distance)

        # Interpolate φ at each grid point
        psi = interp_phi(r_distance)

        return psi.astype(np.complex128)



    def softcopy_psi(self, new_psi, multiplicity=1):
        clone = Wave_function.__new__(Wave_function)  # hopefully this wont initialize new wf

        # Copy shared attributes without reinitializing
        for attr in ['simulation', 'dim', 'boundaries', 'multiplicity', 'N', 'means',
                     'total_time', 'h', 'num_steps', 'dx', 'grids', 'momenta',
                     'mass', 'h_bar_tilde', 'omega', 'packet_type', 'packet_creator',
                     'st_deviations', 'desired_soliton_mass', 'soliton_mass', 'scaling_lambda','soliton_radius','soliton_mass_radius','soliton_dynamic_mass']:
            if hasattr(self, attr):  # the soliton attributes exist only for a soliton profile file
                setattr(clone, attr, getattr(self, attr))

        # Now set ψ and multiplicity
        clone.psi = new_psi
        clone.multiplicity = multiplicity

        return clone

    def drift(self, kinetic_propagator):
        """
        Apply the drift (kinetic) step of split-step Fourier method to this wavefunction.
        ψ_k ← FFT(ψ)
        ψ_k *= kinetic propagator
        ψ ← IFFT(ψ_k)
        """
        psi_k = cp.fft.fftn(self.psi)
        psi_k *= kinetic_propagator
        self.psi = cp.fft.ifftn(psi_k)

    def calculate_soliton_mass_radius(self, mass_fraction=0.5):
        """
        Vypočítá poloměr, do kterého se vejde zadané procento (defaultně 99 %) 
        celkové hmotnosti solitonu.

        Radius (grid units) of the sphere around means that holds the fraction mass_fraction (default 0.5, i.e. half) of
        the mass of the whole box; psi on the grid is already rescaled, so no further scaling is applied.
        mass_fraction must be finite and in (0, 1], otherwise ValueError. Returns None if the mass of the box is zero or
        not finite (e.g. packet_type="blank").
        """
        if not (np.isfinite(mass_fraction) and 0 < mass_fraction <= 1):
            raise ValueError(f"mass_fraction must be in (0, 1], got {mass_fraction}")
        r_sorted, density_sorted = self._sorted_cells()
        return self._mass_fraction_radius(r_sorted, density_sorted, mass_fraction)

    def calculate_soliton_radius(self):
        """
        Vypočítá poloměr solitonu (half-density core radius).
        Vzdálenost od středu, kde hustota klesne na polovinu maxima.

        Distance (grid units) of the first cell, ordered by the distance from means, with density <= max / 2; psi on the
        grid is already rescaled, so no further scaling is applied. None if there is no such cell.
        """
        return self._half_density_radius(*self._sorted_cells())
