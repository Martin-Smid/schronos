import os

import cupy as cp
import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import interp1d

from schronos.Errors.Errors import IncorrectPacketTypeError, InitWaveParamsError
from schronos.Functions.Schrodinger_eq_functions import gaussian_packet, lin_harmonic_oscillator


def _packaged_profile(path):
    """Resolve 'schronos/solitons/<file>' to the profile shipped with the package (works from any working directory)."""
    parts = os.path.normpath(path).replace(os.sep, '/').split('/')
    if len(parts) == 3 and parts[:2] == ['schronos', 'solitons']:
        from importlib.resources import as_file, files
        resource = files('schronos').joinpath('solitons', parts[2])
        if resource.is_file():
            with as_file(resource) as real:
                return str(real)
    return path


class Packet():
    """
    A class for wave packet initialization. It is a helper of Wave_function (it does not inherit from it) and
    creates the initial wavefunction, based on the selected packet type.

    The packet is a configuration object: means, st_deviations and momenta are read in the constructor (the momentum
    factor is computed there once) and changing them afterwards is not supported.
    """

    def __init__(self, packet_type="gaussian",h_bar_tilde=1,dim =1, boundaries=None, potential=None, means=None, st_deviations=None, grids=None, dx=None, mass=1, omega=1, momenta=None,
                 *args, **kwargs):
        """
        Initialize a Packet instance.

        Parameters:
            packet_type (str): Type of the wave packet ('gaussian', 'LHO', etc.).
            means (list): Mean positions for the wave packet in each dimension.
            st_deviations (list): Standard deviations for the wave packet in each dimension.
            grids (list[np.ndarray]): Precomputed grids for the domain (one grid per dimension).
            dx (list[float]): List of grid spacings for each dimension.
            mass (float): Mass of the particle in the wave packet.
            omega (float): Frequency of the harmonic oscillator.
            momenta (list): Momentum in each dimension; None gives [0] * dim.

        Raises:
            ValueError: If grids is None or does not have one grid per dimension.
            InitWaveParamsError: If means, st_deviations or momenta do not have one entry per dimension
                (checked in this order; tag "means", "st_deviations" or "momenta").
        """

        self.dim = dim  # Number of dimensions
        self.momenta = [0] * self.dim if momenta is None else momenta
        self.packet_type = packet_type
        self.profile_path = None      # the resolved profile file, set by create_psi_0 when packet_type is a profile (None otherwise)
        self.means = [0] * self.dim if means is None else means
        self.st_deviations = [0.1] * self.dim if st_deviations is None else st_deviations
        self.grids = grids  # Receive grids from parent class
        self.potential = potential  # Potential function
        self.dx = dx  # Receive dx from parent class

        self.h_bar_tilde = h_bar_tilde

        self.omega = omega

        if self.grids is None or len(self.grids) != self.dim:
            raise ValueError("Grids must be provided for each dimension.")
        self._check_lengths()
        self._check_values()
        self.momentum_propagator = self.compute_momentum_propagator()

    def _check_values(self):
        """Check that momenta and means are finite numbers and h_bar_tilde is finite and positive (InitWaveParamsError)."""
        for tag, values in (("momenta", self.momenta), ("means", self.means)):
            if not np.all(np.isfinite(np.asarray(values, dtype=float))):
                raise InitWaveParamsError(message=f"{tag} must be finite numbers, got {list(values)}", tag=tag)
        if not (np.isfinite(self.h_bar_tilde) and self.h_bar_tilde > 0):
            raise InitWaveParamsError(
                message=f"h_bar_tilde must be finite and positive, got {self.h_bar_tilde}",
                tag="h_bar_tilde"
            )

    def _check_lengths(self):
        """Check that means, st_deviations and momenta have one entry per dimension (InitWaveParamsError)."""
        if len(self.means) != self.dim:
            raise InitWaveParamsError(
                message=f"Expected {self.dim} means, but got {len(self.means)}",
                tag="means"
            )
        if len(self.st_deviations) != self.dim:
            raise InitWaveParamsError(
                message=f"Expected {self.dim} standard deviations, but got {len(self.st_deviations)}",
                tag="st_deviations"
            )
        if len(self.momenta) != self.dim:
            raise InitWaveParamsError(
                message=f"Expected {self.dim} momenta, but got {len(self.momenta)}",
                tag="momenta"
            )

    def return_blank(self):
        return np.zeros(self.grids[0].shape, dtype=np.complex128)
    
    def compute_momentum_propagator(self):
        """Compute the real-space plane-wave phase factor exp(i p . x / h_bar_tilde) used to initialize the packet momentum."""
        # double precision: the phase p x / h_bar_tilde reaches tens of radians, single precision would add ~1e-7 per radian
        if all(momentum == 0 for momentum in self.momenta):
            return np.ones(self.grids[0].shape, dtype=np.complex128)
        phase = np.zeros(self.grids[0].shape, dtype=np.float64)
        for momentum, grid in zip(self.momenta, self.grids):
            phase += (momentum / self.h_bar_tilde) * cp.asnumpy(grid).astype(np.float64, copy=False)
        return np.exp(1j * phase)

    def create_psi_0(self):
        """
        Creates the initial wavefunction (ψ₀), based on the specified packet type. Only the LHO packet has unit mass;
        the Gaussian is not normalized (its mass is the product over d of 1 / (2 sqrt(pi) sigma_d)), the profile
        file is rescaled by Wave_function.

        Raises:
            InitWaveParamsError: If means, st_deviations or momenta do not match the number of dimensions, or a Gaussian
                has a standard deviation that is not finite and positive.
            FileNotFoundError: If packet_type is a profile file (or a pathlib.Path) that does not exist.
            IncorrectPacketTypeError: If packet_type is not recognized.
        """
        # The constructor has checked the lengths already; repeated here as a safeguard
        self._check_lengths()

        # Check if packet_type is a file path (a pathlib.Path is always a file)
        packet_type = self.packet_type
        if isinstance(packet_type, os.PathLike):
            packet_type = os.fspath(packet_type)
            is_file = True
        else:
            is_file = os.path.isfile(packet_type) or packet_type.endswith(('.txt', '.dat', '.csv', '.npy'))

        if is_file:
            # If `packet_type` is a path, treat it as a file

            file_path = packet_type
            if not os.path.exists(file_path):
                file_path = _packaged_profile(file_path)
            if not os.path.exists(file_path):
                raise FileNotFoundError(
                    f"Could not find the specified wave function file '{file_path}'. Raised from Wave_Packet_Class.py")

            self.profile_path = file_path
            return self._create_ground_state(file_path)

        # Start creating the wavefunction
        if packet_type == "blank":
            return self.return_blank()
        elif packet_type == "gaussian":
            st_deviations = np.asarray(self.st_deviations, dtype=float)
            if not np.all(np.isfinite(st_deviations) & (st_deviations > 0)):
                raise InitWaveParamsError(
                    message=f"Gaussian st_deviations must be finite and positive, got {list(self.st_deviations)}",
                    tag="st_deviations"
                )

            wave_packet = self._create_gaussian_packet()

            wave_packet *= self.momentum_propagator

            return wave_packet
        
        elif packet_type == "LHO":
            return self._create_LHO_packet()
        else:
            raise IncorrectPacketTypeError(
                message=f"The packet type '{packet_type}' is not recognized.",
                packet_type=packet_type
            )

    def _create_gaussian_packet(self):
        """
            Creates a Gaussian wave packet based on the provided means and standard deviations.
            It is not normalized to unit mass: the mass is the product over d of 1 / (2 sqrt(pi) sigma_d).

            Returns:
                    np.ndarray: The Gaussian wavefunction (NumPy, complex128), without the momentum factor.
            """
        means_arr = np.array(self.means)
        st_deviations_arr = np.array(self.st_deviations)
        # Stack grids for proper broadcasting
        # grids_stacked = np.stack(self.grids, axis=0)
        psi_0 = cp.ones(self.grids[0].shape, dtype=cp.float64)
        for i in range(len(self.grids)):
            psi_0 *= gaussian_packet(cp.asarray(self.grids[i], dtype=cp.float64), means_arr[i], st_deviations_arr[i])
        psi_0 = cp.asnumpy(psi_0)  # the initial psi is a NumPy array (moved to the GPU in Evolution_Class.evolve)

        return psi_0 + 0j

    def _create_ground_state(self, file_path):
        """
        Creates a ground state wave packet from data file using interpolation.

        Parameters:
            file_path (str): Path to the file containing ground state data.

        Returns:
            np.ndarray: The interpolated ground state wavefunction.
        """

        data = self.read_ground_state_data(file_path)

        # Extract r and phi
        r_values = data[:, 0]
        phi_values = data[:, 1]

        # Interpolator for phi(r)
        interp_phi = interp1d(r_values, phi_values, kind='linear',
                              bounds_error=False, fill_value=0.0)

        # Compute r at each grid point
        grids = [cp.asnumpy(g) for g in self.grids]
        r_distance = np.zeros_like(grids[0])
        for dim in range(self.dim):
            r_distance += (grids[dim] - self.means[dim]) ** 2
        r_distance = np.sqrt(r_distance)

        # Interpolate φ at each grid point
        psi_0 = interp_phi(r_distance)

        return psi_0.astype(np.complex128)

    def read_ground_state_data(self, file_path):
        """
        Reads the ground state wavefunction data from a file.

        Args:
            file_path (str): Path to the file containing wave function data.
            The expected format is:
            #r phi U
            0.0 1.0 -4.75
            ...
        Returns:
            numpy.ndarray: The loaded wave function data (r, phi) as a float64 array sorted by r.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If a number cannot be parsed, there are no data rows with 3+ columns, fewer than 2 rows,
                a NaN or infinite value, a negative r or a repeated r (the message names the file).
        """
        data = []
        try:
            with open(file_path, 'r') as f:
                for line_number, line in enumerate(f, start=1):
                    line = line.strip()
                    if line.startswith('#'):  # comment line
                        continue
                    values = line.split()
                    if len(values) >= 3:  # Ensure at least r, phi, and U values
                        try:
                            r = float(values[0])
                            phi = float(values[1])
                        except ValueError:
                            raise ValueError(
                                f"Invalid number in line {line_number} of file '{file_path}': '{line}'.") from None
                        # U is at index 2, but we don't need it
                        data.append([r, phi])
        except FileNotFoundError:
            raise FileNotFoundError(f"File '{file_path}' not found.") from None

        if not data:
            raise ValueError(f"no data rows with at least 3 columns in '{file_path}'")
        table = np.array(data, dtype=np.float64)
        if len(table) < 2:
            raise ValueError(f"the profile '{file_path}' needs at least 2 data rows, found {len(table)}")
        if not np.all(np.isfinite(table)):
            raise ValueError(f"the profile '{file_path}' contains NaN or infinite values")
        table = table[np.argsort(table[:, 0], kind="stable")]  # the mass integrals need r in increasing order
        if table[0, 0] < 0:
            raise ValueError(f"the profile '{file_path}' has a negative r ({table[0, 0]})")
        if np.any(np.diff(table[:, 0]) <= 0):
            raise ValueError(f"the profile '{file_path}' has a repeated r; r must be strictly increasing after sorting")
        return table

    # In _create_LHO_packet method
    def _create_LHO_packet(self):
        """
        Creates a wave packet for the linear harmonic oscillator (LHO).

        Returns:
            np.ndarray: The LHO ground state with unit mass (NumPy, complex128).
        """
        # Only this packet type uses dx (normalization) and, for a non-positive st_deviation, omega
        dx = np.asarray(self.dx, dtype=float)
        if dx.shape != (self.dim,) or not np.all(np.isfinite(dx) & (dx > 0)):
            raise InitWaveParamsError(message=f"LHO needs one finite positive dx per dimension, got {self.dx}", tag="dx")
        st_deviations = np.asarray(self.st_deviations, dtype=float)
        if not np.all(np.isfinite(st_deviations)):
            raise InitWaveParamsError(message=f"LHO st_deviations must be finite, got {list(self.st_deviations)}",
                                      tag="st_deviations")
        if np.any(st_deviations <= 0) and not (np.isfinite(self.omega) and self.omega > 0):
            raise InitWaveParamsError(
                message=f"LHO with a non-positive st_deviation needs finite positive omega, got {self.omega}",
                tag="omega"
            )
        # Pass self to lin_harmonic_oscillator (it returns a CuPy array)
        psi_0 = cp.asnumpy(lin_harmonic_oscillator(self))
        return psi_0 + 0j

    def compute_original_soliton_mass(self, file_path):
        """
        Compute the mass of the original soliton from file data,
        assuming spherical symmetry: M = 4π ∫ |phi(r)|² * r² dr

        Parameters:
            file_path (str): Path to the file with r and phi values.

        Returns:
            float: The computed original soliton mass.
        """
        # Load data from file using CPU (NumPy)
        data = self.read_ground_state_data(file_path)

        r = data[:, 0]
        phi = data[:, 1]
        # Compute density = |phi(r)|^2, assuming real phi
        density = phi ** 2
        # Compute integrand: ρ(r) * r²
        integrand = density * r ** 2
        # Integrate using the trapezoidal rule
        mass_integral = trapezoid(integrand, x=r)
        # Multiply by 4π for spherical symmetry
        M_original = 4 * np.pi * mass_integral
        return M_original

