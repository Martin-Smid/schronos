import gc
from collections import Counter
from itertools import combinations_with_replacement
from math import factorial, prod

import numpy as np

from schronos.Classes.Wave_function_class import Wave_function


class Wave_vector_class:
    """Construct an irreducible integer-spin ULDM wave vector."""

    def __init__(
        self,
        spin=0,
        polarization_coefficients=None,
        polarization_phases=None,
        random_seed=None,
        independent_fields=False,
        power_spectrum=None,
        **wave_function_kwargs,
    ):
        self._validate_spin(spin)
        self.spin = spin
        self.random_seed = random_seed
        self.m_values = tuple(range(-spin, spin + 1))
        # Tensor metadata is retained for inspection/validation, but the GPU
        # evolution stores the smaller set of 2s+1 polarization amplitudes.
        self.index_combinations = list(
            combinations_with_replacement(range(3), spin)
        )
        self.num_tensor_components = len(self.index_combinations)
        self.num_components = 2 * spin + 1
        self.index_multiplicities = get_index_multiplicities(
            self.index_combinations
        )

        self.wave_blueprint = Wave_function(**wave_function_kwargs)
        if independent_fields:
            # Opt-in: every polarization gets its own Gaussian random field (see _create_independent_wave_functions).
            # The seed is stored so that Simulation.wave_vector_seeds records it; the coefficients are equal mass
            # fractions unless given, and the phases are irrelevant for a complex Gaussian field.
            if random_seed is None:
                random_seed = int(np.random.randint(2**32, dtype=np.uint64))   # the default dtype is int32 on Windows
            self.random_seed = random_seed
            self.polarization_coefficients = (
                np.full(self.num_components, 1.0 / np.sqrt(self.num_components))
                if polarization_coefficients is None
                else self._prepare_coefficients(polarization_coefficients, None)
            )
            self.polarization_phases = (
                np.zeros(self.num_components)
                if polarization_phases is None
                else self._prepare_phases(polarization_phases, None)
            )
            self.wave_vector = self._create_independent_wave_functions(
                np.random.default_rng(random_seed), power_spectrum
            )
            self._mark_spin_basis()
            return
        # Preserve compatibility with existing scripts that call
        # np.random.seed(...), while also allowing a per-vector seed.
        rng = (
            np.random
            if random_seed is None
            else np.random.default_rng(random_seed)
        )
        self.polarization_coefficients = self._prepare_coefficients(
            polarization_coefficients, rng
        )
        self.polarization_phases = self._prepare_phases(
            polarization_phases, rng
        )
        self.wave_vector = self._create_polarization_wave_functions()
        self._mark_spin_basis()

    def _mark_spin_basis(self):
        """Tag the fields of a spin >= 1 vector: they are amplitudes in the complex spherical basis ordered by m, not Cartesian
        components. The i-SPin invariant psi.psi = sum psi_j^2 is valid only for Cartesian (real-basis) components, and
        Simulation_Class.initialize_simulation refuses self_int_model=2 for tagged fields."""
        if self.spin >= 1:
            for wave in self.wave_vector:
                wave.spherical_spin_basis = True

    _UNSET = object()
    _polarization_bases = _UNSET

    @property
    def polarization_bases(self):
        """Spin tensors ordered by m; built on the first read (the evolution does not use them), None after cleanup."""
        if self._polarization_bases is self._UNSET:
            self._polarization_bases = self.generate_spin_basis(self.spin)
        return self._polarization_bases

    @polarization_bases.setter
    def polarization_bases(self, value):
        self._polarization_bases = value

    @staticmethod
    def _validate_spin(spin):
        if isinstance(spin, bool) or not isinstance(spin, (int, np.integer)):
            raise TypeError("Spin must be a non-negative integer")
        if spin < 0:
            raise ValueError("Spin must be a non-negative integer")

    def _prepare_coefficients(self, coefficients, rng):
        size = 2 * self.spin + 1
        values = (
            rng.uniform(-1.0, 1.0, size)
            if coefficients is None
            else np.asarray(coefficients, dtype=float)
        )
        if values.shape != (size,):
            raise ValueError(
                f"polarization_coefficients must have shape ({size},), "
                f"ordered by m={self.m_values}"
            )
        norm = np.linalg.norm(values)
        if not np.isfinite(norm) or norm == 0.0:
            raise ValueError("Polarization coefficients need a finite non-zero norm")
        return values / norm

    def _prepare_phases(self, phases, rng):
        size = 2 * self.spin + 1
        values = (
            rng.uniform(0.0, 2.0 * np.pi, size)
            if phases is None
            else np.array(phases, dtype=float)
        )
        if values.shape != (size,):
            raise ValueError(
                f"polarization_phases must have shape ({size},), "
                f"ordered by m={self.m_values}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("Polarization phases must be finite")
        return values

    @staticmethod
    def spin_one_basis():
        return {
            -1: np.array([1.0, -1.0j, 0.0], complex) / np.sqrt(2.0),
            0: np.array([0.0, 0.0, 1.0], complex),
            1: np.array([-1.0, -1.0j, 0.0], complex) / np.sqrt(2.0),
        }

    @staticmethod
    def _maximal_cg_coefficient(j, m, q):
        """Return <j,m;1,q|j+1,m+q>."""
        denominator = (j + 1) * (2 * j + 1)
        if q == 1:
            return np.sqrt(
                (j + m + 1) * (j + m + 2) / (2.0 * denominator)
            )
        if q == 0:
            return np.sqrt(
                (j - m + 1) * (j + m + 1) / denominator
            )
        if q == -1:
            return np.sqrt(
                (j - m + 1) * (j - m + 2) / (2.0 * denominator)
            )
        raise ValueError("q must be -1, 0, or 1")

    @classmethod
    def generate_spin_basis(cls, spin):
        """Return tensors ordered by m=-spin,...,+spin."""
        cls._validate_spin(spin)
        if spin == 0:
            return [np.array(1.0, dtype=complex)]

        spin_one = cls.spin_one_basis()
        basis_by_m = dict(spin_one)

        for total_spin in range(2, spin + 1):
            previous_spin = total_spin - 1
            next_basis = {}
            for total_m in range(-total_spin, total_spin + 1):
                tensor = np.zeros((3,) * total_spin, dtype=complex)
                for q, vector in spin_one.items():
                    previous_m = total_m - q
                    if previous_m not in basis_by_m:
                        continue
                    coefficient = cls._maximal_cg_coefficient(
                        previous_spin, previous_m, q
                    )
                    tensor += coefficient * np.tensordot(
                        basis_by_m[previous_m], vector, axes=0
                    )
                norm = np.linalg.norm(tensor)
                if not np.isfinite(norm) or norm == 0.0:
                    raise RuntimeError(
                        f"Failed to construct spin={total_spin}, m={total_m}"
                    )
                next_basis[total_m] = tensor / norm
            basis_by_m = next_basis

        return [basis_by_m[m] for m in range(-spin, spin + 1)]

    def _create_polarization_wave_functions(self):
        """Create the directly evolved fields psi_m, ordered by m."""
        result = []
        momentum_factor = (
            1.0
            if self.wave_blueprint.packet_type == "gaussian"
            else self.wave_blueprint.packet_creator.momentum_propagator
        )

        for coefficient, phase in zip(
            self.polarization_coefficients, self.polarization_phases
        ):
            polarization_amplitude = coefficient * np.exp(-1j * phase)
            psi_m = (
                self.wave_blueprint.psi
                * polarization_amplitude
                * momentum_factor
            )
            result.append(
                self.wave_blueprint.softcopy_psi(
                    psi_m, multiplicity=1
                )
            )
        return result

    def _create_independent_wave_functions(self, rng, power_spectrum):
        """psi_m = a_m exp(-i phase_m) g_m with independent Gaussian random fields g_m.

        Each g_m has the power spectrum power_spectrum(|k|) (flat if None) and the mass M of the blueprint (the scalar
        case), so component m has the mass a_m^2 M and the total mass is M. The blueprint's own profile is only used for M;
        the momentum factor is applied exactly once, here."""
        blueprint = self.wave_blueprint
        shape = blueprint.psi.shape
        dV = np.prod(blueprint.dx)
        mass = np.sum(np.abs(blueprint.psi) ** 2) * dV
        if not np.isfinite(mass):
            raise ValueError("The mass of the blueprint wave function must be finite")
        amplitude = None
        if power_spectrum is not None:
            k = np.sqrt(sum(
                k_axis ** 2
                for k_axis in np.meshgrid(
                    *[2.0 * np.pi * np.fft.fftfreq(n, d=dx) for n, dx in zip(shape, blueprint.dx)],
                    indexing="ij",
                )
            ))
            spectrum = np.asarray(power_spectrum(k))
            if np.iscomplexobj(spectrum):
                raise ValueError("power_spectrum must return real values")
            try:
                spectrum = np.broadcast_to(spectrum, shape)
            except ValueError:
                raise ValueError(f"power_spectrum(k) has shape {spectrum.shape}, which cannot be broadcast to {shape}") from None
            if not np.all(np.isfinite(spectrum)):
                raise ValueError("power_spectrum must be finite")
            if np.any(spectrum < 0):
                raise ValueError("power_spectrum must not be negative")
            if not np.any(spectrum > 0):
                raise ValueError("power_spectrum must be positive for at least one wave number")
            amplitude = np.sqrt(spectrum)
        momentum_factor = blueprint.packet_creator.momentum_propagator

        result = []
        for coefficient, phase in zip(
            self.polarization_coefficients, self.polarization_phases
        ):
            field = rng.normal(size=shape) + 1j * rng.normal(size=shape)
            if amplitude is not None:
                field = np.fft.ifftn(np.fft.fftn(field) * amplitude)
            field_mass = np.sum(np.abs(field) ** 2) * dV
            if not (np.isfinite(field_mass) and field_mass > 0):
                raise ValueError("The random field has a non-finite or zero mass (check power_spectrum)")
            field *= np.sqrt(mass / field_mass)
            result.append(
                blueprint.softcopy_psi(
                    coefficient * np.exp(-1j * phase) * field * momentum_factor,
                    multiplicity=1,
                )
            )
        return result

    def cleanup_wave_vector(self):
        self.wave_vector.clear()
        self.wave_blueprint = None
        self.polarization_bases = None
        self.polarization_coefficients = None
        self.polarization_phases = None
        gc.collect()
        try:
            from schronos.Classes.Wave_function_class import cp

            cp.get_default_memory_pool().free_all_blocks()
        except (ImportError, AttributeError):
            pass


def get_index_multiplicities(index_combinations):
    return {
        # number of distinct orderings of the index: the multinomial coefficient
        index: factorial(len(index)) // prod(factorial(count) for count in Counter(index).values())
        for index in index_combinations
    }
