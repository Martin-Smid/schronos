"""Check signed pair accelerations against the radial model and periodic Gaussian series."""
import math
from pathlib import Path
import sys
import numpy as np
from astropy.constants import G

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
L, SIGMA, MASS = 16., .4, 1.e9
DIRECTIONS = [(1, 0, 0), (1, 1, 1), (1, -2, 3), (-4, 1, 2)]


def periodic(offset, cutoff):
    """Gaussian source, point receiver. Offset points FROM receiver TO source, in box units."""
    n = np.arange(-cutoff, cutoff + 1, dtype=float)
    k2 = n[:, None, None]**2 + n[None, :, None]**2 + n[None, None, :]**2
    k2[cutoff, cutoff, cutoff] = 1.
    weight = 2 * np.exp(-2 * (np.pi * SIGMA / L)**2 * k2) / k2
    # Symmetry leaves one sine and two cosine factors in each component.
    phase = 2 * np.pi * offset[:, None] * n
    return np.array([np.einsum("ijk,i,j,k", weight, *(n*np.sin(p) if j == i else np.cos(p)
                                                      for j, p in enumerate(phase))) for i in range(3)])


def radial(offset):
    r = np.linalg.norm(offset)
    x = r * L / (math.sqrt(2) * SIGMA)
    enclosed = math.erf(x) - 2*x*math.exp(-x*x)/math.sqrt(math.pi)
    return (enclosed/r**3 - 4*math.pi/3) * offset


def cases():
    for r in (1/16, 1/8, 1/4):
        for d in DIRECTIONS:
            u = r * np.asarray(d) / np.linalg.norm(d)
            ref = periodic(u, 60)
            np.testing.assert_allclose(periodic(u, 48), ref, atol=1e-9, rtol=0)
            yield r, u, ref


def main():
    from schronos import Simulation_Class, SinkNBody
    sim = Simulation_Class(
        dim=3,
        boundaries=[(-L/2, L/2)] * 3,
        N=32,
        total_time=1e-3,
        h=1e-3,
    )
    scale = G.to_value("kpc3 / (Msun Gyr2)") * MASS / L**2
    for r, u, ref in cases():
        target = np.array([.46, -.41, .43])
        source = (target + u + .5) % 1 - .5
        pair = SinkNBody(
            simulation=sim,
            N_sinks=2,
            initial_masses=[MASS, 1.],
            initial_positions=[source*L, target*L],
            initial_velocities=[[0.] * 3] * 2,
            softening_bh=SIGMA,
            smooth_force=False,
        )
        actual = pair._pair_accelerations()[1].get() / scale
        np.testing.assert_allclose(actual, radial(u), rtol=1e-10, atol=1e-10)
        error = np.linalg.norm(actual-ref) / np.linalg.norm(ref)
        angle = np.arctan2(np.linalg.norm(np.cross(actual, ref)), actual @ ref)
        print(f"r/L={r:g} offset={u} vector error={error:.3g} angle={angle:.3g} rad")
        # A 1% force budget applies only to the sampled inner separations.
        # L/4 illustrates the limitation of the radial approximation.
        if r <= 1/8:
            assert error < .01 and angle < .01
        else:
            assert error < .03 and angle < .03
    print("PASS: signed periodic sink acceleration")
    return True


if __name__ == "__main__":
    main()
