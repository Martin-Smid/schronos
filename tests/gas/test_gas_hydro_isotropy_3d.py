"""Physics validation: 3D isotropy of the dimensionally split scheme on a spherical shock tube (a 'spherical Sod' problem).

Periodic unit box, N = 64, gamma = 1.4, high state (rho = 1, P = 1) for r < 0.25 about the box centre, low state (rho = 0.125,
P = 0.1) outside, t = 0.1 (the shock at ~0.42 has not reached the box faces). Checked:
  - reflection symmetry about the box centre (x -> 1 - x, y -> 1 - y, z -> 1 - z, all three): the update is mirror symmetric,
    so the density must agree to rounding (REFLECTION_MAX);
  - axis permutation symmetry (x <-> y, y <-> z, x <-> z, cyclic): the sweeps are always done in the order x, y, z
    (Lie splitting, no alternation), so the solution is NOT symmetric to rounding; the measured relative asymmetry
    max|rho - rho_perm| / (rho_max - rho_min) is bounded by PERMUTATION_MAX (set after measuring);
  - shock radius along the axes vs along the main diagonal (half-height crossing of the binned profile, as in the Sedov test);
  - conservation of mass and energy to rounding, total momentum zero by symmetry.
Thresholds set after measuring (RTX 3070)."""

import itertools
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gas_hydro_common import *

GAMMA = 1.4
N, T_END = 64, 0.1
REFLECTION_MAX = 1e-12
PERMUTATION_MAX = 8e-3       # measured 2.9e-3 with alternating sweeps (6.7e-3 with the fixed order)
ANISO_MAX = 0.02             # measured +0.006


def shock_radius(rho, radius, mask, dx, level=0.19):
    """Outermost crossing of rho = level (midway between the pre-shock 0.125 and the post-shock plateau ~0.26) of the radial
    profile binned with width dx over the cells selected by mask."""
    bins = np.minimum((radius[mask] / dx).astype(int), int(0.5 / dx) - 1)
    nb = bins.max() + 1
    prof = np.bincount(bins, weights=rho[mask], minlength=nb) / np.maximum(np.bincount(bins, minlength=nb), 1)
    centre = (np.arange(nb) + 0.5) * dx
    for i in range(nb - 2, -1, -1):
        if prof[i] >= level > prof[i + 1]:
            return centre[i] + dx * (prof[i] - level) / (prof[i] - prof[i + 1])
    return float("nan")


def main():
    t0 = time.time()
    xs = cell_centres(3, N)
    radius = np.sqrt(sum((x - 0.5) ** 2 for x in xs))
    inside = radius < 0.25
    gas = make_gas(3, N, np.where(inside, 1.0, 0.125), np.where(inside, 1.0, 0.1), gamma=GAMMA)
    m0, p0, e0 = totals(gas)
    _, steps = advance(gas, T_END)
    m1, p1, e1 = totals(gas)
    rho = cp.asnumpy(gas.rho)
    span = rho.max() - rho.min()

    reflection = max(float(np.abs(rho - np.flip(rho, axes)).max()) / span
                     for r in (1, 2, 3) for axes in itertools.combinations(range(3), r))
    perms = {p: float(np.abs(rho - np.transpose(rho, p)).max()) / span
             for p in itertools.permutations(range(3)) if p != (0, 1, 2)}
    worst = max(perms.values())
    unit = np.array([(x - 0.5) / np.maximum(radius, 1e-30) for x in xs])
    r_axis = shock_radius(rho, radius, np.max(np.abs(unit), axis=0) > 0.97, 1.0 / N)
    r_diag = shock_radius(rho, radius, np.abs(unit.sum(axis=0)) / np.sqrt(3) > 0.97, 1.0 / N)
    aniso = r_diag / r_axis - 1.0
    dm, de, dp = abs(m1 / m0 - 1), abs(e1 / e0 - 1), np.abs(p1).max()
    print(f"N={N}, {steps} steps, {time.time() - t0:.0f} s")
    print(f"reflection asymmetry (max over 7 flips) = {reflection:.1e}")
    print("permutation asymmetry max|rho - rho_perm| / range: " + ", ".join(f"{p}: {v:.2e}" for p, v in perms.items()))
    print(f"shock radius axis {r_axis:.4f}, diagonal {r_diag:.4f}, R_diag/R_axis - 1 = {aniso:+.4f}")
    print(f"dm = {dm:.1e}, dE = {de:.1e}, |total momentum| = {dp:.1e}")

    assert reflection < REFLECTION_MAX, f"reflection asymmetry {reflection:.1e}"
    assert worst < PERMUTATION_MAX, f"permutation asymmetry {worst:.2e}"
    assert abs(aniso) < ANISO_MAX, f"shock radius anisotropy {aniso:+.4f}"
    assert dm < 1e-12 and de < 1e-12 and dp < 1e-12, "conservation"

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(radius.ravel(), rho.ravel(), ".", ms=0.5)
    ax[0].set_xlabel("r"); ax[0].set_ylabel("density"); ax[0].set_title("all cells of the 64^3 box, t = 0.1")
    ax[1].imshow(rho[:, :, N // 2].T, origin="lower", extent=(0, 1, 0, 1)); ax[1].set_title("density, z = 0.5 slice")
    save_figure(fig, "hydro_isotropy_3d.png")
    print("PASS: 3D spherical shock tube is mirror symmetric and near-isotropic")


if __name__ == "__main__":
    main()
