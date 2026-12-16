(wf-soliton)=
# Soliton profile and formulas

This page describes how `Wave_function` reads a soliton profile from a file, rescales it to a requested mass, and computes the mass and radius numbers it stores. Names of the methods are those of `schronos/Classes/Wave_function_class.py`.

(wf-profile-file)=
## The profile file

`Packet.read_ground_state_data` reads a plain text file: lines starting with `#` are skipped, every other line is split on whitespace, and a line with at least three columns gives one row $(r,\ \phi)$ (the third column, $U$, is not used; lines with fewer columns are skipped without a message). The values are held as **`float64`** and sorted by $r$. A file with fewer than 2 rows, a NaN or infinite value, a negative $r$ or a repeated $r$ raises `ValueError` ([Wave packet](wp-validation)).
`schronos/solitons/GroundState(1).dat` has two comment lines (`#-4.756...  -2.453...` and `#r phi U`) and 2049 data lines: 2048 rows at equal spacing $0.005764533\ldots$ ($r=0$ to 11.8) and a last row at $r = 11.800000000001$, $\phi(0)=1$, $\phi(r_\mathrm{max})=0$ **[run]**. The values correspond to the dimensionless Schrödinger–Poisson system with $\tilde\hbar=G=1$ (this is how the code uses them: the conversion factor below is $1$ for `use_units=False`).
The last two $r$ values differ ($11.8$ and $11.800000000001$); the interpolated values are finite (no NaN in $\psi$ **[run]**, **[test: `test_wave_packet_fixes.py`]**).

A `packet_type` is treated as a file if it is path-like, names an existing file, or is a string ending in `.txt`, `.dat`, `.csv` or `.npy`; a missing file raises `FileNotFoundError` **[run]**. The reader expects the text format above for every extension. For `schronos/solitons/<file>`, the loader checks the working directory first and then the installed package. Both initialization and mass rescaling use the same resolved file. The [User guide](../user_guide.md) selects the packaged profile directly.

(wf-rescale)=
## Rescaling to `desired_soliton_mass`

The rescaling runs in `Wave_function.__init__` only if `simulation.use_units` is true and `packet_creator.profile_path` points to a resolved file. With `use_units=False` the interpolated profile $\phi$ is used as it is, without `soliton_mass` and `scaling_lambda` attributes **[run]**.

**Mass of the profile** (`calculate_soliton_mass_from_spherical_data`), with $\tilde\hbar$ and $G$ of the simulation:

$$
M_\mathrm{file} = \int_0^{r_\mathrm{max}} 4\pi r^2\left(\frac{\tilde\hbar}{\sqrt G}\,\phi(r)\right)^2 dr ,
$$

evaluated with the trapezoidal rule (`scipy.integrate.trapezoid`) on the `float64` arrays, so it is a spherical (3D) mass whatever `simulation.dim` is. It is stored as `wf.soliton_mass`. For the default units ($m_s=2.5\times10^{-22}$ eV, kpc, Gyr, $M_\odot$) $M_\mathrm{file}=5.3090068\times10^{7}\,M_\odot$ (**[run]**).

**Scaling.** If $M_\mathrm{file}>0$, then $\lambda = M_\mathrm{des}/M_\mathrm{file}$ (stored as `wf.scaling_lambda`; a `float64` scalar) and the profile is replaced by

$$
\psi_\lambda(r)=\lambda^{2}\,\frac{\tilde\hbar}{\sqrt G}\,\phi(\lambda r),
$$

implemented as `r' = r / lambda` and `phi' = phi * (h_bar_tilde / sqrt(G)) * lambda**2` followed by the same linear interpolation to the grid; the interpolant is zero outside the tabulated interval, that is beyond $r'_\mathrm{max}=r_\mathrm{max}/\lambda$ and also below the first tabulated radius (a file that starts at $r>0$ gives zero at the cell at $r=0$) (`_rescale_psi_to_new_scale_based_on_mass`). The map $\psi\to\lambda^2\psi(\lambda\mathbf x)$ takes a solution of the Schrödinger–Poisson system to another one (with time scaled by $\lambda^{-2}$), and the mass scales as $\lambda^4/\lambda^3=\lambda$; so the continuous profile has mass $M_\mathrm{des}$ and a core radius $r_c/\lambda$. The code does not check that the profile is a stationary solution (**[unverified]**).
A failing scaling raises `SolitonScalingError`: `desired_soliton_mass` not finite or not positive, a profile mass not finite or not positive, or a `psi` that is not finite after the scaling **[test: `test_wave_function_fixes.py`]**; other errors (reading the file) propagate unchanged. With `use_units=False` nothing is scaled and nothing is checked.

**The mass on the grid is not exactly $M_\mathrm{des}$.** The grid sees the profile only at the cell centres, and the box cuts the tail. `Evolution_Class.evolve` prints `Requested soliton mass ..., deviation ... %` at the start of a run when there is exactly one wave function with a `scaling_lambda`. Measured with `Wave_function` alone (**[run]**, box $[-L/2, L/2]^3$, default units; deviation = grid mass / $M_\mathrm{des}$ − 1):

| N | L (kpc) | $\Delta x$ (kpc) | $M_\mathrm{des}$ ($M_\odot$) | $\lambda$ | deviation |
|---|---|---|---|---|---|
| 32 | 19.2 | 0.6 | $5\times10^{7}$ | 0.9418 | $+1.1\times10^{-5}$ |
| 32 | 19.2 | 0.6 | $1\times10^{8}$ | 1.8836 | $+3.7\times10^{-2}$ |
| 32 | 19.2 | 0.6 | $1\times10^{9}$ | 18.84 | $+3.7\times10^{2}$ (`soliton_mass_radius` is 0: half of the mass is in the first sorted cell) |
| 64 | 9.6 | 0.15 | $5\times10^{7}$ | 0.9418 | $+2.3\times10^{-6}$ |
| 64 | 9.6 | 0.15 | $1\times10^{8}$ | 1.8836 | $+4.0\times10^{-6}$ |
| 64 | 9.6 | 0.15 | $2.5\times10^{7}$ | 0.4709 | $-8.4\times10^{-3}$ (wide soliton: file $r_{1/2}/\lambda=1.47$ against $L/2=4.8$) |

For `dim` 1 and 2 the formula above is still the 3D spherical one: the mass on a 2D grid (N = 64, $L=9.6$, $M_\mathrm{des}=5\times10^7$) is 0.577 of $M_\mathrm{des}$ **[run]**. The constructor gives a `UserWarning` for `dim != 3` ("desired_soliton_mass is not reached on the grid") **[test: `test_wave_function_fixes.py`]**.

(wf-soliton-numbers)=
## Radius and core mass

Let $\rho_i=\lvert\psi_i\rvert^2$ on cell $i$, $r_i=\lvert\mathbf x_i-\boldsymbol\mu\rvert$ the Euclidean distance of the cell centre to `means`, $dV=\prod_d\Delta x_d$, and let the cells be sorted by $r_i$ (`numpy.argsort`). The three numbers are computed once in the constructor, in this order, from the `psi` that exists at that time (after the rescaling):

| Attribute | Definition |
|---|---|
| `soliton_radius` | $r_\mathrm{half}=r_k$ with $k$ the first sorted cell with $\rho_k\le\tfrac12\max_i\rho_i$; `None` if there is none |
| `soliton_mass_radius` | $r_k$ with $k$ the first sorted cell whose cumulative mass $dV\sum_{j\le k}\rho_j$ reaches `mass_fraction` (0.5; must be in $(0,1]$) of $dV\sum_i\rho_i$; `None` if that total is zero or not finite |
| `soliton_dynamic_mass` | $dV\sum_{j<k}\rho_j$ with $k$ the first sorted cell with $\rho_k<10^{-3}\rho_{0}$, where $\rho_0$ is the density of the sorted-first cell (the cell nearest to `means`, not the maximum); the sum over all cells if no cell falls below the threshold |

Both radii are grid distances in the units of the run (a cell centre, not an interpolated radius). $\psi$ on the grid is already rescaled, so they are **not** divided by `scaling_lambda` **[test: `test_wave_function_fixes.py`]**. The three numbers are evaluated cell by cell on $\lvert\psi\rvert^2$ without the `multiplicity`; there is no spherical averaging, so they describe a soliton only for a centred, approximately spherical field.

Values for the profile file, $L=9.6$, N = 64 (**[run]**, `test_wave_function_fixes.py` checks the 5e7 and 1e8 rows; "file" is $r_{1/2}/\lambda$ with $r_{1/2}=0.690076$ the half-density radius of the file profile, $\phi=1/\sqrt2$, found by interpolation):

| $M_\mathrm{des}$ | $\lambda$ | `soliton_radius` | file | `soliton_mass_radius` |
|---|---|---|---|---|
| $2.5\times10^{7}$ | 0.4709 | 1.4697 | 1.4654 | 2.1372 |
| $5\times10^{7}$ | 0.9418 | 0.7348 | 0.7327 | 1.0712 |
| $1\times10^{8}$ | 1.8836 | 0.3674 | 0.3664 | 0.5408 |

(the cell spacing is 0.15, so the values are resolved to about one spacing). `soliton_radius` is read by `tests/sink/test_sink_oscillation_in_soliton.py` to place a sink at a fraction of the half-density radius. Checkpoints store all three diagnostics.
