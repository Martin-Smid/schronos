(nb-numerics)=
# Numerical scheme

This page describes what `NBody.deposit_to_grid`, the force interpolation, `NBody.drift` and `NBody.integrate_leapfrog` compute. The class is on [Particles](nb-class), the checked results on [Performance and validation](performance_and_validation.md).

(nb-grid)=
## Grid and coordinates

The grid has $N_g=$ `sim.N` nodes per axis (the same number for every axis) on the box $[x_\mathrm{min},x_\mathrm{max})$ per axis with $L_d=x_{\mathrm{max},d}-x_{\mathrm{min},d}$, spacing $\mathrm dx_d=L_d/N_g$ and cell volume $\mathrm dV$. The fields (density, force components) are stored at the **nodes** $x_i=x_\mathrm{min}+i\,\mathrm dx$, $i=0,\dots,N_g-1$; $x_\mathrm{max}$ is not a node (for $N_g=32$ on $[-1,1)$ the first axis runs from $-1$ to $0.9375$ **[run]**). "Cell" below means the interval $[x_i,x_{i+1})$ between two neighbouring nodes in which a particle lies; the density carried by a node is the mass assigned to it divided by $\mathrm dV$. A particle coordinate $p$ is wrapped, $p\to x_\mathrm{min}+\big((p-x_\mathrm{min})\bmod L\big)$, and then expressed in grid units

$$
s=\frac{p-x_\mathrm{min}}{L}\,N_g,\qquad i_0=\lfloor s\rfloor,\qquad t=s-i_0\in[0,1).
$$

The particle lies between the nodes $i_0$ and $i_1=(i_0+1)\bmod N_g$ with the linear weights $1-t$ and $t$. The same arithmetic is used for the deposit and for the interpolation, so a particle outside the box acts as its periodic image. For `dim` equal to 1, 2 or 3, density and force grids have shape `(N_g,) * dim`. The cell measure is $\mathrm dV=\prod_d\mathrm dx_d$.

(nb-deposit)=
## Deposit: cloud in cell

`deposit_to_grid` returns the density in mass per volume,

$$
\rho_{\mathbf i}=\frac{m_\mathrm{particle}}{\mathrm dV}\sum_p\prod_d W^d_{i_d}(p),\qquad W_{i_0}=1-t,\quad W_{i_1}=t,\quad\text{otherwise }0,
$$

CIC assigns each particle to $2^{\mathrm{dim}}$ periodic corner nodes. The contributions are added in one CUDA kernel with double-precision `atomicAdd` onto the flattened array (so particles that share a node are summed correctly; see [Performance notes](../performance_notes.md)). The result is `float64`, allocated on every call that misses the cache; the node index is computed in `int32`. The call is one CUDA kernel launch ([Cost](nb-cost)).

The weights of one particle sum to 1, so the deposited mass equals $N\,m_\mathrm{particle}$ mathematically for any particle positions; in floating point it holds up to rounding. In the run below the relative error of the total mass was 0, which is a result of that case, not a proof of bitwise-exact conservation for other configurations. The first moment is conserved in the same sense for particles whose cell does not straddle the periodic boundary. Properties measured with the `Baryons` class on $N_g=32$, $[-1,1)^3$ ([example 1](nb-example-deposit)) **[run]**:

- a particle at a known offset $(0.25,0.5,0.75)$ cells from the node $(5,7,9)$ gives exactly 8 non-zero nodes with the masses $m\,W^xW^yW^z$ (largest deviation from the expected values 0);
- a particle $0.25$ cell below $x_\mathrm{max}$ gives $0.25\,m$ to node 31 and $0.75\,m$ to node 0 on that axis; a particle at $x=-1.3$ gives the same array as one at $x=0.7$;
- the total mass $\sum\rho\,\mathrm dV$ equals $N m_\mathrm{particle}$ (relative error 0 for 1000 particles);
- repeated deposits of the same positions agree to rounding, not bit for bit: the atomic additions are made in an order that the GPU decides (identical arrays for 1 to 10 particles, differences up to $3\times10^{-16}$ relative for $10^5$ particles);
- the first moment $\sum\rho\,\mathbf x\,\mathrm dV$ equals $m_\mathrm{particle}\sum_p\mathbf p$: the centre of mass of the grid and of the particles differ by $1.5\times10^{-17}$ for particles in $[-0.8,0.8]^3$ (far from the boundary, where the coordinates are not wrapped).

(nb-cache-scheme)=
The result is cached in `_density_cache`; `_density_cache_valid` is set to `True` after a deposit and to `False` by `invalidate_density_cache()`, which `drift`, `integrate_leapfrog` (twice) and every `initialize_*` call. A particle moved by other code (a sink, the user) needs an explicit `invalidate_density_cache()` ([cache](nb-cache)).

(nb-force)=
## Force on the particles

`drift` accepts the force in two forms, chosen by the type of `potential_grid`:

- a tuple or list with one array per active axis, each of shape `(N_g,) * dim`. Three entries are also accepted, and only the first `dim` are used. This is what `Evolution_Class` passes: the grids of $-\nabla\Phi$ made by the Poisson solver ([Poisson solver and forces](prop-forces)); a `ForceGrids` object is replaced by its Gaussian-filtered `for_particles()` grids ([Gravity of the particles](nb-gravity)). The arrays are read only. A wrong number of arrays or a wrong shape raises `ValueError` (without the check CuPy advanced indexing would wrap indices of a wrongly sized grid) **[run]**, **[test: `test_particle_nbody_baryons.py`]**;
- a potential array $\Phi$ of shape `(N_g,) * dim` (`ValueError` otherwise): `interpolate_force_from_grid` forms $\mathbf F=-\nabla\Phi$ by FFT, $F_d=\mathrm{Re}\,\mathcal F^{-1}\big[-\mathrm i\,k_d\,\mathcal F[\Phi]\big]$ with $k_d=2\pi\,\mathrm{fftfreq}(N_g,\mathrm dx_d)$ in `complex128` (one forward transform total, followed by one inverse transform per active axis), and then interpolates. In `drift` this is done again at every force evaluation; the array form is not used by `Evolution_Class` and does not apply the Gaussian particle filter. Both forms give the same positions for a force grid made the same way (maximum difference of $x$ after one window: 0, earlier revision **[run]**).

The interpolation to the particle (`_interpolate_force_trilinear`) uses the weights and indices of the deposit: the force of a particle is the weighted sum of its $2^{\mathrm{dim}}$ corner values,

$$
\mathbf F_p=\sum_{\text{corners}}\left(\prod_d W^d_{i_d}\right)\mathbf F_{\mathbf i},
$$

evaluated by nested linear interpolation in axis order. The result `(N, dim)` is `float64`. The interpolated force is continuous but piecewise linear in each coordinate: its derivative jumps at the cell faces. For a smooth field the error is that of linear interpolation: for $\Phi=A\sum_d(1-\cos kx_d)$ with $k\,\mathrm dx=0.196$ the largest error of the force at 2000 random points was $4.79\times10^{-3}$ of the largest force (the bound $(k\,\mathrm dx)^2/8=4.82\times10^{-3}$), at the nodes $6\times10^{-14}$ in absolute value, and the values at $x=0.99$ and $x=-1.01$ were identical (periodic images, earlier revision **[run]**) ([example 1](nb-example-deposit)).

(nb-selfforce)=
**Self-force.** With matching CIC deposition and interpolation weights and an antisymmetric discrete periodic force kernel, the instantaneous self-force of a particle cancels apart from floating-point rounding when the force is evaluated at the same particle position that was used for the deposit. The kernel of the project satisfies the assumption: the Poisson solver multiplies $\hat\rho$ by a real function of $\lvert\mathbf k\rvert$ that is even in $\mathbf k$ (zero mode removed), and `Propagator_Class.compute_force_grids_from_potential` differentiates with $-\mathrm i k_j$ per axis with the Nyquist wavenumber of the derivative axis set to zero for an even $N_g$, so the discrete derivative is antisymmetric. The potential-array route of `NBody` takes the real part of the full complex transform, which removes the Nyquist term in the same way (for a real $\Phi$ its coefficient is real and $-\mathrm ik\hat\Phi_{N/2}$ is imaginary). Measured with the Poisson solver of the simulation ([example 5](nb-example-selfforce), **[run]**): for one particle of $10^9$ Msun at an off-node position the acceleration from its own density was $3.3\times10^{-11}$ kpc/Gyr², for a pair at distance 0.39 kpc the acceleration of each is $2.79\times10^{4}$ kpc/Gyr² and $\lvert\mathbf a_1+\mathbf a_2\rvert=5.4\times10^{-11}$ (ratio $10^{-15}$, the rounding of the FFTs; the Gaussian filter is even in $\mathbf k$ and keeps the symmetry). This is a statement about one instant. A `drift` call holds its supplied grid fixed while particles move. Instantaneous cancellation applies when the interpolation and deposit use matching positions.

(nb-gravity)=
## Gravity of the particles on the mesh

The gravity between particles, and between particles and the other components, is particle–mesh with Gaussian-shaped particles:

1. **Deposit.** CIC to the nodes ([above](nb-grid)); the densities of all `NBody` components other than sinks are added.
2. **Source shape.** The summed particle density is multiplied in Fourier space by $W(\mathbf k)=\exp(-\tfrac12\sigma^2\lvert\mathbf k\rvert^2)$ with $\sigma_a=0.85\,\mathrm dx_a$ along axis $a$ (`PARTICLE_FILTER_SIGMA`), once for all components (one `rfftn` and one `irfftn`), and added to the density of the wave functions and the gas. $W(0)=1$, so the mass is conserved (the zero mode of $k^2$ is not replaced by the Poisson regularisation constant here).
3. **Poisson solver** on the total density, as for every component.
4. **Receiver.** The particles read the spectral gradient of the same potential multiplied by $W$: $\hat{\mathbf F}_\mathrm{p}=-\mathrm i\mathbf k\,W\hat\Phi$ (three extra `irfftn`, built lazily only when `NBody` components are present), then CIC interpolation. Wave functions, gas and sinks use the unfiltered force grids; $\psi$ feels $\Phi$ directly. The tuple returned by `compute_force_grids_from_potential` is a `ForceGrids`; `drift` and `Evolution_Class` call its `for_particles()`.

**Why.** The spectral gradient of the potential of a bare CIC point source rings at the grid scale along grid axes. The ringing amplitude decreases more slowly with separation than the Newtonian force ($1/r^2$), so the relative error can grow. Force reversals depend strongly on orientation: for $N=64$ against the Ewald force of the periodic lattice, axial pairs at 4 to 16 $\mathrm dx$ had the wrong sign in 23 to 49 % of 90 random sub-cell offsets, random orientations in at most 1.2 %, diagonal pairs in none. The momentum of the pair, the self-force and the pair symmetry stay at rounding level (so tests that only check them do not see the defect). The Gaussian shape removes the grid-scale content of source and receiver; it keeps exact discrete reciprocity of the spectral operators and the unmodified $\psi$ and sink paths.

**$W$ and $W^2$.** A mode of the particle density enters the potential through $W$ and the force on a particle reads it through $W$ again, so the interaction of two particles has the kernel $W^2=\exp(-\sigma^2k^2)$, i.e. two Gaussian bodies of rms $\sigma$ interact like a Gaussian of rms $\sqrt2\sigma=1.20\,\mathrm dx$:

$$
F(r)=\frac{G m_1 m_2}{r^2}\Big[\operatorname{erf}\!\frac{r}{2\sigma}-\sqrt{\tfrac{2}{\pi}}\,\frac{r}{\sqrt2\sigma}\,e^{-r^2/4\sigma^2}\Big],
$$

which gives $F/F_\mathrm{Newton}\simeq0.90$ at $3\,\mathrm dx$ and $0.99$ at $4\,\mathrm dx$ in the continuum. These values exclude CIC deposition, interpolation and periodic images. A particle in the field of a smooth external density (wave function, gas) is smoothed once, by $W$ (rms $\sigma$); a Gaussian sink of rms $\sigma_b$ acts as a body of rms $\sqrt{\sigma^2+\sigma_b^2}$. Linear modes of the particle density therefore grow with the transfer function $T=W^2$ ([Cosmology](../cosmology.md)).

**Effective softening and near field.** The force is smooth and tends to zero linearly at $r\to0$; there is no singularity and no separate softening parameter. $F/F_\mathrm{Newton}$ for pairs at $N=64$ (mesh measurement with CIC, median of 500 random orientations, axial median in brackets): 0.83 (0.83) at $3\,\mathrm dx$, 0.97 (0.97) at 4, 1.00 at 6 and beyond. The median force is thus Newtonian to about 3 % from $4\,\mathrm dx$ and below $\approx3\,\mathrm dx$ the pair interaction is softened with a length that scales with $\mathrm dx$ (halving $\mathrm dx$ halves the softened region). Close encounters within about $2\,\mathrm dx$ are not resolved; this is a collisionless scheme.

**Accuracy** (axial pairs on the nodes against the Ewald force, the worst case, $r\ge8\,\mathrm dx$ up to $L/4$): the ratio stays within $[0.989,1.011]$ for $N=512$ and $[0.978,1.022]$ for $N=1024$; with sub-cell offsets $[0.977,1.024]$ for every $N$ from 64 to 1024. The remaining $\approx2.4$ % is the linear interpolation of the force to the particle and is independent of $N$ in units of the local force; the removed ringing gave ratios of $-10$ to $+12$ at $N=64$ and $-177$ to $+178$ at $N=1024$. With the smaller $\sigma=0.7\,\mathrm dx$ the ringing still reached 15 % at $N=512$ and 30 % at $N=1024$, which is why $0.85$ was chosen ([study scripts](nb-gravity-studies)). Self-force $<2\times10^{-16}\,GM/\mathrm dx^2$, pair symmetry $\lvert\mathbf a_1+\mathbf a_2\rvert/\lvert\mathbf a_1\rvert<10^{-15}$, discrete reciprocity of a particle and a smooth density $10^{-16}$ **[run]**. The ratio against the Ewald force of the particle is a statement about the pair kernel; the whole-population dynamics are not validated beyond the tests listed on [Performance and validation](nb-tests).

**Periodic and isolated boundaries.** The filter belongs to the periodic spectral gradient. With `poisson_boundary="isolated"` the gradient is the fourth-order finite difference with one-sided stencils at the edges, which does not ring; the filter is not applied and the particles stay CIC point sources, without the Gaussian softening of the periodic case (their near field is that of unfiltered CIC). The finite-difference gradient is not the exact adjoint of the interpolation used by $\psi$ and sinks (sinks are not available with isolated gravity); the discrete reciprocity of a particle with a smooth density, $2\times10^{-3}$ for $\psi$ and $3\times10^{-2}$ for a sink-like blob in the study of the finite-difference option, holds only to this accuracy **[run]**. The isolated path itself is checked directly (`tests/particle/test_particle_isolated_gravity.py`, production zero-padded Green-function solver, $N=64$, 36 orientations per separation inside the central part of the box, reference $1/r^2$): every pair attracts; radial $a/a_\mathrm{Newton}$ in $[0.94,1.51]$ at $2\,\mathrm dx$, $[0.89,1.05]$ at 3, $[0.96,1.05]$ at 4, $[0.99,1.02]$ at 6 and 8, $[0.996,1.009]$ from 12 to $24\,\mathrm dx$; transverse error $\le0.15,0.10,0.03,0.03,0.009,0.02,10^{-3},10^{-3}$ of Newton at $r=2,3,4,6,8,12,16,24\,\mathrm dx$; self-force $10^{-16}$ (against $1.6\times10^{-2}$ of Newton at $8\,\mathrm dx$); pair symmetry $\le2\times10^{-13}$ **[run]**. The results of the periodic finite-difference study are not evidence for this solver.

**Cost.** Per step of an order-2 run with time-centred force (two densities and two force-grid evaluations) the filter adds 2 `rfftn` and 2 `irfftn` for $\psi$ + particles (4 + 8 → 6 + 10 real transforms: the density is filtered twice and the three filtered force grids are built twice, but the three unfiltered force grids are built only when a gas component reads them, see below), one real half-spectrum array $W$ and, per force evaluation, three force grids and the kept spectrum $\hat\Phi$; nothing of this is done without `NBody` components. See [particle timings](performance_and_validation.md#particle-filter-timings).

**Other limits.** The grid-scale content of $\psi$ is not conserved in momentum by the kick whatever the particle operator is ($\psi$ speckle with $k_c=1.5$: median $|\dot P_\psi+M a_p|/|Ma_p|=0.16$ with the filter, 0.25 without; smooth and $k_c=0.5$ fields $\le5\times10^{-7}$ with the filter **[run]**).

(nb-drift)=
## One `drift` call

`drift(dt, potential_grid, first_step=False, last_step=False)` advances the particles from $t$ to $t+\Delta t$ ($\Delta t=$ `dt`, a Python scalar or a 0-dimensional CuPy array, positive or negative) in a force that the caller computed from the grid; the force grids are not recomputed inside. The sequence:

1. `dt` is converted to a Python float; a non-finite `dt` raises `ValueError`. The window is $\lvert\Delta t\rvert$. The density cache is invalidated.
2. The force argument is validated ([shapes](nb-force)). This happens also for $\Delta t=0$ and for an empty component.
3. For $\Delta t=0$, or a component with no particles (`positions` has no rows, e.g. after all particles were removed by sinks), the call returns here: no force evaluation, no change of the arrays **[run]**, **[test: `test_particle_nbody_baryons.py`]**.
4. Grid spacing must contain one positive finite value per active axis. $v_\mathrm{max}=\max_p\lvert\mathbf v_p\rvert$; if it is not finite, `FloatingPointError`; otherwise $v_\mathrm{max}\to\max(v_\mathrm{max},10^{-10})$ and

   $$
   \Delta t_v=0.25\,\frac{\min_d\Delta x_d}{v_\mathrm{max}}.
   $$

5. The force at the current positions gives $a_\mathrm{max}=\max_p\lvert\mathbf a_p\rvert$; if it is not finite, `FloatingPointError` (non-finite positions end here too, since they give non-finite forces **[run]**); if $a_\mathrm{max}<10^{-15}$ the acceleration does not limit the step, $\Delta t_a=\lvert\Delta t\rvert$; otherwise

   $$
   \Delta t_a=0.2\sqrt{\frac{\min_d\Delta x_d}{a_\mathrm{max}}}.
   $$
6. The number of substeps and the signed substep,

   $$
   n=\operatorname{clip}\!\left[\max\!\left(\Big\lceil\frac{\lvert\Delta t\rvert}{\Delta t_v}\Big\rceil,\Big\lceil\frac{\lvert\Delta t\rvert}{\Delta t_a}\Big\rceil\right),1,50\right],\qquad \Delta t_s=\frac{\Delta t}{n}.
   $$
   When the criteria ask for more than 50 substeps the limit stays at 50 and a `RuntimeWarning` is issued: at occurrences 1, 101, 201 and so on for the object (the count is kept in `_substep_cap_hits`; Python's warning filter may suppress repeated identical messages in addition) **[run]**, **[test: `test_particle_nbody_baryons.py`]**. The particles then move with a coarser step than the criteria ask for.
7. Opening half drift: $\mathbf x\mathrel{+}=\mathbf v\,\Delta t_s/2$, wrap.
8. For $i=0,\dots,n-1$: force at the current positions, $\mathbf v\mathrel{+}=\mathbf F\,\Delta t_s$, then $\mathbf x\mathrel{+}=\mathbf v\,\Delta t_s$ (the last substep $\Delta t_s/2$), wrap.

The result is the sequence $D(\Delta t_s/2)\,K\,D\,K\,D\cdots K\,D(\Delta t_s/2)$: the drifts between two kicks are full substeps, the total drift and the total kick are both $\Delta t$ (drift–kick–drift leapfrog with $n$ substeps), and positions and velocities are both at $t+\Delta t$ at the end. A call needs $n+1$ force evaluations (the first one for the criteria): 2 for $n=1$, 10 for $n=9$, 51 for the capped case **[run]**. The maximum speed and acceleration are transferred to the host together. Converting a CuPy scalar `dt` to a Python float incurs a separate transfer. `first_step` and `last_step` are accepted and not used: the result with both set is bitwise identical to the result without them (earlier revision **[run]**). The wrap is $x\to x_\mathrm{low}+\big((x-x_\mathrm{low})\bmod L\big)$ after every drift piece, so `positions` stay inside the box after a call.

The criteria are evaluated once per window, from the velocities and accelerations at the start; they bound the displacement $v\,\Delta t_s\le0.25\,\mathrm dx$ and the acceleration step only for those values. If a particle accelerates strongly during the window, or the cap of 50 is reached, the displacement per substep can exceed the bound; values that turn non-finite inside the window are detected only at the start of the next call. For $n=1$ the criteria do not act at all.

**Order in $\Delta t$.** With one substep per window the position error against an accurate integration in the same interpolated field falls as $h^2$ (order 2.00 at every halving, [example 2](nb-example-oscillator)); with the substep criteria active the number of substeps changes with $\Delta t$ and the error does not follow a power of $h$ ([example 2](nb-example-oscillator)).

**Negative `dt`.** The substep count is computed from $\lvert\Delta t\rvert$ and the integration keeps the sign: for the same state a window $+\Delta t$ and a window $-\Delta t$ use the same $n$ (10 force evaluations each for $\lvert\Delta t\rvert=0.2$ at $x=0.3$ in the field of example 2 **[run]**, **[test: `test_particle_nbody_baryons.py`]**). Because $n$ depends on the state at the start of each window and the backward window starts from the final state, the method is not exactly time reversible in general; in the oscillator of example 2 two windows of $h=T/20$ followed by two of $-h$ returned the particle to $x_0$ to $10^{-15}$ (relative) **[run]**, which is a statement about that case.

**Non-finite and invalid input.** Non-finite `dt`, velocities or accelerations (hence also positions) at the start of a window raise (`ValueError`, `FloatingPointError`) before any array is changed **[run]**; force grids of a wrong number or shape raise `ValueError`. Nothing checks the values inside the window.

(nb-kdk)=
## `integrate_leapfrog`

`integrate_leapfrog(force_computer, dt)` is a kick–drift–kick step: (1) `invalidate_density_cache()`; (2) `forces = force_computer()`, $\mathbf v\mathrel{+}=\mathbf F\,\Delta t/2$; (3) $\mathbf x\mathrel{+}=\mathbf v\,\Delta t$ and periodic wrap along each active axis; (4) `invalidate_density_cache()` again, so that a force callback that deposits the density sees the moved particles; (5) `forces = force_computer()`, $\mathbf v\mathrel{+}=\mathbf F\,\Delta t/2$. The callback is responsible for returning the force of the current positions as an `(N, dim)` array; the method does not validate `dt` or the callback result, has no substeps and no time-step criteria. `Evolution_Class` and the sinks use `drift` for non-cosmological evolution. The second density seen by the callback is that of the drifted positions **[test: `test_particle_nbody_baryons.py`]**.

(nb-evolution-calls)=
## How `Evolution_Class` calls `drift`

In non-cosmological runs, `Evolution_Class` passes a tuple of three force grids, with only the active components used; the density that sources it is $\sum_i\lvert\psi_i\rvert^2$ plus the deposited density of all non-sink components, recomputed at each stage ([Time evolution](ev-order2)).

**Order 2.** With gravity enabled and `sim.baryon_time_centered_force = True` (the default), a trial particle drift uses the start force. The wave density advances, the gravity fields are rebuilt, and the particle state is restored and its density cache invalidated. The final `drift` uses the mean of the start and predicted end forces and keeps that mean grid fixed through its substeps. With the predictor disabled, `drift` uses the start-of-step grid. The time-centred option gave second-order convergence for a test particle in a time-varying source in `test_particle_time_centered_force.py`. See [time-centred force](ev-time-centred).

**Orders 4 and 6.** At every kick stage of the ψ composition the particles receive `drift(dt=h*c, potential_grid=forces_total)`, a full integrator call of length $h\,c$ with $c$ the kick coefficient of that stage, while ψ drifts between the stages with different coefficients ([orders 4 and 6](ev-order46)). The coefficients are computed in `Evolution_Class._calculate_coefficients_and_propagators`: order 4 has five kick stages $c=0.5227,\,-0.2992,\,0.5529,\,-0.2992,\,0.5227$ (the sequence $v_2,v_1,v_0,v_1,v_2$ of the code), order 6 has seven stages with $c=0.7845,\,0.2356,\,-1.1777,\,1.3152,\,-1.1777,\,0.2356,\,0.7845$; each set sums to 1. Negative $c$ gives a negative `dt` (two of five and two of seven stages); such a window uses the same substep rule as a positive one. Each particle drift uses a frozen force. Higher-order convergence of the wave function does not establish the same order for the particles (see [Simulation: order of evolution](sim-constructor)) **[unverified]**.

(nb-cosmology)=
## Comoving particle evolution

In both cosmology modes, register collisionless `NBody` components with `sim.add_baryons`. Store comoving coordinates in `positions` and specific canonical momenta $a^2\,\mathrm d\mathbf x/\mathrm dt$ in `velocities`, with $t$ the cosmic time. Both modes use synchronized kick–drift–kick in supercomoving time. At each endpoint they derive the grid force from the combined comoving density and weight the kick by the scale-factor integral over its half-step. They wrap particle coordinates and invalidate their densities after the full drift. The quiet-start regression in `test_cosmology_particles.py` checks fixed-step linear growth for particles alone and with a wave component.

Both modes use periodic, order-2 evolution. Fixed-step cosmology requires a fresh run. Adaptive cosmology selects its step size from the current state and can resume from a checkpoint to the original final scale factor. See [Cosmology](../cosmology.md).

(nb-conservation)=
## Conservation

| Quantity | Result |
|---|---|
| mass on the grid | exact in the CIC weights (they sum to 1), equal to $N m_\mathrm{particle}$ up to rounding; relative error 0 in the run of example 1 **[run]** |
| first moment (centre of mass) of the deposited density | equals that of the particles to $10^{-17}$ for particles away from the boundary **[run]** |
| energy of a particle in a static field | in the exact dynamics a particle in a static conservative field conserves $\tfrac12v^2+\Phi$ (its momentum changes); the fixed-step DKD leapfrog is second order and has a bounded energy error in a smooth conservative force: in the oscillator of [example 2](nb-example-oscillator) the largest relative change of $\tfrac12v^2+\Phi$ over one period is $2.5\times10^{-2},\,6.2\times10^{-3},\,1.5\times10^{-3},\,3.9\times10^{-4}$ for $h=T/20,\dots,T/160$ with one substep per window **[run]** |
| momentum of two self-gravitating particles | at one instant the pair forces cancel to $10^{-15}$. With the force frozen over a window the momentum is not conserved: $\lvert\mathbf v_1+\mathbf v_2\rvert/\lvert\mathbf v_1\rvert=4.7,\,2.4,\,1.2\times10^{-3}$ after $T=0.04$ Gyr for $h=2,1,0.5\times10^{-3}$ Gyr (first order in $h$, [example 5](nb-example-selfforce)); the cause is the frozen force, not the operator: with the grid rebuilt at every force evaluation it is $10^{-16}$, and with the time-centred force of the production default it is $4\times10^{-4},1\times10^{-4},1\times10^{-5}$ for $h=10^{-4},5\times10^{-5},2.5\times10^{-5}$ Gyr ([bound pair](nb-gravity-energy)) **[run]** |
| angular momentum, energy of a bound pair | time-centred force: $\Delta L/L\approx1$ %, $\max\lvert\Delta E\rvert\approx4$ % of $\lvert U_0\rvert$ over 0.05 Gyr, independent of $h$ (spatial error of the mesh force); frozen force: $\Delta L/L\approx0.6$ to 0.9 ([Energy and momentum](nb-gravity-energy)) **[run]** |

The force acts on a particle from the grid, so a particle in an external field does not conserve its own momentum; the energy of the whole system is booked by `Diagnostics` ([Energy diagnostics](ev-energy-diagnostics)). The oscillator of example 2 is one-dimensional on a grid axis, where the interpolated force is the derivative of its own antiderivative, so the energy of the interpolated field is well defined. In three dimensions the componentwise interpolation of a gradient grid does not in general commute with the gradient,

$$
\mathcal I[-\nabla\Phi]\neq-\nabla\,\mathcal I[\Phi],
$$

so the interpolated force is in general not the gradient of an interpolated scalar potential: exact energy conservation, and symplecticity of the map, are not claimed for an arbitrary interpolated field or for three-dimensional trajectories. The symmetric DKD structure is that of a fixed-step leapfrog; with the substeps chosen from the state at the start of each window the map is state dependent and is not a fixed symplectic integrator. The momentum row measures the integrator, the interpolation and the frozen force of the window together, in the periodic box with the Poisson solver of the simulation; the share of the frozen force was not separated.

(nb-limitations)=
## Limitations

- **Force held fixed during a drift.** The start-force option lags the moving particle density. The time-centred predictor reduces that lag by averaging the start and predicted end force grids before the final drift. See [instantaneous self-force](nb-selfforce).
- **Self-gravitating populations.** The tests use test particles (1 Msun) or a pair; the dynamics of a population of many massive particles that dominate the potential, with ψ, was not validated.
- **Higher orders.** The coupled evolution of particles in orders 4 and 6 was not validated and is not claimed to be of higher order.
- **State-dependent substepping.** The substep count depends on the particle state at the start of a window and is capped at 50; the map is therefore not a fixed-step symplectic or exactly time-reversible integrator.
- **Initial conditions.** The profiles do not solve for equilibrium: the velocities are prescriptions (bulk velocity, noise, circulation law, flat rotation) that do not use the potential.
- **Extended profiles in a periodic box.** An untruncated Hernquist sphere or a disk extends beyond the box; the wrapped images overlap and the periodic Poisson solver sees the sum.
- **Interpolation.** Linear interpolation of the force grid is C0 and its error scales with $(k\,\mathrm dx)^2$ for a mode of wavenumber $k$; structure on the scale of a few nodes is represented poorly.
- **Deposit.** Atomic additions make the deposited density reproducible to rounding only.
