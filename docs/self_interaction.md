# Self-interaction of the wave functions

(self-interaction-models)=
## Models (`self_int_model`)

Equation in code units ($\tilde\hbar=\hbar/m$, $\psi$ carries the **mass density**, $\rho=\lvert\psi\rvert^2$):
$i\tilde\hbar\,\partial_t\psi=\big[-\tfrac{\tilde\hbar^2}{2}\nabla^2+V_\mathrm{ext}+\Phi+V_\mathrm{self}\big]\psi$. Each term is applied as one kick
$\exp(-i\,dt\,V/\tilde\hbar)$ in the split-step scheme, recomputed from the current $\psi$ at every kick (also in orders 4 and 6).

| `self_int_model` | alias | $V_\mathrm{self}\,\psi$ | parameters |
|---|---|---|---|
| 0 | `'none'` | none (default; no extra operation, bitwise identical to the code without the switch) | |
| 1 | `'kerr'` | $g\,\lvert\psi\rvert^2\psi$ | `self_int_g` $=g$ (code units) |
| 2 | `'ispin'` | $-\kappa\,[(\boldsymbol\psi\!\cdot\!\boldsymbol\psi)\,\psi_i^*+2(\boldsymbol\psi^*\!\cdot\!\boldsymbol\psi)\,\psi_i]$, $\kappa=\lambda\tilde\hbar^3/(4mc)$ | `self_int_lambda` $=\lambda$ (dimensionless) |
| 3 | `'cubic_quintic'` | $(g\,\lvert\psi\rvert^2+g_5\lvert\psi\rvert^4)\,\psi$ | `self_int_g`, `self_int_g5` |

Without `use_units` all of $\tilde\hbar$, $m$, $c$ are 1 (so $\kappa=\lambda/4$).

**Kerr (1).** Standard cubic nonlinearity of the Gross-Pitaevskii equation, $V=g\lvert\psi\rvert^2$ with the **own** density of each wave function
(not the baryons, not the other wave functions). $g$ is in code units, i.e. $\Phi$ and $g\lvert\psi\rvert^2$ are both [length²/time²]. For a
scattering length $a_s$ (code length units): $g=4\pi a_s\tilde\hbar^2/m_\mathrm{code}$ (the GPE $g_\mathrm{phys}=4\pi\hbar^2a_s/m$ for the number density, divided by
$m^2$ because $\psi$ is the mass density). `Simulation_Class.self_int_g_from_scattering_length(a_s)` computes it; the test
`tests/ULDM/test_selfint_models.py` compares it to $4\pi\hbar^2a/m^3$ converted by astropy to kpc$^5$/(Msun Gyr$^2$). $g>0$ repulsive, $g<0$ attractive.
The kick conserves $\lvert\psi\rvert^2$, so the phase rotation is the exact flow of the potential part.

**i-SPin (2).** Jain & Amin, arXiv:2211.08433 eq. (2.4), verified in the paper: $\boldsymbol\Psi=(\psi_1,\dots,\psi_n)$ are Cartesian components (SO($n$) symmetry),
$\boldsymbol\Psi\!\cdot\!\boldsymbol\Psi=\sum_j\psi_j^2$ (**no** conjugate), $\boldsymbol\Psi^\dagger\!\cdot\!\boldsymbol\Psi=\sum_j\lvert\psi_j\rvert^2$, $\Psi$ is the number-density
amplitude, $\lambda>0$ attractive, $\lambda$ the dimensionless coupling of eq. (2.2) (not the rescaled $\tilde\lambda$ of eq. 2.12). With $\psi=\sqrt m\,\Psi$ and the
equation divided by $m$ one gets the $\kappa$ above. **All wave functions of the simulation form the one vector** (for example separate `Wave_function` objects that are the Cartesian components); their own multiplicity is ignored.
The components must be Cartesian (real-basis) amplitudes. The fields of a `Wave_vector_class` with `spin` $\ge1$ are amplitudes in the complex spherical basis ordered by $m$,
where the invariant is $\boldsymbol\psi\!\cdot\!\boldsymbol\psi=\psi_0^2-2\psi_+\psi_-$ (spin 1) and not $\sum_m\psi_m^2$; `initialize_simulation()` therefore raises `UnsupportedCombinationError`
for `self_int_model='ispin'` with such fields (`tests/other/test_ispin_basis_guard.py`). A scalar (`spin=0`) wave vector is allowed, and so are fields whose amplitudes you fill with Cartesian components yourself after setting `wave.spherical_spin_basis = False`.
The kick is solved **exactly for all components at once**
(`Propagator_Class.apply_ispin_kick`). With $\Lambda\equiv\kappa/\tilde\hbar$ (**not** the dimensionless $\lambda$; $\Lambda$ has the units of 1/(density $\times$ time)),
$\rho$ and $\lvert s\rvert$, $s=\boldsymbol\psi\!\cdot\!\boldsymbol\psi$, are conserved at every point, $s\to s\,e^{6i\Lambda\rho t}$, and the
rest is a rotation with $\omega=\lvert\Lambda\rvert\sqrt{\rho^2-\lvert s\rvert^2}$. For one component the model is Kerr with $g=-3\kappa$.

**Cubic-quintic (3).** $V=g\lvert\psi\rvert^2+g_5\lvert\psi\rvert^4$, the standard model of nonlinear optics and of BECs with three-body interaction; chosen as the
third model because the potential is again a real function of $\lvert\psi\rvert^2$ (exact phase kick, closed-form energy, no new numerical method).

## Energy

The logged `W` (and therefore `E_total`) contains $U_\mathrm{self}$; `W_self` (gravity) and `W_static` do not. Kerr: $\tfrac g2\int\lvert\psi\rvert^4dV$; cubic-quintic: $\int(\tfrac g2\lvert\psi\rvert^4+\tfrac{g_5}3\lvert\psi\rvert^6)dV$;
i-SPin: $-\tfrac\kappa2\int(\lvert s\rvert^2+2\rho^2)dV$. These are the functionals whose derivative with respect to $\psi_i^*$ is the potential term.

## Not validated

The relation of $\lambda$ (or $g$) to the axion decay constant $f_a$ or to a physical scattering length of the ULDM particle is **not** checked against a publication.
For orientation: a scalar field with $\lambda\sim m^2/f_a^2$ gives $\lambda\sim10^{-96}$ for $m=10^{-22}$ eV and $f_a=10^{17}$ GeV, and $|\psi|^2$ in $M_\odot/\mathrm{kpc}^3$. At this mass, $\kappa/\lambda \simeq 6.9\times10^{85}$ in code units. For $\lambda=10^{-96}$ this gives $\kappa\simeq6.9\times10^{-11}$.
