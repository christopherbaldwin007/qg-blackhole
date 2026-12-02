# Project spec (self-written prompt)

**Build a Python project, "Quantum-corrected black holes: geometry, orbits, light and evaporation",
for a mathematically trained reader (pure math + physics background).**

## Physical case
A small primordial black hole drifting in empty space, a few Planck masses at the end of its life.
Model it with the renormalization-group-improved Schwarzschild metric of asymptotically safe
quantum gravity (Bonanno & Reuter, 2000): Newton's constant runs with distance,
G(r) = G0 r^3 / (r^3 + w G0^2), with w = 118/(15 pi), so

    ds^2 = -f dt^2 + dr^2/f + r^2 dOmega^2,   f(r) = 1 - 2 M r^2 / (r^3 + w)   (Planck units).

## Required content
1. **Differential geometry, done twice.** A general numerical engine that takes any metric g_{mu nu}(x)
   and produces Christoffel symbols, the Riemann tensor, Ricci tensor/scalar and the Kretschmann
   invariant by finite differences. Closed-form curvature for static spherically symmetric metrics.
   Cross-check the two to show the engine is correct.
2. **Behaviours to model**
   - horizon structure vs mass: two horizons, extremal (critical) mass, no horizon below it
   - curvature: singularity resolved (finite Kretschmann, de Sitter core); effective energy density
     and energy conditions
   - tidal forces on an infalling probe (geodesic deviation)
   - timelike geodesics: precessing orbits, ISCO shift
   - null geodesics: light bending, photon sphere, shadow size
   - thermodynamics: Hawking temperature, heat capacity sign change, entropy, cold remnant
   - evaporation history M(t) ending at a remnant instead of exploding
   - scaling of quantum corrections from Planck-mass to stellar black holes
3. **Numerics:** integrate geodesics with the generic Christoffel engine (not the hand-reduced
   equations) and track the conserved quantities E, L and the norm g(u,u) as checks.
4. **Figures** for every behaviour, saved to `figures/`.
5. **Paper** (LaTeX -> PDF) with the full derivations, results, limitations, and a closing note on
   applications of the same mathematics to quantitative finance.
6. Libraries: numpy, scipy (solve_ivp, brentq, quad), matplotlib. No sympy (not installed).
