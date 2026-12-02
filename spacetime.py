"""
spacetime.py -- the quantum-corrected (asymptotic-safety) black hole and its
Schwarzschild limit, with closed-form geometry, orbits, light and thermodynamics.

Planck units throughout: G0 = hbar = c = k_B = 1.  Masses in Planck masses,
lengths in Planck lengths, times in Planck times.

Model.  Bonanno & Reuter (2000) improve Schwarzschild with the running Newton
coupling of asymptotically safe gravity,
    G(r) = G0 r^3 / (r^3 + omega (r + gamma M)),  omega = 118/(15 pi), gamma = 9/2.
Our main model is its Hayward-type closure: the cutoff term is replaced by a
constant Planck volume omega, so G(r) = r^3/(r^3 + omega) and
    ds^2 = -f dt^2 + dr^2/f + r^2 (dtheta^2 + sin^2 theta dphi^2)
    f(r) = 1 - 2 M r^2 / (r^3 + omega).
This keeps the de Sitter core, two horizons, extremal mass and cold remnant in
closed form.  omega = 0 gives Schwarzschild.  BRFull is the original metric.
"""

import numpy as np
from scipy.optimize import brentq, minimize_scalar

OMEGA_QG = 118.0 / (15.0 * np.pi)          # ~ 2.5041, from the running of G
SIGMA_SB = np.pi ** 2 / 60.0               # Stefan-Boltzmann (photons), Planck units


class StaticBH:
    """Static spherically symmetric black hole with f(r) = 1 - 2 M r^2/(r^3 + omega)."""

    def __init__(self, M, omega=OMEGA_QG):
        self.M, self.w = float(M), float(omega)

    # ---- metric function and its derivatives (closed form) -------------------
    def f(self, r):
        return 1.0 - 2.0 * self.M * r ** 2 / (r ** 3 + self.w)

    def df(self, r):
        D = r ** 3 + self.w
        return 2.0 * self.M * r * (r ** 3 - 2.0 * self.w) / D ** 2

    def d2f(self, r):
        D = r ** 3 + self.w
        N = r ** 4 - 2.0 * self.w * r
        dN = 4.0 * r ** 3 - 2.0 * self.w
        return 2.0 * self.M * (dN * D - 6.0 * r ** 2 * N) / D ** 3

    def mass_function(self, r):
        """m(r) with f = 1 - 2 m(r)/r."""
        return self.M * r ** 3 / (r ** 3 + self.w)

    # ---- full 4x4 metric for the generic engine (coords t, r, theta, phi) ----
    def metric(self, x):
        t, r, th, ph = x
        fr = self.f(r)
        return np.diag([-fr, 1.0 / fr, r ** 2, r ** 2 * np.sin(th) ** 2])

    # ---- closed-form Christoffel symbols -------------------------------------
    def christoffel(self, x):
        t, r, th, ph = x
        fr, dfr = self.f(r), self.df(r)
        G = np.zeros((4, 4, 4))
        G[0, 0, 1] = G[0, 1, 0] = dfr / (2 * fr)
        G[1, 0, 0] = fr * dfr / 2
        G[1, 1, 1] = -dfr / (2 * fr)
        G[1, 2, 2] = -r * fr
        G[1, 3, 3] = -r * fr * np.sin(th) ** 2
        G[2, 1, 2] = G[2, 2, 1] = 1.0 / r
        G[2, 3, 3] = -np.sin(th) * np.cos(th)
        G[3, 1, 3] = G[3, 3, 1] = 1.0 / r
        G[3, 2, 3] = G[3, 3, 2] = np.cos(th) / np.sin(th)
        return G

    # ---- curvature invariants (closed form) ----------------------------------
    def ricci_scalar(self, r):
        return -self.d2f(r) - 4 * self.df(r) / r + 2 * (1 - self.f(r)) / r ** 2

    def kretschmann(self, r):
        return (self.d2f(r) ** 2 + 4 * self.df(r) ** 2 / r ** 2
                + 4 * (1 - self.f(r)) ** 2 / r ** 4)

    # ---- effective matter (Einstein tensor / 8 pi) ---------------------------
    def rho(self, r):
        return 3 * self.M * self.w / (4 * np.pi * (r ** 3 + self.w) ** 2)

    def p_tangential(self, r):
        # p_r = -rho ; conservation gives p_t = -rho - (r/2) rho'
        D = r ** 3 + self.w
        drho = -3 * self.M * self.w * 6 * r ** 2 / (4 * np.pi * D ** 3)
        return -self.rho(r) - 0.5 * r * drho

    # ---- tidal accelerations per unit separation (radial infall) -------------
    def tidal_radial(self, r):
        return -0.5 * self.d2f(r)          # >0 = stretching

    def tidal_transverse(self, r):
        return -0.5 * self.df(r) / r        # <0 = squeezing

    # ---- horizons ------------------------------------------------------------
    def horizons(self):
        """Roots of f(r)=0, i.e. of r^3 - 2 M r^2 + omega = 0, sorted (r_-, r_+)."""
        roots = np.roots([1.0, -2.0 * self.M, 0.0, self.w])
        real = np.sort(roots[np.abs(roots.imag) < 1e-10].real)
        return tuple(r for r in real if r > 0)

    @property
    def r_plus(self):
        h = self.horizons()
        return max(h) if h else None

    # ---- circular orbits, photon sphere, ISCO, shadow ------------------------
    def photon_sphere(self):
        g = lambda r: 2 * self.f(r) - r * self.df(r)
        lo = (self.r_plus or 0.1) * 1.0001
        return brentq(g, lo, 10 * self.M + 10)

    def shadow_radius(self):
        rp = self.photon_sphere()
        return rp / np.sqrt(self.f(rp))

    def L2_circular(self, r):
        return r ** 3 * self.df(r) / (2 * self.f(r) - r * self.df(r))

    def isco(self):
        lo = self.photon_sphere() * 1.01
        res = minimize_scalar(self.L2_circular, bounds=(lo, 20 * self.M + 20),
                              method="bounded", options={"xatol": 1e-10})
        return res.x

    # ---- orbit constants for turning points r1 < r2 --------------------------
    def EL_from_turning_points(self, r1, r2):
        f1, f2 = self.f(r1), self.f(r2)
        L2 = (f2 - f1) / (f1 / r1 ** 2 - f2 / r2 ** 2)
        E2 = f1 * (1 + L2 / r1 ** 2)
        return np.sqrt(E2), np.sqrt(L2)

    # ---- thermodynamics ------------------------------------------------------
    @staticmethod
    def mass_of_horizon(rh, w=OMEGA_QG):
        return rh / 2 + w / (2 * rh ** 2)

    @staticmethod
    def temperature_of_horizon(rh, w=OMEGA_QG):
        return (rh ** 3 - 2 * w) / (4 * np.pi * rh * (rh ** 3 + w))

    @staticmethod
    def entropy_of_horizon(rh, w=OMEGA_QG):
        return np.pi * rh ** 2 - 2 * np.pi * w / rh


def critical_mass(w=OMEGA_QG):
    """Extremal mass: below it there is no horizon."""
    return (27.0 * w / 32.0) ** (1.0 / 3.0)


def critical_radius(w=OMEGA_QG):
    return (2.0 * w) ** (1.0 / 3.0)


class BRFull(StaticBH):
    """Full Bonanno-Reuter metric f = 1 - 2 M r^2 / (r^3 + omega (r + gamma M))."""

    def __init__(self, M, omega=OMEGA_QG, gamma=4.5):
        super().__init__(M, omega)
        self.c = omega * gamma * M

    def f(self, r):
        return 1.0 - 2.0 * self.M * r ** 2 / (r ** 3 + self.w * r + self.c)

    def df(self, r):
        D = r ** 3 + self.w * r + self.c
        return 2.0 * self.M * (r ** 4 - self.w * r ** 2 - 2 * self.c * r) / D ** 2

    def d2f(self, r, h=1e-5):
        return (self.df(r + h) - self.df(r - h)) / (2 * h)

    def horizons(self):
        roots = np.roots([1.0, -2.0 * self.M, self.w, self.c])
        real = np.sort(roots[np.abs(roots.imag) < 1e-10].real)
        return tuple(r for r in real if r > 0)
