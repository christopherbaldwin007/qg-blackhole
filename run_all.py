"""
run_all.py -- validates the geometry engine, models every behaviour in the spec,
writes all figures to figures/ and all headline numbers to results.json.

    python run_all.py
"""

import json
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp, quad, cumulative_trapezoid

import geometry as geo
from spacetime import (StaticBH, BRFull, OMEGA_QG, SIGMA_SB, critical_mass, critical_radius)

plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight"})
QG, GR = "#c2410c", "#1d4ed8"          # quantum-corrected / Schwarzschild colours
FIG = "figures/"
results = {}
W = OMEGA_QG
MCR, RCR = critical_mass(), critical_radius()
results["omega"] = W
results["M_crit"] = MCR
results["r_crit"] = RCR
print(f"omega = {W:.5f}   M_crit = {MCR:.5f}   r_crit = {RCR:.5f}")


# =============================================================================
# 0. Validate the generic finite-difference engine against closed forms
# =============================================================================
def kerr_metric(M, a):
    def g(x):
        t, r, th, ph = x
        s2, c2 = np.sin(th) ** 2, np.cos(th) ** 2
        Sig, Del = r ** 2 + a ** 2 * c2, r ** 2 - 2 * M * r + a ** 2
        m = np.zeros((4, 4))
        m[0, 0] = -(1 - 2 * M * r / Sig)
        m[0, 3] = m[3, 0] = -2 * M * a * r * s2 / Sig
        m[1, 1] = Sig / Del
        m[2, 2] = Sig
        m[3, 3] = (r ** 2 + a ** 2 + 2 * M * a ** 2 * r * s2 / Sig) * s2
        return m
    return g


def kerr_K(M, a, r, th):
    c2 = np.cos(th) ** 2
    Sig = r ** 2 + a ** 2 * c2
    return 48 * M ** 2 * (r ** 6 - 15 * r ** 4 * a ** 2 * c2 + 15 * r ** 2 * a ** 4 * c2 ** 2
                          - a ** 6 * c2 ** 3) / Sig ** 6


val = []
for (M, r, th) in [(2.0, 0.6, 1.0), (2.0, 3.0, 1.0), (2.0, 9.0, 0.7), (5.0, 25.0, 1.2)]:
    bh = StaticBH(M)
    x = np.array([0.0, r, th, 0.3])
    G_num = geo.christoffel(bh.metric, x)
    G_ana = bh.christoffel(x)
    cur = geo.curvature(bh.metric, x)
    val.append({"metric": "QG", "M": M, "r": r, "theta": th,
                "max_dGamma": float(np.abs(G_num - G_ana).max()),
                "R_num": float(cur["ricci_scalar"]), "R_ana": float(bh.ricci_scalar(r)),
                "K_num": float(cur["kretschmann"]), "K_ana": float(bh.kretschmann(r))})
# Schwarzschild: Ricci-flat check
sch = StaticBH(2.0, omega=0.0)
cur = geo.curvature(sch.metric, np.array([0, 9.0, 1.0, 0]))
val.append({"metric": "Schwarzschild", "M": 2.0, "r": 9.0, "theta": 1.0,
            "max_abs_Ricci": float(np.abs(cur["ricci"]).max()),
            "K_num": float(cur["kretschmann"]), "K_ana": float(48 * 4 / 9.0 ** 6)})
# Kerr: non-diagonal metric, no symmetry shortcuts
for (r, th) in [(4.0, 0.8), (7.0, 1.3)]:
    cur = geo.curvature(kerr_metric(1.0, 0.9), np.array([0, r, th, 0]))
    val.append({"metric": "Kerr a=0.9", "M": 1.0, "r": r, "theta": th,
                "max_abs_Ricci": float(np.abs(cur["ricci"]).max()),
                "K_num": float(cur["kretschmann"]), "K_ana": float(kerr_K(1.0, 0.9, r, th))})
for v in val:
    v["K_rel_err"] = abs(v["K_num"] - v["K_ana"]) / abs(v["K_ana"])
    print(v)
results["validation"] = val


# =============================================================================
# 1. Metric function and horizon structure
# =============================================================================
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
r = np.linspace(1e-3, 14, 2000)
for M, ls in [(0.9, ":"), (MCR, "-."), (2.0, "-"), (4.0, "--")]:
    ax[0].plot(r, StaticBH(M).f(r), ls, color=QG, label=f"QG, M={M:.2f}")
ax[0].plot(r, StaticBH(2.0, 0).f(r), color=GR, lw=1, label="Schwarzschild, M=2")
ax[0].axhline(0, color="k", lw=0.6)
ax[0].set(ylim=(-2.5, 1.1), xlabel="r  [Planck lengths]", ylabel="f(r)",
          title="(a) Lapse function $f(r)=-g_{tt}$")
ax[0].legend(fontsize=8)

Ms = np.linspace(MCR + 1e-6, 6, 600)
rm, rp = zip(*[StaticBH(M).horizons() for M in Ms])
ax[1].plot(Ms, rp, color=QG, label="outer horizon $r_+$")
ax[1].plot(Ms, rm, color=QG, ls="--", label="inner (Cauchy) horizon $r_-$")
ax[1].plot(Ms, 2 * Ms, color=GR, lw=1, label="Schwarzschild $2M$")
ax[1].plot(MCR, RCR, "ko")
ax[1].annotate(f"extremal: $M_{{cr}}$={MCR:.3f}, $r_{{cr}}$={RCR:.3f}",
               (MCR, RCR), (2.1, 2.3), arrowprops=dict(arrowstyle="->"), fontsize=8)
ax[1].axvspan(0, MCR, color="0.9")
ax[1].text(0.15, 7.5, "no horizon", fontsize=8)
ax[1].set(xlim=(0, 6), ylim=(0, 12.5), xlabel="M  [Planck masses]", ylabel="radius",
          title="(b) Horizons vs mass")
ax[1].legend(fontsize=8, loc="upper left")
fig.savefig(FIG + "fig1_horizons.png")
plt.close(fig)

# =============================================================================
# 2. Curvature, effective matter, energy conditions
# =============================================================================
M = 5.0
bh, gr = StaticBH(M), StaticBH(M, 0)
r = np.logspace(-2, 2, 800)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].loglog(r, bh.kretschmann(r), color=QG, label="QG")
ax[0].loglog(r, gr.kretschmann(r), color=GR, label="Schwarzschild $48M^2/r^6$")
K0 = 96 * M ** 2 / W ** 2
ax[0].axhline(K0, color=QG, ls=":", lw=1)
ax[0].text(0.012, K0 * 2.5, r"core: $K\to 96M^2/\omega^2$", fontsize=8, color=QG)
ax[0].axvline(bh.r_plus, color="k", lw=0.6, ls="--")
ax[0].text(bh.r_plus * 1.1, 1e6, "$r_+$", fontsize=8)
ax[0].set(xlabel="r", ylabel=r"$K=R_{abcd}R^{abcd}$", title=f"(a) Kretschmann scalar, M={M:g}",
          ylim=(1e-9, 1e12))
ax[0].legend(fontsize=8)

r = np.linspace(1e-3, 4, 800)
rho, pt = bh.rho(r), bh.p_tangential(r)
ax[1].plot(r, rho, color=QG, label=r"$\rho=-p_r$")
ax[1].plot(r, pt, color="#7c3aed", label=r"$p_t$")
ax[1].plot(r, rho + pt, color="#059669", ls="--", label=r"$\rho+p_t$ (NEC $\geq 0$)")
ax[1].plot(r, rho + (-rho) + 2 * pt, color="k", ls=":", label=r"$\rho+p_r+2p_t$ (SEC)")
ax[1].axhline(0, color="k", lw=0.5)
sec_edge = r[np.argmax(pt > 0)]   # SEC: rho+p_r+2p_t = 2 p_t >= 0
results["SEC_violated_below_r"] = float(sec_edge)
ax[1].axvspan(0, sec_edge, color="#fde68a", alpha=0.5, label="SEC violated")
ax[1].set(xlabel="r", ylabel="Planck units", title="(b) Effective stress-energy (QG)")
ax[1].legend(fontsize=8)
fig.savefig(FIG + "fig2_curvature.png")
plt.close(fig)
results["K_core_M5"] = K0
results["Lambda_eff_M5"] = 6 * M / W

# =============================================================================
# 3. Tidal forces on an infalling probe
# =============================================================================
fig, ax = plt.subplots(figsize=(6.2, 3.8))
r = np.logspace(-2, 1.3, 600)
ax.plot(r, bh.tidal_radial(r), color=QG, label=r"QG radial $-f''/2$")
ax.plot(r, bh.tidal_transverse(r), color=QG, ls="--", label=r"QG transverse $-f'/2r$")
ax.plot(r, gr.tidal_radial(r), color=GR, label=r"Schwarzschild radial $+2M/r^3$")
ax.plot(r, gr.tidal_transverse(r), color=GR, ls="--", label=r"Schwarzschild transverse $-M/r^3$")
ax.set_xscale("log")
ax.set_yscale("symlog", linthresh=1e-2)
ax.axhline(0, color="k", lw=0.5)
ax.set_yticks([-1e6, -1e4, -1e2, -1, 0, 1, 1e2, 1e4, 1e6])
ax.axvline(bh.r_plus, color="k", lw=0.6, ls="--")
ax.set(xlabel="r", ylabel=r"$\ddot\xi/\xi$  (+ stretch, - squeeze)", ylim=(-1e6, 1e6),
       title=f"Tidal acceleration per unit length, M={M:g}")
ax.legend(fontsize=8)
fig.savefig(FIG + "fig3_tidal.png")
plt.close(fig)
results["tidal_core_M5"] = float(2 * M / W)

# =============================================================================
# 4. Embedding diagram of the t = const equatorial slice (Flamm surface)
# =============================================================================
def embedding(b, rmax=20.0, n=2000):
    s = np.linspace(0, np.sqrt(rmax - b.r_plus), n)
    rr = b.r_plus + s ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        integrand = 2 * s * np.sqrt(np.clip(1 / b.f(rr) - 1, 0, None))
    integrand[0] = 2 * np.sqrt(1 / b.df(b.r_plus))  # limit s -> 0
    return rr, cumulative_trapezoid(integrand, s, initial=0)

M = 2.0
fig = plt.figure(figsize=(11, 4.4))
axa = fig.add_subplot(1, 2, 1)
for b, c, lab in [(StaticBH(M), QG, "QG"), (StaticBH(M, 0), GR, "Schwarzschild")]:
    rr, z = embedding(b)
    axa.plot(rr, z, color=c, label=lab)
    axa.plot(-rr, z, color=c)
axa.set(xlabel="r", ylabel="z(r)", title=f"(a) Embedding profile, M={M:g}", aspect="equal")
axa.legend(fontsize=8)
axb = fig.add_subplot(1, 2, 2, projection="3d")
rr, z = embedding(StaticBH(M), rmax=14, n=80)
phi = np.linspace(0, 2 * np.pi, 80)
R_, P_ = np.meshgrid(rr, phi)
Z_ = np.tile(z, (len(phi), 1))
axb.plot_surface(R_ * np.cos(P_), R_ * np.sin(P_), Z_, cmap="Oranges_r",
                 linewidth=0, antialiased=True, alpha=0.95)
axb.set_title("(b) QG spatial slice as a surface in $\\mathbb{R}^3$", fontsize=10)
axb.set_axis_off()
fig.savefig(FIG + "fig4_embedding.png")
plt.close(fig)

# =============================================================================
# 5. Timelike geodesics: precessing orbit (generic engine) + precession sweep
# =============================================================================
def precession_quadrature(b, r1, r2):
    """Exact periapsis shift.  E^2 - V = P(r) / (r^2 D),  D = r^3 + omega, with
    P(r) = (E^2-1) r^5 + 2M r^4 - L^2 r^3 + (E^2 w - w + 2 M L^2) r^2 - w L^2.
    Factor out the turning points, P = (r - r1)(r2 - r) q(r), and substitute
    r = (r1+r2)/2 - (r2-r1)/2 cos(chi): the integrand becomes L sqrt(D/q)/r,
    which is smooth on [0, pi]."""
    E, L = b.EL_from_turning_points(r1, r2)
    M, w = b.M, b.w
    P = [E ** 2 - 1, 2 * M, -L ** 2, E ** 2 * w - w + 2 * M * L ** 2, 0.0, -w * L ** 2]
    q, rem = np.polydiv(P, [-1.0, r1 + r2, -r1 * r2])
    chi = np.linspace(0, np.pi, 401)
    rr = 0.5 * (r1 + r2) - 0.5 * (r2 - r1) * np.cos(chi)
    if np.any(np.polyval(q, rr) <= 0):
        return np.nan                    # not a bound orbit between r1 and r2
    def integrand(c):
        x = 0.5 * (r1 + r2) - 0.5 * (r2 - r1) * np.cos(c)
        return L * np.sqrt((x ** 3 + w) / np.polyval(q, x)) / x
    val, _ = quad(integrand, 0, np.pi, limit=200, epsabs=1e-13, epsrel=1e-13)
    return 2 * val - 2 * np.pi


def integrate_orbit(b, r1, r2, n_orbits=4, engine="generic"):
    E, L = b.EL_from_turning_points(r1, r2)
    x0 = np.array([0.0, r1, np.pi / 2, 0.0])
    u0 = np.array([E / b.f(r1), 0.0, 0.0, L / r1 ** 2])
    if engine == "generic":
        rhs = geo.geodesic_rhs(b.metric)
    else:
        rhs = lambda tau, y: np.concatenate([y[4:], -np.einsum("abc,b,c->a", b.christoffel(y[:4]), y[4:], y[4:])])
    peri = lambda tau, y: y[5]
    peri.direction = 1
    T_guess = 2 * np.pi * ((r1 + r2) / 2) ** 1.5
    sol = solve_ivp(rhs, (0, n_orbits * T_guess * 1.3), np.concatenate([x0, u0]),
                    method="DOP853", rtol=1e-11, atol=1e-12, events=peri, dense_output=True)
    return sol, E, L


M, r1, r2 = 1.5, 10.0, 24.0
t0 = time.time()
orbits = {}
for key, b in [("QG", StaticBH(M)), ("GR", StaticBH(M, 0))]:
    sol, E, L = integrate_orbit(b, r1, r2)
    tau = np.linspace(0, sol.t[-1], 6000)
    Y = sol.sol(tau)
    Ecur = np.array([b.f(y[1]) * y[4] for y in Y.T])
    Lcur = np.array([y[1] ** 2 * y[7] for y in Y.T])
    ncur = np.array([geo.norm(b.metric, y[:4], y[4:]) for y in Y.T])
    peri_phi = sol.y_events[0][:, 3]
    dphi_ode = np.diff(peri_phi) - 2 * np.pi
    dphi_quad = precession_quadrature(b, r1, r2)
    orbits[key] = dict(Y=Y, tau=tau, dE=np.abs(Ecur / E - 1), dL=np.abs(Lcur / L - 1),
                       dn=np.abs(ncur + 1))
    results[f"orbit_{key}"] = {"E": E, "L": L, "precession_ode": dphi_ode.tolist(),
                               "precession_quad": dphi_quad,
                               "max_rel_dE": float(orbits[key]["dE"].max()),
                               "max_rel_dL": float(orbits[key]["dL"].max()),
                               "max_norm_err": float(orbits[key]["dn"].max())}
    print(key, results[f"orbit_{key}"])
p = 2 * r1 * r2 / (r1 + r2)
results["precession_weak_field"] = 6 * np.pi * M / p
results["orbit_runtime_s"] = time.time() - t0

fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for key, c, lw in [("GR", GR, 1.6), ("QG", QG, 0.9)]:
    Y = orbits[key]["Y"]
    ax[0].plot(Y[1] * np.cos(Y[3]), Y[1] * np.sin(Y[3]), color=c, lw=lw,
               label="QG" if key == "QG" else "Schwarzschild")
ax[0].add_patch(plt.Circle((0, 0), StaticBH(M).r_plus, color="k"))
ax[0].set(aspect="equal", title=f"(a) Bound orbit, M={M}, $r\\in[{r1:g},{r2:g}]$",
          xlabel="x", ylabel="y")
ax[0].legend(fontsize=8, loc="upper right")
for key, c in [("QG", QG)]:
    o = orbits[key]
    ax[1].semilogy(o["tau"], o["dE"] + 1e-17, label=r"$|E/E_0-1|$")
    ax[1].semilogy(o["tau"], o["dL"] + 1e-17, label=r"$|L/L_0-1|$")
    ax[1].semilogy(o["tau"], o["dn"] + 1e-17, label=r"$|g(u,u)+1|$")
ax[1].set(xlabel=r"proper time $\tau$", title="(b) Conserved quantities (generic engine)",
          ylim=(1e-16, 1e-4))
ax[1].legend(fontsize=8)

# precession sweep at fixed eccentricity e = 0.3 (semi-latus rectum p)
e = 0.3
ps = np.linspace(9.0, 40, 60)
pre = {"QG": [], "GR": []}
for pp in ps:
    a1, a2 = pp / (1 + e), pp / (1 - e)
    for key, b in [("QG", StaticBH(M)), ("GR", StaticBH(M, 0))]:
        try:
            pre[key].append(precession_quadrature(b, a1, a2))
        except Exception:
            pre[key].append(np.nan)
pre = {k: np.array(v) for k, v in pre.items()}
ax[2].plot(ps, pre["GR"], color=GR, label="Schwarzschild (exact)")
ax[2].plot(ps, pre["QG"], color=QG, ls="--", label="QG (exact)")
ax[2].plot(ps, 6 * np.pi * M / ps, color="0.5", ls=":", label=r"weak field $6\pi M/p$")
ax2 = ax[2].twinx()
ax2.semilogy(ps, np.abs(pre["QG"] / pre["GR"] - 1), color="#059669", lw=1)
ax2.set_ylabel("|QG/GR - 1|", color="#059669")
ax2.grid(False)
ax[2].set(ylim=(0, 14), xlabel="semi-latus rectum p", ylabel=r"$\Delta\varphi$ per orbit [rad]",
          title=f"(c) Perihelion shift, e={e}")
ax[2].legend(fontsize=8)
fig.savefig(FIG + "fig5_orbits.png")
plt.close(fig)
results["isco"] = {"QG_M1.5": StaticBH(1.5).isco(), "GR_M1.5": StaticBH(1.5, 0).isco()}

# =============================================================================
# 6. Null geodesics: ray tracing, photon sphere, shadow
# =============================================================================
def trace_ray(b, impact, x_start=-30.0, r_out=32.0):
    x, y = x_start, impact
    r0, ph0 = np.hypot(x, y), np.arctan2(y, x)
    # unit spatial direction +x  ->  coordinate components
    ur = np.cos(ph0)                    # dr/dlambda in flat-ish far zone
    uph = -np.sin(ph0) / r0
    ut = np.sqrt((ur ** 2 / b.f(r0) + r0 ** 2 * uph ** 2) / b.f(r0))
    rhs = lambda lam, s: np.concatenate([s[4:], -np.einsum("abc,b,c->a", b.christoffel(s[:4]), s[4:], s[4:])])
    hit = lambda lam, s: s[1] - (b.r_plus * 1.01)
    hit.terminal = True
    esc = lambda lam, s: s[1] - r_out
    esc.terminal, esc.direction = True, 1
    s0 = np.array([0, r0, np.pi / 2, ph0, ut, ur, 0, uph])
    sol = solve_ivp(rhs, (0, 400), s0, rtol=1e-10, atol=1e-12, events=(hit, esc), max_step=0.5)
    return sol.y[1] * np.cos(sol.y[3]), sol.y[1] * np.sin(sol.y[3])

M = 1.5
fig, ax = plt.subplots(1, 3, figsize=(14, 4.4), gridspec_kw={"width_ratios": [1, 1, 0.9]})
for k, (b, c, name) in enumerate([(StaticBH(M, 0), GR, "Schwarzschild"), (StaticBH(M), QG, "QG")]):
    bc = b.shadow_radius()
    for imp in np.concatenate([np.linspace(0.4, 12, 26), [bc * 1.0005, bc * 1.002]]):
        X, Y = trace_ray(b, imp)
        ax[k].plot(X, Y, color=c, lw=0.7, alpha=0.85)
    ax[k].add_patch(plt.Circle((0, 0), b.r_plus, color="k"))
    ax[k].add_patch(plt.Circle((0, 0), b.photon_sphere(), fill=False, ls="--", color="0.3"))
    ax[k].axhline(bc, color="0.4", lw=0.6, ls=":")
    ax[k].set(xlim=(-30, 30), ylim=(-16, 14), aspect="equal",
              title=f"({'ab'[k]}) {name}: $r_+$={b.r_plus:.2f}, $r_{{ph}}$={b.photon_sphere():.2f}, $b_c$={bc:.2f}")
    ax[k].title.set_fontsize(9)
Mg = np.concatenate([np.linspace(MCR * 1.0005, 4, 120), np.linspace(4, 20, 60)])
ratio = np.array([StaticBH(m).shadow_radius() / (3 * np.sqrt(3) * m) for m in Mg])
ax[2].plot(Mg, ratio, color=QG, label="exact")
ax[2].plot(Mg, 1 - W / (27 * Mg ** 3), color="0.4", ls=":", label=r"$1-\omega/27M^3$")
ax[2].axhline(1, color=GR, lw=1, label="Schwarzschild")
ax[2].set_xscale("log")
ax[2].set(xlabel="M", ylabel=r"$b_c/(3\sqrt{3}M)$", title="(c) Shadow radius vs Schwarzschild",
          ylim=(0.94, 1.005))
ax[2].legend(fontsize=8)
fig.savefig(FIG + "fig6_light.png")
plt.close(fig)
results["light_M1.5"] = {k: {"r_plus": b.r_plus, "r_ph": b.photon_sphere(), "b_c": b.shadow_radius()}
                         for k, b in [("QG", StaticBH(1.5)), ("GR", StaticBH(1.5, 0))]}
results["shadow_check_M10"] = {"exact": float(StaticBH(10).shadow_radius() / (3 * np.sqrt(3) * 10) - 1),
                               "first_order": -W / (27 * 1000)}

# =============================================================================
# 7. Thermodynamics
# =============================================================================
rh = np.linspace(RCR * 1.0001, 30, 4000)
Mh = StaticBH.mass_of_horizon(rh)
Th = StaticBH.temperature_of_horizon(rh)
Sh = StaticBH.entropy_of_horizon(rh)
Ch = np.gradient(Mh, rh) / np.gradient(Th, rh)
iT = np.argmax(Th)
results["T_max"] = float(Th[iT])
results["M_at_T_max"] = float(Mh[iT])
results["rh_at_T_max"] = float(rh[iT])

fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
Mg = np.linspace(0.3, 8, 500)
ax[0].plot(Mh, Th, color=QG, label="QG")
ax[0].plot(Mg, 1 / (8 * np.pi * Mg), color=GR, label=r"Hawking $1/8\pi M$")
ax[0].plot(Mh[iT], Th[iT], "o", color=QG)
ax[0].axvline(MCR, color="k", lw=0.6, ls="--")
ax[0].set(xlim=(0, 8), ylim=(0, 0.12), xlabel="M", ylabel="$T_H$", title="(a) Hawking temperature")
ax[0].legend(fontsize=8)
ax[1].plot(Mh[:iT - 3], Ch[:iT - 3], color=QG)
ax[1].plot(Mh[iT + 3:], Ch[iT + 3:], color=QG, label="QG")
ax[1].plot(Mg, -8 * np.pi * Mg ** 2, color=GR, label=r"$-8\pi M^2$")
ax[1].axvline(Mh[iT], color=QG, ls=":", lw=1)
ax[1].set(xlim=(0, 8), ylim=(-600, 600), xlabel="M", ylabel="$C=dM/dT$",
          title="(b) Heat capacity: sign change at $T_{max}$")
ax[1].legend(fontsize=8)
ax[2].plot(Mh, Sh, color=QG, label=r"$S=\pi r_+^2-2\pi\omega/r_+$")
ax[2].plot(Mg, 4 * np.pi * Mg ** 2, color=GR, label=r"$A/4=4\pi M^2$")
ax[2].set(xlim=(0, 8), ylim=(-5, 800), xlabel="M", ylabel="S", title="(c) Entropy from the first law")
ax[2].legend(fontsize=8)
fig.savefig(FIG + "fig7_thermo.png")
plt.close(fig)

# =============================================================================
# 8. Evaporation history: explosion vs cold remnant
# =============================================================================
M0 = 5.0
def drh_dt(t, y):
    r_ = y[0]
    T = StaticBH.temperature_of_horizon(r_)
    dMdr = 0.5 - W / r_ ** 3
    return [-SIGMA_SB * 4 * np.pi * r_ ** 2 * T ** 4 / dMdr]

rh0 = StaticBH(M0).r_plus
t_eval = np.logspace(2, 16, 600)
sol = solve_ivp(drh_dt, (0, t_eval[-1]), [rh0], t_eval=t_eval, method="LSODA",
                rtol=1e-10, atol=1e-14)
M_qg = StaticBH.mass_of_horizon(sol.y[0])
alpha = SIGMA_SB / (256 * np.pi ** 3)
t_evap = M0 ** 3 / (3 * alpha)
tg = np.logspace(2, np.log10(t_evap), 600)
M_gr = (M0 ** 3 - 3 * alpha * tg) ** (1 / 3)
results["t_evap_GR"] = t_evap
results["M_final_QG"] = float(M_qg[-1])

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].semilogx(t_eval, M_qg, color=QG, label="QG: approaches remnant")
ax[0].semilogx(tg, M_gr, color=GR, label="Schwarzschild: ends in finite time")
ax[0].axhline(MCR, color=QG, ls=":", lw=1, label=f"$M_{{cr}}$={MCR:.3f}")
ax[0].axvline(t_evap, color=GR, ls=":", lw=1)
ax[0].set(xlabel="t  [Planck times]", ylabel="M(t)", title=f"(a) Evaporation from $M_0$={M0:g}")
ax[0].legend(fontsize=8)
dM = M_qg - MCR
mask = (dM > 0) & (t_eval > 1e9)
slope = np.polyfit(np.log(t_eval[mask]), np.log(dM[mask]), 1)[0]
results["late_time_exponent"] = float(slope)
ax[1].loglog(t_eval, dM, color=QG, label=r"$M(t)-M_{cr}$")
ax[1].loglog(t_eval[mask], dM[mask][-1] * (t_eval[mask] / t_eval[mask][-1]) ** -1.0, "k:",
             label=r"$\propto t^{-1}$")
ax[1].set(xlabel="t", ylabel=r"$M-M_{cr}$", title=f"(b) Late-time approach (fit slope {slope:.3f})")
ax[1].legend(fontsize=8)
fig.savefig(FIG + "fig8_evaporation.png")
plt.close(fig)

# =============================================================================
# 9. How big are the corrections for real objects?
# =============================================================================
m_pl_g = 2.176434e-5          # Planck mass in grams
M_sun = 1.98847e33 / m_pl_g   # solar mass in Planck masses
Mgrid = np.logspace(np.log10(MCR) + 0.01, 48, 500)
rel_f = 2 * W / (27 * Mgrid ** 3 + W)              # exact, at r = 3M
rel_b = W / (27 * Mgrid ** 3)                      # first order shadow shrink
rel_b_full = 5 * W / (18 * Mgrid ** 2)                  # full Bonanno-Reuter, first order
# check the full-BR first-order formula against the exact shadow
results["shadow_check_BRfull"] = {str(m): [float(1 - BRFull(m).shadow_radius() / (3 * np.sqrt(3) * m)), 5 * W / (18 * m ** 2)] for m in (20.0, 100.0, 500.0)}
fig, ax = plt.subplots(figsize=(7, 4))
ax.loglog(Mgrid, rel_f, color=QG, label=r"$\delta f/f$ at $r=3M$ (exact)")
ax.loglog(Mgrid, rel_b, color="#7c3aed", ls="--", label=r"$|\delta b_c|/b_c\approx\omega/27M^3$ (Hayward-type)")
ax.loglog(Mgrid, rel_b_full, color="#059669", ls="-.", label=r"$|\delta b_c|/b_c\approx 5\omega/18M^2$ (full Bonanno-Reuter)")
marks = {"PBH, $5\\times10^{14}$ g": 5e14 / m_pl_g, "Sun": M_sun,
         "Sgr A*": 4.3e6 * M_sun, "M87*": 6.5e9 * M_sun}
for (name, m), off in zip(marks.items(), [(12, 8), (-40, -28), (-75, 4), (-30, -36)]):
    yv = W / (27 * m ** 3)
    ax.plot(m, yv, "o", color="k", ms=4)
    ax.annotate(f"{name}\n{yv:.0e}", (m, yv), xytext=off, textcoords="offset points",
                fontsize=8, arrowprops=dict(arrowstyle="-", lw=0.5))
ax.set(xlabel="M  [Planck masses]", ylabel="fractional correction",
       title="Size of the quantum correction vs black-hole mass")
ax.legend(fontsize=8)
fig.savefig(FIG + "fig9_scaling.png")
plt.close(fig)
results["correction_at"] = {k: float(W / (27 * m ** 3)) for k, m in marks.items()}
results["correction_at_BRfull"] = {k: float(5 * W / (18 * m ** 2)) for k, m in marks.items()}
# late-time analytic prediction M - M_cr = 9 pi^3 r_c^4 / (4 sigma t)
results["late_time_check"] = [float(dM[-1]), float(9 * np.pi ** 3 * RCR ** 4 / (4 * SIGMA_SB * t_eval[-1]))]

with open("results.json", "w") as fh:
    json.dump(results, fh, indent=2, default=float)
print(json.dumps({k: v for k, v in results.items() if k != "validation"}, indent=1, default=float))
