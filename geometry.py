"""
geometry.py -- a small, metric-agnostic differential-geometry engine.

Give it any metric as a Python function  x -> g_{mu nu}(x)  (a 4x4 numpy array)
and it returns Christoffel symbols, the Riemann and Ricci tensors, the Ricci
scalar and the Kretschmann invariant, all by central finite differences.
It also supplies the right-hand side of the geodesic equation, so any metric
can be integrated without hand-deriving its equations of motion.

Conventions
-----------
Signature (-,+,+,+).  Index order Gamma[a, b, c] = Gamma^a_{bc},
Riem[a, b, c, d] = R^a_{bcd}, with
    R^a_{bcd} = d_c Gamma^a_{db} - d_d Gamma^a_{cb}
              + Gamma^a_{ce} Gamma^e_{db} - Gamma^a_{de} Gamma^e_{cb},
    R_{bd} = R^a_{bad},   R = g^{bd} R_{bd},   K = R_{abcd} R^{abcd}.
"""

import numpy as np

DIM = 4


def metric_derivatives(metric, x, h=1e-5):
    """dg[c, a, b] = partial_c g_{ab}, by 2nd-order central differences."""
    x = np.asarray(x, dtype=float)
    dg = np.empty((DIM, DIM, DIM))
    for c in range(DIM):
        e = np.zeros(DIM)
        e[c] = h
        dg[c] = (metric(x + e) - metric(x - e)) / (2.0 * h)
    return dg


def christoffel(metric, x, h=1e-5):
    """Gamma^a_{bc} = 1/2 g^{ad} (d_b g_{dc} + d_c g_{db} - d_d g_{bc})."""
    g_inv = np.linalg.inv(metric(x))
    dg = metric_derivatives(metric, x, h)
    # term[d, b, c] = d_b g_{dc} + d_c g_{db} - d_d g_{bc}
    term = (np.einsum("bdc->dbc", dg) + np.einsum("cdb->dbc", dg) - dg)
    return 0.5 * np.einsum("ad,dbc->abc", g_inv, term)


def riemann(metric, x, h_gamma=1e-4, h_metric=1e-5):
    """R^a_{bcd} from finite differences of the Christoffel symbols."""
    x = np.asarray(x, dtype=float)
    G = christoffel(metric, x, h_metric)
    dG = np.empty((DIM, DIM, DIM, DIM))  # dG[c, a, b, d] = d_c Gamma^a_{bd}
    for c in range(DIM):
        e = np.zeros(DIM)
        e[c] = h_gamma
        dG[c] = (christoffel(metric, x + e, h_metric)
                 - christoffel(metric, x - e, h_metric)) / (2.0 * h_gamma)
    R = (np.einsum("cadb->abcd", dG) - np.einsum("dacb->abcd", dG)
         + np.einsum("ace,edb->abcd", G, G) - np.einsum("ade,ecb->abcd", G, G))
    return R


def curvature(metric, x, **kw):
    """Return dict with Riemann, Ricci tensor, Ricci scalar, Kretschmann."""
    g = metric(np.asarray(x, dtype=float))
    g_inv = np.linalg.inv(g)
    Rup = riemann(metric, x, **kw)                       # R^a_{bcd}
    ric = np.einsum("abad->bd", Rup)                      # R_{bd}
    scal = np.einsum("bd,bd->", g_inv, ric)
    Rdown = np.einsum("ae,ebcd->abcd", g, Rup)            # R_{abcd}
    Rallup = np.einsum("abcd,ae,bf,cg,dh->efgh", Rdown, g_inv, g_inv, g_inv, g_inv)
    kret = np.einsum("abcd,abcd->", Rdown, Rallup)
    return {"riemann": Rup, "ricci": ric, "ricci_scalar": scal, "kretschmann": kret}


def geodesic_rhs(metric, h=1e-5):
    """Return f(tau, y) for y = (x^mu, u^mu):  dx/dtau = u,  du^a/dtau = -Gamma^a_bc u^b u^c."""
    def rhs(tau, y):
        x, u = y[:DIM], y[DIM:]
        G = christoffel(metric, x, h)
        return np.concatenate([u, -np.einsum("abc,b,c->a", G, u, u)])
    return rhs


def norm(metric, x, u):
    """g_{mu nu} u^mu u^nu (= -1 timelike, 0 null)."""
    return float(u @ metric(np.asarray(x, dtype=float)) @ u)
