"""Study of particle-mesh force operators for compact (point) sources on a periodic mesh. Standalone: needs NumPy, SciPy and CuPy, no SCHRONOS import.

The production solver is not touched. Units G = 1, dx = 1, N = 64 (L = 64 dx).

Methods (assignment scheme, derivative, isotropic Gaussian filter W(k) = exp(-sigma^2 |k|^2 / 2)):
  CIC/spec (the original solver), CIC/FD4, CIC/spec with sigma/dx = 0.4 ... 1.0, TSC/spec, PCS/spec.
The same weights are used for deposit and interpolation; the filter acts on the source and on the receiver (pair kernel W^2, particle
in an unfiltered field W). The spectral derivative has the Nyquist plane of its own axis set to zero, as in the solver.

Speed: the operator is linear and translation invariant, so the periodic force kernel K(m) of a unit source is computed once per method
and every pair is a sum of weights w_n(x1) w_b(x2) K(n - b) over the two stencils (no 3D FFT per pair). The equivalence with the direct
pipeline (deposit -> FFT -> filter -> derivative -> interpolate) is checked first (section 0).

Sections: 0 kernel vs direct FFT; A pair force (isotropic random / axis / diagonal orientations reported separately);
B self-force and pair symmetry; C particle in a sink-like blob and a smooth field (+ discrete reciprocity); D momentum balance of a
particle and a psi field under the split-step kick; E cost. Reference of the point-mass force: Ewald sum.
Section F cross-checks the pair force of the final production solver (Evolution gravity path, sigma = 0.85 dx) against this script.
Run:  python tests/ULDM/study_particle_force_operators.py   (set SCHRONOS_STUDY_OUT=<folder> to also write the tables as CSV)"""
import csv
import itertools
import os
import time

import cupy as cp
import numpy as np
from scipy.special import erf, erfc

TABLES = {}                       # name -> list of row dicts, written as CSV when SCHRONOS_STUDY_OUT is set


def rec(table, **row):
    TABLES.setdefault(table, []).append(row)


N, G = 64, 1.0
L = float(N)
rng = np.random.default_rng(7)

# ---------------------------------------------------------------- operators
k1 = 2 * np.pi * np.fft.fftfreq(N)
KX, KY, KZ = (cp.asarray(a) for a in np.meshgrid(k1, k1, k1, indexing="ij"))
KS = (KX, KY, KZ)
K2 = KX ** 2 + KY ** 2 + KZ ** 2                 # true |k|^2 (zero at k = 0): used by the filter, so W(0) = 1
K2_DEN = K2.copy()
K2_DEN[0, 0, 0] = 1.0                            # safe Poisson denominator only


def deriv(axis, op):
    k = KS[axis]
    if op == "spec":
        return 1j * cp.where(cp.abs(cp.abs(k) - np.pi) < 1e-9, 0.0, k)
    return 1j * (8 * cp.sin(k) - cp.sin(2 * k)) / 6          # fd4


def filt(sigma):
    return cp.exp(-0.5 * sigma ** 2 * K2)


def poisson_k(rho_k):
    out = -4 * np.pi * G * rho_k / K2_DEN
    out[0, 0, 0] = 0.0
    return out


def kernel(op, sigma, power):
    """Force grid (3, N^3) of a unit source at node 0 (rho_k = 1); W**power on the source/receiver path."""
    pk = poisson_k(cp.ones((N, N, N), dtype=cp.complex128)) * filt(sigma) ** power
    return np.stack([cp.asnumpy(cp.fft.ifftn(-deriv(a, op) * pk).real) for a in range(3)]).reshape(3, -1)


# method name -> (scheme, derivative, sigma)
METHODS = {"CIC spec (original)": ("cic", "spec", 0.0), "CIC FD4": ("cic", "fd4", 0.0)}
for s in (0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0):
    METHODS[f"CIC spec W s={s}"] = ("cic", "spec", s)
METHODS["TSC spec"] = ("tsc", "spec", 0.0)
METHODS["PCS spec"] = ("pcs", "spec", 0.0)


# ---------------------------------------------------------------- assignment weights
def b3(u):
    u = np.abs(u)
    return np.where(u < 1, (4 - 6 * u ** 2 + 3 * u ** 3) / 6, np.where(u < 2, (2 - u) ** 3 / 6, 0.0))


def stencil(x, scheme):
    """x (n, 3) in units of dx -> nodes (n, s^3, 3) int, weights (n, s^3). Nodes sit at integer coordinates."""
    if scheme == "cic":
        i = np.floor(x).astype(int)
        t = x - i
        idx = np.stack([i, i + 1], axis=2)
        w = np.stack([1 - t, t], axis=2)
    elif scheme == "tsc":
        j = np.floor(x + 0.5).astype(int)
        d = x - j
        idx = np.stack([j - 1, j, j + 1], axis=2)
        w = np.stack([0.5 * (0.5 - d) ** 2, 0.75 - d ** 2, 0.5 * (0.5 + d) ** 2], axis=2)
    else:
        i = np.floor(x).astype(int)
        idx = np.stack([i - 1, i, i + 1, i + 2], axis=2)
        w = b3(x[:, :, None] - idx)
    combo = np.array(list(itertools.product(range(idx.shape[2]), repeat=3)))
    nodes = np.stack([idx[:, a, :][:, combo[:, a]] for a in range(3)], axis=2)
    wt = np.prod([w[:, a, :][:, combo[:, a]] for a in range(3)], axis=0)
    return nodes, wt


def flat(nodes):
    m = nodes % N
    return (m[..., 0] * N + m[..., 1]) * N + m[..., 2]


def pair_force(K, scheme, x1, x2, chunk=60):
    """Acceleration of a unit-mass particle at x1 from a unit source at x2 (arrays (n, 3)) by the precomputed kernel K (3, N^3)."""
    out = np.empty((len(x1), 3))
    for s in range(0, len(x1), chunk):
        n1, w1 = stencil(x1[s:s + chunk], scheme)
        n2, w2 = stencil(x2[s:s + chunk], scheme)
        idx = flat(n1[:, :, None, :] - n2[:, None, :, :])
        out[s:s + chunk] = np.einsum("cab,dcab->cd", w1[:, :, None] * w2[:, None, :], K[:, idx])
    return out


def deposit(x, scheme):
    rho = np.zeros(N ** 3)
    nodes, w = stencil(x, scheme)
    np.add.at(rho, flat(nodes).ravel(), w.ravel())
    return rho.reshape(N, N, N)


def interpolate(F, x, scheme):
    nodes, w = stencil(x, scheme)
    return np.einsum("cs,dcs->cd", w, F.reshape(3, -1)[:, flat(nodes)])


def field(rho, op, sigma, source_filter, receiver_filter):
    """Force grids (3, N, N, N) from a density grid; W on the source path and/or on the receiver path."""
    W = filt(sigma) if sigma else 1.0
    pk = poisson_k(cp.fft.fftn(cp.asarray(rho))) * (W if source_filter else 1.0)
    rf = W if receiver_filter else 1.0
    return np.stack([cp.asnumpy(cp.fft.ifftn(-deriv(a, op) * pk * rf).real) for a in range(3)])


# ---------------------------------------------------------------- Ewald reference (periodic point-mass acceleration toward the source, G M = 1)
ALPHA = 5.6 / L
IMG = np.array([(i, j, k) for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)], float) * L
KV = np.array([(i, j, k) for i in range(-8, 9) for j in range(-8, 9) for k in range(-8, 9) if (i, j, k) != (0, 0, 0)], float) * 2 * np.pi / L
KW = np.exp(-(KV ** 2).sum(1) / (4 * ALPHA ** 2)) / (KV ** 2).sum(1)


def ewald(dv):
    out = np.empty_like(dv)
    for s in range(0, len(dv), 200):
        d = dv[s:s + 200]
        r = d[:, None, :] + IMG[None]
        rr = np.linalg.norm(r, axis=2)
        f = (erfc(ALPHA * rr) + 2 * ALPHA * rr / np.sqrt(np.pi) * np.exp(-(ALPHA * rr) ** 2)) / rr ** 3
        out[s:s + 200] = (f[:, :, None] * r).sum(1) + 4 * np.pi / L ** 3 * ((KW * np.sin(d @ KV.T)) @ KV)
    return G * out


def gfac(r, s):
    """Force of a Gaussian of rms s relative to a point mass (isolated space)."""
    return erf(r / (np.sqrt(2) * s)) - np.sqrt(2 / np.pi) * (r / s) * np.exp(-r ** 2 / (2 * s ** 2))


def gauss_blob(c, sigma):
    x = np.arange(N)
    g = [np.exp(-0.5 * ((((x - c[a] + L / 2) % L) - L / 2) / sigma) ** 2) for a in range(3)]
    b = g[0][:, None, None] * g[1][None, :, None] * g[2][None, None, :]
    return b / b.sum()


def unit_vectors(kind, n):
    if kind == "random":
        u = rng.normal(size=(n, 3))
    elif kind == "axis":
        u = np.eye(3)[rng.integers(0, 3, n)] * rng.choice([-1, 1], (n, 1))
    else:
        u = rng.choice([-1.0, 1.0], (n, 3))
    return u / np.linalg.norm(u, axis=1, keepdims=True)


def momentum(q):
    """P = sum Im(psi* D_spec psi) (hbar = m = 1)."""
    qk = cp.fft.fftn(q)
    return np.array([float((q.conj() * cp.fft.ifftn(deriv(ax, "spec") * qk)).imag.sum()) for ax in range(3)])


# ---------------------------------------------------------------- main
def main():
    kernels = {name: kernel(op, s, 2) for name, (sc, op, s) in METHODS.items()}

    print("0) pair kernel vs the direct pipeline: max relative difference over 4 random pairs")
    x1 = rng.uniform(0, L, (4, 3))
    x2 = x1 + rng.normal(size=(4, 3)) * 5
    for name, (sc, op, s) in METHODS.items():
        direct = np.array([interpolate(field(deposit(x2[i:i + 1], sc), op, s, bool(s), bool(s)), x1[i:i + 1], sc)[0] for i in range(4)])
        print(f"   {name:22s} {np.abs(direct - pair_force(kernels[name], sc, x1, x2)).max() / np.abs(direct).max():.1e}")

    print("\n0b) filter normalisation: W(0) and the total mass after filtering a deposited density (must be 1 and unchanged)")
    for name, (sc, op, s) in METHODS.items():
        if s:
            rho = cp.asarray(deposit(rng.uniform(0, L, (5, 3)), sc))
            kept = float(cp.fft.ifftn(cp.fft.fftn(rho) * filt(s)).real.sum() / rho.sum())
            assert float(filt(s)[0, 0, 0]) == 1.0 and abs(kept - 1) < 1e-13, (name, kept)
            print(f"   {name:22s} W(0) = {float(filt(s)[0, 0, 0]):.1f}, mass after / before - 1 = {kept - 1:.1e}")

    seps = [0.5, 1, 2, 3, 4, 6, 8, 12, 16]
    counts = {"random": 500, "axis": 90, "diagonal": 90}
    conf = {}
    for kind, n in counts.items():
        for s in seps:
            u = unit_vectors(kind, n)
            p1 = rng.uniform(0, L, (n, 3))
            conf[kind, s] = (p1, p1 + s * u, u, ewald(s * u))      # the Ewald force depends only on the separation vector

    print("\nA) radial ratio a_r / Ewald: [p5, p50, p95], wrong-sign fraction w, transverse |a_perp| / Newton p95 (t), worst radial ratio (min)")
    print("   random = isotropic orientations (500 pairs per separation); axis and diagonal (90 pairs): separately, not mixed")
    for name, (sc, op, s) in METHODS.items():
        print(f"\n{name}")
        s90 = None
        for kind in counts:
            cells = []
            for sep in seps:
                p1, p2, u, ref = conf[kind, sep]
                a = pair_force(kernels[name], sc, p1, p2)
                ar = (a * u).sum(1)
                ratio = ar / (ref * u).sum(1)
                tr = np.linalg.norm(a - ar[:, None] * u, axis=1) * sep ** 2
                p5, p50, p95 = np.percentile(ratio, [5, 50, 95])
                if kind == "random" and s90 is None and p50 > 0.9:
                    s90 = sep
                rec("pair_force", method=name, orientation=kind, separation_dx=sep, ratio_p5=p5, ratio_p50=p50, ratio_p95=p95,
                    wrong_sign_fraction=float((ar < 0).mean()), transverse_p95=float(np.percentile(tr, 95)), ratio_min=float(ratio.min()))
                if sep in (3, 4, 6, 8, 16):
                    cells.append(f"{sep:g}:[{p5:.2f},{p50:.2f},{p95:.2f}] w{(ar < 0).mean() * 100:.1f}% t{np.percentile(tr, 95):.2f} min{ratio.min():.2f}")
            print(f"  {kind:8s} " + "  ".join(cells))
        print(f"  median radial ratio first exceeds 0.9 at {s90} dx (random orientations)")

    print("\nB) self-force of one particle (G M / dx^2, max over 3000 random positions) and pair symmetry max |a1 + a2| / min |a1| (random pairs, 4 dx)")
    xs = rng.uniform(0, L, (3000, 3))
    p1, p2, u, ref = conf["random", 4]
    for name, (sc, op, s) in METHODS.items():
        selff = np.linalg.norm(pair_force(kernels[name], sc, xs, xs), axis=1).max()
        a1, a2 = pair_force(kernels[name], sc, p1, p2), pair_force(kernels[name], sc, p2, p1)
        pair_sym = np.abs(a1 + a2).max() / np.linalg.norm(a1, axis=1).min()
        rec("self_force_symmetry", method=name, self_force=float(selff), pair_symmetry=float(pair_sym))
        print(f"   {name:22s} self {selff:.1e}   pair {pair_sym:.1e}")

    print("\nC) particle at 3 / 6 / 12 dx from a Gaussian blob (sigma_b = 0.9 dx sink-like; 3 dx smooth field), 6 random orientations each:")
    print("   [min, median, max] of a_r / (Ewald x Gaussian factor) and r = median discrete reciprocity |a_particle + F_blob| / |a_particle|")
    print("   (the blob receives with the exact spectral derivative and no filter, as psi and the sinks do)")
    for sb in (0.9, 3.0):
        print(f" blob sigma = {sb}")
        for name, (sc, op, s) in METHODS.items():
            row = []
            for sep in (3, 6, 12):
                ratios, recips = [], []
                for _ in range(6):
                    c = rng.uniform(0, L, 3)
                    u = unit_vectors("random", 1)[0]
                    xp = c - sep * u
                    rb = gauss_blob(c, sb)
                    a = interpolate(field(rb, op, s, False, bool(s)), xp[None], sc)[0]
                    truth = ewald((sep * u)[None])[0] * gfac(sep, sb)
                    ratios.append(a @ u / (truth @ u))
                    Fp = field(deposit(xp[None], sc), "spec", s, bool(s), False)
                    recips.append(np.linalg.norm(a + (rb[None] * Fp).sum(axis=(1, 2, 3))) / np.linalg.norm(a))
                rec("blob_force_reciprocity", method=name, blob_sigma_dx=sb, separation_dx=sep, ratio_min=float(np.min(ratios)),
                    ratio_median=float(np.median(ratios)), ratio_max=float(np.max(ratios)), reciprocity_median=float(np.median(recips)))
                row.append(f"{sep}:[{np.min(ratios):.2f},{np.median(ratios):.2f},{np.max(ratios):.2f}] r{np.median(recips):.0e}")
            print(f"   {name:22s} " + "  ".join(row))

    print("\nD) one split-step kick of psi by the potential of one particle: |dP_psi/dt + M a_particle| / |M a_particle|")
    print("   identical psi fields and particle positions for every method (24 samples), dP/dt by a central difference over +-dt")
    print("   psi: smooth Gaussian (sigma 3 dx, plane-wave phase) or a random speckle field with Gaussian spectrum of width k_c (k_Nyquist = pi)")
    for cname, kc in {"smooth": None, "speckle k_c=0.5": 0.5, "speckle k_c=1.5": 1.5}.items():
        psis = []
        for _ in range(24):
            if kc is None:
                psi = np.sqrt(gauss_blob(rng.uniform(0, L, 3), 3.0) * 100) * np.exp(1j * 2 * np.pi * 3 * np.arange(N)[:, None, None] / N)
            else:
                f = rng.normal(size=(N, N, N)) + 1j * rng.normal(size=(N, N, N))
                psi = cp.asnumpy(cp.fft.ifftn(cp.fft.fftn(cp.asarray(f)) * cp.exp(-0.5 * K2 / kc ** 2)))
                psi *= np.sqrt(100 / (np.abs(psi) ** 2).sum())
            psis.append(psi)
        xps = rng.uniform(0, L, (24, 1, 3))
        print(f" {cname}")
        for name, (sc, op, s) in METHODS.items():
            res = {}
            for rel_dt in (1e-5, 1e-7, 1e-9):
                vals = []
                for psi, xp in zip(psis, xps):
                    a = interpolate(field(np.abs(psi) ** 2, op, s, False, bool(s)), xp, sc)[0]
                    phi = cp.fft.ifftn(poisson_k(cp.fft.fftn(cp.asarray(deposit(xp, sc)))) * (filt(s) if s else 1.0)).real
                    dt = rel_dt / float(cp.abs(phi).max())
                    q = cp.asarray(psi)
                    dP = (momentum(cp.exp(-1j * phi * dt) * q) - momentum(cp.exp(1j * phi * dt) * q)) / (2 * dt)
                    vals.append(np.linalg.norm(dP + a) / np.linalg.norm(a))
                res[rel_dt] = (np.median(vals), np.max(vals))
                rec("psi_momentum_balance", psi=cname, method=name, rel_dt=rel_dt, median=float(np.median(vals)), maximum=float(np.max(vals)))
            print(f"   {name:22s} dt 1e-5: {res[1e-5][0]:.1e}/{res[1e-5][1]:.1e}  1e-7: {res[1e-7][0]:.1e}/{res[1e-7][1]:.1e}  1e-9: {res[1e-9][0]:.1e}/{res[1e-9][1]:.1e}  (median/max)")

    print("\nE) cost per step of the filter route (float64, ms): one extra rfftn + irfftn of the particle density and 3 irfftn of the particle force grids")
    for n in (96, 128, 192):
        a = cp.random.rand(n, n, n)
        f = cp.fft.rfftn(a)
        for _ in range(3):
            cp.fft.irfftn(cp.fft.rfftn(a), s=a.shape)
        cp.cuda.Device().synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            cp.fft.irfftn(cp.fft.rfftn(a), s=a.shape)
            for _ in range(3):
                cp.fft.irfftn(f, s=a.shape)
        cp.cuda.Device().synchronize()
        print(f"   N = {n}: {1000 * (time.perf_counter() - t0) / 10:.1f} ms")
    print("   grid points touched per particle for deposit and interpolation: CIC 8, TSC 27, PCS 64")

    production_check(kernels)
    out = os.environ.get("SCHRONOS_STUDY_OUT")
    if out:
        os.makedirs(out, exist_ok=True)
        for table, rows in TABLES.items():
            with open(os.path.join(out, f"{table}.csv"), "w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)


def production_check(kernels):
    """F) The pair force of the production solver (Evolution gravity path with the Gaussian particles) against this script's kernel, sigma = 0.85."""
    import io
    import sys
    from contextlib import redirect_stdout
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    try:
        from schronos.Classes.Nbody_classes.Baryonic_N_body import Baryons
        from schronos.Classes.Simulation_Class import Simulation_Class
    except ImportError:
        print("\nF) skipped: schronos is not importable")
        return
    import tempfile
    print("\nF) production solver against the kernel of this script (sigma = 0.85 dx, N = 64, 60 random pairs at 2 ... 20 dx): max |a_prod - a_script| / max |a|")
    name = "CIC spec W s=0.85"
    sc = METHODS[name][0]
    with tempfile.TemporaryDirectory() as root, redirect_stdout(io.StringIO()) as log:
        sim = Simulation_Class(dim=3, boundaries=[(-L / 2, L / 2)] * 3, N=N, total_time=0.01, h=0.01, use_gravity=True, use_units=False,
                               use_sponge=False, output_root=root)
        bodies = Baryons(simulation=sim, N_particles=2, total_mass=2.0, init_profile="uniform")
        sim.add_baryons(bodies)
        sim.initialize_simulation()
        prop = sim.propagator
        p1 = rng.uniform(0, L, (60, 3))
        u = unit_vectors("random", 60)
        p2 = p1 + rng.uniform(2, 20, (60, 1)) * u
        production = np.empty((60, 3))
        for i in range(60):
            bodies.positions = cp.asarray(np.stack([p1[i], p2[i]]) % L - L / 2)
            bodies.invalidate_density_cache()
            rho = sim.evolution._compute_total_density([])
            forces = prop.compute_force_grids_from_potential(prop.compute_gravity_potential(rho))
            production[i] = cp.asnumpy(bodies._interpolate_force_trilinear(*forces.for_particles()))[0]
    script = pair_force(kernels[name], sc, p1, p2)
    difference = float(np.abs(production - script).max() / np.abs(script).max())
    print(f"   {difference:.1e}")
    rec("production_vs_study", max_relative_difference=difference, pairs=60)


if __name__ == "__main__":
    main()
