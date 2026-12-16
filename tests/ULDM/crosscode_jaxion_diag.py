"""Shared numpy diagnostics for the jaxion cross-code comparison (used for BOTH codes, so any difference comes from the evolution only).

psi is sqrt(density) [sqrt(Msun/kpc^3)] on an N^3 periodic grid of side L [kpc]; array index j <-> x_j = -L/2 + j dx (our grid;
jaxion's grid is shifted by dx/2 and starts at 0, which does not matter for a translation-invariant periodic problem).
Energy per the code convention: K = hbt^2/2 * int |grad psi|^2 dV, W = 1/2 int rho Phi dV, Phi periodic with zero mean
(Phi_k = -4 pi G rho_k / k^2, k = 0 mode removed), hbt = hbar/m [kpc^2/Gyr].
"""
import numpy as np


def kgrid(N, L):
    k = 2 * np.pi * np.fft.fftfreq(N, d=L / N)
    return np.meshgrid(k, k, k, indexing="ij")


def potential(rho, L, G):
    N = rho.shape[0]
    kx, ky, kz = kgrid(N, L)
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    k2[0, 0, 0] = 1.0
    rk = np.fft.fftn(rho - rho.mean())
    pk = -4 * np.pi * G * rk / k2
    pk[0, 0, 0] = 0.0
    return np.fft.ifftn(pk).real


def half_kick(psi, L, G, hbt, h):
    """exp(-i Phi h / (2 hbt)) psi: the closing half kick of the KDK step (our snapshots between steps omit it)."""
    phi = potential(np.abs(psi) ** 2, L, G)
    return psi * np.exp(-1j * phi * h / (2 * hbt))


def diagnostics(psi, L, hbt, G):
    N = psi.shape[0]
    dx = L / N
    dV = dx ** 3
    rho = np.abs(psi) ** 2
    mass = rho.sum() * dV
    x = -L / 2 + dx * np.arange(N)
    com = []
    for ax in range(3):                      # periodic centre of mass: phase of the first Fourier moment of rho
        marg = rho.sum(axis=tuple(a for a in range(3) if a != ax))
        z = np.sum(marg * np.exp(2j * np.pi * x / L))
        com.append(np.angle(z) * L / (2 * np.pi))
    imax = np.unravel_index(np.argmax(rho), rho.shape)
    kx, ky, kz = kgrid(N, L)
    pk = np.fft.fftn(psi)
    K, P = 0.0, []
    for k in (kx, ky, kz):
        g = np.fft.ifftn(1j * k * pk)
        K += 0.5 * hbt ** 2 * np.sum(np.abs(g) ** 2) * dV
        P.append(hbt * np.sum(np.imag(np.conj(psi) * g)) * dV)
    W = 0.5 * np.sum(rho * potential(rho, L, G)) * dV
    return dict(mass=mass, rho_max=rho.max(), ix=imax[0], iy=imax[1], iz=imax[2], cx=com[0], cy=com[1], cz=com[2],
                px=P[0], py=P[1], pz=P[2], K=K, W=W, E=K + W)


def radial_profile(rho, L, centre, nbins=None):
    """Spherical average of rho about centre (x, y, z in kpc, minimum-image distance), bins of one cell."""
    N = rho.shape[0]
    dx = L / N
    x = -L / 2 + dx * np.arange(N)
    d = [(x - c + L / 2) % L - L / 2 for c in centre]
    r = np.sqrt(d[0][:, None, None] ** 2 + d[1][None, :, None] ** 2 + d[2][None, None, :] ** 2)
    nb = nbins or int(L / 2 / dx)
    idx = np.minimum((r / dx).astype(int), nb)
    cnt = np.bincount(idx.ravel(), minlength=nb + 1)[:nb]
    s = np.bincount(idx.ravel(), weights=rho.ravel(), minlength=nb + 1)[:nb]
    rc = np.bincount(idx.ravel(), weights=r.ravel(), minlength=nb + 1)[:nb]
    ok = cnt > 0
    return rc[ok] / cnt[ok], s[ok] / cnt[ok]


def analyse(snapshots, L, hbt, G, psi0, n_sel=16, nsnap=None, fix=None):
    """snapshots: iterable of (t, psi). fix(psi, index) -> psi may adjust the snapshot (closing half kick). Returns dict of arrays.
    psi_sel holds n_sel evenly spaced full snapshots (index 0 = IC, last = end) for matched-time comparisons."""
    rows, sel, sel_t, ts, ov = [], [], [], [], []
    sel_idx = None if nsnap is None else set(np.linspace(0, nsnap - 1, n_sel).round().astype(int).tolist())
    last = None
    for i, (t, psi) in enumerate(snapshots):
        psi = np.asarray(psi, dtype=np.complex128)
        if fix is not None:
            psi = fix(psi, i)
        rows.append(diagnostics(psi, L, hbt, G))
        ts.append(t)
        ov.append(np.sum(np.conj(psi0) * psi) * (L / psi.shape[0]) ** 3)
        if sel_idx is not None and i in sel_idx:
            sel.append(psi.copy())
            sel_t.append(t)
        last = psi
    out = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    out.update(t=np.array(ts), overlap=np.array(ov), psi_sel=np.array(sel), t_sel=np.array(sel_t), psi_last=last)
    return out
