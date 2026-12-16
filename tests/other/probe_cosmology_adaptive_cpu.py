"""CPU step budget and linearized LCDM composition experiment."""
import math
from collections import Counter
import numpy as np
from scipy.integrate import solve_ivp

from schronos.Functions.adaptive_steps import AdaptiveSteps
from schronos.Functions.cosmology import Cosmology

H0 = .07
LENGTH = 50.
HBT = 7.842780153469577
K = 2 * math.pi / LENGTH


def budgets():
    limits = AdaptiveSteps()
    print("model ai waves (counts by limiter) particles (counts by limiter) mixed (counts by limiter)")
    for matter in (1., .3):
        bg = Cosmology(matter, H0=H0)
        for ai in (.02, .05, .1):
            results = []
            for waves, particles in ((True, False), (False, True), (True, True)):
                tau, end = float(bg.tau(ai)), float(bg.tau(1.))
                count = Counter()
                while tau < end:
                    a = float(bg.a_tau(tau))
                    # Growing dust mode as a common amplitude envelope for this cost estimate.
                    delta = .001 * bg.D(a) / bg.D(ai)
                    eps = a * 1e-5
                    f = (bg.D(a+eps) - bg.D(a-eps)) / (2e-5 * bg.D(a))
                    phi = 1.5 * matter * H0**2 * delta / K**2
                    speed = a*a*bg.H(a)*f*delta/K
                    tau, cause = limits.next_step(
                        bg, tau, end, 1., LENGTH / 32, hbt=HBT if waves else None, phi=phi,
                        speed=speed if particles else 0., acceleration=K*phi if particles else 0.,
                    )
                    count[cause] += 1
                results.append(f"{sum(count.values())} {dict(count)}")
            print("EdS" if matter == 1 else "LCDM", ai, " | ".join(results), flush=True)


def compositions():
    matter, ai = .3, .25
    bg = Cosmology(matter, H0=H0)
    start, stop = float(bg.tau(ai)), float(bg.tau(1.))
    omega = HBT * K**2 / 2
    gravity = 1.5 * matter * H0**2
    f = ai * (bg.D(ai+1e-5)-bg.D(ai-1e-5))/(2e-5*bg.D(ai))
    initial = (.001, .001 * ai**2 * bg.H(ai) * f)

    def rhs(log_a, y):
        a = math.exp(log_a)
        return (y[1], -(2-1.5*matter*H0**2/(a**3*bg.H(a)**2))*y[1]
                + (gravity/a**3 - omega**2/a**4) * y[0] / bg.H(a)**2)

    ref = solve_ivp(rhs, (math.log(ai), 0.), (initial[0], initial[1]/(ai**2*bg.H(ai))),
                    method="DOP853", rtol=3e-14, atol=1e-18).y[0, -1]
    v1 = (121. / 3924.) * (12. - math.sqrt(471.))
    w = math.sqrt(3. - 12.*v1 + 9.*v1*v1)
    t2 = .25 * (1.-math.sqrt((9.*v1 - 4. + 2.*w)/(3.*v1)))
    t1 = .5-t2
    v2 = 1./6. - 4.*v1*t1*t1
    v0 = 1.-2.*(v1+v2)
    order4 = [("K", v2), ("D", t2), ("K", v1), ("D", t1), ("K", v0),
              ("D", t1), ("K", v1), ("D", t2), ("K", v2)]
    w1, w2, w3 = -1.17767998417887, .235573213359357, .784513610477560
    w0 = 1.-2.*(w1+w2+w3)
    order6 = [("D", w3/2), ("K", w3), ("D", (w2+w3)/2), ("K", w2),
              ("D", (w1+w2)/2), ("K", w1), ("D", (w0+w1)/2), ("K", w0),
              ("D", (w0+w1)/2), ("K", w1), ("D", (w1+w2)/2), ("K", w2), ("D", (w2+w3)/2),
              ("K", w3), ("D", w3/2)]
    n = 16
    modes = 2*np.pi*np.fft.fftfreq(n, d=LENGTH/n)
    quantum = .5*HBT*modes**2
    mode = np.cos(2*np.pi*np.arange(n)/n)
    psi_i = np.sqrt(1 + initial[0]*mode)*np.exp(1j*initial[1]*mode/(HBT*K*K))

    def phi(psi):
        spectrum = np.fft.fft(abs(psi)**2 - 1)
        spectrum[0] = 0
        spectrum[1:] *= -gravity/modes[1:]**2
        return np.fft.ifft(spectrum).real

    def wave_rhs(tau, psi):
        kinetic = np.fft.ifft(quantum*np.fft.fft(psi))
        return -1j*(kinetic + float(bg.a_tau(tau))*phi(psi)*psi/HBT)

    wave = solve_ivp(wave_rhs, (start, stop), psi_i, method="DOP853", rtol=3e-14, atol=1e-15)
    assert wave.success
    wave_ref = 2*np.mean((abs(wave.y[:, -1])**2-1)*mode)
    print("LCDM V4 reference, linear / nonlinear FFT", ref, wave_ref)
    for order, composition in [(4, order4), (6, order6)]:
        errors, fft_errors = [], []
        steps = (4, 8, 16, 32, 64)
        for n in steps:
            h = (stop - start) / n
            delta, rate = initial
            psi = psi_i.copy()
            for i in range(n):
                tau = start + i*h
                for op, weight in composition:
                    dt = weight*h
                    if op == "D":
                        s, c = math.sin(omega*dt), math.cos(omega*dt)
                        delta, rate = c*delta+s*rate/omega, c*rate-s*omega*delta
                        tau += dt
                        psi = np.fft.ifft(np.exp(-1j*dt*quantum)*np.fft.fft(psi))
                    else:
                        weight = dt*float(bg.a_tau(tau))
                        rate += weight*gravity*delta
                        psi *= np.exp(-1j*weight*phi(psi)/HBT)
            errors.append(abs(delta/ref-1))
            fft_errors.append(abs(2*np.mean((abs(psi)**2-1)*mode)/wave_ref-1))
        for label, sequence in (("linear", errors), ("nonlinear FFT", fft_errors)):
            print(label, "order", order, "steps", steps, "errors", sequence,
                  "slopes", np.log2(np.array(sequence[:-1])/sequence[1:]))


if __name__ == "__main__":
    budgets()
    compositions()
