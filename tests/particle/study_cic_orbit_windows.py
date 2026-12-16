"""Measure sensitivity of the CIC regression criterion to radius and end time.

This standalone study prints all twelve outcomes, including failed windows.
Each radius uses one family of five orbits. Prefixes of an orbit are correlated.
"""
import numpy as np

import test_particle_breathing_soliton as orbit


def main():
    old = orbit.R0, orbit.Simulation_Class.baryon_time_centered_force
    orbit.Simulation_Class.baryon_time_centered_force = True
    try:
        for radius in (0.75, 1.0, 1.25):
            orbit.R0 = radius
            levels = [orbit.run_orbit(orbit.H_LIST[0] / 2**i) for i in range(5)]
            for end in (0.05, 0.10, 0.15, 0.20):
                count = round(end / orbit.H_LIST[0])
                segments = [a[:count * 2**i + 1] for i, a in enumerate(levels)]
                orders = orbit.adjacent_orders(segments)
                windows = (orders[:-1] + orders[1:]) / 2
                within = (np.all(orders > 0) and np.max(abs(windows - 2)) <= 0.3
                          and abs(windows[0] - windows[1]) < 0.15)
                print("CIC", radius, end, *orders, *windows, within, flush=True)
    finally:
        orbit.R0, orbit.Simulation_Class.baryon_time_centered_force = old


if __name__ == "__main__":
    main()
