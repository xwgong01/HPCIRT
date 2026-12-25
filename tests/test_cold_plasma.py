import unittest

import numpy as np

from _hpic_test import ColdPlasmaRun, UserRun


class ColdUniformPlasmaTest(unittest.TestCase):
    def test_static_cold_plasma_has_no_heating_and_conserves_energy(self):
        sim = ColdPlasmaRun(nx=64, particles_per_cell=4, dt=0.1)
        initial = sim.energy()

        sim.run(100)

        final = sim.energy()
        self.assertAlmostEqual(initial["ion_rest"], 64.0, delta=1e-12)
        self.assertAlmostEqual(initial["ion_kinetic"], 0.0, delta=1e-14)
        self.assertAlmostEqual(initial["field"], 0.0, delta=1e-14)
        self.assertAlmostEqual(final["total"], initial["total"], delta=1e-14)
        self.assertAlmostEqual(final["ion_kinetic"], 0.0, delta=1e-14)
        self.assertLess(sim.max_speed(), 1e-14)
        self.assertLess(sim.max_abs_field(), 1e-14)
        for density in sim.density():
            self.assertAlmostEqual(density, 1.0, delta=1e-14)

    def test_uniform_cold_drift_conserves_energy(self):
        nx = 64
        drift_ux = 0.2
        sim = ColdPlasmaRun(
            nx=nx,
            particles_per_cell=4,
            dt=0.1,
            drift_ux=drift_ux,
        )
        initial = sim.energy()
        expected_kinetic = nx * ((1.0 + drift_ux**2) ** 0.5 - 1.0)
        self.assertAlmostEqual(initial["ion_kinetic"], expected_kinetic, delta=1e-12)

        sim.run(100)

        final = sim.energy()
        self.assertAlmostEqual(final["total"], initial["total"], delta=1e-11)
        self.assertAlmostEqual(final["ion_kinetic"], expected_kinetic, delta=1e-11)
        self.assertLess(sim.max_abs_field(), 1e-12)
        self.assertAlmostEqual(sim.max_speed(), drift_ux, delta=1e-12)
        for density in sim.density():
            self.assertAlmostEqual(density, 1.0, delta=1e-12)

    def test_maxwellian_ion_initialization_uses_requested_temperatures(self):
        nx = 64
        particles_per_cell = 32
        ion_temperature = 0.02
        electron_temperature = 0.05
        sim = UserRun(nx, nx * particles_per_cell, 0.01)
        sim.initialize_maxwellian(
            particles_per_cell,
            ion_temperature,
            electron_temperature,
            pe_gamma=5.0 / 3.0,
            seed=90210,
        )

        state = np.asarray(sim.particles())
        self.assertAlmostEqual(sim.ion_temperature, ion_temperature)
        self.assertAlmostEqual(sim.electron_temperature, electron_temperature)
        self.assertEqual(state.shape, (nx * particles_per_cell, 5))
        self.assertTrue(np.all(np.abs(state[:, 1:4].mean(axis=0)) < 0.02))
        np.testing.assert_allclose(
            state[:, 1:4].var(axis=0),
            ion_temperature,
            rtol=0.12,
            atol=0.0,
        )
        for density in sim.density():
            self.assertAlmostEqual(density, 1.0, delta=1e-12)


if __name__ == "__main__":
    unittest.main()
