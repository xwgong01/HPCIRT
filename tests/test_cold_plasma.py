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

    def test_periodic_counterstreaming_ion_beams_grow_seeded_mode(self):
        nx = 64
        mode = 1
        particles_per_cell_per_beam = 32
        sim = UserRun(nx, 2 * nx * particles_per_cell_per_beam, 0.005)
        sim.initialize_counterstream(
            particles_per_cell_per_beam=particles_per_cell_per_beam,
            ion_temperature=1e-4,
            electron_temperature=1.0,
            drift_ux=0.5,
            density_perturbation=1e-3,
            perturbation_mode=mode,
            seed=10,
        )

        def mode_amplitude():
            density = np.asarray(sim.density())
            return abs(np.fft.rfft(density - density.mean())[mode]) / (nx / 2)

        initial_amplitude = mode_amplitude()
        initial_state = np.asarray(sim.particles())
        self.assertEqual(initial_state.shape[0], 2 * nx * particles_per_cell_per_beam)
        self.assertAlmostEqual(initial_state[0::2, 1].mean(), 0.5, delta=0.01)
        self.assertAlmostEqual(initial_state[1::2, 1].mean(), -0.5, delta=0.01)
        self.assertGreater(initial_amplitude, 5e-4)

        sim.run(6000)  # t = 30 in code units; before strong nonlinear saturation.

        final_amplitude = mode_amplitude()
        self.assertGreater(final_amplitude, 3.0 * initial_amplitude)
        self.assertTrue(np.all(np.isfinite(sim.density())))
        self.assertTrue(np.all(np.isfinite(sim.fields())))
        final_positions = np.asarray(sim.particles())[:, 0]
        self.assertTrue(np.all((final_positions >= 0.0) & (final_positions < nx)))

    def test_warm_drifting_maxwellian_conserves_total_energy(self):
        nx = 64
        particles_per_cell = 64
        ion_temperature = 0.01
        electron_temperature = 0.05
        drift_ux = 0.2
        sim = UserRun(nx, nx * particles_per_cell, 0.002)
        sim.initialize_maxwellian(
            particles_per_cell=particles_per_cell,
            ion_temperature=ion_temperature,
            electron_temperature=electron_temperature,
            seed=90210,
            drift_ux=drift_ux,
        )

        initial = dict(sim.energy())
        initial_particles = np.asarray(sim.particles())
        self.assertAlmostEqual(initial_particles[:, 1].mean(), drift_ux, delta=0.01)
        self.assertAlmostEqual(initial_particles[:, 1].var(), ion_temperature, delta=0.002)
        self.assertGreater(initial["electron_internal"], 0.0)
        self.assertGreater(initial["ion_kinetic"], 0.0)

        sim.run(200)

        final = dict(sim.energy())
        relative_error = abs(final["total"] - initial["total"]) / initial["total"]
        self.assertLess(relative_error, 1e-5)
        self.assertGreater(final["field"], 0.0)


if __name__ == "__main__":
    unittest.main()
