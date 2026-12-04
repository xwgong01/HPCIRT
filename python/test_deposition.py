import pathlib
import sys

import numpy as np


ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python" / "build"))

import hpic


PARAMETERS = str(ROOT / "pgen" / "periodic_2d_box" / "params.toml")
NCELLS = 32
VOLUME = 1.0 / (NCELLS * NCELLS)
NPART = 100


def new_simulation():
    simulation = hpic.Simulation(PARAMETERS)
    simulation.initialize()
    return simulation


def total_charge(rho):
    return rho.sum() * VOLUME


def test_sampled_distribution():
    simulation = new_simulation()
    positions = np.zeros((NPART, 3))
    grid = np.arange(10, dtype=float) + 0.5
    positions[:, 0] = np.tile(grid, 10) / 10.0
    positions[:, 1] = np.repeat(grid, 10) / 10.0
    momenta = np.zeros((NPART, 3))

    simulation.set_particles(positions, momenta)
    simulation.deposit()
    data = simulation.fields()

    assert np.isclose(total_charge(data["rho"]), NPART)
    assert np.allclose(data["J"], 0.0)


def test_cold_drift():
    simulation = new_simulation()
    rng = np.random.default_rng(10)
    positions = rng.random((NPART, 3))
    momenta = np.zeros((NPART, 3))
    momenta[:, 0] = 0.6

    simulation.set_particles(positions, momenta)
    data = simulation.fields()
    current = data["J"].sum(axis=(0, 1)) * VOLUME
    expected = NPART * 0.6 / np.sqrt(1.0 + 0.6**2)

    assert np.isclose(total_charge(data["rho"]), NPART)
    assert np.isclose(current[0], expected)
    assert np.isclose(current[1], 0.0)
    assert np.isclose(current[2], 0.0)


def test_finite_temperature_drift():
    simulation = new_simulation()
    rng = np.random.default_rng(20)
    positions = rng.random((NPART, 3))
    momenta = rng.normal(0.0, 0.2, size=(NPART, 3))
    momenta[:, 0] += 0.5

    simulation.set_particles(positions, momenta)
    data = simulation.fields()
    gamma = np.sqrt(1.0 + np.sum(momenta * momenta, axis=1))
    expected = np.sum(momenta / gamma[:, None], axis=0)
    current = data["J"].sum(axis=(0, 1)) * VOLUME

    assert np.isclose(total_charge(data["rho"]), NPART)
    assert np.allclose(current, expected)


if __name__ == "__main__":
    test_sampled_distribution()
    test_cold_drift()
    test_finite_temperature_drift()
    print("deposition tests passed")
