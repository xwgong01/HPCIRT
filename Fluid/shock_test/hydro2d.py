"""A small 2-D compressible hydrodynamics solver.

The solver advances the Euler equations in conservative form,

    dU/dt + dF/dx + dG/dy = 0,

using a finite-volume Godunov method with a vectorised HLL Riemann solver.
The boundary condition is periodic in both directions.  The structure of
``advance`` follows page 27 of ``M2IRT_COURS-3.pdf``: an x-direction
half-step prediction, followed by a y-direction flux evaluation and a full
update.

The file is intentionally self-contained.  Its only required dependency is
NumPy; Matplotlib is imported only when the example is plotted.
"""

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


@dataclass
class Parameters:
    """Simulation and numerical parameters."""

    nx: int = 400
    ny: int = 40
    xmin: float = 0.0
    xmax: float = 1.0
    ymin: float = 0.0
    ymax: float = 1.0
    gamma: float = 1.4
    cfl: float = 0.4
    t_end: float = 0.2
    rho_floor: float = 1.0e-10
    pressure_floor: float = 1.0e-10

    # Planar Sod shock-tube setup in the x direction.
    shock_position: float = 0.5
    left_density: float = 1.0
    left_pressure: float = 1.0
    left_u: float = 0.0
    right_density: float = 0.125
    right_pressure: float = 0.1
    right_u: float = 0.0

    @property
    def dx(self) -> float:
        return (self.xmax - self.xmin) / self.nx

    @property
    def dy(self) -> float:
        return (self.ymax - self.ymin) / self.ny


def primitive_to_conserved(W: np.ndarray, gamma: float) -> np.ndarray:
    """Convert primitive variables ``[rho, u, v, p]`` to ``U``.

    The first axis stores the four physical variables, so a 2-D state has
    shape ``(4, ny, nx)``.
    """

    rho, u, v, pressure = W
    energy = pressure / (gamma - 1.0) + 0.5 * rho * (u * u + v * v)
    return np.stack((rho, rho * u, rho * v, energy), axis=0)


def conserved_to_primitive(
    U: np.ndarray,
    gamma: float,
    rho_floor: float = 1.0e-10,
    pressure_floor: float = 1.0e-10,
) -> np.ndarray:
    """Convert conserved variables to ``[rho, u, v, p]``.

    Floors are applied only to the values used by the Riemann solver.  The
    explicit ``enforce_physical`` function below is used after an update if a
    time step produces an unphysical cell.
    """

    rho = np.maximum(U[0], rho_floor)
    u = U[1] / rho
    v = U[2] / rho
    pressure = (gamma - 1.0) * (U[3] - 0.5 * rho * (u * u + v * v))
    pressure = np.maximum(pressure, pressure_floor)
    return np.stack((rho, u, v, pressure), axis=0)


def enforce_physical(
    U: np.ndarray,
    gamma: float,
    rho_floor: float = 1.0e-10,
    pressure_floor: float = 1.0e-10,
) -> np.ndarray:
    """Apply density and pressure floors to a conserved state."""

    result = np.array(U, dtype=float, copy=True)
    result[0] = np.maximum(result[0], rho_floor)

    kinetic_energy = 0.5 * (result[1] ** 2 + result[2] ** 2) / result[0]
    minimum_energy = kinetic_energy + pressure_floor / (gamma - 1.0)
    result[3] = np.maximum(result[3], minimum_energy)
    return result


def minmod(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Component-wise minmod slope limiter."""

    same_sign = a * b > 0.0
    return np.where(same_sign, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)


def reconstruct(W: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """MUSCL reconstruction at periodic cell faces.

    The returned arrays are the left and right primitive states at the face
    between cell ``i`` and cell ``i+1`` along ``axis``.  For the state layout
    ``(4, ny, nx)``, use ``axis=2`` for x faces and ``axis=1`` for y faces.
    """

    backward_difference = W - np.roll(W, 1, axis=axis)
    forward_difference = np.roll(W, -1, axis=axis) - W
    slope = minmod(backward_difference, forward_difference)

    left_state = W + 0.5 * slope
    right_state = np.roll(W - 0.5 * slope, -1, axis=axis)
    return left_state, right_state


def euler_flux(W: np.ndarray, direction: int, gamma: float) -> np.ndarray:
    """Physical Euler flux in x (``direction=0``) or y (``direction=1``)."""

    rho, u, v, pressure = W
    energy = pressure / (gamma - 1.0) + 0.5 * rho * (u * u + v * v)

    if direction == 0:
        return np.stack(
            (
                rho * u,
                rho * u * u + pressure,
                rho * u * v,
                u * (energy + pressure),
            ),
            axis=0,
        )
    if direction == 1:
        return np.stack(
            (
                rho * v,
                rho * u * v,
                rho * v * v + pressure,
                v * (energy + pressure),
            ),
            axis=0,
        )
    raise ValueError("direction must be 0 (x) or 1 (y)")


def hll_flux(
    W_left: np.ndarray,
    W_right: np.ndarray,
    gamma: float,
    direction: int,
) -> np.ndarray:
    """Vectorised HLL flux for all faces in one coordinate direction."""

    rho_left, u_left, v_left, p_left = W_left
    rho_right, u_right, v_right, p_right = W_right
    normal_left = u_left if direction == 0 else v_left
    normal_right = u_right if direction == 0 else v_right

    sound_left = np.sqrt(gamma * p_left / rho_left)
    sound_right = np.sqrt(gamma * p_right / rho_right)
    speed_left = np.minimum(normal_left - sound_left, normal_right - sound_right)
    speed_right = np.maximum(normal_left + sound_left, normal_right + sound_right)

    U_left = primitive_to_conserved(W_left, gamma)
    U_right = primitive_to_conserved(W_right, gamma)
    flux_left = euler_flux(W_left, direction, gamma)
    flux_right = euler_flux(W_right, direction, gamma)

    denominator = speed_right - speed_left
    middle_flux = (
        speed_right[None, ...] * flux_left
        - speed_left[None, ...] * flux_right
        + (speed_left * speed_right)[None, ...] * (U_right - U_left)
    ) / np.maximum(denominator[None, ...], 1.0e-30)

    return np.where(
        (speed_left >= 0.0)[None, ...],
        flux_left,
        np.where((speed_right <= 0.0)[None, ...], flux_right, middle_flux),
    )


def face_fluxes(W: np.ndarray, gamma: float, direction: int) -> np.ndarray:
    """Reconstruct primitive states and calculate HLL face fluxes."""

    axis = 2 if direction == 0 else 1
    W_left, W_right = reconstruct(W, axis=axis)
    return hll_flux(W_left, W_right, gamma=gamma, direction=direction)


def flux_divergence(flux: np.ndarray, axis: int) -> np.ndarray:
    """Return ``F_(i+1/2) - F_(i-1/2)`` with periodic indexing."""

    return flux - np.roll(flux, 1, axis=axis)


def advance(
    U: np.ndarray,
    dt: float,
    dx: float,
    dy: float,
    gamma: float,
    rho_floor: float = 1.0e-10,
    pressure_floor: float = 1.0e-10,
) -> np.ndarray:
    """Advance one time step using the page-27 predictor/corrector scheme.

    Periodicity is built into every ``np.roll`` operation, so no ghost-cell
    array or separate boundary-condition function is needed.
    """

    U = enforce_physical(U, gamma, rho_floor, pressure_floor)

    # x-direction flux at time n and half-step predictor.
    W = conserved_to_primitive(U, gamma, rho_floor, pressure_floor)
    flux_x = face_fluxes(W, gamma, direction=0)
    U_half = U - 0.5 * dt / dx * flux_divergence(flux_x, axis=2)
    U_half = enforce_physical(U_half, gamma, rho_floor, pressure_floor)

    # y-direction flux evaluated from the predicted state.
    W_half = conserved_to_primitive(U_half, gamma, rho_floor, pressure_floor)
    flux_y = face_fluxes(W_half, gamma, direction=1)

    # Full conservative update.
    U_new = U - dt / dx * flux_divergence(flux_x, axis=2)
    U_new -= dt / dy * flux_divergence(flux_y, axis=1)
    return enforce_physical(U_new, gamma, rho_floor, pressure_floor)


def compute_dt(U: np.ndarray, parameters: Parameters) -> float:
    """Compute the CFL time step from the maximum directional wave speeds."""

    W = conserved_to_primitive(
        U,
        parameters.gamma,
        parameters.rho_floor,
        parameters.pressure_floor,
    )
    rho, u, v, pressure = W
    sound_speed = np.sqrt(parameters.gamma * pressure / rho)
    max_x_speed = np.max(np.abs(u) + sound_speed)
    max_y_speed = np.max(np.abs(v) + sound_speed)

    dt_x = parameters.dx / max_x_speed if max_x_speed > 0.0 else np.inf
    dt_y = parameters.dy / max_y_speed if max_y_speed > 0.0 else np.inf
    return parameters.cfl * min(dt_x, dt_y)


def cell_centres(parameters: Parameters) -> tuple[np.ndarray, np.ndarray]:
    """Return periodic finite-volume cell-centre coordinates ``X, Y``."""

    x = parameters.xmin + (np.arange(parameters.nx) + 0.5) * parameters.dx
    y = parameters.ymin + (np.arange(parameters.ny) + 0.5) * parameters.dy
    return np.meshgrid(x, y)


def initial_condition(parameters: Parameters) -> np.ndarray:
    """Initialize a planar Sod shock tube in a periodic 2-D box.

    The left state has higher density and pressure than the right state.
    This produces a right-moving shock, a contact discontinuity, and a
    left-moving rarefaction.  The state is uniform in y, so the 2-D solver
    reduces to a clean 1-D shock test while retaining periodic boundaries.
    """

    X, Y = cell_centres(parameters)

    left_state = X < parameters.shock_position
    rho = np.where(left_state, parameters.left_density, parameters.right_density)
    pressure = np.where(left_state, parameters.left_pressure, parameters.right_pressure)
    u = np.where(left_state, parameters.left_u, parameters.right_u)
    v = np.zeros_like(X)

    return primitive_to_conserved(np.stack((rho, u, v, pressure)), parameters.gamma)


def forward(
    U0: Optional[np.ndarray] = None,
    parameters: Optional[Parameters] = None,
    t_end: Optional[float] = None,
    callback: Optional[Callable[[np.ndarray, float], None]] = None,
) -> np.ndarray:
    """Run the solver from ``U0`` to ``t_end`` and return the final state.

    ``callback(U, t)`` is optional and is called after every completed time
    step, which makes it easy to save snapshots without changing the solver.
    """

    parameters = Parameters() if parameters is None else parameters
    final_time = parameters.t_end if t_end is None else t_end
    U = initial_condition(parameters) if U0 is None else np.array(U0, dtype=float, copy=True)

    if U.shape != (4, parameters.ny, parameters.nx):
        raise ValueError(
            f"U must have shape (4, {parameters.ny}, {parameters.nx}), got {U.shape}"
        )
    if final_time < 0.0:
        raise ValueError("t_end must be non-negative")

    time = 0.0
    while time < final_time:
        dt = min(compute_dt(U, parameters), final_time - time)
        if not np.isfinite(dt) or dt <= 0.0:
            raise FloatingPointError("non-positive or non-finite CFL time step")
        U = advance(
            U,
            dt,
            parameters.dx,
            parameters.dy,
            parameters.gamma,
            parameters.rho_floor,
            parameters.pressure_floor,
        )
        time += dt
        if callback is not None:
            callback(U, time)
    return U


def make_animation(
    parameters: Optional[Parameters] = None,
    output: str = "shock.mp4",
    frame_directory: str = "shock_frames",
    nframes: int = 100,
    fps: int = 15,
    play: bool = False,
) -> str:
    """Save a density/pressure movie using PNG frames and ``ffmpeg``.

    This follows the same workflow as ``repo/PICDataAnalysis/src/movie.py``:
    states are advanced to equally spaced output times, rendered as numbered
    PNG files, and assembled into an MP4 movie.  The temporary frame files
    are kept in ``frame_directory`` so individual frames can be inspected.

    Parameters
    ----------
    output:
        Output MP4 filename.
    frame_directory:
        Directory for numbered PNG frames.
    nframes:
        Number of frames, including the initial and final states.
    fps:
        Movie frame rate.
    play:
        If true, launch VLC after creating the movie.
    """

    import shutil
    import subprocess
    from pathlib import Path

    import matplotlib.pyplot as plt

    parameters = Parameters() if parameters is None else parameters
    if nframes < 2:
        raise ValueError("nframes must be at least 2")
    if fps <= 0:
        raise ValueError("fps must be positive")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to create the MP4 movie")

    frame_path = Path(frame_directory).expanduser()
    frame_path.mkdir(parents=True, exist_ok=True)
    for old_frame in frame_path.glob("frame_*.png"):
        old_frame.unlink()

    # Advance sequentially, but save states at uniformly spaced movie times.
    target_times = np.linspace(0.0, parameters.t_end, nframes)
    states: list[np.ndarray] = []
    U = initial_condition(parameters)
    time = 0.0
    for target_time in target_times:
        while time < target_time:
            dt = min(compute_dt(U, parameters), target_time - time)
            U = advance(
                U,
                dt,
                parameters.dx,
                parameters.dy,
                parameters.gamma,
                parameters.rho_floor,
                parameters.pressure_floor,
            )
            time += dt
        states.append(U.copy())

    primitive_states = [conserved_to_primitive(state, parameters.gamma) for state in states]
    density_min = min(float(state[0].min()) for state in primitive_states)
    density_max = max(float(state[0].max()) for state in primitive_states)
    pressure_min = min(float(state[3].min()) for state in primitive_states)
    pressure_max = max(float(state[3].max()) for state in primitive_states)

    extent = (parameters.xmin, parameters.xmax, parameters.ymin, parameters.ymax)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for index, (state, primitive) in enumerate(zip(states, primitive_states)):
        density = primitive[0]
        pressure = primitive[3]
        axes[0].clear()
        axes[1].clear()
        density_image = axes[0].imshow(
            density,
            origin="lower",
            extent=extent,
            aspect="auto",
            interpolation="nearest",
            vmin=density_min,
            vmax=density_max,
            cmap="viridis",
        )
        pressure_image = axes[1].imshow(
            pressure,
            origin="lower",
            extent=extent,
            aspect="auto",
            interpolation="nearest",
            vmin=pressure_min,
            vmax=pressure_max,
            cmap="inferno",
        )
        axes[0].set_title(r"density $\rho$")
        axes[1].set_title("pressure p")
        for axis in axes:
            axis.set_xlabel("x")
            axis.set_ylabel("y")
        fig.suptitle(f"Planar shock tube, t = {target_times[index]:.3f}")
        # Colorbars are recreated after clearing the axes; remove the previous
        # ones first by using a fresh figure for each saved frame is expensive,
        # so the color scale is also written into the titles below.
        density_image.set_clim(density_min, density_max)
        pressure_image.set_clim(pressure_min, pressure_max)
        frame_file = frame_path / f"frame_{index:05d}.png"
        fig.savefig(frame_file, dpi=120)

    plt.close(fig)

    output_path = Path(output).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(frame_path / "frame_%05d.png"),
            "-c:v",
            "mpeg4",
            "-q:v",
            "2",
            "-pix_fmt",
            "yuv420p",
            str(output_path),
        ],
        check=True,
    )

    if play and shutil.which("vlc") is not None:
        subprocess.Popen(["vlc", str(output_path)])
    return str(output_path)


def plot_fields(U: np.ndarray, parameters: Parameters, time: float = 0.0) -> None:
    """Plot density, pressure, and velocity components for a saved state."""

    import matplotlib.pyplot as plt

    rho, u, v, pressure = conserved_to_primitive(U, parameters.gamma)
    X, Y = cell_centres(parameters)
    extent = (parameters.xmin, parameters.xmax, parameters.ymin, parameters.ymax)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    fields = ((rho, r"density $\rho$"), (pressure, "pressure $p$"), (u, "velocity $u$"), (v, "velocity $v$"))
    for axis, (field, title) in zip(axes.flat, fields):
        image = axis.imshow(
            field,
            origin="lower",
            extent=extent,
            aspect="auto",
            interpolation="nearest",
        )
        axis.set_title(title)
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        fig.colorbar(image, ax=axis)
    fig.suptitle(f"2-D periodic Euler solver, t = {time:.4f}")
    plt.show()


def main() -> None:
    """Create the built-in planar shock movie."""

    parameters = Parameters()
    make_animation(
        parameters=parameters,
        output="shock.mp4",
        frame_directory="shock_frames",
    )


if __name__ == "__main__":
    main()
