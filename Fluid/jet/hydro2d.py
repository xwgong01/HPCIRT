"""A small 2-D compressible hydrodynamics solver.

The solver advances the Euler equations in conservative form,

    dU/dt + dF/dx + dG/dy = 0,

using a finite-volume Godunov method with a vectorised HLL Riemann solver.
    The jet version uses ghost cells and mixed boundaries: a prescribed
    inflow nozzle at the lower y boundary and copy-outflow everywhere else.

The file is intentionally self-contained.  Its only required dependency is
NumPy; Matplotlib is imported only when the example is plotted.
"""

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


@dataclass
class Parameters:
    """Simulation and numerical parameters."""

    nx: int = 100
    ny: int = 500
    xmin: float = 0.0
    xmax: float = 10.0
    ymin: float = 0.0
    ymax: float = 50.0
    gamma: float = 5.0 / 3.0
    cfl: float = 0.49
    t_end: float = 10.0
    rho_floor: float = 1.0e-10
    pressure_floor: float = 1.0e-10

    # Jet setup from Application_notes.pdf, with the jet injected along +y.
    mach_jet: float = 5.0
    jet_density: float = 1.0
    jet_pressure: float = 1.0
    density_ratio: float = 1  # eta = rho_jet / rho_ambient
    jet_radius: float = 0.5
    jet_center_x: float = 5.0
    ghost_cells: int = 2

    @property
    def dx(self) -> float:
        return (self.xmax - self.xmin) / self.nx

    @property
    def dy(self) -> float:
        return (self.ymax - self.ymin) / self.ny

    @property
    def ambient_density(self) -> float:
        return self.jet_density / self.density_ratio

    @property
    def ambient_pressure(self) -> float:
        return self.jet_pressure

    @property
    def jet_sound_speed(self) -> float:
        return np.sqrt(self.gamma * self.jet_pressure / self.jet_density)

    @property
    def jet_speed(self) -> float:
        return self.mach_jet * self.jet_sound_speed


def initial_condition(parameters: Parameters) -> np.ndarray:
    """Initialize the box with ambient gas.

    The jet is not pre-filled in the domain.  It enters through the nozzle
    imposed by ``fill_ghost_cells`` at the bottom boundary.
    """

    X, _ = cell_centres(parameters)
    rho = np.full_like(X, parameters.ambient_density)
    pressure = np.full_like(X, parameters.ambient_pressure)
    u = np.zeros_like(X)
    v = np.zeros_like(X)
    return primitive_to_conserved(np.stack((rho, u, v, pressure)), parameters.gamma)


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


def limited_slopes(W: np.ndarray, axis: int) -> np.ndarray:
    """Compute minmod slopes without wrapping across a physical boundary."""

    slope = np.zeros_like(W)
    if axis == 1:
        slope[:, 1:-1, :] = minmod(
            W[:, 1:-1, :] - W[:, :-2, :],
            W[:, 2:, :] - W[:, 1:-1, :],
        )
    elif axis == 2:
        slope[:, :, 1:-1] = minmod(
            W[:, :, 1:-1] - W[:, :, :-2],
            W[:, :, 2:] - W[:, :, 1:-1],
        )
    else:
        raise ValueError("axis must be 1 (y) or 2 (x)")
    return slope


def reconstruct(
    W: np.ndarray,
    axis: int,
    first_face: int,
    number_of_faces: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct states at a selected range of non-periodic faces."""

    slope = limited_slopes(W, axis)
    indices = np.arange(first_face, first_face + number_of_faces)
    left_state = np.take(W + 0.5 * slope, indices, axis=axis)
    right_state = np.take(W - 0.5 * slope, indices + 1, axis=axis)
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


def fill_ghost_cells(U: np.ndarray, parameters: Parameters) -> np.ndarray:
    """Fill ghost cells for the bottom-nozzle jet boundary problem.

    Boundary conditions:
      * bottom nozzle: prescribed inflow with ``v = +v_jet``;
      * bottom outside the nozzle: copy-outflow;
      * top, left, and right: copy-outflow.
    """

    ng = parameters.ghost_cells
    ny, nx = parameters.ny, parameters.nx
    ghost = np.empty((4, ny + 2 * ng, nx + 2 * ng), dtype=float)
    ghost[:, ng:ng + ny, ng:ng + nx] = U

    x = parameters.xmin + (np.arange(nx) + 0.5) * parameters.dx
    nozzle = np.abs(x - parameters.jet_center_x) <= parameters.jet_radius
    jet_primitive = np.array(
        [parameters.jet_density, 0.0, parameters.jet_speed, parameters.jet_pressure]
    )
    jet_state = primitive_to_conserved(jet_primitive, parameters.gamma)

    # Bottom boundary: inflow at the nozzle and copy-outflow elsewhere.
    for layer in range(ng):
        destination = ng - 1 - layer
        source = ng + layer
        ghost[:, destination, ng:ng + nx] = ghost[:, source, ng:ng + nx]
        for component in range(4):
            bottom_row = ghost[component, destination, ng:ng + nx]
            bottom_row[nozzle] = jet_state[component]

    # Top boundary: zero-gradient copy-outflow.
    for layer in range(ng):
        destination = ng + ny + layer
        source = ng + ny - 1 - layer
        ghost[:, destination, ng:ng + nx] = ghost[:, source, ng:ng + nx]

    # Left and right boundaries: zero-gradient copy-outflow.
    for layer in range(ng):
        left_destination = ng - 1 - layer
        left_source = ng + layer
        right_destination = ng + nx + layer
        right_source = ng + nx - 1 - layer
        ghost[:, :, left_destination] = ghost[:, :, left_source]
        ghost[:, :, right_destination] = ghost[:, :, right_source]

    return ghost


def face_fluxes(U: np.ndarray, parameters: Parameters, direction: int) -> np.ndarray:
    """Calculate HLL fluxes on physical faces using boundary ghost cells."""

    ghost = fill_ghost_cells(U, parameters)
    W = conserved_to_primitive(
        ghost,
        parameters.gamma,
        parameters.rho_floor,
        parameters.pressure_floor,
    )
    axis = 2 if direction == 0 else 1
    if direction == 0:
        first_face = parameters.ghost_cells - 1
        number_of_faces = parameters.nx + 1
    elif direction == 1:
        first_face = parameters.ghost_cells - 1
        number_of_faces = parameters.ny + 1
    else:
        raise ValueError("direction must be 0 (x) or 1 (y)")
    W_left, W_right = reconstruct(W, axis, first_face, number_of_faces)
    if direction == 0:
        W_left = W_left[:, parameters.ghost_cells:parameters.ghost_cells + parameters.ny, :]
        W_right = W_right[:, parameters.ghost_cells:parameters.ghost_cells + parameters.ny, :]
    else:
        W_left = W_left[:, :, parameters.ghost_cells:parameters.ghost_cells + parameters.nx]
        W_right = W_right[:, :, parameters.ghost_cells:parameters.ghost_cells + parameters.nx]
    flux = hll_flux(W_left, W_right, parameters.gamma, direction)

    # The nozzle is a supersonic prescribed inflow.  At this boundary all
    # characteristics enter the domain, so impose the physical jet flux
    # instead of allowing the ambient interior state to determine it through
    # an approximate boundary Riemann problem.
    if direction == 1:
        x = parameters.xmin + (np.arange(parameters.nx) + 0.5) * parameters.dx
        nozzle = np.abs(x - parameters.jet_center_x) <= parameters.jet_radius
        jet_primitive = np.array(
            [parameters.jet_density, 0.0, parameters.jet_speed, parameters.jet_pressure]
        )
        jet_flux = euler_flux(jet_primitive, direction=1, gamma=parameters.gamma)
        flux[:, 0, nozzle] = jet_flux[:, None]
    return flux


def flux_divergence(flux: np.ndarray, axis: int) -> np.ndarray:
    """Return ``F_(i+1/2) - F_(i-1/2)`` with periodic indexing."""

    return flux - np.roll(flux, 1, axis=axis)


def advance(
    U: np.ndarray,
    dt: float,
    parameters: Parameters,
) -> np.ndarray:
    """Advance one time step with the bottom-nozzle boundary conditions."""

    dx = parameters.dx
    dy = parameters.dy
    gamma = parameters.gamma
    rho_floor = parameters.rho_floor
    pressure_floor = parameters.pressure_floor
    U = enforce_physical(U, gamma, rho_floor, pressure_floor)

    # x-direction flux at time n and half-step predictor.
    flux_x = face_fluxes(U, parameters, direction=0)
    U_half = U - 0.5 * dt / dx * (flux_x[:, :, 1:] - flux_x[:, :, :-1])
    U_half = enforce_physical(U_half, gamma, rho_floor, pressure_floor)

    # y-direction flux evaluated from the predicted state.
    flux_y = face_fluxes(U_half, parameters, direction=1)

    # Full conservative update.
    U_new = U - dt / dx * (flux_x[:, :, 1:] - flux_x[:, :, :-1])
    U_new -= dt / dy * (flux_y[:, 1:, :] - flux_y[:, :-1, :])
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
    # The imposed supersonic inlet is not present in the physical state yet,
    # but it still limits the stable step at the bottom boundary.
    max_y_speed = max(
        max_y_speed,
        abs(parameters.jet_speed) + parameters.jet_sound_speed,
    )

    dt_x = parameters.dx / max_x_speed if max_x_speed > 0.0 else np.inf
    dt_y = parameters.dy / max_y_speed if max_y_speed > 0.0 else np.inf
    return parameters.cfl * min(dt_x, dt_y)


def cell_centres(parameters: Parameters) -> tuple[np.ndarray, np.ndarray]:
    """Return periodic finite-volume cell-centre coordinates ``X, Y``."""

    x = parameters.xmin + (np.arange(parameters.nx) + 0.5) * parameters.dx
    y = parameters.ymin + (np.arange(parameters.ny) + 0.5) * parameters.dy
    return np.meshgrid(x, y)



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
        U = advance(U, dt, parameters)
        time += dt
        if callback is not None:
            callback(U, time)
    return U


def make_animation(
    parameters: Optional[Parameters] = None,
    output: str = "jet.mp4",
    frame_directory: str = "jet_frames",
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
            U = advance(U, dt, parameters)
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
        fig.suptitle(f"Supersonic jet, t = {target_times[index]:.3f}")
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
    """Create the built-in supersonic jet movie."""

    parameters = Parameters()
    make_animation(
        parameters=parameters,
        output="jet.mp4",
        frame_directory="jet_frames",
    )


if __name__ == "__main__":
    main()
