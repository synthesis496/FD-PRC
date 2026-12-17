"""Dynamical systems diagnostics for physical and software reservoirs."""

from copy import deepcopy

import numpy as np

from .readout import RidgeReadout
from .reservoir import IDENTITY_HEAL


def _validated_signal(signal, minimum=2):
    values = np.asarray(signal, dtype=float)
    if values.ndim != 1 or len(values) < minimum or not np.isfinite(values).all():
        raise ValueError(f"signal must be a finite one-dimensional sequence of length >= {minimum}")
    return values


def _run_step(reservoir, value, index, heal):
    result = reservoir.step(float(value), index, heal=heal)
    state = np.asarray(getattr(reservoir, "psi", getattr(reservoir, "state", result)))
    if not np.isfinite(state).all():
        raise ValueError("reservoir produced a non-finite state")
    return np.asarray(result, dtype=float).reshape(-1), state.copy()


def _state_norm(reservoir):
    state = np.asarray(reservoir.psi if hasattr(reservoir, "psi") else reservoir.state)
    return float(np.linalg.norm(state))


def _unit_random_like(state, rng):
    direction = rng.standard_normal(state.shape)
    if np.iscomplexobj(state):
        direction = direction + 1j * rng.standard_normal(state.shape)
    norm = np.linalg.norm(direction)
    if norm <= 1e-15:
        direction.flat[0] = 1.0
        norm = np.linalg.norm(direction)
    return direction / norm


def _perturb_state(reservoir, epsilon, rng):
    attribute = "psi" if hasattr(reservoir, "psi") else "state"
    state = np.asarray(getattr(reservoir, attribute)).copy()
    direction = _unit_random_like(state, rng)
    if attribute == "psi":
        direction -= state * np.vdot(state, direction)
        direction_norm = np.linalg.norm(direction)
        if direction_norm <= 1e-15:
            direction = np.roll(state, 1)
            direction -= state * np.vdot(state, direction)
            direction_norm = np.linalg.norm(direction)
        direction /= max(direction_norm, 1e-15)
        perturbed = np.cos(epsilon) * state + np.sin(epsilon) * direction
        perturbed /= np.linalg.norm(perturbed)
    else:
        perturbed = state + epsilon * direction
    setattr(reservoir, attribute, perturbed)


def compute_lyapunov_exponent(reservoir, signal, transient=100, delta=1e-7,
                              heal=None, seed=0, return_details=False):
    """Estimate the largest conditional Lyapunov exponent by Benettin rescaling.

    Two copies receive the same input sequence. Their state separation is
    measured at each step, accumulated after ``transient``, and rescaled to
    ``delta`` to avoid overflow or collapse. The exponent is per reservoir
    step. With ``return_details=True``, return it alongside boundedness
    diagnostics; otherwise return the exponent as a float.
    """
    values = _validated_signal(signal)
    if not isinstance(transient, (int, np.integer)) or not 0 <= transient < len(values) - 1:
        raise ValueError("transient must be an integer in [0, len(signal)-2]")
    if not np.isfinite(delta) or delta <= 0:
        raise ValueError("delta must be finite and positive")

    reference = deepcopy(reservoir)
    perturbed = deepcopy(reservoir)
    _perturb_state(perturbed, delta, np.random.default_rng(seed))
    healing = IDENTITY_HEAL if heal is None else deepcopy(heal)
    perturbed_healing = IDENTITY_HEAL if heal is None else deepcopy(heal)
    log_growth = []
    norms = []

    for index, value in enumerate(values):
        _run_step(reference, value, index, healing)
        _run_step(perturbed, value, index, perturbed_healing)
        norms.extend((_state_norm(reference), _state_norm(perturbed)))
        ref_state = np.asarray(getattr(reference, "psi", getattr(reference, "state", None)))
        pert_state = np.asarray(getattr(perturbed, "psi", getattr(perturbed, "state", None)))
        separation = float(np.linalg.norm(pert_state - ref_state))
        if index >= transient:
            if not np.isfinite(separation):
                raise ValueError("reservoir trajectory separation became non-finite")
            separation = max(separation, np.finfo(float).tiny)
            log_growth.append(np.log(separation / delta))
        attribute = "psi" if hasattr(reference, "psi") else "state"
        base = np.asarray(getattr(reference, attribute))
        direction = np.asarray(getattr(perturbed, attribute)) - base
        if attribute == "psi":
            direction -= base * np.vdot(base, direction)
        direction_norm = np.linalg.norm(direction)
        if direction_norm <= 1e-15:
            direction = _unit_random_like(base, np.random.default_rng(seed + index + 1))
            if attribute == "psi":
                direction -= base * np.vdot(base, direction)
                direction /= max(np.linalg.norm(direction), 1e-15)
        else:
            direction /= direction_norm
        if attribute == "psi":
            next_state = np.cos(delta) * base + np.sin(delta) * direction
            next_state /= np.linalg.norm(next_state)
        else:
            next_state = base + delta * direction
        setattr(perturbed, attribute, next_state)

    exponent = float(np.mean(log_growth))
    details = {
        "exponent": exponent,
        "steps": len(log_growth),
        "transient": int(transient),
        "max_state_norm": float(np.max(norms)),
        "states_bounded": bool(np.isfinite(norms).all() and np.max(norms) < 1e6),
    }
    return details if return_details else exponent


def _reset_input_history(reservoir):
    for name, value in (("_input_count", 0), ("_input_mean", 0.0),
                        ("_input_m2", 0.0), ("_input_history", [])):
        if hasattr(reservoir, name):
            setattr(reservoir, name, value)


def verify_echo_state_property(reservoir, signal, tolerance=1e-3, seed=0,
                               heal=None):
    """Measure convergence of two initial states driven by the same signal.

    Returns the full distance trace and summary diagnostics. For FD reservoirs
    the distinct initial ``psi`` vectors are normalized and their input
    standardization histories are reset to the same neutral state.
    """
    values = _validated_signal(signal)
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")
    first, second = deepcopy(reservoir), deepcopy(reservoir)
    healing = IDENTITY_HEAL if heal is None else deepcopy(heal)
    second_healing = IDENTITY_HEAL if heal is None else deepcopy(heal)
    rng = np.random.default_rng(seed)
    attribute = "psi" if hasattr(first, "psi") else "state"
    state_a = np.asarray(getattr(first, attribute)).copy()
    state_b = _unit_random_like(state_a, rng)
    if attribute == "psi":
        state_a /= np.linalg.norm(state_a)
    setattr(first, attribute, state_a)
    setattr(second, attribute, state_b)
    _reset_input_history(first)
    _reset_input_history(second)

    distances, norms = [], []
    for index, value in enumerate(values):
        _run_step(first, value, index, healing)
        _run_step(second, value, index, second_healing)
        a = np.asarray(getattr(first, attribute))
        b = np.asarray(getattr(second, attribute))
        distances.append(float(np.linalg.norm(a - b)))
        norms.extend((float(np.linalg.norm(a)), float(np.linalg.norm(b))))

    distances = np.asarray(distances)
    initial = float(distances[0])
    final = float(distances[-1])
    return {
        "converged": bool(final <= tolerance),
        "distances": distances,
        "initial_distance": initial,
        "final_distance": final,
        "convergence_ratio": final / max(initial, np.finfo(float).tiny),
        "max_state_norm": float(np.max(norms)),
        "states_bounded": bool(np.isfinite(norms).all() and np.max(norms) < 1e6),
        "tolerance": float(tolerance),
    }


def _reservoir_states(reservoir, values, heal):
    instance = deepcopy(reservoir)
    heal = deepcopy(heal)
    outputs = []
    for index, value in enumerate(values):
        output, _ = _run_step(instance, value, index, heal)
        outputs.append(output)
    return np.asarray(outputs)


def _squared_correlations(targets, predictions):
    result = np.zeros(targets.shape[1], dtype=float)
    for column in range(targets.shape[1]):
        target = targets[:, column]
        prediction = predictions[:, column]
        if np.std(target) <= 1e-12 or np.std(prediction) <= 1e-12:
            continue
        result[column] = np.corrcoef(target, prediction)[0, 1] ** 2
    return np.clip(np.nan_to_num(result, nan=0.0), 0.0, 1.0)


def compute_memory_capacity(reservoir, max_lag=40, n_samples=3000,
                            washout=100, train_fraction=0.7, seed=0,
                            signal=None, heal=None, alpha=1e-6):
    """Measure test-set linear and quadratic memory capacity at each lag.

    The reservoir is evaluated on i.i.d. Gaussian input and its direct step
    outputs only (no explicit input-delay features). Linear capacity decodes
    ``u[t-lag]``; nonlinear capacity decodes the centered quadratic component
    ``u[t-lag]**2 - 1``. Each lag's held-out squared correlation is returned.
    """
    if not isinstance(max_lag, (int, np.integer)) or max_lag < 1:
        raise ValueError("max_lag must be a positive integer")
    if not isinstance(washout, (int, np.integer)) or washout < 0:
        raise ValueError("washout must be a non-negative integer")
    if not np.isfinite(train_fraction) or not 0.1 <= train_fraction <= 0.9:
        raise ValueError("train_fraction must be between 0.1 and 0.9")
    if signal is None:
        if not isinstance(n_samples, (int, np.integer)) or n_samples <= max_lag + washout + 2:
            raise ValueError("n_samples must be greater than max_lag + washout + 2")
        values = np.random.default_rng(seed).standard_normal(n_samples)
    else:
        values = _validated_signal(signal, minimum=max_lag + washout + 3)
    if len(values) <= max_lag + washout + 2:
        raise ValueError("signal is too short for max_lag and washout")
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and non-negative")

    states = _reservoir_states(reservoir, values, IDENTITY_HEAL if heal is None else heal)
    time = np.arange(washout + max_lag, len(values))
    targets = np.column_stack([
        values[time - lag] for lag in range(1, max_lag + 1)
    ])
    quadratic = np.column_stack([
        values[time - lag] ** 2 - 1.0 for lag in range(1, max_lag + 1)
    ])
    split = int(len(time) * train_fraction)
    if split < 2 or split >= len(time):
        raise ValueError("not enough samples for train/test memory-capacity split")
    model_linear = RidgeReadout(alpha=alpha).fit(states[time[:split]], targets[:split])
    model_quadratic = RidgeReadout(alpha=alpha).fit(states[time[:split]], quadratic[:split])
    linear = _squared_correlations(targets[split:], model_linear.predict(states[time[split:]]))
    nonlinear = _squared_correlations(
        quadratic[split:], model_quadratic.predict(states[time[split:]])
    )
    return {
        "lags": np.arange(1, max_lag + 1),
        "linear": linear,
        "nonlinear": nonlinear,
        "linear_total": float(np.sum(linear)),
        "nonlinear_total": float(np.sum(nonlinear)),
        "total": float(np.sum(linear) + np.sum(nonlinear)),
    }
