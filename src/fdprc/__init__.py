"""Fibonacci-dissipative physical reservoir computing public API."""

__version__ = "3.1.0"

from .reservoir import (
    FDReservoir, FDNoFib, FDNoMirror, FDNoLimitCycle,
    IDENTITY_HEAL, PHI, fibonacci_word,
)
from .healing import HealingLayer
from .quantum import QuantumFDReservoir
from .export_c import CRunner, export_to_c
from .readout import (
    HebbianReadout, RidgeReadout, ZeroShotReadout,
    mae, r2, recovery_time, ridge_fit, ridge_predict, rmse,
)
from .data import sine_signal, mackey_glass, narma10, collect, FeatureScaler
from .dynamics import (
    compute_lyapunov_exponent, compute_memory_capacity,
    verify_echo_state_property,
)
from .readout import autonomous_predict
from .config import (
    DEFAULT, ExperimentConfig, ReservoirConfig, HealingConfig,
    ReadoutConfig, DataConfig, build_reservoir, build_healing, build_readout,
)

__all__ = [
    "FDReservoir", "FDNoFib", "FDNoMirror", "FDNoLimitCycle", "IDENTITY_HEAL",
    "PHI", "fibonacci_word", "HealingLayer", "QuantumFDReservoir", "CRunner", "export_to_c", "RidgeReadout", "HebbianReadout",
    "ZeroShotReadout", "ridge_fit", "ridge_predict", "rmse", "mae", "r2",
    "recovery_time", "sine_signal", "mackey_glass", "narma10", "collect", "FeatureScaler",
    "compute_lyapunov_exponent", "compute_memory_capacity",
    "verify_echo_state_property", "autonomous_predict",
    "DEFAULT", "ExperimentConfig", "ReservoirConfig", "HealingConfig",
    "ReadoutConfig", "DataConfig", "build_reservoir", "build_healing", "build_readout",
]
