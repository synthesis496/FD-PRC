"""Export the supported complex FD + adaptive healer pipeline as standalone C99."""

import ctypes
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from .data import FeatureScaler
from .healing import HealingLayer
from .readout import RidgeReadout
from .reservoir import FDReservoir


def _array(name, values, ctype="double"):
    values = np.asarray(values).ravel()
    if ctype == "double":
        if not np.isfinite(values).all():
            raise ValueError(f"{name} must be finite")
        rendered = ", ".join(float(v).hex() for v in values)
    else:
        rendered = ", ".join(str(int(v)) for v in values)
    return f"static const {ctype} {name}[{len(values)}] = {{{rendered}}};"


def export_to_c(reservoir, healing, scaler, readout, output_dir):
    """Export a fresh 32-component complex-mode reservoir and fitted readout.

    The streaming model uses the healer's local input extrapolation and a
    same-step collect-compatible readout. It does not support external input
    forecasts, the ECG template model, or a previously advanced state.
    """
    if (type(reservoir) is not FDReservoir or reservoir.dim != 32
            or not reservoir.multi_timescale or not reservoir.complex_modes
            or reservoir.limit_cycle_feedback != 0):
        raise ValueError("requires a 32-component complex multi-timescale FDReservoir without feedback")
    if reservoir._input_count or not np.array_equal(reservoir.psi, reservoir._reference):
        raise ValueError("reservoir must be fresh; replay inputs to initialize streaming state")
    if (type(healing) is not HealingLayer or not healing.adaptive
            or healing.reference.shape != reservoir.psi.shape):
        raise ValueError("requires an adaptive HealingLayer matching the reservoir")
    if (healing._observations or healing._input_observations or healing._pending_input is not None
            or healing._accepted_inputs or healing._flatline_count
            or not np.array_equal(healing.psi_ref, healing.reference)):
        raise ValueError("healing must be fresh")
    if (type(scaler) is not FeatureScaler or scaler.mean is None or scaler.std is None
            or np.shape(scaler.mean) != (46,) or np.shape(scaler.std) != (46,)
            or not np.isfinite(scaler.mean).all() or not np.isfinite(scaler.std).all()
            or np.any(scaler.std <= 0)):
        raise ValueError("scaler must be fitted on 46 finite features")
    if (type(readout) is not RidgeReadout or readout.w is None
            or np.shape(readout.w) != (46,) or not np.isfinite(readout.w).all()
            or not np.isscalar(readout.bias) or not np.isfinite(readout.bias)):
        raise ValueError("readout must be a fitted scalar RidgeReadout with 46 features")
    taps = reservoir.delay_taps
    if not taps or max(taps) > 256:
        raise ValueError("requires between 1 and 256 maximum input delay")
    if not all(np.isfinite(v).all() for v in (
            reservoir.psi, healing.reference, reservoir.w_in,
            reservoir._quadratic_input_weights)):
        raise ValueError("reservoir and healer parameters must be finite")
    _, pole, gain = reservoir._multiscale_kinetics(0.1)
    constants = [
        _array("initial_real", reservoir.psi.real), _array("initial_imag", reservoir.psi.imag),
        _array("healing_real", healing.reference.real), _array("healing_imag", healing.reference.imag),
        _array("win_real", reservoir.w_in.real), _array("win_imag", reservoir.w_in.imag),
        _array("wquad_real", reservoir._quadratic_input_weights.real),
        _array("wquad_imag", reservoir._quadratic_input_weights.imag),
        _array("pole_real", pole.real), _array("pole_imag", pole.imag),
        _array("taps", taps, "int"), _array("feature_mean", scaler.mean),
        _array("feature_std", scaler.std), _array("readout_w", readout.w),
    ]
    scalars = dict(INPUT_SCALE=reservoir.input_scale, GAIN=gain,
                   ALPHA=healing.alpha, K_GATE=healing.k,
                   STATE_THRESHOLD=healing.anomaly_threshold,
                   GAMMA_HEAL=healing.gamma_heal, FLAT_TOL=healing.flatline_tolerance,
                   READOUT_BIAS=readout.bias)
    constants += [f"#define {key} ({float(value).hex()})" for key, value in scalars.items()]
    constants += [f"#define WARMUP {healing.warmup}",
                  f"#define FLAT_WINDOW {healing.flatline_window}"]
    header = f"""#ifndef FDPRC_MODEL_H
#define FDPRC_MODEL_H
#define FD_DIM 32
#define FD_TAPS {len(taps)}
#define FD_HISTORY {max(taps) + 1}
typedef struct {{
    double real[FD_DIM], imag[FD_DIM], ref_real[FD_DIM], ref_imag[FD_DIM];
    double z_history[FD_HISTORY], delays[10], accepted[3];
    double input_mean, input_m2, input_innov_mean, input_var;
    double state_mean, state_var, flat_anchor;
    unsigned long long step, input_count, input_observations, state_observations;
    unsigned long long flat_count;
    int accepted_count;
}} FDPRCState;
void fdprc_init(FDPRCState *state);
float fdprc_step(FDPRCState *state, float raw_input);
void fdprc_process(FDPRCState *state, const float *input, float *output, unsigned long n);
unsigned long fdprc_state_size(void);
#endif
"""
    source = Path(__file__).with_name("_export_c_template.c").read_text()
    source = source.replace("/* MODEL_CONSTANTS */", "\n".join(constants))
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    (path / "fdprc_model.h").write_text(header)
    (path / "fdprc_model.c").write_text(source)
    return path / "fdprc_model.h", path / "fdprc_model.c"


class CRunner:
    """Compile and run the exported engine on the local host."""

    def __init__(self, output_dir, compiler=None, native=False):
        path = Path(output_dir).resolve()
        compiler = compiler or shutil.which("gcc") or shutil.which("clang")
        if not compiler:
            raise RuntimeError("gcc or clang is required to compile the C runner")
        self._build_dir = tempfile.TemporaryDirectory(prefix="fdprc-c-")
        self.library_path = Path(self._build_dir.name) / "fdprc_model.so"
        command = [compiler, "-std=c99", "-O3", "-fPIC", "-shared"]
        if native:
            command.append("-march=native")
        command += [str(path / "fdprc_model.c"), "-o", str(self.library_path), "-lm"]
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"C compilation failed:\n{error.stderr}") from error
        self.library = ctypes.CDLL(str(self.library_path))
        self.library.fdprc_state_size.restype = ctypes.c_ulong
        self.library.fdprc_init.argtypes = [ctypes.c_void_p]
        self.library.fdprc_step.argtypes = [ctypes.c_void_p, ctypes.c_float]
        self.library.fdprc_step.restype = ctypes.c_float
        self.library.fdprc_process.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float), ctypes.c_ulong,
        ]
        self.state_size = self.library.fdprc_state_size()
        class AlignedState(ctypes.Union):
            _fields_ = [("alignment", ctypes.c_longdouble),
                        ("bytes", ctypes.c_ubyte * self.state_size)]

        self.state = AlignedState()
        self._state_pointer = ctypes.byref(self.state)
        self.reset()

    def reset(self):
        self.library.fdprc_init(self._state_pointer)

    def step(self, value):
        if not np.isscalar(value) or not np.isfinite(value) or abs(value) > np.finfo(np.float32).max:
            raise ValueError("input must be finite and representable as float32")
        result = float(self.library.fdprc_step(self._state_pointer, value))
        if not np.isfinite(result):
            raise FloatingPointError("C inference produced a non-finite result")
        return result

    def process(self, values):
        with np.errstate(over="ignore", invalid="ignore"):
            values = np.ascontiguousarray(values, dtype=np.float32)
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError("inputs must be a finite one-dimensional sequence")
        output = np.empty_like(values)
        pointer = ctypes.POINTER(ctypes.c_float)
        self.library.fdprc_process(self._state_pointer, values.ctypes.data_as(pointer),
                                   output.ctypes.data_as(pointer), len(values))
        if not np.isfinite(output).all():
            raise FloatingPointError("C inference produced a non-finite result")
        return output
