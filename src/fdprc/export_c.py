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

_OPT_LEVELS = ("-O3", "-O2", "-Os")


def _array(name, values, ctype="double"):
    values = np.asarray(values).ravel()
    if ctype == "double":
        if not np.isfinite(values).all():
            raise ValueError(f"{name} must be finite")
        rendered = ", ".join(float(v).hex() for v in values)
    else:
        rendered = ", ".join(str(int(v)) for v in values)
    return f"static const {ctype} {name}[{len(values)}] = {{{rendered}}};"


def export_to_c(reservoir, healing, scaler, readout, output_dir, forecast_readout=None,
                flatline_damping=None, fast_tanh=True):
    """Export a fresh 32-component complex-mode reservoir and fitted readout.

    The streaming model uses the healer's local input extrapolation and a
    same-step collect-compatible readout. With ``forecast_readout`` (a fitted
    46-feature one-step-ahead ``RidgeReadout`` sharing ``scaler``) the healer
    instead screens each input against that readout's forecast from the previous
    step, matching ``collect(..., forecaster=(scaler, forecast_readout))``.
    ``flatline_damping`` (in [0, 1], requires ``forecast_readout``) blends the
    forecast with the one made at the start of a flatline, as in ``collect``.
    A positive ``healing.input_step_threshold`` enables the same step-change
    guard as Python from the first input; calibrate it using training data only.
    ``fast_tanh`` replaces the 46 feature ``tanh`` calls with a cubic-Hermite
    table (maximum error about 1e-10). It does not support external input
    forecasts or a previously advanced state.
    Generated code offers both float and double streaming entry points.
    """
    if (type(reservoir) is not FDReservoir or reservoir.dim != 32
            or not reservoir.multi_timescale or not reservoir.complex_modes
            or reservoir.limit_cycle_feedback != 0):
        raise ValueError("requires a 32-component complex multi-timescale FDReservoir "
                         "without feedback")
    if reservoir._input_count or not np.array_equal(reservoir.psi, reservoir._reference):
        raise ValueError("reservoir must be fresh; replay inputs to initialize streaming state")
    if (type(healing) is not HealingLayer or not healing.adaptive
            or healing.reference.shape != reservoir.psi.shape):
        raise ValueError("requires an adaptive HealingLayer matching the reservoir")
    if healing.decoupled_healing:
        raise ValueError("C99 export does not support decoupled_healing")
    if healing.slow_drift:
        raise ValueError("C99 export does not support slow_drift")
    if (not np.isscalar(healing.input_step_threshold)
            or not np.isfinite(healing.input_step_threshold)
            or healing.input_step_threshold < 0):
        raise ValueError("input_step_threshold must be finite and non-negative")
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
    if forecast_readout is not None and (
            type(forecast_readout) is not RidgeReadout or forecast_readout.w is None
            or np.shape(forecast_readout.w) != (46,) or not np.isfinite(forecast_readout.w).all()
            or not np.isscalar(forecast_readout.bias) or not np.isfinite(forecast_readout.bias)):
        raise ValueError("forecast_readout must be a fitted scalar RidgeReadout with 46 features")
    if flatline_damping is not None and (
            forecast_readout is None or not np.isscalar(flatline_damping)
            or not 0.0 <= flatline_damping <= 1.0):
        raise ValueError("flatline_damping requires forecast_readout and must be in [0, 1]")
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
                   READOUT_BIAS=readout.bias, STEP_THRESHOLD=healing.input_step_threshold)
    constants += [f"#define {key} ({float(value).hex()})" for key, value in scalars.items()]
    if forecast_readout is not None:
        constants += [_array("forecast_w", forecast_readout.w),
                      f"#define FORECAST_BIAS ({float(forecast_readout.bias).hex()})"]
    constants += [f"#define FORECAST {int(forecast_readout is not None)}",
                  f"#define FAST_TANH {int(bool(fast_tanh))}",
                  f"#define STEP_GUARD {int(healing.input_step_threshold > 0)}",
                  f"#define FLAT_DAMPING_ON {int(flatline_damping is not None)}",
                  f"#define FLAT_DAMPING ({float(flatline_damping or 0.0).hex()})"]
    if fast_tanh:
        points = np.tanh(np.arange(641) / 128.0)
        slopes = (1.0 - points * points) / 128.0
        left, right = points[:-1], points[1:]
        d0, d1 = slopes[:-1], slopes[1:]
        coefficients = np.column_stack((
            left, d0, 3 * (right - left) - 2 * d0 - d1,
            2 * (left - right) + d0 + d1,
        ))
        constants.append(_array("tanh_coefficients", coefficients))
        constants.append(f"#define TANH_FIVE ({float(points[-1]).hex()})")
    constants += [f"#define WARMUP {healing.warmup}",
                  f"#define FLAT_WINDOW {healing.flatline_window}"]
    header = f"""#ifndef FDPRC_MODEL_H
#define FDPRC_MODEL_H
#define FD_DIM 32
#define FD_TAPS {len(taps)}
#define FD_HISTORY {max(taps) + 1}
#define ADVANCE_GATED_HISTORY {int(healing.advance_gated_history)}
typedef struct {{
    double real[FD_DIM], imag[FD_DIM], ref_real[FD_DIM], ref_imag[FD_DIM];
    double z_history[FD_HISTORY], delays[10], accepted[3];
    double input_mean, input_m2, input_innov_mean, input_var;
    double state_mean, state_var, flat_anchor, forecast, run_forecast;
    unsigned long long step, input_count, input_observations, state_observations;
    unsigned long long flat_count;
    int accepted_count;
#if ADVANCE_GATED_HISTORY
    double gated_anchor;
    int gated_streak, gated_anchor_valid, was_flatline;
#endif
}} FDPRCState;
typedef char fdprc_state_size_check[(sizeof(FDPRCState) <= 2048) ? 1 : -1];
void fdprc_init(FDPRCState *state);
float fdprc_step(FDPRCState *state, float raw_input);
void fdprc_process(FDPRCState *state, const float *input, float *output, unsigned long n);
double fdprc_step_double(FDPRCState *state, double raw_input);
void fdprc_process_double(FDPRCState *state, const double *input, double *output, unsigned long n);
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

    def __init__(self, output_dir, compiler=None, native=False, opt_level="-O3"):
        if not isinstance(opt_level, str) or opt_level not in _OPT_LEVELS:
            raise ValueError(f"opt_level must be one of {_OPT_LEVELS}")
        path = Path(output_dir).resolve()
        compiler = compiler or shutil.which("gcc") or shutil.which("clang")
        if not compiler:
            raise RuntimeError("gcc or clang is required to compile the C runner")
        self._source_path = path / "fdprc_model.c"
        self._compiler = compiler
        self._native = native
        self.opt_level = opt_level
        self._build_dir = tempfile.TemporaryDirectory(prefix="fdprc-c-")
        self.library_path = Path(self._build_dir.name) / "fdprc_model.so"
        command = [compiler, "-std=c99", opt_level, "-fPIC", "-shared"]
        if native:
            command.append("-march=native")
        command += [str(self._source_path), "-o", str(self.library_path), "-lm"]
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"C compilation failed:\n{error.stderr}") from error
        self.library = ctypes.CDLL(str(self.library_path))
        self.library.fdprc_state_size.restype = ctypes.c_ulong
        self.library.fdprc_init.argtypes = [ctypes.c_void_p]
        self.library.fdprc_step.argtypes = [ctypes.c_void_p, ctypes.c_float]
        self.library.fdprc_step.restype = ctypes.c_float
        self.library.fdprc_step_double.argtypes = [ctypes.c_void_p, ctypes.c_double]
        self.library.fdprc_step_double.restype = ctypes.c_double
        self.library.fdprc_process.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float), ctypes.c_ulong,
        ]
        self.library.fdprc_process_double.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double), ctypes.c_ulong,
        ]
        self.state_size = self.library.fdprc_state_size()
        class AlignedState(ctypes.Union):
            _fields_ = [("alignment", ctypes.c_longdouble),
                        ("bytes", ctypes.c_ubyte * self.state_size)]

        self.state = AlignedState()
        self._state_pointer = ctypes.byref(self.state)
        self.reset()

    def measure_rodata(self):
        """Compile the generated source to an object and return read-only bytes."""
        size = shutil.which("size")
        if not size:
            raise RuntimeError("the `size` utility is required to measure .rodata sections")
        object_path = Path(self._build_dir.name) / "fdprc_model.o"
        command = [self._compiler, "-std=c99", self.opt_level, "-c",
                   str(self._source_path), "-o", str(object_path)]
        if self._native:
            command.append("-march=native")
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
            result = subprocess.run([size, "-A", str(object_path)], check=True,
                                    capture_output=True, text=True)
        except subprocess.CalledProcessError as error:
            detail = error.stderr.strip() or error.stdout.strip()
            raise RuntimeError(f".rodata measurement failed:\n{detail}") from error
        sections = []
        for line in result.stdout.splitlines():
            fields = line.split()
            if fields and (fields[0] == ".rodata" or fields[0].startswith(".rodata.")):
                try:
                    sections.append(int(fields[1]))
                except (IndexError, ValueError) as error:
                    raise RuntimeError(f"could not parse `size -A` output: {line}") from error
        if not sections:
            raise RuntimeError("`size -A` reported no .rodata or .rodata.* sections")
        return sum(sections)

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

    def step_double(self, value):
        """Advance using double-precision input and output."""
        if not np.isscalar(value) or not np.isfinite(value):
            raise ValueError("input must be finite")
        result = float(self.library.fdprc_step_double(self._state_pointer, value))
        if not np.isfinite(result):
            raise FloatingPointError("C inference produced a non-finite result")
        return result

    def process_double(self, values):
        """Process a one-dimensional double-precision stream."""
        values = np.ascontiguousarray(values, dtype=np.float64)
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError("inputs must be a finite one-dimensional sequence")
        output = np.empty_like(values)
        pointer = ctypes.POINTER(ctypes.c_double)
        self.library.fdprc_process_double(self._state_pointer, values.ctypes.data_as(pointer),
                                          output.ctypes.data_as(pointer), len(values))
        if not np.isfinite(output).all():
            raise FloatingPointError("C inference produced a non-finite result")
        return output
