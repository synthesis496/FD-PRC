from dataclasses import dataclass, field

from .reservoir import FDReservoir
from .healing import HealingLayer
from .readout import ridge_fit


@dataclass(frozen=True)
class ReservoirConfig:
    n_qudits: int = 8
    d: int = 4
    gamma: float = 0.15
    a: float = -0.05
    beta: float = 0.4
    mu: float = 0.0
    seed: int = 42
    multi_timescale: bool = False
    limit_cycle_feedback: float = 0.0
    complex_modes: bool = False
    mirror_folding: bool = False
    smooth_envelope: bool = False


@dataclass(frozen=True)
class HealingConfig:
    gamma_heal: float = 0.08
    p: float = 0.5
    e_omni: float = 1.0
    adaptive: bool = False
    anomaly_threshold: float = 3.0
    warmup: int = 30
    alpha: float = 0.02
    k: float = 10.0


@dataclass(frozen=True)
class ReadoutConfig:
    alpha: float = 1e-6


@dataclass(frozen=True)
class DataConfig:
    T: int = 2000
    noise: float = 0.05
    seed: int = 0
    train_frac: float = 0.7


@dataclass(frozen=True)
class ExperimentConfig:
    reservoir: ReservoirConfig = field(default_factory=ReservoirConfig)
    healing: HealingConfig = field(default_factory=HealingConfig)
    readout: ReadoutConfig = field(default_factory=ReadoutConfig)
    data: DataConfig = field(default_factory=DataConfig)


DEFAULT = ExperimentConfig()


def build_reservoir(cfg: ExperimentConfig = DEFAULT) -> FDReservoir:
    r = cfg.reservoir
    return FDReservoir(
        n_qudits=r.n_qudits,
        d=r.d,
        gamma=r.gamma,
        a=r.a,
        beta=r.beta,
        mu=r.mu,
        seed=r.seed,
        multi_timescale=r.multi_timescale,
        limit_cycle_feedback=r.limit_cycle_feedback,
        complex_modes=r.complex_modes,
        mirror_folding=r.mirror_folding,
        smooth_envelope=r.smooth_envelope,
    )


def build_healing(reservoir: FDReservoir, cfg: ExperimentConfig = DEFAULT) -> HealingLayer:
    h = cfg.healing
    return HealingLayer(
        initial_psi=reservoir.psi,
        gamma_heal=h.gamma_heal,
        p=h.p,
        e_omni=h.e_omni,
        adaptive=h.adaptive,
        anomaly_threshold=h.anomaly_threshold,
        warmup=h.warmup,
        alpha=h.alpha,
        k=h.k,
    )


def build_readout(cfg: ExperimentConfig = DEFAULT):
    alpha = cfg.readout.alpha

    def fit(X, y):
        return ridge_fit(X, y, alpha=alpha)

    return fit
