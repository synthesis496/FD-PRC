import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from fdprc.reservoir import FDReservoir
from fdprc.healing import HealingLayer
from fdprc.readout import ridge_fit, ridge_predict
from fdprc.data import sine_signal, collect

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

u = sine_signal(noise=0.05)
n_tr = int(0.5 * len(u))
perturb_at = n_tr + 20
perturb = np.zeros(len(u))
perturb[perturb_at] = 15.0
perturbed_u = u + perturb

fd_no = FDReservoir()
X_no = collect(fd_no, perturbed_u, train_len=n_tr - 1)
w_no = ridge_fit(X_no[:n_tr - 1], u[1:n_tr])
err_no = np.abs(ridge_predict(X_no[n_tr:-1], w_no) - u[n_tr + 1:])

fd_h = FDReservoir()
heal = HealingLayer(fd_h.psi, adaptive=True)
X_h = collect(fd_h, perturbed_u, heal=heal, train_len=n_tr - 1)
w_h = ridge_fit(X_h[:n_tr - 1], u[1:n_tr])
err_h = np.abs(ridge_predict(X_h[n_tr:-1], w_h) - u[n_tr + 1:])

shock_index = perturb_at - n_tr
recovery_steps = 20
mae_no = float(np.mean(err_no[shock_index:shock_index + recovery_steps]))
mae_h = float(np.mean(err_h[shock_index:shock_index + recovery_steps]))
print(f"First {recovery_steps} predictions from shock: "
      f"MAE without healing={mae_no:.4f}, adaptive healing={mae_h:.4f}")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(err_no, label="FD-PRC (no heal)", lw=1.3)
ax.plot(err_h, label="FD-PRC + adaptive healing", lw=1.3)
ax.axvline(shock_index, color="red", ls="--", alpha=0.5, label="perturbation")
ax.set_xlabel("steps after train/test split")
ax.set_ylabel("absolute error")
ax.set_title(f"Recovery after perturbation (20-step MAE: {mae_no:.3f} vs {mae_h:.3f})")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "fig3_recovery.png", dpi=150)
fig.savefig(OUT / "fig3_recovery.svg")
plt.close(fig)
