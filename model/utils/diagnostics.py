from __future__ import annotations
import jax
import jax.numpy as jnp
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for diagnostics
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from typing import NamedTuple
from matplotlib.animation import FuncAnimation, PillowWriter
import importlib
import model.utils.physics_ops
importlib.reload(model.utils.physics_ops)
import model.core.states as states
from model.core.model import QGM
from model.utils.physics_ops import (
    invert_pv_to_psi,
    velocity_from_psi,
    isotropic_ke_spectrum,
    isotropic_scalar_spectrum,
)


def _sanitize_numeric_array(values):
    """Replace non-finite values with zeros so plotting diagnostics stay robust."""
    if values is None:
        return None
    arr = np.asarray(values)
    if arr.dtype.kind in {"U", "S", "O"}:
        return arr
    try:
        return np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return arr


def _get_traj_array(trajs, *keys, default=None):
    """Return the first available trajectory array from a list of legacy/new keys."""
    for key in keys:
        if key in trajs and trajs.get(key) is not None:
            return trajs.get(key)
    return default


def _prepare_array(values):
    """Normalize assorted trajectory arrays into a form the diagnostics can plot."""
    arr = _sanitize_numeric_array(values)
    if arr is None:
        return None
    arr = np.asarray(arr)
    if arr.ndim == 0:
        return arr.reshape(1, 1, 1, 1)
    if arr.ndim == 1:
        return arr.reshape(-1, 1, 1, 1)
    if arr.ndim == 2:
        return arr[None, ...]
    return arr


def _pick_frame(arr, idx, layer=0):
    """Extract a frame from a prediction/truth array, handling 2D/3D/4D layouts."""
    if arr is None:
        return None
    arr = np.asarray(arr)
    if arr.ndim == 4:
        return arr[idx, layer]
    if arr.ndim == 3:
        if arr.shape[0] > 1 and idx < arr.shape[0]:
            return arr[idx]
        return arr[layer] if layer < arr.shape[0] else arr[0]
    if arr.ndim == 2:
        return arr
    return arr[idx] if arr.shape[0] > 1 else arr[0]


def _get_reference_model(trajs, grid):
    """Resolve the QG model whose scaling defines the plotted wavenumbers."""
    model = trajs.get("model")
    if model is not None:
        return model

    params = dict(trajs.get("params") or {})
    params.setdefault("nx", grid.nx)
    params.setdefault("ny", grid.ny)
    params.setdefault("nz", getattr(grid, "nz", 1))
    return QGM(params)


def _get_reference_wavenumbers(trajs, grid):
    model = _get_reference_model(trajs, grid)
    return model.beta, model.kmin, model.kmax, 1.0 / model.Ld, model.nz


def rollout_correlation(pred, truth):
    """Pearson correlation between predicted and true rollout states.

    Follows the correlation scorer of Ross et al. (2023, "Benchmarking of
    machine learning ocean subgrid parameterizations in an idealized model"),
    which applies ``xr.corr(truth, pred)`` separately to each layer. The
    per-step score correlates over samples and space (their
    ``temporal_correlation``); the overall score also pools time (their
    ``correlation``). Both are then averaged over layers.

    Args:
        pred, truth: Arrays shaped ``(..., nt, nz, ny, nx)``; any leading
            dimensions (e.g. trajectories) are pooled as samples.

    Returns:
        ``(per_step, overall)``: a ``(nt,)`` array and a float. Steps whose
        fields are non-finite or have zero variance give NaN.
    """
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    if pred.shape != truth.shape:
        raise ValueError(
            f"Prediction shape {pred.shape} does not match truth shape {truth.shape}"
        )
    if pred.ndim < 4:
        raise ValueError("Rollout correlation needs arrays shaped (..., nt, nz, ny, nx)")
    nt, nz = pred.shape[-4], pred.shape[-3]
    pred = pred.reshape(-1, nt, nz, pred.shape[-2] * pred.shape[-1])
    truth = truth.reshape(-1, nt, nz, truth.shape[-2] * truth.shape[-1])

    def pearson(axes):
        p = pred - pred.mean(axis=axes, keepdims=True)
        t = truth - truth.mean(axis=axes, keepdims=True)
        covariance = (p * t).sum(axis=axes)
        scale = np.sqrt((p * p).sum(axis=axes) * (t * t).sum(axis=axes))
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(scale > 0, covariance / scale, np.nan)

    per_step = pearson((0, 3)).mean(axis=-1)
    overall = float(pearson((0, 1, 3)).mean())
    return per_step, overall


# One fixed (colour, marker) per architecture, so a model type looks the same in
# every plot and every run. "*" is reserved for the high-resolution reference.
_ARCHITECTURE_STYLES = {
    "cnn": ("#257de0", "o"),
    "rno": ("#ec4647", "s"),
    "fno": ("#00b894", "^"),
    "resnet": ("#f2a600", "D"),
    "gru": ("#ee7fac", "v"),
    "unet": ("#008a17", "P"),
    "mlp": ("#6a4ce2", "X"),
    "diffusion": ("#f47230", "h"),
    "zero": ("0.5", "p"),
    "leith": ("0.3", "<"),
    "biharmonic": ("0.3", ">"),
    "dsm": ("0.3", "8"),
}
_OTHER_ARCHITECTURE_STYLE = ("0.6", "d")


# A rollout is no longer drawn once its error exceeds this multiple of the best.
_DIVERGENCE_FACTOR = 10.0


def mean_ke_spectrum(q, grid):
    """Time-mean isotropic KE spectrum of a (time, layer, y, x) PV trajectory,
    over its finite frames only. Returns ``(k, E)``."""
    q = np.asarray(q)
    q = q[np.isfinite(q).reshape(q.shape[0], -1).all(axis=1)]
    if q.shape[0] == 0:
        return None, None
    psi = invert_pv_to_psi(q, grid)
    u, v = velocity_from_psi(psi, grid)
    spec = isotropic_ke_spectrum(u, v, grid)
    return np.asarray(spec["k"]).ravel(), np.asarray(spec["E"]).ravel()


def _ensemble_band(members):
    """Mean over the validation trajectories (rows of `members`) and the
    half-width of its 95% confidence interval (Student t, n - 1 dof).

    Returns ``(mean, half_width)``, or ``(None, None)`` with fewer than two rows.
    """
    if members is None:
        return None, None
    members = np.asarray(members, dtype=float)
    if members.ndim != 2 or members.shape[0] < 2:
        return None, None
    from scipy.stats import t
    n = members.shape[0]
    half = t.ppf(0.975, n - 1) * members.std(axis=0, ddof=1) / np.sqrt(n)
    return members.mean(axis=0), half


def _shade_band(ax, x, mean, half, colour, floor=None):
    """Shade mean +/- half; `floor` clips the lower edge (e.g. 0 for losses)."""
    if half is None:
        return
    n = len(x)
    lower, upper = mean[:n] - half[:n], mean[:n] + half[:n]
    if floor is not None:
        lower = np.maximum(lower, floor)
    ax.fill_between(x, lower, upper, color=colour, alpha=0.2, linewidth=0, zorder=1)


_BAND_LABEL = "shading: 95% CI of the mean\nover the validation trajectories"


def _band_handle():
    from matplotlib.patches import Patch
    return Patch(color="0.6", alpha=0.4, label=_BAND_LABEL)


def _divergence_cutoffs(curves):
    """Find where each error curve stops being worth plotting.

    The best value is the lowest peak error of any curve that stays finite. It
    is one number for the whole rollout, not a per-step minimum: first-step
    errors are tiny and can differ tenfold between perfectly stable models.

    Returns ``(cutoffs, ceiling)``; curve ``i`` is drawn for its first
    ``cutoffs[i]`` steps, i.e. until it is non-finite or above ``ceiling``.
    """
    curves = [np.asarray(curve, dtype=float) for curve in curves]
    peaks = [c.max() for c in curves if c.size and np.all(np.isfinite(c))]
    ceiling = _DIVERGENCE_FACTOR * min(peaks) if peaks else np.inf
    cutoffs = []
    for curve in curves:
        diverged = ~(np.isfinite(curve) & (curve <= ceiling))
        cutoffs.append(int(np.argmax(diverged)) if diverged.any() else curve.size)
    return cutoffs, ceiling


def _mae_cutoffs(results):
    """Cutoffs from per-step MAE, which is comparable across architectures.

    Returns ``({model_name: cutoff}, zero_cutoff, ceiling)``. Models without a
    per-step MAE are left out, and ``zero_cutoff`` may be None.
    """
    names = [
        name for name, result in results.items()
        if result.get("validation_mae_rollout") is not None
    ]
    curves = [results[name]["validation_mae_rollout"] for name in names]
    zero = next(
        (
            result["zero_validation_mae_rollout"]
            for result in results.values()
            if result.get("zero_validation_mae_rollout") is not None
        ),
        None,
    )
    cutoffs, ceiling = _divergence_cutoffs(
        curves + ([zero] if zero is not None else [])
    )
    return (
        dict(zip(names, cutoffs)),
        cutoffs[-1] if zero is not None else None,
        ceiling,
    )


def _correlation_score(pooled, per_step, cutoff):
    """Pooled correlation, or the per-step mean if the rollout diverged.

    Pooling over time is undefined (NaN) or swamped by a few huge fields once a
    rollout diverges, so average its per-step correlation instead and let every
    step after the cutoff count as 0.
    """
    pooled = float(np.nan if pooled is None else pooled)
    if per_step is None:
        return pooled
    per_step = np.nan_to_num(np.asarray(per_step, dtype=float))
    if cutoff is None:
        cutoff = per_step.size
    if cutoff >= per_step.size and np.isfinite(pooled):
        return pooled
    return float(per_step[:cutoff].sum() / per_step.size)


def _correlation_scores(results):
    """Return ``({model_name: score}, zero_score)``; see `_correlation_score`."""
    cutoffs, zero_cutoff, _ = _mae_cutoffs(results)
    scores = {
        name: _correlation_score(
            result.get("validation_correlation"),
            result.get("validation_correlation_rollout"),
            cutoffs.get(name),
        )
        for name, result in results.items()
    }
    first = next(iter(results.values()), {})
    zero_score = _correlation_score(
        first.get("zero_validation_correlation"),
        first.get("zero_validation_correlation_rollout"),
        zero_cutoff,
    )
    return scores, zero_score


def _blank_after_cutoff(prediction, cutoff):
    """Copy a (time, ...) rollout with every step from ``cutoff`` on set to NaN."""
    if cutoff is None or cutoff >= prediction.shape[0]:
        return prediction
    prediction = np.array(prediction, dtype=float)
    prediction[cutoff:] = np.nan
    return prediction


def _pv_cmap():
    """PV colour map that draws stopped (NaN) rollouts as plain grey."""
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("0.85")
    return cmap


class _ModelStyle(NamedTuple):
    architecture: str
    colour: str
    marker: str
    best: bool  # the best variant of its architecture


def _model_styles(results):
    """Return ``{model_name: _ModelStyle}``.

    The best variant of each architecture is the one with the highest overall PV
    correlation with truth, whichever quantity is being plotted, so that the same
    model is highlighted everywhere. Sweep settings are deliberately not shown.
    """
    architectures = {
        name: str(result.get("model_type") or name) for name, result in results.items()
    }
    scores, _ = _correlation_scores(results)
    best = {}
    for name, architecture in architectures.items():
        if np.isfinite(scores[name]) and (
            architecture not in best or scores[name] > scores[best[architecture]]
        ):
            best[architecture] = name
    return {
        name: _ModelStyle(
            architecture,
            *_ARCHITECTURE_STYLES.get(architecture.lower(), _OTHER_ARCHITECTURE_STYLE),
            best.get(architecture) == name,
        )
        for name, architecture in architectures.items()
    }


def _plot_model_line(ax, x, y, style):
    """Draw one model: bold solid for the best of its type, thin dashed otherwise."""
    if style.best:
        line, = ax.plot(
            x, y, color=style.colour, linewidth=2.8, zorder=3,
            marker=style.marker, markersize=6, markeredgecolor="white",
            markevery=max(1, len(x) // 8),
        )
    else:
        line, = ax.plot(
            x, y, color=style.colour, linewidth=1, linestyle="--", alpha=0.55, zorder=2,
        )
    return line


def _scatter_models(ax, xs, ys, model_names, styles):
    """Scatter models, emphasising the best of each type."""
    for x, y, name in zip(xs, ys, model_names):
        style = styles[name]
        ax.scatter(
            [x], [y],
            s=130 if style.best else 40,
            alpha=1.0 if style.best else 0.55,
            color=style.colour,
            marker=style.marker,
            edgecolors="black" if style.best else "white",
            linewidths=1.2 if style.best else 0.5,
            zorder=4 if style.best else 3,
        )


def _pareto_front(xs, ys):
    """Indices, sorted by x, of the points no other beats on both low x and high y."""
    front = [
        i for i in range(len(xs))
        if not any(
            xs[j] <= xs[i] and ys[j] >= ys[i] and (xs[j] < xs[i] or ys[j] > ys[i])
            for j in range(len(xs))
        )
    ]
    return sorted(front, key=lambda i: xs[i])


def _model_key(styles, shown, scatter=False):
    """Key entries: one per architecture in `shown`, then what bold/dashed mean."""
    shown = [styles[name] for name in shown]
    handles = []
    for architecture in dict.fromkeys(style.architecture for style in shown):
        style = next(style for style in shown if style.architecture == architecture)
        handles.append(Line2D(
            [], [], color=style.colour, marker=style.marker, markersize=7,
            linewidth=0 if scatter else 2.8, label=architecture,
        ))
    if any(style.best for style in shown) and not all(style.best for style in shown):
        if scatter:
            best_kwargs = dict(
                marker="o", linewidth=0, markersize=10, color="0.6", markeredgecolor="black"
            )
            other_kwargs = dict(marker="o", linewidth=0, markersize=5, color="0.6")
        else:
            best_kwargs = dict(linewidth=2.8, color="0.4")
            other_kwargs = dict(linewidth=1, linestyle="--", color="0.4")
        handles.append(Line2D(
            [], [], label="best of type\n(highest PV correlation)", **best_kwargs
        ))
        handles.append(Line2D([], [], label="other variants", **other_kwargs))
    return handles


def _save_with_key(fig, out_path, handles):
    """Save `fig` with its key underneath the axes."""
    fig.tight_layout()
    if handles:
        # Use as many columns as fit within the width of the figure
        for ncol in range(len(handles), 0, -1):
            key = fig.legend(
                handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0),
                ncol=ncol, fontsize=8, frameon=False, columnspacing=1.5,
            )
            if ncol == 1 or key.get_window_extent().width <= fig.bbox.width:
                break
            key.remove()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# Base class
# ============================================================

class Diagnostic:
    name: str
    output: str = "png"

    def run(self, trajs: dict, out_path: str, cadence: int = 10):
        raise NotImplementedError

class LossDiagnostic(Diagnostic):
    name = "loss"

    def run(self, trajs, out_path, cadence):
        losses = trajs.get("loss_history") or {}
        if not isinstance(losses, dict):
            losses = {}

        train = np.asarray(losses.get("train", []), dtype=float)
        zero_train = np.asarray(losses.get("zero_train", []), dtype=float)
        test = np.asarray(losses.get("test", []), dtype=float)
        zero = np.asarray(losses.get("zero", []), dtype=float)
        n_epochs = losses.get("n_epochs", 1)
        if n_epochs is None or n_epochs <= 0:
            n_epochs = 1

        if zero_train.size != train.size:
            zero_train = zero.copy()
        else:
            zero_train = np.where(np.isfinite(zero_train), zero_train, zero)

        def stage_means(values):
            means = [
                np.nanmean(values[i:i + n_epochs])
                for i in range(0, len(values), n_epochs)
            ]
            return np.repeat(means, n_epochs)[:len(values)]

        # Normalize each split against its own no-closure reference trajectory.
        train = (train - zero_train) / stage_means(zero_train)
        test = (test - zero) / stage_means(zero)

        fig, ax = plt.subplots()

        if train.size:
            ax.plot(np.arange(1, len(train) + 1), train, label="train")
        if test.size:
            ax.plot(np.arange(1, len(test) + 1), test, label="test")
        

        ax.set_title("Train / Test Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss minus split baseline / stage mean baseline")
        ax.grid(True)
        if train.size or test.size:
            ax.legend()

        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)


class RawLossDiagnostic(Diagnostic):
    name = "rawloss"

    def run(self, trajs, out_path, cadence):
        losses = trajs.get("loss_history") or {}
        if not isinstance(losses, dict):
            losses = {}

        train = np.asarray(losses.get("train", []), dtype=float)
        zero_train = np.asarray(losses.get("zero_train", []), dtype=float)
        test = np.asarray(losses.get("test", []), dtype=float)
        zero = np.asarray(losses.get("zero", []), dtype=float)
        n_epochs = losses.get("n_epochs", 1)
        if n_epochs is None or n_epochs <= 0:
            n_epochs = 1

        fig, ax = plt.subplots()

        if train.size:
            ax.plot(np.arange(1, len(train) + 1), train, label="train")
        if test.size:
            ax.plot(np.arange(1, len(test) + 1), test, label="test")
        if zero.size:
            # plot average zero loss per curriculum stage
            x = np.arange(1, len(zero)+1)
            y = np.repeat([np.mean(zero[i:i+n_epochs]) for i in range(0, len(zero), n_epochs)], n_epochs)
            ax.step(x, y[:len(x)], label="test zero model", linestyle="--", color="C2")
        if zero_train.size:
            x = np.arange(1, len(zero_train) + 1)
            y = np.repeat(
                [
                    np.mean(zero_train[i:i + n_epochs])
                    for i in range(0, len(zero_train), n_epochs)
                ],
                n_epochs,
            )
            ax.step(
                x,
                y[:len(x)],
                label="train zero model",
                linestyle=":",
                color="C3",
            )

        ax.set_title("Train / Test Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True)
        if train.size or test.size:
            ax.legend()

        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)


# ============================================================
# KE Spectrum Animation (time-resolved)
# ============================================================

class KESpectrumAnimationDiagnostic(Diagnostic):
    name = "ke_spectrum_movie"
    output = "gif"

    def run(self, trajs, out_path, cadence):
        grid = trajs.get("grid")
        if grid is None:
            raise KeyError("ke_spectrum_movie requires 'grid' in trajectories")

        # prefer physical predicted frames produced by validation; fallback to 'pred'
        q_truth = _sanitize_numeric_array(trajs.get("truth"))
        q_pred = _sanitize_numeric_array(trajs.get("pred"))
        zero = _sanitize_numeric_array(trajs.get("zero"))
        q_truth = q_truth[10:] # im trying out skipping first few frames to avoid 0s ?
        zero = zero[10:]
        if q_pred is not None:
            q_pred = q_pred[10:]

        beta, k_min, k_max, k_deformation, nz = _get_reference_wavenumbers(trajs, grid)

        def rhines_wavenumber(frame):
            psi = invert_pv_to_psi(_sanitize_numeric_array(frame), grid)
            u, v = velocity_from_psi(psi, grid)
            U_rms = np.sqrt(np.mean(u**2 + v**2))
            return np.sqrt(beta / U_rms)

        # compute per-frame spectra helper
        def compute_frame_spectra(q):
            try:
                frames = []
                nt = q.shape[0]
                for t in range(nt):
                    q_t = _sanitize_numeric_array(q[t])
                    psi_t = invert_pv_to_psi(q_t, grid)
                    u_t, v_t = velocity_from_psi(psi_t, grid) # shape (nz, ny, nx)
                    spec_t = isotropic_ke_spectrum(u_t, v_t, grid)
                    Et = spec_t["E"]
                    frames.append(np.asarray(Et).ravel())
                k = np.asarray(spec_t["k"]).ravel()
                return np.stack(frames, axis=0), k
            except Exception:
                return None, None

        E_truth_frames, k = compute_frame_spectra(q_truth)
        E_zero, _ = compute_frame_spectra(zero)
        if q_pred is not None:
            E_pred, _ = compute_frame_spectra(q_pred) 

        # averages and stds
        E_truth_avg = E_truth_frames.mean(axis=0)
        if q_pred is not None:
            E_pred_avg = E_pred.mean(axis=0)
            E_pred_std = E_pred.std(axis=0)


        # select frames for animation using cadence
        nt = E_truth_frames.shape[0]
        frame_indices = list(range(0, nt, max(1, cadence)))

        # Build plot: avg lines + shading, instant lines animated on top
        fig, ax = plt.subplots()
        ax.loglog(k[1:], E_truth_avg[1:], label="Truth", color="k")

        try:
            ax.fill_between(k[1:], (E_pred_avg - E_pred_std)[1:], (E_pred_avg + E_pred_std)[1:], color="C1", alpha=0.08)
            Ep0 = E_pred[frame_indices[0]]
            ln_pred, = ax.loglog(k[1:], Ep0[1:], label="ML", color="C3", linestyle="--")
        except Exception:
            pass

        # instantaneous lines
        Ez0 = E_zero[frame_indices[0]]
        ln_zero, = ax.loglog(k[1:], Ez0[1:], label="Zero", color="C2", linestyle="--")
        if nz>1:
            ax.axvline(k_deformation, ymin=0, ymax=1, color='red', linestyle="--")
            ax.text(k_deformation,1e-14,'k_deformation',rotation=270, color='k')
        k_Rhines = rhines_wavenumber(q_truth[frame_indices[0]])
        rhines_line = ax.axvline(k_Rhines, ymin=0, ymax=1, color='red', linestyle="--")
        rhines_label = ax.text(k_Rhines,1e-14,'k_Rhines',rotation=270, color='k')


        ax.axvline(k_min, ymin=0, ymax=1, color='red', linestyle="--")
        ax.text(k_min,1e-14,'k_min',rotation=270, color='k')
        ax.axvline(k_max, ymin=0, ymax=1, color='red', linestyle="--")
        ax.text(k_max,1e-14,'k_max',rotation=270, color='k')
        #ax.axvline(k_nyquist, ymin=0, ymax=1, color='red', linestyle="--")
        #ax.text(k_nyquist,1e-14,'k_nyquist',rotation=270, color='k')
        ax.set_xlabel("k")
        ax.set_ylabel("E(k)")
        ax.set_title(f"KE spectrum (t={frame_indices[0]})")
        ax.grid(True, which="both")
        ax.legend()

        def update(i):
            idx = frame_indices[i]
            k_Rhines = rhines_wavenumber(q_truth[idx])
            rhines_line.set_xdata([k_Rhines, k_Rhines])
            rhines_label.set_position((k_Rhines, 1e-14))
            ax.relim()
            ax.autoscale_view()
            ax.set_title(f"KE spectrum (t={idx})")
            Ez = E_zero[idx]
            ln_zero.set_data(k[1:], Ez[1:])
            if q_pred is not None:
                Ep = E_pred[idx]
                ln_pred.set_data(k[1:], Ep[1:])
                return (ln_pred, ln_zero)
            else: 
                return (None, ln_zero)

        ani = FuncAnimation(fig, update, frames=len(frame_indices), interval=200)
        ani.save(out_path, writer=PillowWriter(fps=5))
        plt.close(fig)


# ============================================================
# KE Spectrum (time-averaged)
# ============================================================



class KESpectrumDiagnostic(Diagnostic):
    name = "ke_spectrum"

    # Hardcoded plotting options
    PLOT_COMPONENTS = True

    def run(self, trajs, out_path, cadence):
        # --- get stuff ---
        grid = trajs.get("grid")
        q_truth = _sanitize_numeric_array(trajs.get("truth"))
        q_pred = _sanitize_numeric_array(trajs.get("pred"))
        zero = _sanitize_numeric_array(trajs.get("zero"))

        beta, k_min, k_max, k_deformation, nz = _get_reference_wavenumbers(trajs, grid)
        k_damping = 0.65 * np.pi / grid.dx

        # --- helper: compute spectra ---
        def compute_avg_spectrum(q):
            if q is None:
                return None, None, None, None

            psi = invert_pv_to_psi(q, grid)
            u, v = velocity_from_psi(psi, grid)

            # Total KE spectrum
            spec_total = isotropic_ke_spectrum(u, v, grid)

            # Individual component spectra
            spec_x = isotropic_ke_spectrum(u, np.zeros_like(v), grid)
            spec_y = isotropic_ke_spectrum(np.zeros_like(u), v, grid)

            k = np.asarray(spec_total["k"]).ravel()
            E_total = np.asarray(spec_total["E"]).ravel()
            E_x = np.asarray(spec_x["E"]).ravel()
            E_y = np.asarray(spec_y["E"]).ravel()

            return k, E_total, E_x, E_y

        # --- compute averaged spectra ---
        k, E_truth_avg, Ex_truth_avg, Ey_truth_avg = compute_avg_spectrum(q_truth)

        _, E_zero_avg, _, _ = compute_avg_spectrum(zero)

        if q_pred is not None:
            _, E_pred_avg, Ex_pred_avg, Ey_pred_avg = compute_avg_spectrum(q_pred)
        else:
            E_pred_avg = Ex_pred_avg = Ey_pred_avg = None

        # --- compute Rhines wavenumber ---
        u, v = velocity_from_psi(invert_pv_to_psi(q_truth, grid), grid)
        U_rms = np.sqrt(np.mean(u**2 + v**2))
        k_Rhines = np.sqrt(beta / U_rms)

        # --- compute per-frame spectra ---
        def compute_frame_spectra(q):
            try:
                total_frames = []
                x_frames = []
                y_frames = []

                for t in range(q.shape[0]):
                    q_t = _sanitize_numeric_array(q[t])
                    psi_t = invert_pv_to_psi(q_t, grid)
                    u_t, v_t = velocity_from_psi(psi_t, grid)

                    total_frames.append(
                        np.asarray(
                            isotropic_ke_spectrum(u_t, v_t, grid)["E"]
                        ).ravel()
                    )
                    x_frames.append(
                        np.asarray(
                            isotropic_ke_spectrum(u_t, np.zeros_like(v_t), grid)["E"]
                        ).ravel()
                    )
                    y_frames.append(
                        np.asarray(
                            isotropic_ke_spectrum(np.zeros_like(u_t), v_t, grid)["E"]
                        ).ravel()
                    )

                return (
                    np.stack(total_frames),
                    np.stack(x_frames),
                    np.stack(y_frames),
                )

            except Exception:
                return None, None, None

        E_truth_frames, Ex_truth_frames, Ey_truth_frames = compute_frame_spectra(q_truth)

        E_truth_std = E_truth_frames.std(axis=0) if E_truth_frames is not None else None
        Ex_truth_std = Ex_truth_frames.std(axis=0) if Ex_truth_frames is not None else None
        Ey_truth_std = Ey_truth_frames.std(axis=0) if Ey_truth_frames is not None else None

        if q_pred is not None:
            E_pred_frames, Ex_pred_frames, Ey_pred_frames = compute_frame_spectra(q_pred)

            E_pred_std = E_pred_frames.std(axis=0) if E_pred_frames is not None else None
            Ex_pred_std = Ex_pred_frames.std(axis=0) if Ex_pred_frames is not None else None
            Ey_pred_std = Ey_pred_frames.std(axis=0) if Ey_pred_frames is not None else None
        else:
            E_pred_std = Ex_pred_std = Ey_pred_std = None

        # --- plotting ---
        fig, ax = plt.subplots(figsize=(9, 6))

        # Total KE: black
        ax.loglog(
            k[1:], E_truth_avg[1:],
            color="k", linestyle="-",
            label="Truth: $K_x+K_y$"
        )

        if E_pred_avg is not None:
            ax.loglog(
                k[1:], E_pred_avg[1:],
                color="k", linestyle="--",
                label="Prediction: $K_x+K_y$"
            )

        # Individual components
        if self.PLOT_COMPONENTS:
            ax.loglog(
                k[1:], Ex_truth_avg[1:],
                color="red", linestyle="-",
                label="Truth: $K_x$"
            )
            ax.loglog(
                k[1:], Ey_truth_avg[1:],
                color="blue", linestyle="-",
                label="Truth: $K_y$"
            )

            if Ex_pred_avg is not None:
                ax.loglog(
                    k[1:], Ex_pred_avg[1:],
                    color="red", linestyle="--",
                    label="Prediction: $K_x$"
                )
                ax.loglog(
                    k[1:], Ey_pred_avg[1:],
                    color="blue", linestyle="--",
                    label="Prediction: $K_y$"
                )

        # Zero baseline: green
        if E_zero_avg is not None:
            ax.loglog(
                k[1:], E_zero_avg[1:],
                color="green", linestyle="-",
                label="Zero"
            )

        # --- uncertainty bands ---
        try:
            if E_truth_std is not None:
                ax.fill_between(
                    k[1:],
                    (E_truth_avg - E_truth_std)[1:],
                    (E_truth_avg + E_truth_std)[1:],
                    color="k", alpha=0.10
                )

            if E_pred_std is not None and E_pred_avg is not None:
                ax.fill_between(
                    k[1:],
                    (E_pred_avg - E_pred_std)[1:],
                    (E_pred_avg + E_pred_std)[1:],
                    color="k", alpha=0.06
                )

            if self.PLOT_COMPONENTS:
                if Ex_truth_std is not None:
                    ax.fill_between(
                        k[1:],
                        (Ex_truth_avg - Ex_truth_std)[1:],
                        (Ex_truth_avg + Ex_truth_std)[1:],
                        color="red", alpha=0.08
                    )

                if Ey_truth_std is not None:
                    ax.fill_between(
                        k[1:],
                        (Ey_truth_avg - Ey_truth_std)[1:],
                        (Ey_truth_avg + Ey_truth_std)[1:],
                        color="blue", alpha=0.08
                    )

                if Ex_pred_std is not None:
                    ax.fill_between(
                        k[1:],
                        (Ex_pred_avg - Ex_pred_std)[1:],
                        (Ex_pred_avg + Ex_pred_std)[1:],
                        color="red", alpha=0.04
                    )

                if Ey_pred_std is not None:
                    ax.fill_between(
                        k[1:],
                        (Ey_pred_avg - Ey_pred_std)[1:],
                        (Ey_pred_avg + Ey_pred_std)[1:],
                        color="blue", alpha=0.04
                    )

        except Exception:
            pass

        # --- reference wavenumbers ---
        if nz > 1:
            ax.axvline(k_deformation, color="grey", linestyle="--")

        ax.axvline(k_Rhines, color="grey", linestyle="--", label="$k_{Rhines}$")
        ax.axvline(k_min, color="grey", linestyle=":")
        ax.axvline(k_max, color="grey", linestyle=":")
        if nz > 1:
            ax.text(k_deformation, 1e-14, "$k_{deformation}$", rotation=270, color="grey")
            ax.axvline(k_deformation, color="grey", linestyle="--")

        ax.axvline(
            k_damping,
            color="purple",
            linestyle="-.",
            label="Exact-filter damping onset",
        )

        ax.set_xlabel("k")
        ax.set_ylabel("E(k)")
        ax.set_title("Time-averaged KE spectrum")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=9)

        fig.tight_layout()
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)



# ============================================================
# PV Animation
# ============================================================

class VorticityDiagnostic(Diagnostic): # this might need cadence adding to it tbh
    name = "PV"
    output = "gif"

    def run(self, trajs, out_path, cadence):
        truth = _prepare_array(_get_traj_array(trajs, "truth", "q"))
        if truth is None:
            raise KeyError("PV diagnostic requires 'q' or 'truth' in trajectories")
        ml = _prepare_array(_get_traj_array(trajs, "pred", "pred"))

        # Auto-determine number of layers from data shape
        # Expected shape: (nt, nz, ny, nx)
        nt = truth.shape[0]
        nz = truth.shape[1] if truth.ndim >= 2 else 1
        cols = 2 if ml is not None else 1

        fig, axes = plt.subplots(nz, cols, squeeze=False,
                                 figsize=(4 * cols, 3 * nz))

        # fixed color scale (important)
        vmin = np.nanmin(truth)
        vmax = np.nanmax(truth)

        ims = []

        for layer in range(nz):
            for col in range(cols):
                ax = axes[layer][col]

                src = truth if col == 0 else ml

                im = ax.imshow(
                    src[0, layer],
                    origin="lower",
                    cmap="RdBu_r",
                    vmin=vmin,
                    vmax=vmax,
                    animated=True,
                )

                title = "Truth" if col == 0 else "ML"
                if nz > 1:
                    title += f" (layer {layer})"

                ax.set_title(title)
                ims.append((im, src, layer, ax, col))

        def update(frame):
            for im, src, layer, ax, col in ims:
                im.set_data(src[frame, layer])
                title = "Truth" if col == 0 else "ML"
                if nz > 1:
                    title += f" (layer {layer})"
                title += f" - Step {frame}"
                ax.set_title(title)
            return [im for im, _, _, _, _ in ims]

        anim = FuncAnimation(fig, update, frames=nt, interval=200)
        anim.save(out_path, writer=PillowWriter(fps=10))
        plt.close(fig)


class PVSpectrumDiagnostic(Diagnostic):
    name = "pv_spectrum"

    def run(self, trajs, out_path, cadence):

        grid = trajs.get("grid")
        q_truth = _sanitize_numeric_array(trajs.get("truth"))
        q_pred  = _sanitize_numeric_array(trajs.get("pred"))
        q_zero  = _sanitize_numeric_array(trajs.get("zero"))


        def compute_avg_spectrum(q):
            if q is None:
                return None, None

            spec = isotropic_scalar_spectrum(q, grid)

            return (
                np.asarray(spec["k"]).ravel(),
                np.asarray(spec["E"]).ravel(),
            )

        k, E_truth = compute_avg_spectrum(q_truth)
        _, E_zero  = compute_avg_spectrum(q_zero)

        if q_pred is not None:
            _, E_pred = compute_avg_spectrum(q_pred)
        else:
            E_pred = None

        fig, ax = plt.subplots()

        ax.loglog(k[1:], E_truth[1:], "k", label="Truth")

        if E_pred is not None:
            ax.loglog(k[1:], E_pred[1:], color="C1",
                      label="Parameterisation")

        if E_zero is not None:
            ax.loglog(k[1:], E_zero[1:], color="C2",
                      label="Zero")

        ax.set_xlabel("k")
        ax.set_ylabel(r"$Q(k)$")
        ax.set_title("Time-averaged PV spectrum")
        ax.grid(True, which="both")
        ax.legend()

        fig.savefig(out_path,
                    dpi=150,
                    bbox_inches="tight")

        plt.close(fig)


# ============================================================
# Comprehensive SGS Diagnostic Quad GIF
# ============================================================

class QuadGifDiagnostic(Diagnostic):
    name = "quad"
    output = "gif"

    def run(self, trajs, out_path, cadence):
        """
        Comprehensive diagnostic showing:
        - Row 1: PV fields (Truth, ML, Zero, Error)  
        - Row 2: SGS forcing fields (Target, Rollout, Teacher-Forced, Difference)
        - Text annotations with statistics
        """
        # Extract data
        pred = _prepare_array(_get_traj_array(trajs, "pred", "pred"))
        truth = _prepare_array(_get_traj_array(trajs, "truth", "q"))
        zero = _prepare_array(_get_traj_array(trajs, "zero", "zero"))
        grid = trajs.get("grid")
        
        pred_np = np.asarray(pred)
        truth_np = np.asarray(truth)
        zero_np = np.asarray(zero) if zero is not None else None

        # Get SGS data
        sgs_pred = trajs.get("sgs")  # Applied during rollout
        sgs_target = trajs.get("target_sgs")  # Ideal from physics
        sgs_teacher = trajs.get("teacher_forced_sgs")  # Model evaluated at truth states
        
        sgs_pred_np = np.asarray(sgs_pred)
        sgs_target_np = np.asarray(sgs_target)
        sgs_teacher_np = np.asarray(sgs_teacher) if sgs_teacher is not None else None

        nt = pred_np.shape[0]

        # Padding helper
        def pad_to_frames(arr):
            if arr is None:
                return None
            if arr.shape[0] == nt:
                return arr
            if arr.shape[0] == nt - 1:
                pad = np.zeros_like(arr[0:1])
                return np.concatenate([pad, arr], axis=0)
            if arr.shape[0] < nt:
                pad = np.zeros((nt - arr.shape[0],) + arr.shape[1:], dtype=arr.dtype)
                return np.concatenate([pad, arr], axis=0)
            return arr[:nt]

        sgs_pred_np = pad_to_frames(sgs_pred_np)
        sgs_target_np = pad_to_frames(sgs_target_np)
        sgs_teacher_np = pad_to_frames(sgs_teacher_np)
        zero_np = pad_to_frames(zero_np)

        # Frame indices for animation
        indices = np.arange(0, nt, max(1, int(cadence)))
        if indices.size == 0:
            raise ValueError("No frames selected for quad diagnostic (check cadence)")

        def pick(arr, idx):
            """Extract single frame, handling 2D/3D/4D arrays."""
            return _pick_frame(arr, idx)

        # Robust percentiles for color scaling
        def pct(a, q):
            try:
                return np.nanpercentile(a, q)
            except Exception:
                return 0.0

        # Color scales
        vmin_pv = pct(truth_np, 1)
        vmax_pv = pct(truth_np, 99)
        
        # Unified SGS scale
        all_sgs = [sgs_target_np, sgs_pred_np]
        if sgs_teacher_np is not None:
            all_sgs.append(sgs_teacher_np)
        all_sgs_concat = np.concatenate([s for s in all_sgs if s is not None], axis=0)
        vmin_sgs = pct(all_sgs_concat, 1)
        vmax_sgs = pct(all_sgs_concat, 99)

        # Error scale
        pv_error = pred_np - truth_np
        vmax_err = np.percentile(np.abs(pv_error), 99)

        # ==== Layout: 2 rows x 4 columns ====
        fig = plt.figure(figsize=(20, 10))
        gs = fig.add_gridspec(2, 4, hspace=0.35, wspace=0.3)
        
        # Row 1: PV fields
        ax_truth = fig.add_subplot(gs[0, 0])
        ax_ml = fig.add_subplot(gs[0, 1])
        ax_zero = fig.add_subplot(gs[0, 2])
        ax_pv_err = fig.add_subplot(gs[0, 3])
        
        # Row 2: SGS fields
        ax_target_sgs = fig.add_subplot(gs[1, 0])
        ax_pred_sgs = fig.add_subplot(gs[1, 1])
        ax_teacher_sgs = fig.add_subplot(gs[1, 2])
        ax_sgs_analysis = fig.add_subplot(gs[1, 3])

        # ==== initialise PV plots (Row 1) ====
        im_truth = ax_truth.imshow(pick(truth_np, indices[0]), origin="lower", 
                                   cmap="RdBu_r", vmin=vmin_pv, vmax=vmax_pv)
        ax_truth.set_title("Truth PV", fontsize=11, fontweight='bold')
        
        im_ml = ax_ml.imshow(pick(pred_np, indices[0]), origin="lower", 
                            cmap="RdBu_r", vmin=vmin_pv, vmax=vmax_pv)
        ax_ml.set_title("ML Rollout PV", fontsize=11, fontweight='bold')
        
        if zero_np is not None:
            im_zero = ax_zero.imshow(pick(zero_np, indices[0]), origin="lower", 
                                    cmap="RdBu_r", vmin=vmin_pv, vmax=vmax_pv)
            ax_zero.set_title("Zero Model PV", fontsize=11, fontweight='bold')
        else:
            ax_zero.text(0.5, 0.5, 'No Zero Model', ha='center', va='center', 
                        transform=ax_zero.transAxes)
            ax_zero.set_title("Zero Model PV", fontsize=11, fontweight='bold')
            im_zero = None
        
        im_pv_err = ax_pv_err.imshow(pick(pv_error, indices[0]), origin="lower", 
                                     cmap="viridis", vmin=-vmax_err, vmax=vmax_err)
        ax_pv_err.set_title("PV Error\n(ML - Truth)", fontsize=11, fontweight='bold')

        # ==== initialise SGS plots (Row 2) ====
        im_target_sgs = ax_target_sgs.imshow(pick(sgs_target_np, indices[0]), 
                                            origin="lower", cmap="seismic", 
                                            vmin=vmin_sgs, vmax=vmax_sgs)
        ax_target_sgs.set_title("Target SGS\n(Physics @ Truth)", fontsize=11, fontweight='bold')
        
        im_pred_sgs = ax_pred_sgs.imshow(pick(sgs_pred_np, indices[0]), 
                                        origin="lower", cmap="seismic", 
                                        vmin=vmin_sgs, vmax=vmax_sgs)
        ax_pred_sgs.set_title("Rollout SGS\n(Applied in Deployment)", fontsize=11, fontweight='bold')
        
        if sgs_teacher_np is not None:
            im_teacher_sgs = ax_teacher_sgs.imshow(pick(sgs_teacher_np, indices[0]), 
                                                  origin="lower", cmap="seismic", 
                                                  vmin=vmin_sgs, vmax=vmax_sgs)
            ax_teacher_sgs.set_title("Teacher-Forced SGS\n(Model @ Truth)", fontsize=11, fontweight='bold')
        else:
            ax_teacher_sgs.text(0.5, 0.5, 'No Teacher Forcing', ha='center', va='center',
                               transform=ax_teacher_sgs.transAxes)
            ax_teacher_sgs.set_title("Teacher-Forced SGS", fontsize=11, fontweight='bold')
            im_teacher_sgs = None

        # Bottom-right: SGS difference (teacher - rollout) as spatial field
        if sgs_teacher_np is not None:
            sgs_diff = sgs_teacher_np - sgs_pred_np
            vmax_diff = np.percentile(np.abs(sgs_diff), 99)
            im_sgs_diff = ax_sgs_analysis.imshow(pick(sgs_diff, indices[0]), 
                                                origin="lower", cmap="seismic",
                                                vmin=-vmax_diff, vmax=vmax_diff)
            ax_sgs_analysis.set_title("SGS Difference\n(Teacher - Rollout)", fontsize=11, fontweight='bold')
        else:
            sgs_diff = sgs_target_np - sgs_pred_np
            vmax_diff = np.percentile(np.abs(sgs_diff), 99)
            im_sgs_diff = ax_sgs_analysis.imshow(pick(sgs_diff, indices[0]), 
                                                origin="lower", cmap="seismic",
                                                vmin=-vmax_diff, vmax=vmax_diff)
            ax_sgs_analysis.set_title("SGS Error\n(Target - Rollout)", fontsize=11, fontweight='bold')

        # Remove ticks
        for ax in [ax_truth, ax_ml, ax_zero, ax_pv_err, 
                   ax_target_sgs, ax_pred_sgs, ax_teacher_sgs, ax_sgs_analysis]:
            ax.set_xticks([])
            ax.set_yticks([])

        # Colorbars
        fig.colorbar(im_truth, ax=[ax_truth, ax_ml, ax_zero], shrink=0.8, label="PV")
        fig.colorbar(im_pv_err, ax=ax_pv_err, shrink=0.8, label="Error")
        fig.colorbar(im_target_sgs, ax=[ax_target_sgs, ax_pred_sgs, ax_teacher_sgs], 
                    shrink=0.8, label="SGS Forcing")
        fig.colorbar(im_sgs_diff, ax=ax_sgs_analysis, shrink=0.8, label="Δ SGS")

        # ==== Statistics text (will be updated each frame) ====
        stats_text = fig.text(0.5, 0.95, "", ha='center', va='top', fontsize=10,
                             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        def compute_stats(idx):
            """Compute diagnostic statistics for current frame"""
            # PV errors
            pv_rmse = np.sqrt(np.mean((pick(pred_np, idx) - pick(truth_np, idx))**2))
            pv_max_err = np.max(np.abs(pick(pred_np, idx) - pick(truth_np, idx)))
            
            # SGS errors and correlations
            target = pick(sgs_target_np, idx)
            rollout = pick(sgs_pred_np, idx)
            
            sgs_rmse = np.sqrt(np.mean((rollout - target)**2))
            sgs_rms_target = np.sqrt(np.mean(target**2))
            sgs_rms_pred = np.sqrt(np.mean(rollout**2))
            
            # Correlation
            target_flat = target.ravel()
            rollout_flat = rollout.ravel()
            corr = np.corrcoef(target_flat, rollout_flat)[0, 1]
            
            # Magnitude ratio
            mag_ratio = sgs_rms_pred / sgs_rms_target if sgs_rms_target > 0 else 0
            
            stats = (f"Step {idx} | PV RMSE: {pv_rmse:.3e} | PV Max Error: {pv_max_err:.3e} | "
                    f"SGS RMSE: {sgs_rmse:.3e} | SGS Corr: {corr:.3f} | "
                    f"SGS Mag Ratio: {mag_ratio:.3f}")
            
            # Teacher forcing stats if available
            if sgs_teacher_np is not None:
                teacher = pick(sgs_teacher_np, idx)
                teacher_rmse = np.sqrt(np.mean((teacher - target)**2))
                deployment_gap = np.sqrt(np.mean((teacher - rollout)**2))
                stats += f" | Teacher RMSE: {teacher_rmse:.3e} | Deploy Gap: {deployment_gap:.3e}"
            
            return stats

        def update(i):
            """Update animation frame"""
            idx = indices[i]
            
            # Update PV fields
            im_truth.set_data(pick(truth_np, idx))
            im_ml.set_data(pick(pred_np, idx))
            if im_zero is not None:
                im_zero.set_data(pick(zero_np, idx))
            im_pv_err.set_data(pick(pv_error, idx))
            
            # Update SGS fields
            im_target_sgs.set_data(pick(sgs_target_np, idx))
            im_pred_sgs.set_data(pick(sgs_pred_np, idx))
            if im_teacher_sgs is not None:
                im_teacher_sgs.set_data(pick(sgs_teacher_np, idx))
            
            # Update difference field
            if sgs_teacher_np is not None:
                im_sgs_diff.set_data(pick(sgs_diff, idx))
            else:
                im_sgs_diff.set_data(pick(sgs_diff, idx))
            
            # Update statistics
            stats_text.set_text(compute_stats(idx))
            
            return (im_truth, im_ml, im_pv_err, im_target_sgs, im_pred_sgs, 
                   im_sgs_diff, stats_text)

        anim = FuncAnimation(fig, update, frames=len(indices), interval=150, blit=False)

        try:
            writer = PillowWriter(fps=8)
            anim.save(out_path, writer=writer)
            plt.close(fig)
        except Exception as e:
            print(f"Failed to save quad diagnostic: {e}")
            raise


# ============================================================
# Zero Comparison Quad GIF (same as above but with zero model SGS as one of the panels)
# ============================================================

class ZeroComparisonDiagnostic(Diagnostic):
    name = "zero"
    output = "gif"

    def run(self, trajs, out_path, cadence):
        truth = _prepare_array(_get_traj_array(trajs, "truth", "q"))
        zero = _prepare_array(_get_traj_array(trajs, "zero", "zero"))

        truth_np = np.asarray(truth)
        zero_np = np.asarray(zero)
        
        if "pred" in trajs:
            pred = _prepare_array(_get_traj_array(trajs, "pred"))
            pred_np = np.asarray(pred)
        else: 
            pred_np = None

        # Get predicted/applied SGS (if present)
        if "sgs" in trajs:
            sgs_pred = trajs.get("sgs")
            sgs_pred_np = np.asarray(sgs_pred)
        else:
            sgs_pred_np = None

        # Determine number of timesteps from available prediction/truth
        nt = truth_np.shape[0]

        def pad_to_frames(arr):
            if arr is None:
                return None
            if arr.shape[0] == nt:
                return arr
            if arr.shape[0] == nt - 1:
                pad = np.zeros_like(arr[0:1])
                return np.concatenate([pad, arr], axis=0)
            if arr.shape[0] < nt:
                pad = np.zeros((nt - arr.shape[0],) + arr.shape[1:], dtype=arr.dtype)
                return np.concatenate([pad, arr], axis=0)
            return arr[:nt]

        # Only prediction-related arrays may need padding
        sgs_pred_np = pad_to_frames(sgs_pred_np)

        indices = np.arange(0, nt, max(1, int(cadence)))
        if indices.size == 0:
            raise ValueError("No frames selected for diagnostic (check cadence)")

        def pick(arr, idx):
            return _pick_frame(arr, idx)

        # Robust colour limits
        def pct(a, q):
            try:
                return np.nanpercentile(a, q)
            except Exception:
                return 0.0

        vmin_truth = pct(truth_np, 1)
        vmax_truth = pct(truth_np, 99)

        # ------------------------------------------------------------------
        # Build panels dynamically
        # ------------------------------------------------------------------
        panels = [
            ("Truth", truth_np),
            ("Without closure", zero_np),
        ]

        if pred_np is not None:
            panels.insert(1, ("Closure adjusted", pred_np))

        nplots = len(panels)

        fig, axes = plt.subplots(1, nplots, figsize=(4 * nplots, 4))

        # Ensure axes is iterable
        if nplots == 1:
            axes = [axes]
        else:
            axes = np.atleast_1d(axes)

        images = []

        for ax, (title, data) in zip(axes, panels):
            im = ax.imshow(
                pick(data, indices[0]),
                origin="lower",
                cmap="RdBu_r",
                vmin=vmin_truth,
                vmax=vmax_truth,
            )
            ax.set_title(title)
            ax.set_xticks([])
            ax.set_yticks([])
            images.append(im)

        fig.colorbar(images[0], ax=axes, shrink=0.6)

        def update(i):
            idx = indices[i]

            for im, (_, data) in zip(images, panels):
                im.set_data(pick(data, idx))

            fig.suptitle(f"timestep {idx}")
            return images

        anim = FuncAnimation(
            fig,
            update,
            frames=len(indices),
            interval=100,
            blit=False,
        )

        try:
            writer = PillowWriter(fps=10)
            anim.save(out_path, writer=writer)
            plt.close(fig)
        except Exception as e:
            print("Pillow save failed:", e)


# ============================================================
# Energy (timeseries)
# ============================================================

class EnergyDiagnostic(Diagnostic):
    name = "energy"

    def run(self, trajs, out_path):
        q = _prepare_array(_get_traj_array(trajs, "truth", "q"))
        if q is None:
            raise KeyError("KE spectrum diagnostic requires 'q' or 'truth' in trajectories")
        grid = trajs["grid"]

        psi = invert_pv_to_psi(q, grid)
        u, v = velocity_from_psi(psi, grid)

        ke = 0.5 * np.mean(u**2 + v**2, axis=(-2, -1))  # (nt, nz)
        ke = ke.mean(axis=1)

        fig, ax = plt.subplots()
        ax.plot(ke)
        ax.set_title("Kinetic Energy")
        ax.set_xlabel("t")
        ax.set_ylabel("KE")
        ax.grid(True)

        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)


class ZonostrophyDiagnostic(Diagnostic):
    name = "zonostrophy"

    def run(self, trajs, out_path, cadence=10):
        traj_q = _get_traj_array(trajs, "truth", "q")
        if traj_q is None:
            raise KeyError("zonostrophy requires 'truth' or 'q' in trajectories")
        q = np.asarray(traj_q)
        if q.ndim != 4 or q.shape[0] == 0:
            raise ValueError(
                "zonostrophy expects a nonempty (time, layer, y, x) trajectory"
            )
        if not np.all(np.isfinite(q)):
            raise FloatingPointError("zonostrophy trajectory contains non-finite values")

        grid = trajs.get("grid")
        if trajs.get("model") is None and grid is None:
            raise KeyError("zonostrophy requires 'model' or 'grid' in trajectories")
        model = _get_reference_model(trajs, grid)
        if q.shape[1:] != (model.nz, model.ny, model.nx):
            raise ValueError(
                "trajectory shape does not match model "
                f"({model.nz}, {model.ny}, {model.nx})"
            )

        epsilon_nd = float(model.epsilon) / model.nz
        beta = float(model.beta)
        const = float(trajs.get("zonostrophy_const", 1.0))
        burn_in = int(trajs.get("zonostrophy_burn_in", 0))
        if epsilon_nd <= 0 or beta <= 0 or const <= 0:
            raise ValueError("epsilon, beta, and zonostrophy_const must be positive")
        if burn_in < 0 or burn_in >= q.shape[0]:
            raise ValueError("zonostrophy_burn_in must leave at least one frame")

        shape = (model.ny, model.nx)
        rms_speed_batches = []
        batch_size = 64
        for start in range(burn_in, q.shape[0], batch_size):
            q_batch = jnp.asarray(q[start:start + batch_size])
            qh = states._generic_rfftn(q_batch)
            state_batch = jax.vmap(
                lambda qh_frame: states.State(qh=qh_frame, _q_shape=shape)
            )(qh)
            full = jax.vmap(model.get_full_state)(state_batch)
            rms_speed = jnp.sqrt(
                jnp.mean(full.u**2 + full.v**2, axis=(-3, -2, -1))
            )
            rms_speed_batches.append(np.asarray(jax.device_get(rms_speed)))

        U_t = np.concatenate(rms_speed_batches)
        if not np.all(np.isfinite(U_t)) or np.any(U_t <= 0):
            raise FloatingPointError(
                "zonostrophy requires finite, positive RMS speed at every frame"
            )

        U = np.sqrt(np.mean(U_t**2))
        L_Rh = np.sqrt(U / beta)
        L_eps = (epsilon_nd / beta**3) ** 0.2
        R_beta = const * L_Rh / L_eps
        R_beta_t = const * np.sqrt(U_t / beta) / L_eps

        time_steps = np.arange(burn_in, q.shape[0])
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(time_steps, R_beta_t, label=r"$R_\beta(t)$")
        ax.axhline(
            R_beta,
            color="C1",
            linestyle="--",
            label=r"$R_\beta$ from time-RMS speed",
        )
        ax.set_title("Zonostrophy parameter")
        ax.set_xlabel("Time step")
        ax.set_ylabel(r"$R_\beta$")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)


class ZonalDiagnostic(Diagnostic):
    name = "zonal"

    def run(self, trajs, out_path, cadence=10):
        grid = trajs.get("grid")
        if grid is None:
            raise KeyError("zonal requires 'grid' in trajectories")

        def zonal_mean_u(values, key):
            q = _sanitize_numeric_array(values)
            if q is None:
                return None
            q = np.asarray(q)
            if q.ndim == 2:
                q = q[None, None, ...]
            elif q.ndim == 3:
                q = q[:, None, ...]
            if q.ndim != 4:
                raise ValueError(f"{key} must have shape (time, layer, y, x)")
            psi = invert_pv_to_psi(q, grid)
            u, _ = velocity_from_psi(psi, grid)
            return u.mean(axis=-1)

        truth = zonal_mean_u(_get_traj_array(trajs, "truth", "q"), "truth")
        if truth is None:
            raise KeyError("zonal_mean_velocity requires 'truth' or 'q' in trajectories")

        comparisons = [("Truth", truth, "k", "-")]
        for key, label, color, linestyle in (
            ("pred", "Closure adjusted", "C1", "--"),
            ("zero", "Without closure", "C2", ":"),
        ):
            values = zonal_mean_u(trajs.get(key), key)
            if values is not None:
                comparisons.append((label, values, color, linestyle))

        nt, nz, ny = truth.shape
        dt = trajs.get("dt")
        dt = float(dt) if dt is not None else 1.0
        time_edges = np.arange(nt + 1) * dt
        y_edges = np.arange(ny + 1) * grid.dy
        y_centers = (np.arange(ny) + 0.5) * grid.dy

        fig, axes = plt.subplots(
            nz,
            2,
            squeeze=False,
            figsize=(12, 3.5 * nz),
            constrained_layout=True,
        )
        for layer in range(nz):
            ax_hovmoller, ax_profile = axes[layer]
            field = truth[:, layer, :]
            limit = float(np.nanpercentile(np.abs(field), 99))
            if not np.isfinite(limit) or limit == 0:
                limit = 1.0

            image = ax_hovmoller.pcolormesh(
                time_edges,
                y_edges,
                field.T,
                shading="auto",
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit,
            )
            fig.colorbar(image, ax=ax_hovmoller, label="Zonal-mean u")
            ax_hovmoller.set_title(f"Truth, layer {layer}: zonal-mean velocity")
            ax_hovmoller.set_xlabel("Time (model units)" if dt != 1.0 else "Time step")
            ax_hovmoller.set_ylabel("y")
            ax_hovmoller.grid(False)

            for label, values, color, linestyle in comparisons:
                if layer < values.shape[1]:
                    ax_profile.plot(
                        values[:, layer, :].mean(axis=0),
                        y_centers,
                        color=color,
                        linestyle=linestyle,
                        label=label,
                    )
            ax_profile.set_title(f"Time-mean zonal velocity, layer {layer}")
            ax_profile.set_xlabel("Zonal-mean u")
            ax_profile.set_ylabel("y")
            ax_profile.grid(True, alpha=0.3)
            ax_profile.legend()

        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)


class PVStaircaseDiagnostic(Diagnostic):
    name = "pv_staircase"

    def run(self, trajs, out_path, cadence=10):
        grid = trajs.get("grid")
        if grid is None:
            raise KeyError("pv_staircase requires 'grid' in trajectories")

        q = _sanitize_numeric_array(_get_traj_array(trajs, "truth", "q"))
        if q is None:
            raise KeyError("pv_staircase requires 'truth' or 'q' in trajectories")
        q = np.asarray(q)
        if q.ndim == 2:
            q = q[None, None, ...]
        elif q.ndim == 3:
            q = q[:, None, ...]
        if q.ndim != 4:
            raise ValueError("truth must have shape (time, layer, y, x)")
        if q.shape[0] == 0:
            raise ValueError("pv_staircase requires a nonempty trajectory")

        n_steps = 1000 #min(100, q.shape[0])
        pv_profile = q[-n_steps:].mean(axis=(0, 3))
        nz, ny = pv_profile.shape
        y_centers = (np.arange(ny) + 0.5) * grid.dy

        fig, axes = plt.subplots(
            nz,
            1,
            squeeze=False,
            figsize=(6, 3.5 * nz),
            constrained_layout=True,
        )
        for layer, (ax,) in enumerate(axes):
            ax.step(pv_profile[layer], y_centers, where="mid")
            ax.set_title(f"PV staircase, layer {layer} (last {n_steps} steps)")
            ax.set_xlabel("Zonal- and time-mean PV")
            ax.set_ylabel("y")
            ax.grid(True, alpha=0.3)

        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)


# ============================================================
# CFL condition over time
# ============================================================

class CFLDiagnostic(Diagnostic):
    name = "cfl"

    def run(self, trajs, out_path, cadence):
        grid = trajs.get("grid")
        if grid is None:
            raise KeyError("cfl diagnostic requires 'grid' in trajectories")

        q_pred = trajs.get("pred")
        q_pred = np.asarray(q_pred)
        if q_pred.ndim == 3:
            q_pred = q_pred[:, None, ...]

        dt = float(trajs.get("dt", 1.0))
        dx = float(grid.dx)
        dy = float(grid.dy)

        # Subsample with cadence to keep this fast
        nt = q_pred.shape[0]
        frame_indices = list(range(0, nt, max(1, cadence)))

        cfl_vals = []
        for t in frame_indices:
            psi = invert_pv_to_psi(q_pred[t], grid)
            u, v = velocity_from_psi(psi, grid)
            cfl_x = float(np.max(np.abs(u))) * dt / dx
            cfl_y = float(np.max(np.abs(v))) * dt / dy
            cfl_vals.append(max(cfl_x, cfl_y))

        cfl_vals = np.array(cfl_vals)

        fig, ax = plt.subplots()
        ax.plot(frame_indices, cfl_vals, label="CFL (max over domain)")
        ax.axhline(1.0, color='r', linestyle='--', label='CFL = 1 (unstable above)')
        ax.set_title("CFL condition over time")
        ax.set_xlabel("Timestep")
        ax.set_ylabel("CFL number")
        ax.legend()
        ax.grid(True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

# ============================================================
# Domain-averaged Energy and Enstrophy
# ============================================================

class DomainDiagnostic(Diagnostic):
    name = "domain"

    def run(self, trajs, out_path, cadence):
        grid = trajs.get("grid")
        if grid is None:
            raise KeyError("domain diagnostic requires 'grid' in trajectories")

        # Get truth data
        q_truth = _prepare_array(_get_traj_array(trajs, "truth", "q"))
        if q_truth is None:
            raise KeyError("domain diagnostic requires 'q' or 'truth' in trajectories")

        # Get predicted and zero model data if available
        q_pred = _prepare_array(_get_traj_array(trajs, "pred", "pred"))
        q_zero = _prepare_array(_get_traj_array(trajs, "zero", "zero"))

        # Compute energy and enstrophy over time for truth
        def compute_timeseries(q):
            """Compute energy and enstrophy for each timestep."""
            energy = []
            enstrophy = []
            
            for t in range(q.shape[0]):
                # Invert PV to streamfunction
                psi_t = invert_pv_to_psi(q[t], grid)
                u_t, v_t = velocity_from_psi(psi_t, grid)
                
                # Domain-averaged kinetic energy
                ke = 0.5 * np.mean(u_t**2 + v_t**2)
                energy.append(ke)
                
                # Domain-averaged enstrophy (using q as vorticity for QG)
                ens = 0.5 * np.mean(q[t]**2)
                enstrophy.append(ens)
            
            return np.array(energy), np.array(enstrophy)

        energy_truth, enstrophy_truth = compute_timeseries(q_truth)
        
        # Compute for predicted and zero models if available
        energy_pred, enstrophy_pred = None, None
        energy_zero, enstrophy_zero = None, None
        
        if q_pred is not None:
            energy_pred, enstrophy_pred = compute_timeseries(q_pred)
        if q_zero is not None:
            energy_zero, enstrophy_zero = compute_timeseries(q_zero)

        # Create side-by-side plots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        nt = len(energy_truth)
        time = np.arange(nt)

        # Energy plot
        ax1.plot(time, energy_truth, label="Truth", color="k")
        if energy_pred is not None:
            ax1.plot(time, energy_pred, label="ML", linestyle="--", color="C1")
        if energy_zero is not None:
            ax1.plot(time, energy_zero, label="Zero", linestyle="--", color="C2")
        ax1.set_xlabel("Time")
        ax1.set_ylabel("Energy")
        ax1.set_title("Domain-averaged Energy")
        ax1.grid(True)
        ax1.legend()

        # Enstrophy plot
        ax2.plot(time, enstrophy_truth, label="Truth", color="k")
        if enstrophy_pred is not None:
            ax2.plot(time, enstrophy_pred, label="ML", linestyle="--", color="C1")
        if enstrophy_zero is not None:
            ax2.plot(time, enstrophy_zero, label="Zero", linestyle="--", color="C2")
        ax2.set_xlabel("Time")
        ax2.set_ylabel("Enstrophy")
        ax2.set_title("Domain-averaged Enstrophy")
        ax2.grid(True)
        ax2.legend()

        plt.tight_layout()
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)


# ============================================================
# SGS Spectral Analysis
# ============================================================

class SGSSpectralDiagnostic(Diagnostic):
    name = "sgs_spectrum"

    def run(self, trajs, out_path, cadence):
        """
        Analyze spectral properties of SGS forcing to diagnose why KE spectrum fails.
        Shows:
        - Power spectrum of target vs predicted SGS forcing
        - Time-averaged and instantaneous comparisons
        - Identifies scale-dependent errors
        """
        grid = trajs.get("grid")
        if grid is None:
            raise KeyError("sgs_spectrum diagnostic requires 'grid' in trajectories")

        sgs_target = trajs.get("target_sgs")
        sgs_rollout = trajs.get("sgs")
        sgs_teacher = trajs.get("teacher_forced_sgs")
        sgs_pred = sgs_teacher if sgs_teacher is not None else sgs_rollout
        
        if sgs_target is None or sgs_pred is None:
            raise KeyError(
                "sgs_spectrum requires 'target_sgs' and either "
                "'teacher_forced_sgs' or 'sgs' in trajectories"
            )

        sgs_target_np = np.asarray(sgs_target)
        sgs_pred_np = np.asarray(sgs_pred)
        sgs_rollout_np = np.asarray(sgs_rollout) if sgs_rollout is not None else None

        # Ensure same length
        nt = min(sgs_target_np.shape[0], sgs_pred_np.shape[0])
        sgs_target_np = sgs_target_np[:nt]
        sgs_pred_np = sgs_pred_np[:nt]
        if sgs_rollout_np is not None:
            sgs_rollout_np = sgs_rollout_np[:nt]

        def compute_2d_spectrum(field_2d):
            """Compute isotropic power, averaging over all head/layer axes."""
            field_2d = np.asarray(field_2d, dtype=float)
            fft = np.fft.fft2(field_2d, axes=(-2, -1))
            power = np.abs(fft) ** 2
            if power.ndim > 2:
                power = power.mean(axis=tuple(range(power.ndim - 2)))

            ny, nx = field_2d.shape[-2:]
            kx = 2 * np.pi * np.fft.fftfreq(nx, d=grid.dx)
            ky = 2 * np.pi * np.fft.fftfreq(ny, d=grid.dy)
            kx_grid, ky_grid = np.meshgrid(kx, ky)
            k_mag = np.sqrt(kx_grid**2 + ky_grid**2)

            dk = min(2 * np.pi / grid.Lx, 2 * np.pi / grid.Ly)
            k_bins = np.arange(0, k_mag.max() + dk, dk)
            if k_bins.size < 2:
                k_bins = np.array([0.0, dk])
            k_centers = (k_bins[:-1] + k_bins[1:]) / 2
            spectrum = np.zeros(len(k_centers))
            counts = np.zeros(len(k_centers))
            for i in range(len(k_centers)):
                mask = (k_mag >= k_bins[i]) & (k_mag < k_bins[i+1])
                spectrum[i] = np.sum(power[mask])
                counts[i] = np.sum(mask)
            spectrum = np.where(counts > 0, spectrum / counts, 0)
            return k_centers, spectrum

        def compute_time_avg_spectrum(sgs_array):
            """Compute time-averaged spectrum"""
            spectra = []
            for t in range(sgs_array.shape[0]):
                k, spec = compute_2d_spectrum(sgs_array[t])
                spectra.append(spec)
            return k, np.mean(spectra, axis=0), np.std(spectra, axis=0)

        # Compute time-averaged spectra
        k, spec_target_avg, spec_target_std = compute_time_avg_spectrum(sgs_target_np)
        _, spec_pred_avg, spec_pred_std = compute_time_avg_spectrum(sgs_pred_np)
        
        if sgs_rollout_np is not None:
            _, spec_rollout_avg, spec_rollout_std = compute_time_avg_spectrum(sgs_rollout_np)

        # Create comprehensive plot
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)

        # Top row: Spectral comparisons
        ax_spectrum = fig.add_subplot(gs[0, :2])
        ax_ratio = fig.add_subplot(gs[0, 2])
        
        # Bottom row: Error analysis
        ax_error_spec = fig.add_subplot(gs[1, 0])
        ax_correlation = fig.add_subplot(gs[1, 1])
        ax_transfer = fig.add_subplot(gs[1, 2])

        # Main spectrum plot
        ax_spectrum.loglog(k, spec_target_avg, 'k-', linewidth=2, label='Interval SGS target')
        ax_spectrum.fill_between(k,
                                 spec_target_avg - spec_target_std,
                                 spec_target_avg + spec_target_std,
                                 color='k', alpha=0.15)
        
        ax_spectrum.loglog(k, spec_pred_avg, 'C2:', linewidth=2, label='Teacher-forced closure')
        ax_spectrum.fill_between(k,
                                 spec_pred_avg - spec_pred_std,
                                 spec_pred_avg + spec_pred_std,
                                 color='C2', alpha=0.15)
        
        if sgs_rollout_np is not None:
            ax_spectrum.loglog(k, spec_rollout_avg, 'C1--', linewidth=2, label='Rollout SGS')
            ax_spectrum.fill_between(k,
                                     spec_rollout_avg - spec_rollout_std,
                                     spec_rollout_avg + spec_rollout_std,
                                     color='C1', alpha=0.15)
        
        ax_spectrum.set_xlabel('Wavenumber k')
        ax_spectrum.set_ylabel('SGS Forcing Power')
        ax_spectrum.set_title('Time-Averaged SGS Forcing Spectrum', fontsize=12, fontweight='bold')
        ax_spectrum.grid(True, which='both', alpha=0.3)
        ax_spectrum.legend()

        # Spectral ratio (how well does prediction match target at each scale?)
        ratio = np.where(spec_target_avg > 1e-20, spec_pred_avg / spec_target_avg, 1.0)
        ax_ratio.semilogx(k, ratio, 'C2-', linewidth=2)
        ax_ratio.axhline(1.0, color='k', linestyle='--', alpha=0.5, label='Perfect match')
        ax_ratio.fill_between(k[1:], 0.8, 1.2, color='green', alpha=0.1, label='±20%')
        ax_ratio.set_xlabel('Wavenumber k')
        ax_ratio.set_ylabel('Teacher-forced / Target')
        ax_ratio.set_title('Spectral Amplitude Ratio', fontsize=11, fontweight='bold')
        ax_ratio.grid(True, which='both', alpha=0.3)
        ax_ratio.legend()
        ax_ratio.set_ylim([0, 3])

        # Error spectrum
        error_sgs = sgs_pred_np - sgs_target_np
        _, spec_error_avg, spec_error_std = compute_time_avg_spectrum(error_sgs)
        
        ax_error_spec.loglog(k, spec_target_avg, 'k-', linewidth=2, alpha=0.5, label='Target')
        ax_error_spec.loglog(k, spec_error_avg, 'r-', linewidth=2, label='Error')
        ax_error_spec.set_xlabel('Wavenumber k')
        ax_error_spec.set_ylabel('Power')
        ax_error_spec.set_title('Error Spectrum\n(Teacher-forced - Target)', fontsize=11, fontweight='bold')
        ax_error_spec.grid(True, which='both', alpha=0.3)
        ax_error_spec.legend()

        # Scale-dependent correlation
        def compute_scale_correlation(field1, field2, k_bins_edges):
            """Compute correlation at different scales using filtering"""
            correlations = []
            scales = []
            
            for i in range(len(k_bins_edges) - 1):
                k_low, k_high = k_bins_edges[i], k_bins_edges[i+1]
                
                # Simple low-pass approach: skip for now, use full field correlation
                # This is a placeholder - would need proper bandpass filtering
                corr = np.corrcoef(field1.ravel(), field2.ravel())[0, 1]
                correlations.append(corr)
                scales.append((k_low + k_high) / 2)
            
            return scales, correlations

        # Time-averaged spatial correlation
        corr_time = []
        for t in range(nt):
            target_flat = sgs_target_np[t].ravel()
            pred_flat = sgs_pred_np[t].ravel()
            corr_time.append(np.corrcoef(target_flat, pred_flat)[0, 1])
        
        ax_correlation.plot(np.arange(nt), corr_time, 'C1-', linewidth=1.5)
        ax_correlation.axhline(0, color='k', linestyle='--', alpha=0.3)
        ax_correlation.axhline(1, color='k', linestyle='--', alpha=0.3)
        ax_correlation.set_xlabel('Time Step')
        ax_correlation.set_ylabel('Spatial Correlation')
        ax_correlation.set_title('SGS Correlation\n(Target vs Teacher-forced)', fontsize=11, fontweight='bold')
        ax_correlation.grid(True, alpha=0.3)
        ax_correlation.set_ylim([-1, 1])

        # Energy transfer at different scales (simplified metric)
        # RMS by scale as a proxy for energy transfer
        rms_target = np.sqrt(np.mean(sgs_target_np**2, axis=(1, 2, 3)))
        rms_pred = np.sqrt(np.mean(sgs_pred_np**2, axis=(1, 2, 3)))
        rms_error = np.sqrt(np.mean(error_sgs**2, axis=(1, 2, 3)))
        
        ax_transfer.plot(np.arange(nt), rms_target, 'k-', linewidth=2, label='Target RMS')
        ax_transfer.plot(np.arange(nt), rms_pred, 'C2:', linewidth=2, label='Teacher-forced RMS')
        if sgs_rollout_np is not None:
            rms_rollout = np.sqrt(np.mean(sgs_rollout_np**2, axis=(1, 2, 3)))
            ax_transfer.plot(np.arange(nt), rms_rollout, 'C1--', linewidth=2, label='Rollout RMS')
        ax_transfer.plot(np.arange(nt), rms_error, 'r:', linewidth=2, label='Error RMS')
        ax_transfer.set_xlabel('Time Step')
        ax_transfer.set_ylabel('RMS SGS Forcing')
        ax_transfer.set_title('SGS Magnitude Evolution', fontsize=11, fontweight='bold')
        ax_transfer.grid(True, alpha=0.3)
        ax_transfer.legend()

        plt.suptitle('SGS Forcing Spectral Diagnostics', fontsize=14, fontweight='bold')
        fig.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

# ============================================================
# ========= Model Comparison Diagnostics =====================
# ============================================================ 

class MultiModelComparisonDiagnostic(Diagnostic):
    """Compare KE spectra across multiple models."""
    name = "ke_comparison"
    output = "png"

    def run(self, trajs, out_path, cadence):
        grid = trajs.get("grid")
        model_names = trajs.get("model_names", [])
        
        if not model_names:
            print("No models to compare")
            return
        
        q_truth = trajs.get("truth")
        if q_truth is None:
            print("No truth trajectory provided")
            return
        
        q_truth = np.asarray(q_truth)
        
        # Compute truth spectrum
        def compute_avg_spectrum(q):
            psi = invert_pv_to_psi(q, grid)
            u, v = velocity_from_psi(psi, grid)
            spec = isotropic_ke_spectrum(u, v, grid)
            k = np.asarray(spec["k"]).ravel()
            E = np.asarray(spec["E"]).ravel()
            return k, E
        
        k, E_truth_avg = compute_avg_spectrum(q_truth)
        k_damping = 0.65 * np.pi / grid.dx
        
        fig, ax = plt.subplots(figsize=(9, 5))
        results = trajs["model_results"]
        styles = _model_styles(results)
        cutoffs, _, _ = _mae_cutoffs(results)
        # With several validation trajectories, every spectrum is their mean
        members = next(
            (r["rollout_members"] for r in results.values() if r.get("rollout_members")),
            None,
        )
        truth_half = None
        if members is not None:
            E_truth_avg, truth_half = _ensemble_band(members["truth_ke_spectrum"])
        truth_line, = ax.loglog(
            k[1:], E_truth_avg[1:], label="Truth", color="black", linewidth=2, zorder=4
        )
        _shade_band(ax, k[1:], E_truth_avg[1:], None if truth_half is None else truth_half[1:], "black")
        banded = truth_half is not None

        shown = []
        for model_name in model_names:
            model_members = results[model_name].get("rollout_members")
            if model_members is not None:
                E_mean, half = _ensemble_band(model_members["ke_spectrum"])
                if E_mean is not None and np.all(np.isfinite(E_mean)):
                    line = _plot_model_line(ax, k[1:], E_mean[1:], styles[model_name])
                    if styles[model_name].best:
                        _shade_band(ax, k[1:], E_mean[1:], half[1:], line.get_color())
                    shown.append(model_name)
                    continue
            q_pred = trajs.get(f"pred_{model_name}")
            if q_pred is None:
                continue
            # Average diverged rollouts over the steps before they diverged
            q_pred = np.asarray(q_pred)[..., :cutoffs.get(model_name), :, :, :]
            if q_pred.shape[-4] == 0:
                print(f"{model_name}: diverged at the first step, no spectrum to plot")
                continue
            _, E_pred_avg = compute_avg_spectrum(q_pred)
            _plot_model_line(ax, k[1:], E_pred_avg[1:], styles[model_name])
            shown.append(model_name)

        damping_line = ax.axvline(
            k_damping,
            color="0.4",
            linestyle=":",
            label="Exact-filter damping onset",
        )

        ax.set_xlabel("Wavenumber k")
        ax.set_ylabel("E(k)")
        ax.set_title("KE Spectrum Comparison")
        ax.grid(True, which="both", alpha=0.3)
        _save_with_key(
            fig, out_path,
            [truth_line, damping_line, *_model_key(styles, shown)]
            + ([_band_handle()] if banded else []),
        )


class MultiModelLossDiagnostic(Diagnostic):
    """Compare training loss across multiple models."""
    name = "multi_loss"
    output = "png"

    def run(self, trajs, out_path, cadence):
        model_names = trajs.get("model_names", [])
        
        if not model_names:
            print("No models to compare")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        styles = _model_styles(trajs["model_results"])
        shown = []
        for ax, split, title in zip(axes, ("train", "test"), ("Training", "Test")):
            for model_name in model_names:
                losses = trajs.get(f"loss_history_{model_name}") or {}
                values = np.asarray(losses.get(split, []))
                if values.size:
                    _plot_model_line(
                        ax, np.arange(1, values.size + 1), values, styles[model_name]
                    )
                    if model_name not in shown:
                        shown.append(model_name)
            ax.set_xlabel("Epoch")
            ax.set_ylabel(f"{title} Loss")
            ax.set_title(f"{title} Loss Comparison")
            ax.grid(True, alpha=0.3)
            ax.set_yscale('log')

        _save_with_key(fig, out_path, _model_key(styles, shown))


def _check_rollout_curve(values, size, label):
    """Validate a per-step curve, optionally against an expected length."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"{label} has no per-step values")
    if size is not None and values.size != size:
        raise ValueError(f"{label} per-step length does not match")
    return values


def _span_rollout(ax, n_steps):
    """Keep the axis spanning the whole rollout even if curves stop early."""
    if n_steps > 1:
        ax.set_xlim(1, n_steps)


class MultiModelLossRolloutDiagnostic(Diagnostic):
    """Compare per-step validation loss using each model's training objective."""
    name = "loss_rollout"
    output = "png"

    @staticmethod
    def _shade(ax, line, members, key):
        """Shade the 95% interval of `members[key]` around a mean-loss line."""
        steps, mean = line.get_data()
        _, half = _ensemble_band(None if members is None else members[key])
        _shade_band(ax, steps, mean, half, line.get_color(), floor=0.0)
        return half is not None

    def run(self, trajs, out_path, cadence):
        model_names = trajs.get("model_names", [])
        if not model_names and trajs.get("loss_rollout") is None:
            print("No per-step validation loss available")
            return

        fig, ax = plt.subplots(figsize=(9, 5))
        if model_names:
            results = trajs["model_results"]
            styles = _model_styles(results)
            losses = {
                name: _check_rollout_curve(
                    results[name].get("validation_loss_rollout"), None, name
                )
                for name in model_names
            }
            n_steps = max(loss.size for loss in losses.values())
            # Losses are only comparable when they share an objective, so each
            # loss function gets its own cutoff and its own zero-model baseline.
            groups = {}
            for name in model_names:
                loss_name = str(results[name].get("loss_name", "configured loss"))
                groups.setdefault(loss_name, []).append(name)
            zero_lines = []
            banded = False
            for loss_name, names in groups.items():
                curves = [losses[name] for name in names]
                baseline = next(
                    (
                        results[name] for name in names
                        if results[name].get("zero_validation_loss_rollout") is not None
                    ),
                    None,
                )
                if baseline is not None:
                    curves.append(_check_rollout_curve(
                        baseline["zero_validation_loss_rollout"], None, "zero model"
                    ))
                cutoffs, _ = _divergence_cutoffs(curves)
                for name, loss, cutoff in zip(names, curves, cutoffs):
                    line = _plot_model_line(
                        ax, np.arange(1, cutoff + 1), loss[:cutoff], styles[name]
                    )
                    if styles[name].best:
                        banded |= self._shade(
                            ax, line, results[name].get("rollout_members"), "loss"
                        )
                    if cutoff < loss.size:
                        print(f"{name}: loss plotted to step {cutoff} of {loss.size}")
                if baseline is not None:
                    zero_line, = ax.plot(
                        np.arange(1, cutoffs[-1] + 1),
                        curves[-1][:cutoffs[-1]],
                        color="black",
                        linestyle=":",
                        linewidth=1.8,
                        zorder=4,
                        label="zero closure (physics only)",
                    )
                    banded |= self._shade(
                        ax, zero_line, baseline.get("rollout_members"), "zero_loss"
                    )
                    zero_lines.append(zero_line)
            handles = [*_model_key(styles, model_names), *zero_lines[:1]]
            if banded:
                handles.append(_band_handle())
        else:
            loss = _check_rollout_curve(trajs["loss_rollout"], None, "model")
            n_steps = loss.size
            members = trajs.get("rollout_members")
            curves = [(loss, "loss", {"label": "model"})]
            if trajs.get("zero_loss_rollout") is not None:
                curves.append((
                    _check_rollout_curve(trajs["zero_loss_rollout"], n_steps, "zero model"),
                    "zero_loss",
                    {"label": "zero", "linestyle": "--", "color": "C2"},
                ))
            cutoffs, _ = _divergence_cutoffs([values for values, _, _ in curves])
            handles = []
            banded = False
            for (values, key, kwargs), cutoff in zip(curves, cutoffs):
                line, = ax.plot(np.arange(1, cutoff + 1), values[:cutoff], **kwargs)
                banded |= self._shade(ax, line, members, key)
                handles.append(line)
            if banded:
                handles.append(_band_handle())

        _span_rollout(ax, n_steps)
        ax.set_xlabel("Validation rollout step")
        ax.set_ylabel("Configured training loss")
        ax.set_title("Per-step validation rollout loss")
        ax.grid(True, alpha=0.3)
        _save_with_key(fig, out_path, handles)


class MultiModelCorrelationRolloutDiagnostic(Diagnostic):
    """Per-step PV correlation with truth (Ross et al. 2023 correlation scorer).

    Correlation is bounded, so curves stop where the model's error diverges.
    """
    name = "correlation_rollout"
    output = "png"

    def run(self, trajs, out_path, cadence):
        model_names = trajs.get("model_names", [])
        if not model_names and trajs.get("correlation_rollout") is None:
            print("No per-step rollout correlation available")
            return

        fig, ax = plt.subplots(figsize=(9, 5))
        zero_corr = None
        if model_names:
            results = trajs["model_results"]
            styles = _model_styles(results)
            cutoffs, zero_cutoff, _ = _mae_cutoffs(results)
            n_steps = 0
            banded = False
            zero_members = None
            for name in model_names:
                corr = _check_rollout_curve(
                    results[name].get("validation_correlation_rollout"), None, name
                )
                members = results[name].get("rollout_members")
                mean, half = _ensemble_band(None if members is None else members["correlation"])
                if mean is not None:
                    corr = mean  # with several validation trajectories, plot their mean
                n_steps = max(n_steps, corr.size)
                cutoff = cutoffs.get(name, corr.size)
                steps = np.arange(1, cutoff + 1)
                line = _plot_model_line(ax, steps, corr[:cutoff], styles[name])
                if styles[name].best and half is not None:
                    _shade_band(ax, steps, corr, half, line.get_color())
                    banded = True
                if zero_corr is None:
                    zero_corr = results[name].get("zero_validation_correlation_rollout")
                    zero_members = members
            handles = _model_key(styles, model_names)
        else:
            corr = _check_rollout_curve(trajs["correlation_rollout"], None, "model")
            n_steps = corr.size
            cutoff, zero_cutoff = n_steps, None
            errors = [trajs.get(key) for key in ("loss_rollout", "zero_loss_rollout")]
            if all(error is not None for error in errors):
                (cutoff, zero_cutoff), _ = _divergence_cutoffs(errors)
            members = zero_members = trajs.get("rollout_members")
            mean, half = _ensemble_band(None if members is None else members["correlation"])
            if mean is not None:
                corr = mean
            steps = np.arange(1, cutoff + 1)
            handles = ax.plot(steps, corr[:cutoff], label="model")
            _shade_band(ax, steps, corr, half, handles[0].get_color())
            banded = half is not None
            zero_corr = trajs.get("zero_correlation_rollout")
        if zero_corr is not None:
            zero_corr = _check_rollout_curve(zero_corr, None, "zero model")
            mean, half = _ensemble_band(
                None if zero_members is None else zero_members["zero_correlation"]
            )
            if mean is not None:
                zero_corr = mean
            zero_corr = zero_corr[:zero_cutoff]
            steps = np.arange(1, zero_corr.size + 1)
            zero_line, = ax.plot(
                steps, zero_corr,
                color="black", linestyle=":", linewidth=1.8, zorder=4,
                label="zero closure (physics only)",
            )
            _shade_band(ax, steps, zero_corr, half, "black")
            handles.append(zero_line)
        if banded:
            handles.append(_band_handle())
        _span_rollout(ax, n_steps)
        ax.axhline(1.0, color="k", linestyle=":", alpha=0.4)
        ax.set_xlabel("Validation rollout step")
        ax.set_ylabel("PV correlation with truth")
        ax.set_title("Per-step rollout correlation (layer-mean Pearson r)")
        ax.set_ylim(top=1.02)
        ax.grid(True, alpha=0.3)
        _save_with_key(fig, out_path, handles)


class ComplexityDiagnostic(Diagnostic):
    """Rollout PV correlation against the number of trainable parameters."""
    name = "complexity"
    output = "png"

    def run(self, trajs, out_path, cadence):
        results = trajs.get("model_results", {})
        scores, zero_score = _correlation_scores(results)
        # Models without trainable parameters (the zero closure, physics-based
        # closures) can't go on a log axis; the zero closure is the baseline.
        names = [
            name for name, result in results.items()
            if result.get("n_parameters") and np.isfinite(scores[name])
        ]
        if not names:
            print("No models with trainable parameters and a finite correlation")
            return
        params = np.asarray([results[name]["n_parameters"] for name in names], dtype=float)
        correlations = np.asarray([scores[name] for name in names])
        styles = _model_styles(results)

        fig, ax = plt.subplots(figsize=(9, 6))
        _scatter_models(ax, params, correlations, names, styles)
        front = _pareto_front(params, correlations)
        front_line, = ax.plot(
            params[front], correlations[front], "--", linewidth=1.5, color="0.35",
            zorder=2, label="Pareto front",
        )
        handles = [*_model_key(styles, names, scatter=True), front_line]
        if np.isfinite(zero_score):
            handles.append(ax.axhline(
                zero_score, color="black", linestyle=":", label="zero closure (physics only)",
            ))
        ax.set_xscale("log")
        ax.set_xlabel("Trainable parameters")
        ax.set_ylabel("Rollout PV correlation with truth")
        ax.set_title("Model complexity vs correlation")
        ax.grid(True, which="both", alpha=0.3)
        _save_with_key(fig, out_path, handles)


class DataEfficiencyDiagnostic(Diagnostic):
    """Test loss relative to the no-closure model, against training data seen."""
    name = "data_efficiency"
    output = "png"

    def run(self, trajs, out_path, cadence):
        results = trajs.get("model_results", {})
        styles = _model_styles(results)
        fig, ax = plt.subplots(figsize=(9, 5))
        shown = []
        for name, result in results.items():
            history = result.get("loss_history") or {}
            test = np.asarray(history.get("test", []), dtype=float)
            zero = np.asarray(history.get("zero", []), dtype=float)
            samples = np.asarray(history.get("train_samples", []), dtype=float)
            n = min(test.size, zero.size, samples.size)
            if n == 0:
                continue
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = test[:n] / zero[:n]
            _plot_model_line(ax, np.cumsum(samples[:n]), ratio, styles[name])
            shown.append(name)
        if not shown:
            plt.close(fig)
            print("No training histories with data counts available")
            return
        baseline = ax.axhline(
            1.0, color="black", linestyle=":", label="no better than zero closure",
        )
        ax.set_yscale("log")
        ax.set_xlabel("Training snapshots seen (low-res steps, cumulative)")
        ax.set_ylabel("Test loss / zero-closure test loss")
        ax.set_title("Data efficiency")
        ax.grid(True, which="both", alpha=0.3)
        _save_with_key(fig, out_path, [*_model_key(styles, shown), baseline])


class ParetoValidationDiagnostic(Diagnostic):
    name = "pareto_validation"
    output = "png"

    def run(self, trajs, out_path, cadence):

        results = trajs.get("model_results", {})

        if not results:
            print("No model results available")
            return

        fig, ax = plt.subplots(figsize=(8, 6))

        xs = []
        ys = []
        labels = []
        zero_baseline_rollout = None
        training_horizon_steps = None
        _, _, mae_ceiling = _mae_cutoffs(results)

        for model_name, result in results.items():
            model_mae = np.asarray(result.get("validation_mae_rollout"))
            zero_mae_rollout = np.asarray(
                result.get("zero_validation_mae_rollout")
            )
            result_horizon_steps = int(result["training_horizon_steps"])
            if result_horizon_steps <= 0:
                raise ValueError(
                    f"Model {model_name!r} has an invalid training horizon"
                )
            if training_horizon_steps is None:
                training_horizon_steps = result_horizon_steps
            elif result_horizon_steps != training_horizon_steps:
                raise ValueError(
                    "Models must use the same maximum training horizon"
                )
            if model_mae.ndim != 1 or model_mae.size == 0:
                raise ValueError(
                    f"Model {model_name!r} has no per-step validation MAE"
                )
            if zero_mae_rollout.ndim != 1 or zero_mae_rollout.size == 0:
                raise ValueError(
                    f"Model {model_name!r} has no per-step zero-model MAE baseline"
                )
            if zero_mae_rollout.size < training_horizon_steps:
                raise ValueError(
                    f"Model {model_name!r} has only {zero_mae_rollout.size} "
                    "zero-model validation steps; the training horizon is "
                    f"{training_horizon_steps}"
                )

            zero_baseline = float(
                np.max(zero_mae_rollout[:training_horizon_steps])
            )
            if not np.isfinite(zero_baseline):
                raise ValueError(
                    "The zero model is non-finite within the training horizon"
                )
            if zero_baseline_rollout is None:
                zero_baseline_rollout = zero_mae_rollout
            elif (
                zero_mae_rollout.shape != zero_baseline_rollout.shape
                or not np.allclose(
                    zero_mae_rollout, zero_baseline_rollout, equal_nan=True
                )
            ):
                raise ValueError(
                    "Models must use the same zero-model validation baseline"
                )
            failed = ~(model_mae <= zero_baseline)  # NaN counts as failed
            survival_steps = int(
                np.argmax(failed) if failed.any() else model_mae.size
            )
            # Diverged steps score the ceiling, so a model that blows up stays
            # on the plot but is still penalised for every step it lost.
            xs.append(float(np.mean(np.minimum(
                np.where(np.isfinite(model_mae), model_mae, np.inf), mae_ceiling
            ))))
            ys.append(survival_steps)
            labels.append(model_name)

        xs = np.asarray(xs)
        ys = np.asarray(ys)

        styles = _model_styles(results)
        front = _pareto_front(xs, ys)
        _scatter_models(ax, xs, ys, labels, styles)
        front_line, = ax.plot(
            xs[front], ys[front], "--", linewidth=1.5, color="0.35", zorder=2,
            label="Pareto front",
        )

        ax.set_xlabel("Mean Validation MAE")
        ax.set_ylabel("Rollout Survival Time (steps)")
        ax.set_title("Pareto Comparison: Error vs Survival Relative to Zero Model")
        ax.grid(True, which="both", alpha=0.3)
        _save_with_key(
            fig, out_path, [*_model_key(styles, labels, scatter=True), front_line]
        )


class ParetoRolloutAccuracyDiagnostic(Diagnostic):
    """Compare rollout latency against rollout correlation with truth.

    Uses the Ross et al. (2023) correlation scorer; the high-resolution
    reference sits at r = 1 and the zero closure is drawn as a baseline.
    """
    name = "pareto_rollout_accuracy"
    output = "png"

    def run(self, trajs, out_path, cadence):
        results = trajs.get("model_results", {})
        if not results:
            print("No model results available")
            return

        scores, zero_score = _correlation_scores(results)
        points = []
        zero_result = next(
            (
                result
                for result in results.values()
                if result.get("model_type") == "zero"
            ),
            None,
        )
        zero_correlation_reference = float(
            next(iter(results.values()))["zero_validation_correlation"]
        )
        if zero_result is not None and not np.isclose(
            float(zero_result["validation_correlation"]),
            zero_correlation_reference,
            equal_nan=True,
        ):
            # Rounding differences grow over a long chaotic rollout, so only warn
            print("Warning: the explicit zero model differs from the physics-only rollout")
        high_resolution_times = np.asarray(
            [
                result["high_resolution_rollout_seconds"]
                for result in results.values()
            ],
            dtype=float,
        )
        if not np.all(np.isfinite(high_resolution_times)) or np.any(
            high_resolution_times <= 0
        ):
            raise ValueError("Invalid high-resolution rollout timing baseline")
        high_resolution_seconds = float(np.mean(high_resolution_times))
        for model_name, result in results.items():
            rollout_seconds = float(result["rollout_prediction_seconds"])
            zero_correlation = float(result["zero_validation_correlation"])
            if not np.isfinite(rollout_seconds) or rollout_seconds <= 0:
                raise ValueError(
                    f"Model {model_name!r} has an invalid rollout time"
                )
            if not np.isclose(
                zero_correlation, zero_correlation_reference, equal_nan=True
            ):
                raise ValueError(
                    "Models must use the same zero-model correlation baseline"
                )
            points.append((rollout_seconds, scores[model_name], model_name))

        fig, ax = plt.subplots(figsize=(9, 6))
        labels = [name for _, _, name in points]
        # The high-resolution reference goes last, after all the models
        times = np.asarray([seconds for seconds, _, _ in points] + [high_resolution_seconds])
        correlations = np.asarray([corr for _, corr, _ in points] + [1.0])
        styles = _model_styles(results)
        front = _pareto_front(times, correlations)
        _scatter_models(ax, times[:-1], correlations[:-1], labels, styles)
        reference = ax.scatter(
            times[-1:], correlations[-1:], marker="*", s=180, color="black",
            label="High-resolution truth reference", zorder=4,
        )
        front_line, = ax.plot(
            times[front], correlations[front], "--", linewidth=1.5, color="0.35",
            zorder=2, label="Pareto front",
        )
        handles = [*_model_key(styles, labels, scatter=True), front_line, reference]
        if np.isfinite(zero_score):
            handles.append(ax.axhline(
                zero_score,
                color="black",
                linestyle=":",
                label="zero closure (physics only)",
            ))
        ax.set_xscale("log")
        ax.set_xlabel("Rollout time (seconds / trajectory)")
        ax.set_ylabel("Rollout PV correlation with truth")
        ax.set_title("Pareto Comparison: Model Speed vs Correlation")
        ax.grid(True, which="both", alpha=0.3)
        _save_with_key(fig, out_path, handles)


class MultiModelPVRolloutDiagnostic(Diagnostic):
    """Animate truth and all model PV rollouts on synchronized frames."""
    name = "pv_rollout"
    output = "gif"

    def run(self, trajs, out_path, cadence):
        truth = _prepare_array(_sanitize_numeric_array(trajs.get("truth")))
        model_names = trajs.get("model_names", [])
        results = trajs.get("model_results", {})
        styles = _model_styles(results)
        cutoffs, _, _ = _mae_cutoffs(results)
        predictions = {}
        if truth is not None:
            for model_name in model_names:
                prediction = trajs.get(f"pred_{model_name}")
                if prediction is not None:
                    predictions[model_name] = _blank_after_cutoff(
                        np.asarray(prediction), cutoffs.get(model_name)
                    )

        if truth is None or not predictions:
            print("No comparable model PV rollouts available")
            return

        arrays = [truth, *predictions.values()]
        if any(array.ndim != 4 for array in arrays):
            raise ValueError("PV rollouts must have shape (time, layer, y, x)")
        n_steps = min(array.shape[0] for array in arrays)
        n_layers = min(array.shape[1] for array in arrays)
        if n_steps == 0 or n_layers == 0:
            print("No PV rollout frames available")
            return

        truth = truth[:n_steps, :n_layers]
        predictions = {
            name: prediction[:n_steps, :n_layers]
            for name, prediction in predictions.items()
        }
        scale = float(np.nanpercentile(np.abs(truth), 99.5))
        if not np.isfinite(scale) or scale == 0:
            scale = 1.0

        panels = []
        for layer in range(n_layers):
            panels.append((f"Truth, layer {layer}", truth[:, layer]))
            panels.extend(
                (f"{styles[name].architecture}, layer {layer}", prediction[:, layer])
                for name, prediction in predictions.items()
            )

        ncols = min(4, len(panels))
        nrows = int(np.ceil(len(panels) / ncols))
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(4 * ncols, 3.5 * nrows),
            squeeze=False,
            constrained_layout=True,
        )
        axes_flat = axes.flat
        images = []
        used_axes = []
        for ax, (label, trajectory) in zip(axes_flat, panels):
            image = ax.imshow(
                trajectory[0],
                origin="lower",
                cmap=_pv_cmap(),
                vmin=-scale,
                vmax=scale,
                animated=True,
            )
            ax.set_title(label)
            ax.set_xticks([])
            ax.set_yticks([])
            images.append(image)
            used_axes.append(ax)

        for ax in list(axes_flat)[len(panels):]:
            ax.set_visible(False)
        fig.colorbar(images[0], ax=used_axes, shrink=0.8, label="PV")

        frame_indices = np.arange(0, n_steps, max(1, int(cadence)))
        if frame_indices[-1] != n_steps - 1:
            frame_indices = np.append(frame_indices, n_steps - 1)
        title = fig.suptitle("")

        def update(frame_index):
            frame = frame_indices[frame_index]
            for image, (_, trajectory) in zip(images, panels):
                image.set_data(trajectory[frame])
            title.set_text(f"PV rollout comparison, step {frame}")
            return (*images, title)

        animation = FuncAnimation(
            fig,
            update,
            frames=len(frame_indices),
            interval=180,
            blit=False,
        )
        animation.save(out_path, writer=PillowWriter(fps=5))
        plt.close(fig)


class MultiModelPVFinalSnapshotDiagnostic(Diagnostic):
    """Render the final synchronized truth and model PV rollout frames."""
    name = "pv_final_snapshot"
    output = "png"

    def run(self, trajs, out_path, cadence):
        truth = _prepare_array(_sanitize_numeric_array(trajs.get("truth")))
        model_names = trajs.get("model_names", [])
        results = trajs.get("model_results", {})
        styles = _model_styles(results)
        cutoffs, _, _ = _mae_cutoffs(results)
        predictions = {}
        if truth is not None:
            for model_name in model_names:
                prediction = trajs.get(f"pred_{model_name}")
                if prediction is not None:
                    predictions[model_name] = _blank_after_cutoff(
                        np.asarray(prediction), cutoffs.get(model_name)
                    )

        if truth is None or not predictions:
            print("No comparable model PV rollouts available")
            return

        arrays = [truth, *predictions.values()]
        if any(array.ndim != 4 for array in arrays):
            raise ValueError("PV rollouts must have shape (time, layer, y, x)")
        n_steps = min(array.shape[0] for array in arrays)
        n_layers = min(array.shape[1] for array in arrays)
        if n_steps == 0 or n_layers == 0:
            print("No PV rollout frames available")
            return

        final_step = n_steps - 1
        truth = truth[:n_steps, :n_layers]
        predictions = {
            name: prediction[:n_steps, :n_layers]
            for name, prediction in predictions.items()
        }
        scale = float(np.nanpercentile(np.abs(truth), 99.5))
        if not np.isfinite(scale) or scale == 0:
            scale = 1.0

        panels = []
        for layer in range(n_layers):
            panels.append((f"Truth, layer {layer}", truth[final_step, layer]))
            panels.extend(
                (f"{styles[name].architecture}, layer {layer}", prediction[final_step, layer])
                for name, prediction in predictions.items()
            )

        ncols = min(4, len(panels))
        nrows = int(np.ceil(len(panels) / ncols))
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(4 * ncols, 3.5 * nrows),
            squeeze=False,
        )
        axes_flat = axes.flat
        images = []
        used_axes = []
        for ax, (label, snapshot) in zip(axes_flat, panels):
            image = ax.imshow(
                snapshot,
                origin="lower",
                cmap=_pv_cmap(),
                vmin=-scale,
                vmax=scale,
            )
            ax.set_title(label)
            ax.set_xticks([])
            ax.set_yticks([])
            images.append(image)
            used_axes.append(ax)

        for ax in list(axes_flat)[len(panels):]:
            ax.set_visible(False)
        fig.colorbar(images[0], ax=used_axes, shrink=0.8, label="PV")
        fig.suptitle(f"Final PV rollout comparison, step {final_step}")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)


class SGSDiagnostic(Diagnostic):
    """Animate closure-head increments against interval-mean inferred SGS targets."""
    name = "sgs"
    output = "gif"

    def run(self, trajs, out_path, cadence):
        prediction = np.asarray(trajs.get("teacher_forced_sgs"), dtype=float)
        target = np.asarray(trajs.get("target_sgs"), dtype=float)
        rollout = trajs.get("sgs")
        rollout = np.asarray(rollout, dtype=float) if rollout is not None else prediction
        if prediction.shape != target.shape:
            raise ValueError(
                "teacher_forced_sgs and target_sgs must have matching shapes; "
                f"got {prediction.shape} and {target.shape}"
            )
        if rollout.shape != target.shape:
            raise ValueError(
                "sgs and target_sgs must have matching shapes; "
                f"got {rollout.shape} and {target.shape}"
            )
        if prediction.ndim != 4:
            raise ValueError(
                "SGS contributions must have shape (time, heads, y, x); "
                f"got {prediction.shape}"
            )
        if prediction.shape[0] == 0:
            raise ValueError("No SGS contribution frames are available")

        n_heads = prediction.shape[1]
        frame_indices = np.arange(0, prediction.shape[0], max(1, int(cadence)))
        if frame_indices[-1] != prediction.shape[0] - 1:
            frame_indices = np.append(frame_indices, prediction.shape[0] - 1)
        fig, axes = plt.subplots(
            n_heads,
            4,
            figsize=(16, max(4, 3.8 * n_heads)),
            squeeze=False,
        )
        head_statistics = []
        all_fields = np.concatenate((target.ravel(), prediction.ravel(), rollout.ravel()))
        field_scale = max(float(np.nanpercentile(np.abs(all_fields), 99)), 1e-12)
        all_differences = prediction - target
        difference_scale = max(
            float(np.nanpercentile(np.abs(all_differences), 99)), 1e-12
        )
        images = []

        for head in range(n_heads):
            predicted_head = prediction[:, head]
            target_head = target[:, head]
            valid = np.isfinite(predicted_head) & np.isfinite(target_head)
            predicted_values = predicted_head[valid]
            target_values = target_head[valid]
            correlation = (
                float(np.corrcoef(predicted_values, target_values)[0, 1])
                if predicted_values.size > 1
                and np.std(predicted_values) > 0
                and np.std(target_values) > 0
                else float("nan")
            )
            rmse = (
                float(np.sqrt(np.mean((predicted_values - target_values) ** 2)))
                if predicted_values.size
                else float("nan")
            )
            head_statistics.append((predicted_values, target_values, correlation, rmse))

            target_image = axes[head, 0].imshow(
                target[0, head], origin="lower", cmap="RdBu_r",
                vmin=-field_scale, vmax=field_scale,
            )
            axes[head, 0].set_title(f"Head {head}: interval-mean SGS target")
            fig.colorbar(target_image, ax=axes[head, 0], fraction=0.046)
            images.append(target_image)

            prediction_image = axes[head, 1].imshow(
                prediction[0, head], origin="lower", cmap="RdBu_r",
                vmin=-field_scale, vmax=field_scale,
            )
            axes[head, 1].set_title(f"Head {head}: closure head addition")
            fig.colorbar(prediction_image, ax=axes[head, 1], fraction=0.046)
            images.append(prediction_image)

            rollout_image = axes[head, 2].imshow(
                rollout[0, head], origin="lower", cmap="RdBu_r",
                vmin=-field_scale, vmax=field_scale,
            )
            axes[head, 2].set_title(f"Head {head}: rollout-applied addition")
            fig.colorbar(rollout_image, ax=axes[head, 2], fraction=0.046)
            images.append(rollout_image)

            error_image = axes[head, 3].imshow(
                all_differences[0, head], origin="lower", cmap="RdBu_r",
                vmin=-difference_scale, vmax=difference_scale,
            )
            axes[head, 3].set_title(
                f"Head {head}: error (r={correlation:.3f}, RMSE={rmse:.2e})"
            )
            fig.colorbar(error_image, ax=axes[head, 3], fraction=0.046)
            images.append(error_image)

        all_prediction = np.concatenate(
            [item[0] for item in head_statistics if item[0].size]
        ) if any(item[0].size for item in head_statistics) else np.array([])
        all_target = np.concatenate(
            [item[1] for item in head_statistics if item[1].size]
        ) if any(item[1].size for item in head_statistics) else np.array([])
        if all_prediction.size:
            overall_corr = (
                float(np.corrcoef(all_prediction, all_target)[0, 1])
                if all_prediction.size > 1
                and np.std(all_prediction) > 0
                and np.std(all_target) > 0
                else float("nan")
            )
        else:
            overall_corr = float("nan")
        print(f"Teacher-forced SGS correlation across heads: {overall_corr:.6f}")
        for head, (_, _, correlation, rmse) in enumerate(head_statistics):
            print(f"  Head {head}: Pearson r={correlation:.6f}")
            print(f"  Head {head}: RMSE={rmse:.6e}")

        for ax in axes.flat:
            ax.set_xticks([])
            ax.set_yticks([])

        title = fig.suptitle("")

        def update(frame_index):
            frame = frame_indices[frame_index]
            for head in range(n_heads):
                images[head * 4].set_data(target[frame, head])
                images[head * 4 + 1].set_data(prediction[frame, head])
                images[head * 4 + 2].set_data(rollout[frame, head])
                images[head * 4 + 3].set_data(all_differences[frame, head])
            title.set_text(f"Closure SGS additions vs interval target (frame {frame})")
            return (*images, title)

        fig.tight_layout()
        animation = FuncAnimation(
            fig, update, frames=len(frame_indices), interval=180, blit=False
        )
        animation.save(out_path, writer=PillowWriter(fps=5))
        plt.close(fig)

_REGISTRY = {
    "loss": LossDiagnostic,
    "rawloss": RawLossDiagnostic,
    "ke_spectrum": KESpectrumDiagnostic,
    "ke_spectrum_movie": KESpectrumAnimationDiagnostic,
    'vorticity': VorticityDiagnostic,
    'pv_spectrum': PVSpectrumDiagnostic,
    'quad': QuadGifDiagnostic,
    'zero': ZeroComparisonDiagnostic,
    'energy': EnergyDiagnostic,
    'zonostrophy': ZonostrophyDiagnostic,
    'zonal': ZonalDiagnostic,
    'pv_staircase': PVStaircaseDiagnostic,
    'cfl': CFLDiagnostic,
    "domain": DomainDiagnostic,
    "sgs_spectrum": SGSSpectralDiagnostic,
    "sgs": SGSDiagnostic,
    "ke_comparison": MultiModelComparisonDiagnostic,
    "multi_loss": MultiModelLossDiagnostic,
    "loss_rollout": MultiModelLossRolloutDiagnostic,
    "correlation_rollout": MultiModelCorrelationRolloutDiagnostic,
    "pv_rollout": MultiModelPVRolloutDiagnostic,
    "pv_final_snapshot": MultiModelPVFinalSnapshotDiagnostic,
    "pareto_validation": ParetoValidationDiagnostic,
    "complexity": ComplexityDiagnostic,
    "data_efficiency": DataEfficiencyDiagnostic,
    "pareto_rollout_accuracy": ParetoRolloutAccuracyDiagnostic,
}

def build_diagnostic(name: str) -> Diagnostic:
    if name not in _REGISTRY:
        raise ValueError(f"Unknown diagnostic '{name}'")
    return _REGISTRY[name]()