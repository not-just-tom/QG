"""Reference-scale conversions for the quasi-geostrophic model."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class RhinesScales:
    """Dimensional reference scales selected by the target jet count."""

    length: float
    velocity: float
    time: float


def _wavenumber(modes: float, length: float) -> float:
    return 2.0 * math.pi * modes / length


def _modes(wavenumber: float, length: float) -> float:
    return wavenumber * length / (2.0 * math.pi)


def zonostrophy_preset(
    R_beta: float,
    U: float,
    Lx: float,
    nz: int = 1,
    *,
    beta: float | None = None,
    friction_modes: float | None = None,
) -> dict:
    """Dimensional (beta, epsilon, drag) giving a target zonostrophy index.

    Uses the same conventions as the zonostrophy diagnostic:
        U     = sqrt(epsilon / drag)              (energy balance)
        k_Rh  = sqrt(beta / U)
        k_beta = (beta**3 / (epsilon / nz))**(1/5)
        R_beta = k_beta / k_Rh
        k_fr  = drag / U                          (friction-arrest scale)
    These imply k_fr = nz * k_Rh * R_beta**-5, so for fixed k_Rh, lowering
    R_beta by 4 pushes k_fr up by 1024. Pass ``beta`` to fix the Rhines scale
    (good for R_beta > 1), or ``friction_modes`` to fix k_fr in domain modes
    (needed for R_beta < 1, where k_fr must sit below the forcing scale).
    """
    if (beta is None) == (friction_modes is None):
        raise ValueError("Give exactly one of beta or friction_modes")
    if friction_modes is not None:
        k_fr = _wavenumber(friction_modes, Lx)
        k_Rh = k_fr * R_beta**5 / nz
        beta = U * k_Rh**2
    else:
        k_Rh = math.sqrt(beta / U)
    k_beta = R_beta * k_Rh
    epsilon = nz * beta**3 / k_beta**5
    drag = epsilon / U**2
    return {"beta": beta, "epsilon": epsilon, "drag": drag}


def zonostrophy_diagnostics(params: dict) -> dict:
    """Expected regime scales (in domain Fourier modes) from dimensional params."""
    lx = float(params["Lx"])
    beta = float(params["beta"])
    eps = float(params.get("epsilon", 0.0))
    drag = float(params.get("drag", 0.0))
    nz = int(params.get("nz", 1))
    if eps <= 0 or drag <= 0 or beta <= 0:
        return {}
    U = math.sqrt(eps / drag)
    k_Rh = math.sqrt(beta / U)
    k_beta = (beta**3 * nz / eps) ** 0.2
    k_fr = drag / U
    k_f = _wavenumber(0.5 * (float(params["kmin"]) + float(params["kmax"])), lx)
    return {
        "U": U,
        "R_beta": k_beta / k_Rh,
        "k_Rh_modes": _modes(k_Rh, lx),
        "k_beta_modes": _modes(k_beta, lx),
        "k_fr_modes": _modes(k_fr, lx),
        "k_forcing_modes": _modes(k_f, lx),
        # drag rate relative to the eddy rate at the forcing scale; >~1 means
        # forcing-scale eddies are damped before they turn over (no cascade).
        "drag_over_forcing_eddy_rate": drag / (U * k_f),
    }


def nondimensionalise(params: dict) -> tuple[dict, RhinesScales]:
    """Convert dimensional QG parameters to Rhines-scaled parameters."""
    nondim = params.get("nondimensional", True) # there isn't a nondim in default.yaml, so true unless explicitly set in coarsen.
    if not nondim:
        return dict(params), RhinesScales(1.0, 1.0, 1.0)

    n_jets = params.get("n_jets")
    if n_jets is None or n_jets <= 0:
        raise ValueError("n_jets must be positive when nondimensional=True")

    lx = float(params.get("Lx", 0))
    ly = float(params.get("Ly", lx))
    beta = float(params.get("beta"))
    if lx <= 0 or ly <= 0:
        raise ValueError("Lx and Ly must be positive for Rhines scaling")

    # n_jets is a meridional Fourier-mode count: k_R = 2*pi*n_jets/Ly.
    length = ly
    epsilon = float(params.get("epsilon", 0.0))
    drag = float(params.get("drag", 0.0))
    if epsilon > 0 and drag > 0:
        # Energy-balance velocity U = sqrt(epsilon/drag), so U ~ 1 in model
        # units in every regime. This equals beta/k_R^2 when the Rhines scale
        # sits at n_jets (zonostrophic presets), but stays O(1) when beta is
        # weak and friction sets the eddy scale (R_beta < 1).
        velocity = math.sqrt(epsilon / drag)
    elif beta > 0:
        # Classic Rhines scaling: U = beta / k_R^2
        k_R = (2.0 * math.pi * float(n_jets)) / ly
        velocity = beta / k_R**2
    else:
        # really should have a reference velocity scale rather than pinning to 0.03
        velocity = 0.03
    time = length / velocity

    scaled = dict(params)
    scaled["Lx"] = lx / length
    scaled["Ly"] = ly / length
    scaled["beta"] = beta * length * time
    scaled["Ld"] = float(params["Ld"]) / length
    scaled["U1"] = float(params.get("U1", 0.0)) / velocity
    scaled["U2"] = float(params.get("U2", 0.0)) / velocity
    scaled["drag"] = float(params.get("drag", 0.0)) * time
    scaled["epsilon"] = float(params.get("epsilon", 0.0)) * length / velocity**3
    mode_min = float(params.get("kmin", 0.0))
    mode_max = float(params.get("kmax", 0.0))
    scaled["kmin"] = 2.0 * math.pi * mode_min / scaled["Lx"]
    scaled["kmax"] = 2.0 * math.pi * mode_max / scaled["Lx"]
    if "dt" in params:
        scaled["dt"] = float(params["dt"]) / time
    # Hyperviscosity: e-folding time `hypervisc_tau` (s) at the high-res Nyquist
    # wavenumber. Stored as a rate and reference wavenumber so the coarse model
    # (built from these already-scaled values) gets the same physical operator.
    # Disabled when tau <= 0 or order <= 0 (order 0 would otherwise be a
    # uniform linear damping of every mode, not a hyperviscosity).
    hv_tau = float(params.get("hypervisc_tau", 0.0) or 0.0)
    hv_order = int(params.get("hypervisc_order", 2) or 0)
    scaled.pop("hv_rate", None)
    if hv_tau > 0 and hv_order > 0:
        n_grid = float(params.get("hr_nx", params["nx"]))
        scaled["hv_rate"] = time / hv_tau
        scaled["hv_k"] = math.pi * n_grid / scaled["Lx"]
    return scaled, RhinesScales(length, velocity, time)