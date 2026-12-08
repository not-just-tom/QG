"""Two-layer quasi-geostrophic model implementation."""

import inspect
import logging
import jax
import jax.numpy as jnp
import importlib
import model.core.kernel 
import model.ML.forced_model
import model.core.scales
importlib.reload(model.core.kernel)
importlib.reload(model.ML.forced_model)
importlib.reload(model.core.scales)
from model.core.kernel import Kernel
import model.core.states as states
import model.utils.pytree as Pytree
from model.core.grid import Grid
from model.core.scales import nondimensionalise

logger = logging.getLogger(__name__)

def grid(nx, ny, Lx, Ly):
    x, y = jnp.meshgrid(
        (jnp.arange(0.5, nx, 1.0) / nx) * Lx,
        (jnp.arange(0.5, ny, 1.0) / ny) * Ly,
    )
    return x, y

@Pytree.register_pytree_class_attrs(
    children=["beta", "Ld", "delta", "U1", "U2", "H1"],
    static_attrs=["params"],
)
class QGM(Kernel):
    """multi-layer quasi-geostrophic model.
    """
    def __init__(self, params):
        params, self.scales = nondimensionalise(params)
        self.params = params
        # Use safe dict lookups so missing keys 
        nx = params.get('nx')
        ny = params.get('ny', nx)
        nz = params.get('nz', 1)
        if nz not in (1, 2):
            raise ValueError("QGM supports only nz=1 or nz=2; multilayer inversion is not implemented")
        drag = params.get('drag')
        kmin = params.get('kmin')
        kmax = params.get('kmax')
        epsilon = params.get('epsilon', 0.0)
        self.seed = seed = params.get('seed', 0)
        self.beta = params.get('beta', 10.0)
        self.Lx = Lx = params.get('Lx', 6.28)
        self.Ly = Ly = params.get('Ly', self.Lx)
        self._Lz = params.get('Lz', 500)
        self.filterfac = params.get('filterfac', 23.6)
        dt = params.get('dt', 1.0)
        self.g = params.get('g', 9.81)
        self.f = params.get('f', None)
        self.Ld = params.get('Ld', 15.0)
        self.delta = delta = params.get('delta', 1.0)
        self.U1 = params.get('U1', 0.0)
        self.U2 = params.get('U2', 0.0)

        super().__init__(
            nx=nx,
            ny=ny,
            nz=nz,
            Lx=Lx,
            Ly=Ly,
            delta=delta,
            drag=drag,
            kmin=kmin,
            kmax=kmax,
            epsilon=epsilon,
            seed=seed,
            dt=dt,
        )

        # Precompute spectral grids and dealias filter to avoid recomputation
        # during tight stepping loops.
        grid = self.get_grid()
        # spectral frequencies (note normalization matches previous properties)
        self._kx = jnp.fft.rfftfreq(self.nx, d=(grid.dx / (2 * jnp.pi)))
        self._ky = jnp.fft.fftfreq(self.ny, d=(grid.dy / (2 * jnp.pi)))
        self._KX, self._KY = jnp.meshgrid(self._kx, self._ky)
        self._Kmag = jnp.sqrt(self._KX ** 2 + self._KY ** 2) # dimensional, remember. all of it is. *dx if u want dimless
        self._K2 = self._Kmag ** 2        
        # I removed an update from the forcing mask here 
        # Precompute two-layer elliptic inversion matrix A such that ph = A qh.
        det = self._K2 * (self._K2 + self.F1 + self.F2)
        det_inv = jnp.where(det != 0, 1.0 / det, 0.0)
        det_inv = det_inv.at[0, 0].set(0.0)
        A = jnp.zeros((2, 2, self.ny, self.nx // 2 + 1), dtype=det_inv.dtype)
        A = A.at[0, 0].set(-(self._K2 + self.F2))
        A = A.at[0, 1].set(-self.F1)
        A = A.at[1, 0].set(-self.F2)
        A = A.at[1, 1].set(-(self._K2 + self.F1))
        self._A = A * det_inv
        # Use the same default dealiasing form as before (alpha=36, p=8)
        self._dealias_mask = jnp.exp(-36 * (self._Kmag / jnp.max(self._Kmag)) ** 8)
        # Exact post-step spectral damping
        cphi = 0.65 * jnp.pi
        wvx = jnp.sqrt((self._KX * grid.dx) ** 2 + (self._KY * grid.dx) ** 2)
        exact_filter = jnp.exp(-self.filterfac * (wvx - cphi) ** 4)
        self._exact_step_filter = jnp.where(wvx <= cphi, 1.0, exact_filter)
        # Hyperviscosity dq/dt = -hv_rate (K/hv_k)^(2n) q, integrated exactly
        # post-step (n = hypervisc_order; n=2 is biharmonic, n=4 is del^8).
        self.hv_order = int(params.get("hypervisc_order", 2))
        self.hv_rate = float(params.get("hv_rate", 0.0)) if self.hv_order > 0 else 0.0
        self.hv_k = float(params.get("hv_k", 1.0))
        self._hv_exponent = self.hv_rate * (self._Kmag / self.hv_k) ** (2 * self.hv_order)

    @property
    def length_scale(self):
        return self.scales.length

    @property
    def velocity_scale(self):
        return self.scales.velocity

    @property
    def time_scale(self):
        return self.scales.time

    def seconds_to_model_time(self, seconds):
        """Convert dimensional seconds to the model's internal time."""
        return seconds / self.time_scale

    def initialise( 
        self,
        key,
        n_jets=None,
        pseudo=False,
        verbose=False,
    ) -> states.State: 
        """This still needs a lot of work - i need an auto replacing dt with the suggested dt from cfl, 
        and probably change to a energy level ? figure whether i should step the model/filter out some noise later
        """
        if pseudo and n_jets is None:
            raise ValueError("n_jets must be specified for pseudo random initialisation.")
        
        base_state = super().initialise(key, n_jets)
        if n_jets is not None:
            full_state = self.get_full_state(base_state)
            velocity_rms = jnp.sqrt(jnp.mean(full_state.u**2 + full_state.v**2))
            base_state = base_state.update(
                qh=base_state.qh / jnp.maximum(velocity_rms, jnp.finfo(velocity_rms.dtype).tiny)
            )
        return base_state
    
    def set_initial(self, qh, _q_shape=None) -> states.State: 
        """Set the initial state from a given spectral PV array `qh`."""
        return states.State(qh=qh, _q_shape=_q_shape)
    
    def get_full_state(self, state: states.State) -> states.FullState:
        return super().get_full_state(state)

    def get_updates(self, state: states.State) -> states.State:
        return super().get_updates(state)

    def get_grid(self) -> Grid:
        """Retrieve the grid for this model."""
        return Grid(
            nz=getattr(self, "nz", 1),
            nx=self.nx,
            ny=self.ny,
            Lx=self.Lx,
            Ly=self.Ly,
        )
    
    def _get_dealias_filter(self, alpha=36, p=8) -> jnp.ndarray:
        """Apply a precomputed dealias mask from the grid if available.
        """
        # fix: fall back to precomputed dealias mask when using default params
        if alpha == 36 and p == 8:
            return self._dealias_mask
        return jnp.exp(-alpha * (self.Kmag / jnp.max(self.Kmag)) ** p)
    
    @property
    def _dealias(self):
        """Dealias filter as a property."""
        return self._get_dealias_filter()

    def apply_drag(self, state: states.State, dt: float) -> states.State:
        """Apply the exact linear bottom-drag update for one model step."""
        if self.nz == 2:
            b = self.drag * self._K2 * self._A[1, 1]
            a = self.drag * self._K2 * self._A[1, 0]
            bdt = b * dt
            exp_bdt = jnp.exp(bdt)
            safe_b = jnp.where(b == 0, 1.0, b)
            phi = jnp.where(b == 0, dt, jnp.expm1(bdt) / safe_b)
            q1, q2 = state.qh[0], state.qh[1]
            qh = jnp.stack([q1, a * phi * q1 + exp_bdt * q2])
        else:
            decay = jnp.where(
                self._K2 == 0,
                1.0,
                jnp.exp(-self.drag * dt),
            )
            qh = state.qh * jnp.expand_dims(decay, 0)
        return state.update(qh=qh)

    def apply_exact_step_filter(
        self, state: states.State, *, dt: float | None = None
    ) -> states.State:
        """Apply exact bottom drag, hyperviscosity and spectral damping after each step."""
        step_dt = self.dt if dt is None else dt
        state = self.apply_drag(state, step_dt)
        damping = self._exact_step_filter
        if self.hv_rate > 0:
            damping = damping * jnp.exp(-self._hv_exponent * step_dt)
        return state.update(qh=state.qh * jnp.expand_dims(damping, 0))

    def do_stochastic_forcing(
        self,
        state: states.State,
        forcing_key: jax.Array | None = None,
        *,
        dt: float | None = None,
    ) -> states.State:
        """Apply stochastic forcing.
        
        Provides the qh increment to the state due to stochastic forcing, avoiding stepping states. 
        """

        if self.epsilon == 0.0:
            return states.State(
                qh=jnp.zeros_like(state.qh),
                _q_shape=state._q_shape,
            )

        forcing = super().do_stochastic_forcing(forcing_key, dt=dt)

        return states.State(
            qh=forcing,
            _q_shape=state._q_shape,
        )

    def _forcing_energy_response(self):
        if self.nz != 2:
            return super()._forcing_energy_response()
        A = self._A                                   # (i, j, nl, nk): ph_i = A_ij qh_j
        return self._K2[None] * jnp.sum(jnp.abs(A) ** 2, axis=0)   # (j, nl, nk)
    
    @property
    def x(self):
        return grid(
            nx=self.nx,
            ny=self.ny,
            Lx=self.Lx,
            Ly=self.Ly,
        )[0]

    @property
    def y(self):
        return grid(
            nx=self.nx,
            ny=self.ny,
            Lx=self.Lx,
            Ly=self.Ly,
        )[1]
    
    @property
    def dx(self):
        return self.get_grid().dx

    @property
    def dy(self):
        return self.get_grid().dy
    
    @property
    def ky(self):
        return self._ky

    @property
    def kx(self):
        return self._kx

    @property
    def KX(self):
        return self._KX

    @property
    def KY(self):
        return self._KY

    @property
    def ik(self):
        return 1j * self.KX

    @property
    def il(self):
        return 1j * self.KY

    @property
    def Kmag(self):
        """Total wavenumber magnitude."""
        return self._Kmag

    @property
    def K2(self):
        return self._K2
    
    @property
    def U(self):
        return self.U1 - self.U2

    @property
    def Lz(self):
        """Layer thicknesses: [H1, H2]"""
        return jnp.array(
            [self._Lz, self._Lz / self.delta]
        )

    @property
    def Ubg(self):
        return jnp.array([self.U1, self.U2])

    @property
    def F1(self):
        return self.Ld**-2 / (1 + self.delta)

    @property
    def F2(self):
        return self.delta * self.F1

    @property
    def Qy1(self):
        if self.nz == 1:
            return self.beta
        return self.beta + self.F1 * (self.U1 - self.U2)

    @property
    def Qy2(self):
        return self.beta - self.F2 * (self.U1 - self.U2)

    @property
    def Qy(self):
        return jnp.array([self.Qy1, self.Qy2])

    @property
    def ikQy1(self):
        return self.Qy1 * 1j * self.k

    @property
    def ikQy2(self):
        return self.Qy2 * 1j * self.k

    @property
    def ikQy(self):
        return jnp.stack([self.ikQy1, self.ikQy2], axis=-3)

    @property
    def ilQx(self):
        return 0

    @property
    def del1(self):
        return self.delta / (self.delta + 1)

    @property
    def del2(self):
        return (self.delta + 1) ** -1

    def _apply_a_ph(self, state: states.State) -> jnp.ndarray:
        qh = state.qh

        # find layer axis (size == self.nz)
        try:
            layer_axis = next(i for i, s in enumerate(qh.shape) if s == self.nz)
        except StopIteration:
            raise ValueError("Could not find layer axis in state.qh")

        # move layer axis to the last position: (..., nl, nk, nz)
        qh_last = jnp.moveaxis(qh, layer_axis, -1)

        # qg_closure-style stable inversion: ph = A qh with A[...,0,0] mode zeroed.
        A = self._A.astype(qh.dtype)
        ph_last = jnp.einsum("ijlk,...lkj->...lki", A, qh_last)
        ph = jnp.moveaxis(ph_last, -1, layer_axis)
        return ph

    def rhines_length(self, state: states.State):
        """Estimate Rhines length from a `State` by computing U_rms and Lr = sqrt(U/beta).

        Returns (Lr, U_rms) as JAX scalars (trace-safe under jit/vmap).
        """
        full = self.get_full_state(state)
        u = full.u
        v = full.v
        U_rms = jnp.sqrt(jnp.mean(u ** 2 + v ** 2))
        beta = jnp.asarray(self.beta, dtype=U_rms.dtype)
        safe_beta = jnp.where(beta == 0, jnp.inf, beta)
        Lr = jnp.sqrt(U_rms / safe_beta)
        return Lr, U_rms

    def estimate_cfl_dt(self, state: states.State, cfl=0.1):
        """Estimate a stable `dt` based on CFL: dt = courant_no. * x_lengthscale/abs(U)
        """
        full = self.get_full_state(state)
        U_rms = jnp.sqrt(jnp.mean(full.u ** 2 + full.v ** 2))
        # Return a JAX scalar so this function remains safe under jit/vmap.
        dt = jnp.asarray(cfl, dtype=U_rms.dtype) * jnp.asarray(self.dx, dtype=U_rms.dtype) / (jnp.abs(U_rms) + 1e-12)
        return dt

    @classmethod
    def from_params(cls, params):
        """Factory method to create `QGM` from a params dict.
        """
        # Filter params to only include those accepted by __init__
        sig = inspect.signature(cls.__init__)
        valid_params = {k: v for k, v in params.items() if k in sig.parameters}
        return cls(**valid_params)



