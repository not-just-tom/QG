import jax.numpy as jnp
import jax
import functools
import equinox as eqx
import importlib
import time
import model.ML.architectures.build_model
import model.ML.utils.dataloading
importlib.reload(model.ML.architectures.build_model)
importlib.reload(model.ML.utils.dataloading)
from model.ML.utils.dataloading import load_forced_model


def benchmark_jax_call(call, *args):
    """Time one run of a JAX workload, compiling it beforehand so that
    compilation is not counted.

    Returns ``(seconds, result, samples)``.
    """
    compiled = jax.jit(call).lower(*args).compile()
    start = time.perf_counter()
    result = jax.block_until_ready(compiled(*args))
    elapsed = time.perf_counter() - start
    return elapsed, result, (elapsed,)


def rollout_traj_errors(
    target_traj,
    forced_model,
    template_state,
    closure_params,
    lr_model,
    dt,
    forcing_key=None,
):
    # nsteps is number of intervals
    nsteps = target_traj.shape[0] - 1

    init_qh = jnp.fft.rfftn(target_traj[0], axes=(-2, -1), norm='ortho').astype(template_state.qh.dtype)
    base_state = template_state.update(qh=init_qh)
    init_state = forced_model.initialise_stepper_state(
        forced_model.model.initialise_param_state(base_state, closure_params),
        forcing_key=forcing_key,
    )

    grid = lr_model.get_grid()
    dx = jnp.asarray(grid.dx, dtype=target_traj.dtype)
    dy = jnp.asarray(grid.dy, dtype=target_traj.dtype)
    dt_arr = jnp.asarray(dt, dtype=target_traj.dtype)

    def step(carry, _x):
        next_state = forced_model.step_model(carry, closure_params)
        dqh_total = next_state.state.model_state.qh - carry.state.model_state.qh
        full = lr_model.get_full_state(next_state.state.model_state)
        cfl_val = (jnp.max(jnp.abs(full.u)) * dt_arr) / dx + (jnp.max(jnp.abs(full.v)) * dt_arr) / dy
        return next_state, (dqh_total, cfl_val)

    _, (traj_dqh, cfl_vals) = jax.lax.scan(step, init_state, None, length=nsteps)
    max_cfl = jnp.max(cfl_vals)

    target_qh = jax.vmap(lambda x: jnp.fft.rfftn(x, axes=(-2, -1), norm='ortho'))(target_traj)

    # pred_qh[t] = q(t0) + sum_{s=0}^{t} dqh[s]  (shape: nsteps, nz, ny, nx//2+1)
    pred_qh = init_qh[None] + jnp.cumsum(traj_dqh, axis=0)

    # State-level residual: truth trajectory vs predicted trajectory
    residual_qh = target_qh[1:] - pred_qh

    # Map back to physical space only at the very end for the loss
    # (nsteps, nz, ny, nx)
    residual_q = jax.vmap(lambda x: jnp.fft.irfftn(x, axes=(-2, -1), norm='ortho', s=target_traj.shape[-2:]))(residual_qh)

    return residual_q, max_cfl, target_qh[1:], pred_qh


def time_model_rollout(stepped_model, key, n_steps, **init_kwargs):
    """Measure synchronized model-stepping time for a fixed number of steps."""
    if n_steps <= 0:
        raise ValueError("n_steps must be positive")

    initial_state = stepped_model.initialise(key, **init_kwargs)

    def step(state, _):
        next_state = stepped_model.step_model(state)
        return next_state, None

    def run_rollout(initial_state):
        final_state, _ = jax.lax.scan(step, initial_state, None, length=n_steps)
        return final_state.state.qh

    elapsed, _, _ = benchmark_jax_call(run_rollout, initial_state)
    return elapsed


def make_train_epoch(
    lr_model,
    dt,
    optim,
    loss_fn,
    cfl_limit=1.0,
    closure_scale=0.1,
    lr_schedule=None,
):
    """Factory that returns a JIT-compiled `train_epoch` function bound to
    the provided low-resolution physics model `lr_model`, a step `dt` (low_res?), and optimizer.
    
    loss_fn should take (errors, lr_model) and return scalar loss.
    """
    # Prepare any template state that is static and can be captured
    template_state = lr_model.initialise(jax.random.PRNGKey(0))

    def _train_epoch(train_trajs, closure, optim_state, rng=None, schedule_step=0):
        # Use the low-resolution physics model for training 
        forced_model, closure_params, static_closure_obj, _ = load_forced_model(
            lr_model,
            closure,
            dt,
            trajs=train_trajs,
            closure_scale=closure_scale,
        )
        from model.ML.architectures.zero import ZeroModel

        zero_closure = ZeroModel()
        zero_forced_model, zero_closure_params, _, _ = load_forced_model(
            lr_model,
            zero_closure,
            dt,
            trajs=train_trajs,
            closure_scale=closure_scale,
        )

        def loss_rollout(params, batch):
            """Compute loss and CFL from rollout in one pass.
            Returns mean loss over batch and max CFL.
            """
            forcing_key = jax.random.PRNGKey(0) # fix: check this is ok
            errs, max_cfl, target_qh, pred_qh = jax.vmap(
                functools.partial(
                    rollout_traj_errors,
                    forced_model=forced_model,
                    template_state=template_state,
                    closure_params=params,
                    lr_model=lr_model,
                    dt=dt,
                    forcing_key=forcing_key,
                )
            )(batch)
            # loss_fn now returns per-sample losses (shape: batch_size)
            per_sample_losses = loss_fn(errs, lr_model)
            # Average over batch for gradient computation
            loss = jnp.mean(per_sample_losses)
            return loss, max_cfl

        def step_fn(carry, batch):
            closure_params, optim_state, schedule_step = carry
            
            # Compute loss and CFL in one rollout with gradients
            (loss, max_cfl), grads = eqx.filter_value_and_grad(
                loss_rollout, has_aux=True
            )(closure_params, batch)

            # This adds a second, non-gradient rollout over each training batch.
            forcing_key = jax.random.PRNGKey(0)
            zero_errs, _, _, _ = jax.vmap(
                functools.partial(
                    rollout_traj_errors,
                    forced_model=zero_forced_model,
                    template_state=template_state,
                    closure_params=zero_closure_params,
                    lr_model=lr_model,
                    dt=dt,
                    forcing_key=forcing_key,
                )
            )(batch)
            zero_loss = jnp.mean(loss_fn(zero_errs, lr_model))
            
            discard = jnp.any(max_cfl > cfl_limit)

            def do_update(args):
                params, state, grads, loss, max_cfl, schedule_step = args
                updates, new_optim_state = optim.update(grads, state, params)
                if lr_schedule is not None:
                    learning_rate_scale = lr_schedule(schedule_step)
                    updates = jax.tree_util.tree_map(
                        lambda update: update * learning_rate_scale,
                        updates,
                    )
                new_closure_params = eqx.apply_updates(params, updates)
                return (
                    new_closure_params,
                    new_optim_state,
                    schedule_step + 1,
                ), (loss, jnp.bool_(False), jnp.max(max_cfl), zero_loss)

            def skip_update(args):
                params, state, grads, loss, max_cfl, schedule_step = args
                return (
                    params,
                    state,
                    schedule_step,
                ), (
                    jnp.asarray(jnp.nan, dtype=batch.dtype),
                    jnp.bool_(True),
                    jnp.max(max_cfl),
                    jnp.asarray(jnp.nan, dtype=batch.dtype),
                )

            return jax.lax.cond(
                discard,
                skip_update,
                do_update,
                (closure_params, optim_state, grads, loss, max_cfl, schedule_step),
            )

        (
            final_closure_params,
            final_optim_state,
            final_schedule_step,
        ), (losses, discard_flags, max_cfls, zero_losses) = jax.lax.scan(
            step_fn,
            (closure_params, optim_state, schedule_step),
            train_trajs,
        )
        return (
            eqx.combine(final_closure_params, static_closure_obj),
            final_optim_state,
            losses,
            discard_flags,
            max_cfls,
            final_schedule_step,
            zero_losses,
        )

    return eqx.filter_jit(_train_epoch)

def make_test_epoch(lr_model, dt, loss_fn, cfl_limit=1.0, closure_scale=0.1):
    """basically the same minus the optim update. I've moved the zero loss output on the same trajs to here 
    rather than having a split function and dealing with the random_keys matching up.
    """
    # Prepare any template state that is static and can be captured
    template_state = lr_model.initialise(jax.random.PRNGKey(0))

    def _test_epoch(test_trajs, closure, optim_state):
        # Use the low-resolution physics model for testing 
        forced_model, closure_params, static_closure_obj, _ = load_forced_model(
            lr_model,
            closure,
            dt,
            trajs=test_trajs,
            closure_scale=closure_scale,
        )
        from model.ML.architectures.zero import ZeroModel
        zero_closure_obj = ZeroModel()
        zero_forced_model, zero_closure_params, zero_static_closure_obj, _ = load_forced_model(
            lr_model,
            zero_closure_obj,
            dt,
            trajs=test_trajs,
            closure_scale=closure_scale,
        )

        def step_fn(carry, batch):
            # carry is (closure_params, optim_state) but test epoch does not update
            closure_params, optim_state = carry

            # Single rollout to get errors and CFL
            forcing_key = jax.random.PRNGKey(0)
            errs, max_cfl, _, _ = jax.vmap(
                functools.partial(
                    rollout_traj_errors,
                    forced_model=forced_model,
                    template_state=template_state,
                    closure_params=closure_params,
                    lr_model=lr_model,
                    dt=dt,
                    forcing_key=forcing_key,
                )
            )(batch)
            
            discard = jnp.any(max_cfl > cfl_limit)
            # loss_fn now returns per-sample losses; take mean for logging
            computed_loss = jax.lax.cond(
                discard,
                lambda _: jnp.asarray(jnp.nan, dtype=batch.dtype),
                lambda _: jnp.mean(loss_fn(errs, lr_model)),
                operand=None,
            )
            # Return unchanged carry and the computed loss
            return (closure_params, optim_state), (computed_loss, discard, jnp.max(max_cfl))

        def step_zero(carry, batch):
            # carry is (closure_params, optim_state) but test epoch does not update
            closure_params, optim_state = carry

            # Single rollout to get errors and CFL
            forcing_key = jax.random.PRNGKey(0)
            errs, max_cfl, _, _ = jax.vmap(
                functools.partial(
                    rollout_traj_errors,
                    forced_model=zero_forced_model,
                    template_state=template_state,
                    closure_params=closure_params,
                    lr_model=lr_model,
                    dt=dt,
                    forcing_key=forcing_key,
                )
            )(batch)
            
            discard = jnp.any(max_cfl > cfl_limit)
            # loss_fn now returns per-sample losses; take mean for logging
            computed_loss = jax.lax.cond(
                discard,
                lambda _: jnp.asarray(jnp.nan, dtype=batch.dtype),
                lambda _: jnp.mean(loss_fn(errs, lr_model)),
                operand=None,
            )
            # Return unchanged carry and the computed loss
            return (closure_params, optim_state), (computed_loss, discard, jnp.max(max_cfl))
        # test trajs with closure
        (final_closure_params, final_optim_state), (losses, discard_flags, max_cfls) = jax.lax.scan(
            step_fn, (closure_params, optim_state), test_trajs
        )

        # test traj with zero closure
        (final_zero_closure_params, final_zero_optim_state), (zero_losses, zero_discard_flags, zero_max_cfls) = jax.lax.scan(
            step_zero, (zero_closure_params, optim_state), test_trajs
        )
        return eqx.combine(final_closure_params, static_closure_obj), final_optim_state, losses, discard_flags, max_cfls, zero_losses

    return eqx.filter_jit(_test_epoch)


def make_validation_epoch(lr_model, dt, init_key, closure_scale=0.1):
    """Factory that returns a validation_epoch function with
    SGS diagnostics and target SGS computation.
    """

    def _validation_epoch(truth_traj, cfg, closure, extra_members=()):
        """Validate on `truth_traj`. `extra_members` holds further
        (trajectory, init_key) pairs that are only rolled out, for ensemble
        statistics; they use the same normalisation as `truth_traj`.
        """

        truth_traj = jnp.asarray(truth_traj)
        nsteps_cfg = int(
            getattr(cfg.plotting, "validation_rollout", truth_traj.shape[0]-1)
        )
        n_intervals = min(nsteps_cfg, int(truth_traj.shape[0]) - 1)

        forced_model, closure_params, closure_static, closure_adapter = load_forced_model(
            lr_model,
            closure,
            dt,
            trajs=truth_traj,
            closure_scale=closure_scale,
        )

        template_state = lr_model.initialise(init_key)

        def _initial_stepper_state(stepped_model, params, q0, forcing_key):
            qh = jnp.fft.rfftn(
                q0,
                axes=(-2, -1),
                norm='ortho'
            ).astype(template_state.qh.dtype)
            base_state = template_state.update(qh=qh)
            return stepped_model.initialise_stepper_state(
                stepped_model.model.initialise_param_state(base_state, params),
                forcing_key=forcing_key,
            )

        init_stepper_state = _initial_stepper_state(
            forced_model, closure_params, truth_traj[0], init_key
        )

        real_shape = truth_traj.shape[-2:]

        def _to_physical(q0, dqh):
            """Rebuild the physical-space trajectory from its spectral increments."""
            qh0 = jnp.fft.rfftn(q0, axes=(-2, -1), norm='ortho')
            qh_traj = jnp.concatenate(
                [qh0[None, ...], qh0[None, ...] + jnp.cumsum(dqh, axis=0)],
                axis=0,
            )
            return jax.vmap(
                lambda x: jnp.fft.irfftn(
                    x,
                    axes=(-2, -1),
                    norm='ortho',
                    s=real_shape,
                )
            )(qh_traj)

        # ML closure rollout
        def _run_rollout(initial_state, params):
            def _step(carry, _x):
                dq, _ = closure_adapter.predict(
                    carry.state.model_state,
                    params,
                    carry.state.param_aux.value,
                    lr_model,
                )

                next_state = forced_model.step_model(carry, params)

                dqh_total = (
                    next_state.state.model_state.qh
                    - carry.state.model_state.qh
                )

                return next_state, (dqh_total, dq)

            _, outputs = jax.lax.scan(
                _step,
                initial_state,
                None,
                length=n_intervals,
            )
            return outputs

        (
            rollout_prediction_seconds,
            (traj_dqh, sgs_increment_step),
            rollout_timing_samples,
        ) = benchmark_jax_call(_run_rollout, init_stepper_state, closure_params)

        teacher_latent = init_stepper_state.state.param_aux.value

        def _teacher_forced_step(latent_state, q):
            qh = jnp.fft.rfftn(q, axes=(-2, -1), norm='ortho').astype(template_state.qh.dtype)
            state = lr_model.set_initial(qh)
            sgs_increment, next_latent = closure_adapter.predict(
                state,
                closure_params,
                latent_state,
                lr_model,
            )
            resolved_tendency_h = lr_model.get_updates(state).qh
            resolved_tendency = jnp.fft.irfftn(
                resolved_tendency_h,
                axes=(-2, -1),
                norm='ortho',
                s=real_shape,
            )
            return next_latent, (sgs_increment, resolved_tendency)

        _, (teacher_forced_sgs, resolved_tendency) = jax.lax.scan(
            _teacher_forced_step,
            teacher_latent,
            truth_traj[:n_intervals],
        )
        target_sgs = (
            truth_traj[1:n_intervals + 1]
            - truth_traj[:n_intervals]
            - dt * resolved_tendency
        )
        jax.block_until_ready((teacher_forced_sgs, resolved_tendency, target_sgs))

        pred = _to_physical(truth_traj[0], traj_dqh)

        # Build a physics-only model (no closure) for comparison
        from model.ML.architectures.zero import ZeroModel
        zero_closure = ZeroModel()
        zero_model, zero_params, _, _ = load_forced_model(
            lr_model,
            zero_closure,
            dt,
            trajs=truth_traj,
            closure_scale=1.0,  # No scaling for zero model
        )
        
        init_zero_state = _initial_stepper_state(
            zero_model, zero_params, truth_traj[0], init_key
        )
        
        # Zero model rollout
        def _zero_step(carry, _x):
            next_state = zero_model.step_model(carry, zero_params)
            dqh_total = (
                next_state.state.model_state.qh
                - carry.state.model_state.qh
            )
            return next_state, dqh_total
        
        def _run_zero_rollout(initial_state):
            _, zero_dqh = jax.lax.scan(
                _zero_step,
                initial_state,
                None,
                length=n_intervals,
            )
            return zero_dqh

        (
            zero_rollout_prediction_seconds,
            zero_dqh,
            zero_rollout_timing_samples,
        ) = benchmark_jax_call(_run_zero_rollout, init_zero_state)

        zero = _to_physical(truth_traj[0], zero_dqh)

        # Roll out the extra ensemble members, compiling each rollout only once
        ensemble = []
        if extra_members:
            rollout = jax.jit(lambda state, params: _run_rollout(state, params)[0])
            zero_rollout = jax.jit(_run_zero_rollout)
            for member_truth, member_key in extra_members:
                q0 = jnp.asarray(member_truth[0])
                member_dqh = rollout(
                    _initial_stepper_state(forced_model, closure_params, q0, member_key),
                    closure_params,
                )
                member_zero_dqh = zero_rollout(
                    _initial_stepper_state(zero_model, zero_params, q0, member_key)
                )
                ensemble.append({
                    "truth": member_truth,
                    "pred": jax.device_get(_to_physical(q0, member_dqh)),
                    "zero": jax.device_get(_to_physical(q0, member_zero_dqh)),
                })

        # Rollout SGS (what was actually applied during deployment)
        sgs_increment = sgs_increment_step

        result = {
            "pred": jax.device_get(pred),
            "rollout_prediction_seconds": rollout_prediction_seconds,
            "rollout_prediction_seconds_samples": rollout_timing_samples,
            "zero_rollout_prediction_seconds": zero_rollout_prediction_seconds,
            "zero_rollout_prediction_seconds_samples": zero_rollout_timing_samples,

            "zero": jax.device_get(zero),

            "sgs": jax.device_get(sgs_increment),

            "teacher_forced_sgs": jax.device_get(teacher_forced_sgs),

            "target_sgs": jax.device_get(target_sgs),

            "truth": jax.device_get(truth_traj),

            "ensemble": ensemble,
        }
        return result

    return _validation_epoch
