import warnings
warnings.filterwarnings(
    "ignore",
    message=r"Explicitly requested dtype float64 requested in astype is not available.*",
    category=UserWarning,
    module=r"jax\\._src\\.numpy\\.array_methods",
)
import copy
import importlib 
import os
from omegaconf import OmegaConf
import tempfile

# Force JAX to write its compilation cache to your local Windows temporary folder
local_temp_dir = tempfile.gettempdir()
os.environ["JAX_COMPILER_CACHE_DIR"] = os.path.join(local_temp_dir, "jax_cache")

# Now import JAX safely
import jax
import jax.numpy as jnp


# Base repo paths
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
CONFIG_DEFAULT_PATH = os.path.join(BASE_DIR, "config", "default.yaml")
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, 'saved_closures')

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# Hydra will supply `cfg` into main(); set no global config here.
OUTDIR_OVERRIDE = None
import model.core.model
import model.core.steppers
import model.ML.generate_data
import model.ML.utils.coarsen
import model.ML.utils.loss
import model.ML.architectures.build_model
import model.ML.utils.dataloading
import model.ML.train
import model.utils.plotting
import model.ML.train
importlib.reload(model.ML.train)
importlib.reload(model.core.model)
importlib.reload(model.core.steppers)
importlib.reload(model.ML.generate_data)
importlib.reload(model.ML.utils.coarsen)
importlib.reload(model.ML.utils.loss)
importlib.reload(model.ML.architectures.build_model)
importlib.reload(model.ML.utils.dataloading)
importlib.reload(model.ML.train)
importlib.reload(model.utils.plotting)
from model.ML.train import make_train_epoch, make_test_epoch, make_validation_epoch, time_model_rollout
from model.ML.architectures.build_model import build_closure
from model.ML.utils.coarsen import coarsen
from model.ML.utils.loss import build_loss
from model.ML.generate_data import generate_train_data, generate_validation, extend_validation, ensure_validation_ensemble, VALIDATION_ENSEMBLE_SIZE
from model.ML.utils.dataloading import find_existing_closure, find_existing_data, ZarrDataLoader, checkpointer, prefetch_generator
from model.utils.logging import configure_logging
from model.utils.plotting import find_output_dir, gif_that, Plotter
from model.utils.diagnostics import rollout_correlation, mean_ke_spectrum
from model.core.steppers import SteppedModel, AB3Stepper, CNABStepper
from model.core.model import QGM
from model.core.scales import zonostrophy_diagnostics
import logging
import functools
import os
import json
import time
import numpy as np
import equinox as eqx
import optax
import gc


# =========================================
# Main loop to run from Command Line 
# =========================================
def count_parameters(closure):
    """Trainable real-valued parameters (a complex weight counts as two)."""
    return int(sum(
        leaf.size * (2 if jnp.iscomplexobj(leaf) else 1)
        for leaf in jax.tree_util.tree_leaves(eqx.filter(closure, eqx.is_inexact_array))
    ))


def estimate_train_samples(
    recorded, n_recorded_epochs, n_epochs, n_train, nsteps, window_curriculums, steps_per_curriculum
):
    """Training snapshots used in each epoch, estimated from the curriculum where
    not recorded (checkpoints from before this was tracked)."""
    estimates = []
    for epoch in range(n_recorded_epochs):
        value = recorded[epoch] if epoch < len(recorded) else float('nan')
        if not np.isfinite(value):
            curriculum = window_curriculums[min(epoch // n_epochs, len(window_curriculums) - 1)]
            batch_steps = curriculum * steps_per_curriculum
            value = n_train * (nsteps // batch_steps) * batch_steps
        estimates.append(float(value))
    return estimates


# Most models for which the comparison still draws the PV rollout and snapshot plots
MAX_PV_COMPARISON_MODELS = 8

# High-res rollout timings, shared by every model run in this process
_HIGH_RES_SECONDS = {}


def run(cfg, quick=False):
    # load values
    dt = cfg.plotting.dt
    spinup = cfg.plotting.spinup
    nsteps = int(getattr(cfg.plotting, 'nsteps', 0))
    cadence = int(getattr(cfg.plotting, 'cadence', 100))
    validation_rollout = int(getattr(cfg.plotting, 'validation_rollout', 1000))
    batch_size = cfg.ml.batch_size
    n_train = cfg.ml.n_train
    n_test = cfg.ml.n_test
    n_epochs = n_train + n_test
    patience = cfg.ml.patience
    params = dict(OmegaConf.to_container(cfg.params, resolve=True))
    params["dt"] = float(dt)
    n_jets = params.get('n_jets', 4)
    seed = params.get("seed", 42)
    key = jax.random.PRNGKey(seed)
    ratio = params["hr_nx"]/params["nx"]
    cfl_limit = float(getattr(cfg.plotting, 'cfl', 1.0))
    
    prefetch = cfg.ml.prefetch
    model_type = cfg.ml.model_type
    learning_rate = cfg['architectures'][model_type].get('learning_rate', 0)
    loss_fn = build_loss(cfg['architectures'][model_type].get('loss'))
    closure_scale = cfg['architectures'][model_type].get('closure_scale', 0.1)
    gc_every_batches = int(getattr(cfg.ml, 'gc_every_batches', 50))

    # curriculum stuff
    start_curriculum = int(cfg.ml.start_curriculum)
    end_curriculum = int(cfg.ml.end_curriculum)
    steps_per_curriculum = int(cfg.ml.steps_per_curriculum)
    if start_curriculum < 1 or end_curriculum < start_curriculum:
        raise ValueError("Curriculum preiods must satisfy 1 <= start_curriculum <= end_curriculum")
    window_curriculums = list(range(start_curriculum, end_curriculum + 1))
    total_curriculum_epochs = len(window_curriculums) * n_epochs

    logger = configure_logging(level=cfg.filepaths.log_level, out_file="../logs/run.log")
    logger = logging.getLogger(__name__)
    
    # GPU or CPU setup 
    device_type = (cfg.ml.device).lower()
    devices = jax.devices()
    gpu_devices = [d for d in devices if d.platform == "gpu"]
    if gpu_devices:
        jax.config.update("jax_platforms", "gpu")
        chosen = "gpu"
    else:
        jax.config.update("jax_platforms", "cpu")
        chosen = "cpu"

    logger.info(f"Requested device: {device_type}, using device: {chosen.upper()}")
    
    # === dataloading === #
    old_dt = dt
    if cfg.plotting.auto_dt == True:
        old_dt = dt
        logger.info("Auto-setting initial dt using CFL condition on a sample initial state.")
        raw_model = QGM({**params, "nx": params['hr_nx']})
        init_state = raw_model.initialise(key, n_jets=n_jets, verbose=True)
        dt = float(raw_model.estimate_cfl_dt(init_state, cfl=float(cfg.plotting.cfl)))
        params["dt"] = dt * raw_model.time_scale

    # instantiate the model
    hr_physics_model = QGM({**params, "nx": params['hr_nx']})
    dt = float(hr_physics_model.dt) #fix:check this is wrong
    hr_model = SteppedModel(
        model=hr_physics_model,
        stepper=AB3Stepper(dt=dt),
    )
    # build low-resolution physics model (coarsened from high-res physics)
    lr_model = coarsen(hr_model.model, params['nx'])
    low_res_dt = dt * ratio

    tau_eddy = hr_model.estimate_tau_eddy(n_jets=n_jets, seed=seed, n_probes=6)
    logger.info(
        'Fine timestep is %.2gs and coarsened timestep is %.2gs. '
        'Model spinup for %.2f eddy turnover times (~%.2g high-res steps). '
        'Training horizon is %d low-res steps (~%.2f days). '
        'Validation plotting window is %d steps (~%.2f days).',
        dt * hr_physics_model.time_scale,
        low_res_dt * hr_physics_model.time_scale,
        spinup,
        spinup * tau_eddy / dt,
        nsteps,
        nsteps * low_res_dt * hr_physics_model.time_scale / (24.0 * 3600.0),
        validation_rollout,
        validation_rollout * low_res_dt * hr_physics_model.time_scale / (24.0 * 3600.0),
    )

    zdiag = zonostrophy_diagnostics(params)
    if zdiag:
        if zdiag["k_fr_modes"] >= params["kmin"]:
            logger.warning(
                "Friction-arrest scale (mode %.3g) is at/below the forcing scale "
                "(mode %s): no inverse cascade, and with nz=2 bottom drag freezes the "
                "lower layer, leaving the upper layer undamped (likely blow-up).",
                zdiag["k_fr_modes"], params["kmin"],
            )

    timing_metadata = {
        'nsteps': int(nsteps),
        "dt (original)": float(old_dt),
        'auto_dt': bool(cfg.plotting.auto_dt),
        'final dt': float(dt),
        "spinup": cfg.plotting.spinup,
    }

    training_info = {
        "optimiser": cfg.ml.optimiser,
        "model_arch": OmegaConf.to_container(cfg['architectures'][model_type], resolve=True),
    }
    memory_config = cfg.ml.get("memory", {})
    if memory_config.get("enabled", False):
        training_info["memory"] = OmegaConf.to_container(
            memory_config,
            resolve=True,
        )
    else: 
        training_info["memory"] = 'disabled'
    training_metadata = {"training": training_info}

    run_dir, found = find_existing_data(DATA_DIR, params, timing_metadata)
    if found == True: 
        data_loader = ZarrDataLoader(run_dir)
        available_trajectories = min(n_epochs, len(data_loader))
        if available_trajectories:
            traj, _ = data_loader.get_trajectory(available_trajectories - 1)
            extra_steps = nsteps - traj.shape[0]
        else:
            extra_steps = 0
        if extra_steps > 0:
            logger.info(f"Found existing data with matching parameters at {run_dir}, but it has insufficient length. Loading trajectories and generating additional steps to reach desired length.")
            for i in range(available_trajectories): # extend each available train/test trajectory
                traj, _ = data_loader.get_trajectory(i)
                extra_steps = nsteps - traj.shape[0]
                if extra_steps > 0:
                    @functools.partial(jax.jit, static_argnames=["nsteps"])
                    def extend_trajectory(init_state, nsteps):
                        def step(carry, _):
                            next_state = hr_model.step_model(carry)
                            return next_state, next_state.qh
                        _, traj_q = jax.lax.scan(step, init_state, None, length=nsteps)
                        return traj_q

                    last_state = jax.device_put(traj[-1])
                    extra_traj_q = extend_trajectory(last_state, extra_steps)
                    extra_traj_q = jax.device_get(extra_traj_q)
                    full_traj_q = np.concatenate([traj, extra_traj_q], axis=0)
                    data_loader.save_trajectory(i, full_traj_q)
                    data_loader = ZarrDataLoader(run_dir) # dunno if it updates automatically so put this line here lol
        else:
            logger.info(f"Found existing data with matching parameters at {run_dir}, loading trajectories from there.")
        if data_loader.validation_trajectory is None:
            generate_validation(cfg, params, tau_eddy, hr_model, lr_model, run_dir)
        elif data_loader.validation_trajectory.shape[0] < validation_rollout:
            extend_validation(cfg, params, tau_eddy, hr_model, lr_model, run_dir)
        data_loader = ZarrDataLoader(run_dir)
    else:
        logger.info(f"No existing data found, generating new dataset at {run_dir}")
        os.makedirs(run_dir, exist_ok=False)
        if cfg.ml.enabled == True:
            try:
                generate_train_data(cfg, params, tau_eddy, timing_metadata, hr_model, lr_model, run_dir)
                generate_validation(cfg, params, tau_eddy, hr_model, lr_model, run_dir)
            except Exception:
                logger.exception("Failed to generate training data; cleaning up and exiting.")
                if os.path.exists(run_dir):
                    import shutil
                    shutil.rmtree(run_dir)
            data_loader = ZarrDataLoader(run_dir)
        else:
            cfg['ml']['n_train'] = 0 
            cfg['ml']['n_test'] = 0
            try: 
                generate_train_data(cfg, params, tau_eddy, timing_metadata, hr_model, lr_model, run_dir) # just validations for plots
                generate_validation(cfg, params, tau_eddy, hr_model, lr_model, run_dir)
            except Exception:
                logger.exception("Failed to generate trajectory; cleaning up and exiting.")
                if os.path.exists(run_dir):
                    import shutil
                    shutil.rmtree(run_dir)
            data_loader = ZarrDataLoader(run_dir)

    # The loss rollout's mean/std needs several held-out trajectories
    use_ensemble = cfg.ml.enabled and not quick and os.environ.get('HPC_RUN', '0') != '1'
    if use_ensemble:
        ensure_validation_ensemble(cfg, params, tau_eddy, hr_model, lr_model, run_dir)
        data_loader = ZarrDataLoader(run_dir)

    trajectories = {}
    trajectories['grid'] = lr_model.get_grid()
    trajectories['params'] = params
    
    if cfg.ml.enabled == False:
        # just plot
        truth_traj = data_loader.validation_trajectory[:validation_rollout]
        init_key = data_loader.validation_init_key
        outbase = os.path.join(cfg.filepaths.out_dir)
        out_dir, found = find_output_dir(outbase, params, model_type, timing_metadata=timing_metadata,  training_metadata=training_metadata)
        if found:
            logger.info(f"Found existing output directory with matching parameters, replacing the original.")
        else:
            # Ensure the output directory exists when creating a new run directory
            os.makedirs(out_dir, exist_ok=True)
        # Set up trajectories dict with truth data for PV diagnostic
        trajectories['truth'] = truth_traj
        try:
            validation_epoch = make_validation_epoch(lr_model, low_res_dt, init_key, closure_scale=closure_scale)
            from model.ML.architectures.zero import ZeroModel
            zero_closure = ZeroModel()
            validation_results = validation_epoch(truth_traj, cfg, zero_closure)
            trajectories['zero'] = validation_results['zero']
        except Exception as e:
            raise RuntimeError("Failed to compute zero model baseline: ", e)
        
        cfg_plot = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        Plotter(cfg_plot, trajectories=trajectories, out_dir=out_dir, cadence=cadence).plot()
        return

    
    # ================================================================
    # === closure building ===========================================
    # ================================================================

    # Build training/sweep metadata to avoid accidentally reusing closures from different sweeps
    model_dir, found, id= find_existing_closure(MODEL_DIR, params, timing_metadata, model_type, training_metadata)
    total_time_to_train_seconds = 0.0
    metadata_path = os.path.join(model_dir, "metadata.json")
    saved_metadata = None
    if found and os.path.exists(metadata_path):
        with open(metadata_path, "r") as f:
            saved_metadata = json.load(f)
        total_time_to_train_seconds = float(saved_metadata.get("time_to_train_seconds", 0.0))
    meta = saved_metadata or {
        "parameters": params,
        "timing": timing_metadata,
        "model_type": model_type,
        "training": training_metadata.get("training", {}),
    }

    start_epoch = 0
    optimizer_step_count = 0
    loaded_leaves = None
    loaded_optim = None
    ckpt_meta = None
    loaded_loss_history = None
    if found:
        logger.info(f"Found existing {model_type} closure with matching parameters at {model_dir}, attempting to load checkpoint.")
        try:
            loaded_leaves, loaded_optim, ckpt_meta, loaded_loss_history = checkpointer(None, None, model_dir, save=False)
        except Exception:
            logger.exception("Failed to load checkpoint; will build a new closure")
            loaded_leaves, loaded_optim, ckpt_meta, loaded_loss_history = None, None, None, None
        if ckpt_meta is not None:
            saved_epoch = int(ckpt_meta.get('epoch', 0))
            saved_n_epochs = int(ckpt_meta.get('n_epochs', n_epochs))
            if 'optimizer_step_count' in ckpt_meta:
                optimizer_step_count = int(ckpt_meta['optimizer_step_count'])
            elif saved_epoch > 0:
                logger.warning(
                    "Checkpoint predates cosine scheduler progress tracking; "
                    "resuming its schedule from the initial learning rate."
                )
            if saved_epoch >= saved_n_epochs:
                logger.info(f"Model at {model_dir} already trained for {saved_n_epochs} epochs; skipping training loop.")
            start_epoch = saved_epoch

    closure = build_closure(cfg, loaded_leaves)

    if cfg.ml.optimiser not in ('Adam', 'AdamW'):
        raise ValueError(f"Unsupported optimiser: {cfg.ml.optimiser}. Supported options are 'Adam' and 'AdamW'.")
    optimizer_factory = optax.adam if cfg.ml.optimiser == 'Adam' else optax.adamw
    base_optimizer = optimizer_factory(learning_rate)
    if model_type == 'fno':
        # Give FNO spectral weights a separate rate to counter their weaker
        # gradients at higher modes.
        spectral_lr_multiplier = float(
            cfg['architectures'][model_type].get('spectral_lr_multiplier', 5.0)
        )
        if spectral_lr_multiplier <= 0:
            raise ValueError("FNO spectral_lr_multiplier must be positive")
        def label_parameters(params):
            return jax.tree_util.tree_map_with_path(
                lambda path, leaf: (
                    (
                        "spectral"
                        if any(
                            getattr(key, "name", None) == "spectral"
                            for key in path
                        )
                        else "base"
                    )
                    if eqx.is_array(leaf)
                    else None
                ),
                params,
            )

        optimizer = optax.multi_transform(
            {
                "base": base_optimizer,
                "spectral": optimizer_factory(learning_rate * spectral_lr_multiplier),
            },
            label_parameters,
        )
    else:
        optimizer = base_optimizer
    optim = optax.chain(optax.clip_by_global_norm(1.0), optimizer)

    planned_optimizer_steps = 0
    for curriculum in window_curriculums:
        curriculum_batch_steps = curriculum * steps_per_curriculum
        curriculum_samples = nsteps // curriculum_batch_steps
        if curriculum_samples < 1:
            break
        curriculum_batch_size = batch_size
        if curriculum >= 56:
            curriculum_batch_size = max(1, batch_size // 4)
        elif curriculum >= 28:
            curriculum_batch_size = max(1, batch_size // 2)
        batches_per_epoch = (
            n_train * curriculum_samples + curriculum_batch_size - 1
        ) // curriculum_batch_size
        planned_optimizer_steps += n_epochs * batches_per_epoch
    lr_schedule = optax.cosine_decay_schedule(
        init_value=1.0,
        decay_steps=max(1, planned_optimizer_steps),
    )
    
    # Initialise optimiser state from template and, if available, map saved optimiser leaves into it
    template_optim_state = optim.init(eqx.filter(closure, eqx.is_array))
    if 'loaded_optim' in locals() and loaded_optim is not None:
        try:
            tpl_leaves, tpl_treedef = jax.tree_util.tree_flatten(template_optim_state)
            # loaded_optim is already a flat list of numpy arrays
            saved_leaves = loaded_optim
            if len(tpl_leaves) != len(saved_leaves):
                raise ValueError("Saved optimiser state does not match template structure")
            # cast and place saved leaves into template treedef
            new_leaves = []
            for tpl, sv in zip(tpl_leaves, saved_leaves):
                arr = np.asarray(sv)
                try:
                    arr = arr.astype(np.asarray(tpl).dtype)
                except Exception:
                    pass
                new_leaves.append(arr)
            optim_state = jax.tree_util.tree_unflatten(tpl_treedef, new_leaves)
            logger.info("Reconstructed optimiser state from checkpoint")
        except Exception:
            logger.exception("Failed to reconstruct optimiser state; using freshly initialised state")
            optim_state = template_optim_state
    else:
        optim_state = template_optim_state

    # Build training and test functions (JIT retraces automatically when batch_steps changes shape)
    train_epoch = make_train_epoch(
        lr_model,
        low_res_dt,
        optim,
        loss_fn,
        cfl_limit=cfl_limit,
        closure_scale=closure_scale,
        lr_schedule=lr_schedule,
    )
    test_epoch = make_test_epoch(lr_model, low_res_dt, loss_fn, cfl_limit=cfl_limit, closure_scale=closure_scale)

    # Prepare trajectory indices
    all_traj_indices = list(range(min(n_epochs, len(data_loader))))
    if len(all_traj_indices) < n_epochs:
        logger.info(f"Not enough trajectories in dataset for requested train/test split. Generating more")
        fake_cfg = cfg.copy()
        fake_cfg.ml.n_train = max(0, n_epochs - len(all_traj_indices))
        fake_cfg.ml.n_test = 0
        generate_train_data(fake_cfg, params, tau_eddy, timing_metadata, hr_model, lr_model, run_dir)
        data_loader = ZarrDataLoader(run_dir)
        all_traj_indices = list(range(len(data_loader)))

    if os.environ.get('GENERATE_ONLY') == '1':
        logger.info("Generate-only flag set; exiting now.")
        return
    

    # initialise loss history; if we loaded a saved history, continue it
    train_mean_losses = []
    test_mean_losses = []
    zero_mean_losses = []
    zero_train_mean_losses = []
    train_samples = []  # training snapshots (low-res steps) used in each epoch
    try:
        if 'loaded_loss_history' in locals() and loaded_loss_history is not None and ckpt_meta is not None:
            saved_epoch = int(ckpt_meta.get('epoch', 0))
            loaded_train = list(loaded_loss_history.get('train', []))
            loaded_test = list(loaded_loss_history.get('test', []))
            loaded_zero = list(loaded_loss_history.get('zero', []))
            loaded_zero_train = list(loaded_loss_history.get('zero_train', []))
            if len(loaded_train) == saved_epoch:
                train_mean_losses = loaded_train
                test_mean_losses = loaded_test
                zero_mean_losses = loaded_zero
                zero_train_mean_losses = loaded_zero_train
                train_samples = list(loaded_loss_history.get('train_samples', []))
                logger.info(f"Loaded existing loss history: {len(train_mean_losses)} train entries, {len(test_mean_losses)} test entries, {len(zero_mean_losses)} zero entries")
            else:
                logger.warning(
                    "Ignoring loaded loss history: found %d train entries but checkpoint epoch=%d."
                    " This can happen after interrupted runs. Starting fresh.",
                    len(loaded_train), saved_epoch,
                )
    except Exception:
        logger.exception("Failed to restore loss history; starting fresh")

    # === Curriculum learning =============================================
    epoch_counter = int(start_epoch)
    if len(train_mean_losses) < epoch_counter:
        train_mean_losses.extend([float('nan')] * (epoch_counter - len(train_mean_losses)))
    if len(test_mean_losses) < epoch_counter:
        test_mean_losses.extend([float('nan')] * (epoch_counter - len(test_mean_losses)))
    if len(zero_mean_losses) < epoch_counter:
        zero_mean_losses.extend([float('nan')] * (epoch_counter - len(zero_mean_losses)))
    if len(zero_train_mean_losses) < epoch_counter:
        zero_train_mean_losses.extend(
            [float('nan')] * (epoch_counter - len(zero_train_mean_losses))
        )
    # Older checkpoints did not record this; estimate_train_samples fills the gaps
    train_samples = (train_samples + [float('nan')] * epoch_counter)[:epoch_counter]
    rng = jax.random.PRNGKey(seed + 1)

    for curriculum_idx, current_curriculum in enumerate(window_curriculums):
        best_stage_gain = -np.inf  # best improvement on the zero model so far this stage
        epochs_without_improvement=0 # resets each stage
        current_batch_steps = current_curriculum * steps_per_curriculum
        current_n_samples   = nsteps // current_batch_steps
        stage_batch_size = batch_size
        if current_curriculum >= 56:
            stage_batch_size = max(1, batch_size // 4)
        elif current_curriculum >= 28:
            stage_batch_size = max(1, batch_size // 2)
        if current_n_samples < 1:
            logger.warning(
                "Window %d days (%d steps) >= nsteps=%d; stopping curriculum early.",
                current_curriculum, current_batch_steps, nsteps,
            )
            break

        stage_start_epoch = curriculum_idx * n_epochs
        stage_resume_epoch = min(max(0, epoch_counter - stage_start_epoch), n_epochs)

        # Split once per stage for deterministic per-stage shuffle.
        window_rng, rng = jax.random.split(rng)
        shuffled = np.asarray(jax.random.permutation(window_rng, len(all_traj_indices))).tolist()

        # Fast-forward stage RNG/shuffle for already-completed sub-epochs.
        for _ in range(stage_resume_epoch):
            _, _, rng = jax.random.split(rng, 3)
            shuffled = shuffled[1:] + shuffled[:1]

        if stage_resume_epoch >= n_epochs:
            logger.info(
                "Skipping curriculum stage %d/%d : already completed.",
                curriculum_idx + 1, len(window_curriculums),
            )
            continue

        # Reset adaptive moments between stages, while schedule_step stays global.
        # For mid-stage resume, keep the restored optimizer state.
        if stage_resume_epoch == 0:
            optim_state = optim.init(eqx.filter(closure, eqx.is_array))

        logger.info(
            "Curriculum stage %d/%d | window = %d days (%d steps, %d samples/traj, batch_size=%d) | sub-epoch %d/%d",
            curriculum_idx + 1, len(window_curriculums), current_curriculum, current_batch_steps, current_n_samples, stage_batch_size,
            stage_resume_epoch + 1, n_epochs,
        )

        window_train_epoch_means = []
        window_test_epoch_means = []
        window_zero_epoch_means = []
        window_zero_train_epoch_means = []

        for stage_epoch in range(stage_resume_epoch, n_epochs):
            train_losses_accum = []
            zero_train_losses_accum = []
            test_losses_accum = []
            zero_losses_accum = []
            epoch_train_samples = 0
            current_time_to_train_seconds = 0.0
            batch_counter = 0
            train_rng, test_rng, rng = jax.random.split(rng, 3)
            shuffled = shuffled[1:] + shuffled[:1] # move all indice in shuffled forward one
            
            train_idx = [all_traj_indices[i] for i in shuffled[:n_train]]
            test_idx = [all_traj_indices[i] for i in shuffled[n_train:n_epochs]]

            train_gen = data_loader.iterate_batches(
                traj_indices=train_idx,
                n_samples=current_n_samples,
                batch_steps=current_batch_steps,
                key=train_rng,
                batch_size=stage_batch_size,
            )
            for windows in prefetch_generator(train_gen, size=prefetch):
                batch_counter += 1
                windows = windows.astype(np.float32)
                chunk = windows.reshape((1, windows.shape[0], current_batch_steps) + windows.shape[2:])
                chunk = jax.device_put(chunk)
                train_call_start = time.perf_counter()
                if model_type == "diffusion":
                    (
                        closure,
                        optim_state,
                        losses,
                        discard_flags,
                        max_cfls,
                        optimizer_step_count,
                        zero_train_losses,
                    ) = train_epoch(
                        chunk,
                        closure,
                        optim_state,
                        train_rng,
                        schedule_step=optimizer_step_count,
                    )
                else:
                    (
                        closure,
                        optim_state,
                        losses,
                        discard_flags,
                        max_cfls,
                        optimizer_step_count,
                        zero_train_losses,
                    ) = train_epoch(
                        chunk,
                        closure,
                        optim_state,
                        schedule_step=optimizer_step_count,
                    )
                jax.block_until_ready((losses, zero_train_losses))
                current_time_to_train_seconds += time.perf_counter() - train_call_start
                discard_flags = np.asarray(discard_flags).reshape(-1)
                losses = np.asarray(losses).reshape(-1)
                zero_train_losses = np.asarray(zero_train_losses).reshape(-1)
                max_cfls = np.asarray(max_cfls).reshape(-1)
                if np.any(discard_flags):
                    n_discard = int(np.sum(discard_flags))
                    logger.warning(
                        "Discarded training batch: %d/%d samples; max rollout CFL=%.4f > limit %.4f",
                        n_discard, discard_flags.size, float(np.max(max_cfls)), cfl_limit,
                    )
                train_losses_accum.extend([float(loss) for loss, discarded in zip(losses, discard_flags) if not discarded])
                if not np.any(discard_flags):
                    epoch_train_samples += windows.shape[0] * current_batch_steps
                zero_train_losses_accum.extend(
                    float(loss)
                    for loss, discarded in zip(zero_train_losses, discard_flags)
                    if not discarded
                )
                if batch_counter % gc_every_batches == 0:
                    gc.collect()


            test_gen = data_loader.iterate_batches(
                traj_indices=test_idx,
                n_samples=current_n_samples,
                batch_steps=current_batch_steps,
                key=test_rng,
                batch_size=stage_batch_size,
            )
            for windows in prefetch_generator(test_gen, size=prefetch):
                batch_counter += 1
                windows = windows.astype(np.float32)
                chunk = windows.reshape((1, windows.shape[0], current_batch_steps) + windows.shape[2:])
                chunk = jax.device_put(chunk)
                if model_type == "diffusion":
                    closure, optim_state, losses, discard_flags, max_cfls, zero_losses = test_epoch(chunk, closure, optim_state, test_rng)
                else:
                    closure, optim_state, losses, discard_flags, max_cfls, zero_losses = test_epoch(chunk, closure, optim_state)
                discard_flags = np.asarray(discard_flags).reshape(-1)
                losses = np.asarray(losses).reshape(-1)
                max_cfls = np.asarray(max_cfls).reshape(-1)
                zero_losses = np.asarray(zero_losses).reshape(-1)
                if np.any(discard_flags):
                    n_discard = int(np.sum(discard_flags))
                    logger.warning(
                        "Discarded test batch: %d/%d samples; max rollout CFL=%.4f > limit %.4f",
                        n_discard, discard_flags.size, float(np.max(max_cfls)), cfl_limit,
                    )
                test_losses_accum.extend([float(loss) for loss, discarded in zip(losses, discard_flags) if not discarded])
                zero_losses_accum.extend([float(zero_loss) for zero_loss, discarded in zip(zero_losses, discard_flags) if not discarded])
                if batch_counter % gc_every_batches == 0:
                    gc.collect()


            train_mean = float(np.mean(train_losses_accum)) if train_losses_accum else float('nan')
            zero_train_mean = (
                float(np.mean(zero_train_losses_accum))
                if zero_train_losses_accum
                else float('nan')
            )
            test_mean  = float(np.mean(test_losses_accum))  if test_losses_accum  else float('nan')
            zero_mean  = float(np.mean(zero_losses_accum))  if zero_losses_accum  else float('nan')
            train_mean_losses.append(train_mean)
            zero_train_mean_losses.append(zero_train_mean)
            test_mean_losses.append(test_mean)
            zero_mean_losses.append(zero_mean)
            train_samples.append(epoch_train_samples)
            window_train_epoch_means.append(train_mean)
            window_zero_train_epoch_means.append(zero_train_mean)
            window_test_epoch_means.append(test_mean)
            window_zero_epoch_means.append(zero_mean)

            epoch_counter += 1

            logger.info(
                "Stage %d/%d | sub-epoch %d/%d | global epoch %d/%d | "
                "mean_train=%.4E | mean_test=%.4E | mean_zero_test=%.4E",
                curriculum_idx + 1, len(window_curriculums),
                stage_epoch + 1, n_epochs,
                epoch_counter, total_curriculum_epochs,
                train_mean, test_mean, zero_mean,
            )

            try:
                checkpointer(
                    closure, optim_state, model_dir, save=True,
                    epoch=epoch_counter,
                    n_epochs=total_curriculum_epochs,
                    losses={
                        "train": train_mean_losses,
                        "zero_train": zero_train_mean_losses,
                        "test": test_mean_losses,
                        "zero": zero_mean_losses,
                        "train_samples": train_samples,
                    },
                    optimizer_step_count=optimizer_step_count,
                )
                meta = {
                    "parameters": params,
                    "timing": timing_metadata,
                    "model_type": model_type,
                    "training": training_metadata.get("training", {}),
                    "curriculum": {
                        "steps_per_curriculum": steps_per_curriculum,
                        "start_curriculum": start_curriculum,
                        "end_curriculum": end_curriculum,
                        "n_epochs": n_epochs,
                        "current_curriculum": current_curriculum,
                        "stage_epoch": stage_epoch + 1,
                    },
                    "time_to_train_seconds": (
                        total_time_to_train_seconds + current_time_to_train_seconds
                    ),
                }
                total_time_to_train_seconds = meta["time_to_train_seconds"]
                tmp_metadata_path = metadata_path + ".tmp"
                with open(tmp_metadata_path, "w") as f:
                    json.dump(meta, f, indent=4)
                os.replace(tmp_metadata_path, metadata_path)
                logger.info(
                    "Saved curriculum checkpoint: stage %d/%d | sub-epoch %d/%d",
                    curriculum_idx + 1, len(window_curriculums), stage_epoch + 1, n_epochs,
                )
            except Exception:
                logger.exception(
                    "Failed to save checkpoint at stage %d sub-epoch %d", curriculum_idx + 1, stage_epoch + 1
                )

            # patience clause
            # variance between traj runs is huge so the best performance is measured by deviation from zero closure run.
            # A larger gain is better; a NaN gain counts as no improvement
            if zero_mean - test_mean > best_stage_gain:
                best_stage_gain = zero_mean - test_mean
                epochs_without_improvement = 0
            else:
                epochs_without_improvement+=1
            if epochs_without_improvement>=patience:
                logger.warning(f"Model didn't improve in {patience} epochs, training stopping early.")
                break

        # Summarise results once the full window has completed.
        window_train_mean = float(np.mean(window_train_epoch_means)) if window_train_epoch_means else float('nan')
        window_test_mean = float(np.mean(window_test_epoch_means)) if window_test_epoch_means else float('nan')
        window_zero_mean = float(np.mean(window_zero_epoch_means)) if window_test_epoch_means else float('nan')
        logger.info(
            "Completed window %d/%d: mean train=%.4E | mean test=%.4E | mean zero = %.4E over %d epochs",
            curriculum_idx + 1,
            len(window_curriculums),
            window_train_mean,
            window_test_mean,
            window_zero_mean,
            len(window_train_epoch_means),
        )
        gc.collect()
        if hasattr(jax, "clear_caches"):
            jax.clear_caches()

    # ================================================================================================
    # === validation & diagnostics ===================================================================
    # ================================================================================================
    truth_traj = data_loader.validation_trajectory[:validation_rollout]
    init_key = data_loader.validation_init_key
    logger.info(
        "Requested validation rollout is %d steps (~%.2f days).",
        validation_rollout,
        validation_rollout * low_res_dt * hr_physics_model.time_scale / (24.0 * 3600.0),
    )
    if validation_rollout>end_curriculum*steps_per_curriculum:
        logger.warning(
        "The validation rollout (%d steps) extends past the limits of the model's training horizon (%d steps).",
        validation_rollout, end_curriculum*steps_per_curriculum)

    try:
        loaded_leaves, loaded_optim, ckpt_meta, loaded_loss_history = checkpointer(None, None, model_dir, save=False)
        closure = build_closure(cfg, loaded_leaves)
    except Exception:
        logger.exception("Failed to load trained model for testing.")
    
    # Build validation function and run it on a held-out trajectory
    validation_epoch = make_validation_epoch(lr_model, low_res_dt, init_key, closure_scale=closure_scale)
    extra_members = []
    if use_ensemble:
        for member in range(1, VALIDATION_ENSEMBLE_SIZE):
            member_traj, member_key = data_loader.load_validation(f"validation_trajectory_{member}")
            extra_members.append((member_traj[:validation_rollout], member_key))
    validation_results = validation_epoch(truth_traj, cfg, closure, extra_members)
    ensemble = validation_results.pop("ensemble")
    rollout_prediction_seconds = validation_results["rollout_prediction_seconds"]
    trajectories.update(validation_results)

    for k,v in trajectories.items():
        if isinstance(v, np.ndarray) and v.ndim > 1 and v.shape[0] > validation_rollout:
            trajectories[k] = v[:validation_rollout]

    # Use per-epoch zero losses from training loop
    trajectories["loss_history"] = {
        "train": train_mean_losses, 
        "zero_train": zero_train_mean_losses,
        "test": test_mean_losses,
        "zero": zero_mean_losses,  # Per-epoch zero losses with curriculum progression
        'n_epochs': n_epochs,
        "train_samples": estimate_train_samples(
            train_samples, len(train_mean_losses), n_epochs, n_train, nsteps,
            window_curriculums, steps_per_curriculum,
        ),
    }
    trajectories["grid"] = lr_model.get_grid()
    trajectories["params"] = params

    truth = np.asarray(trajectories["truth"])
    prediction = np.asarray(trajectories["pred"])
    n_common = min(truth.shape[0], prediction.shape[0])
    residuals = prediction[:n_common] - truth[:n_common]
    rollout_residuals = jnp.asarray(prediction[:n_common] - truth[:n_common])
    if rollout_residuals.shape[0] == 0:
        raise ValueError("Validation rollout must contain at least one predicted step")

    def per_step_configured_loss(residuals):
        return jax.device_get(
            jax.vmap(
                lambda residual: jnp.mean(
                    loss_fn(residual[None, None, ...], lr_model)
                )
            )(residuals)
        )

    validation_loss_rollout = per_step_configured_loss(rollout_residuals)
    zero_prediction = jnp.asarray(trajectories["zero"][:n_common])
    zero_rollout_residuals = zero_prediction[:n_common] - jnp.asarray(
        truth[:n_common]
    )
    zero_validation_loss_rollout = per_step_configured_loss(zero_rollout_residuals)
    # Per-trajectory curves over all the validation trajectories, for the plots'
    # 95% intervals; None in quick mode, which only uses the first trajectory
    members = None
    if ensemble:
        all_members = [
            {"truth": truth[:n_common], "pred": prediction[:n_common], "zero": np.asarray(zero_prediction)}
        ] + [
            {field: np.asarray(member[field][:n_common]) for field in ("truth", "pred", "zero")}
            for member in ensemble
        ]

        def stack(curve):
            return np.stack([curve(member) for member in all_members])

        members = {
            "loss": stack(lambda m: per_step_configured_loss(jnp.asarray(m["pred"] - m["truth"]))),
            "zero_loss": stack(lambda m: per_step_configured_loss(jnp.asarray(m["zero"] - m["truth"]))),
            "correlation": stack(lambda m: rollout_correlation(m["pred"], m["truth"])[0]),
            "zero_correlation": stack(lambda m: rollout_correlation(m["zero"], m["truth"])[0]),
            "ke_spectrum": stack(lambda m: mean_ke_spectrum(m["pred"], lr_model.get_grid())[1]),
            "truth_ke_spectrum": stack(lambda m: mean_ke_spectrum(m["truth"], lr_model.get_grid())[1]),
        }
        # The plotted rollout loss is the mean over the trajectories
        validation_loss_rollout = members["loss"].mean(axis=0)
        zero_validation_loss_rollout = members["zero_loss"].mean(axis=0)
    validation_mae_rollout = jax.device_get(
        jnp.mean(jnp.abs(rollout_residuals), axis=(1, 2, 3))
    )
    zero_validation_mae_rollout = jax.device_get(
        jnp.mean(jnp.abs(zero_rollout_residuals), axis=(1, 2, 3))
    )
    validation_loss = float(
        jax.device_get(
            jnp.mean(loss_fn(rollout_residuals[None, ...], lr_model))
        )
    )
    validation_mae = float(jnp.mean(jnp.abs(rollout_residuals)))
    zero_validation_loss = float(
        jax.device_get(
            jnp.mean(loss_fn(zero_rollout_residuals[None, ...], lr_model))
        )
    )
    zero_validation_mae = float(jnp.mean(jnp.abs(zero_rollout_residuals)))
    validation_correlation_rollout, validation_correlation = rollout_correlation(
        prediction[:n_common], truth[:n_common]
    )
    zero_validation_correlation_rollout, zero_validation_correlation = (
        rollout_correlation(np.asarray(zero_prediction), truth[:n_common])
    )
    loss_name = cfg["architectures"][model_type]["loss"]
    trajectories["loss_rollout"] = validation_loss_rollout
    trajectories["zero_loss_rollout"] = zero_validation_loss_rollout
    trajectories["rollout_members"] = members
    trajectories["correlation_rollout"] = validation_correlation_rollout
    trajectories["zero_correlation_rollout"] = zero_validation_correlation_rollout
    trajectories["loss_name"] = loss_name
    comparison_result = {
        "model_type": model_type,
        "training_horizon_steps": steps_per_curriculum * end_curriculum,
        "validation_loss": validation_loss,
        "validation_mae": validation_mae,
        "validation_loss_rollout": validation_loss_rollout,
        "rollout_members": members,
        "n_parameters": count_parameters(closure),
        "validation_mae_rollout": validation_mae_rollout,
        "zero_validation_loss": zero_validation_loss,
        "zero_validation_loss_rollout": zero_validation_loss_rollout,
        "zero_validation_mae": zero_validation_mae,
        "zero_validation_mae_rollout": zero_validation_mae_rollout,
        "validation_correlation": validation_correlation,
        "validation_correlation_rollout": validation_correlation_rollout,
        "zero_validation_correlation": zero_validation_correlation,
        "zero_validation_correlation_rollout": zero_validation_correlation_rollout,
        "zero_rollout_prediction_seconds": validation_results[
            "zero_rollout_prediction_seconds"
        ],
        "zero_rollout_prediction_seconds_samples": validation_results[
            "zero_rollout_prediction_seconds_samples"
        ],
        "rollout_prediction_seconds": rollout_prediction_seconds,
        "rollout_prediction_seconds_samples": validation_results[
            "rollout_prediction_seconds_samples"
        ],
        "loss_name": loss_name,
        "loss_history": trajectories["loss_history"],
        "residuals": residuals,
        "truth": truth[:n_common],
        "pred": prediction[:n_common],
        "grid": trajectories["grid"],
    }
    
    if os.environ.get('HPC_RUN', '0') == '1':
        print("HPC mode: skipped plotting")
        return validation_loss
    else:
        # The high-res model doesn't depend on the closure, so only time it once
        high_res_steps = max(1, (n_common - 1) * int(params["hr_nx"] / params["nx"]))
        timing_key = (json.dumps(params, sort_keys=True), high_res_steps)
        if timing_key not in _HIGH_RES_SECONDS:
            _HIGH_RES_SECONDS[timing_key] = time_model_rollout(
                hr_model,
                key,
                high_res_steps,
                **({"n_jets": n_jets, "pseudo": True} if n_jets is not None else {}),
            )
            logger.info(
                "High-res reference rollout took %.1fs for %d steps; reusing this for later models",
                _HIGH_RES_SECONDS[timing_key], high_res_steps,
            )
        comparison_result["high_resolution_rollout_seconds"] = _HIGH_RES_SECONDS[timing_key]
        if not quick:
            outbase = os.path.join(cfg.filepaths.out_dir)
            out_dir, found = find_output_dir(outbase, params, model_type, metadata=meta, id=str(id))
            if found:
                logger.info(f"Found existing output directory with matching parameters")
            else:
                os.makedirs(out_dir, exist_ok=True)
            Plotter(cfg, trajectories=trajectories, out_dir=out_dir, cadence=cadence).plot()
        else:
            logger.info("Quick mode: skipped individual plots for %s", model_type)

    return comparison_result


# ============================================================================================
# ====== main loop for parsing arguments and doing param sweep logic =========================
# ============================================================================================
def main():
    import argparse
    from itertools import product
    p = argparse.ArgumentParser()
    p.add_argument('--config', default=CONFIG_DEFAULT_PATH, help='Path to YAML config file')
    p.add_argument('--outdir', default=None, help='Optional output directory override')
    p.add_argument('--dry-run', action='store_true', help='Print sweep jobs but do not execute')
    p.add_argument('--generate-only', action='store_true', help='Only generate dataset then exit')
    p.add_argument('--hpc-run', help='HPC mode: no plotting; collect final validation MSE for sweep ranking')
    p.add_argument('--quick', action='store_true', help='Validate on one trajectory and skip individual model plots; only produce the final model comparison plots')
    args = p.parse_args()

    if args.quick and (args.generate_only or args.hpc_run):
        p.error('--quick cannot be combined with --generate-only or --hpc-run, which skip the comparison plots')

    # If requested, set an env var so `run()` can detect generate-only behavior.
    if args.generate_only:
        os.environ['GENERATE_ONLY'] = '1'

    # If requested, set an env var so `run()` can detect HPC mode and skip plotting.
    if getattr(args, 'hpc_run', False):
        os.environ['HPC_RUN'] = '1'
    else:
        os.environ['HPC_RUN'] = '0'

    base_cfg = OmegaConf.load(args.config)
    # apply optional outdir override
    if args.outdir is not None:
        if 'filepaths' not in base_cfg:
            base_cfg.filepaths = {}
        base_cfg.filepaths.out_dir = args.outdir

    # Convert to plain python containers for sweep detection (OmegaConf keeps ListConfig/DictConfig types)
    cfg_plain = OmegaConf.to_container(base_cfg, resolve=True)
    model_types = cfg_plain.get('ml', {}).get('model_type')
    if not isinstance(model_types, list):
        model_types = [model_types]
    # Fail before any training if the comparison plots could never be produced.
    if args.quick:
        has_sweep = any(
            isinstance(v, list) and len(v) > 1
            for m in model_types
            for v in (cfg_plain.get('architectures', {}).get(m) or {}).values()
        )
        if not base_cfg.ml.enabled or (len(set(model_types)) < 2 and not has_sweep):
            p.error('--quick needs ml.enabled: true and at least two models to compare (several ml.model_type entries or a sweep)')
    comparison_results = {}
    for model_type in model_types:
        archs = cfg_plain.get('architectures', {})
        arch_cfg = archs.get(model_type, {}) if archs else {}
        model_cfg = OmegaConf.to_container(base_cfg, resolve=True)
        model_cfg['ml']['model_type'] = model_type
        model_run = OmegaConf.create(model_cfg)
        # Find sweeped keys whose value is a list with length > 1
        sweep_keys = [k for k, v in arch_cfg.items() if isinstance(v, list) and len(v) > 1]
        if not sweep_keys:
            # No sweep: run normally
            if args.dry_run:
                print('No sweep axes found; would run single job with provided config.')
                return
            result = run(model_run, quick=args.quick)
            if isinstance(result, dict) and os.environ.get('HPC_RUN', '0') != '1':
                comparison_results[model_type] = result
        else:
            # Build lists for sweep axes
            lists = [arch_cfg[k] for k in sweep_keys]
            total = 1
            for l in lists:
                total *= max(1, len(l))
            print(f"Found sweep axes for {model_type}: {sweep_keys} -> {total} combinations")

            idx = 0
            results = []
            for combo in product(*lists):
                # model_cfg is already a plain dict, so deep-copy it before mutation.
                cfg_copy = copy.deepcopy(model_cfg)
                if 'architectures' not in cfg_copy:
                    cfg_copy['architectures'] = {}
                if model_type not in cfg_copy['architectures']:
                    cfg_copy['architectures'][model_type] = {}
                for k, val in zip(sweep_keys, combo):
                    cfg_copy['architectures'][model_type][k] = val

                # set per-run outdir
                out_base = cfg_copy.get('filepaths', {}).get('out_dir', 'outputs')
                run_out = os.path.join(out_base, f'sweep_{model_type}', f'run_{idx+1}')
                if 'filepaths' not in cfg_copy:
                    cfg_copy['filepaths'] = {}
                cfg_copy['filepaths']['out_dir'] = run_out

                cfg_run = OmegaConf.create(cfg_copy)

                print(f"Running sweep {idx+1}/{total}: {dict(zip(sweep_keys, combo))} -> {run_out}")
                if args.dry_run:
                    idx += 1
                    continue

                # run() will return a scalar metric when in HPC mode; otherwise None
                try:
                    run_result = run(cfg_run, quick=args.quick)
                    metric = run_result.get('validation_loss') if isinstance(run_result, dict) else run_result
                except Exception:
                    # If a single sweep job fails, log and continue to next combo
                    logging.getLogger(__name__).exception("Sweep run failed for combo %s", dict(zip(sweep_keys, combo)))
                    metric = None
                    run_result = None

                if isinstance(run_result, dict) and os.environ.get('HPC_RUN', '0') != '1':
                    label = model_type
                    if len(lists) > 0:
                        label = f"{model_type} " + ", ".join(
                            f"{k}={v}" for k, v in zip(sweep_keys, combo)
                        )
                    comparison_results[label] = run_result

                if os.environ.get('HPC_RUN', '0') == '1':
                    results.append({
                        'idx': idx + 1,
                        'combo': dict(zip(sweep_keys, combo)),
                        'out_dir': run_out,
                        'mse': metric,
                    })
                idx += 1

            # If HPC mode was requested, print top-5 runs by lowest validation MSE
            if os.environ.get('HPC_RUN', '0') == '1':
                # filter out failed runs (None mse)
                filtered = [r for r in results if r['mse'] is not None]
                filtered.sort(key=lambda r: r['mse'])
                print('\nTop 5 runs by validation MSE:')
                for i, r in enumerate(filtered[:5], 1):
                    print(f"{i}. mse={r['mse']:.6E} -> {r['combo']} -> outdir={r['out_dir']}")

    # Compare whenever there is more than one trained model, including several
    # sweep variants of a single architecture type. A single configuration gets
    # the same plots, with 95% intervals over the validation trajectories.
    single = len(comparison_results) == 1 and not args.quick
    if (
        (len(comparison_results) > 1 or single)
        and not args.dry_run
        and not args.generate_only
        and os.environ.get('HPC_RUN', '0') != '1'
    ):
        comparison_trajs = {
            "model_names": list(comparison_results),
            "model_results": comparison_results,
        }
        first_result = next(iter(comparison_results.values()))
        comparison_steps = int(base_cfg.plotting.validation_rollout)
        comparison_trajs["truth"] = first_result["truth"][:comparison_steps]
        comparison_trajs["grid"] = first_result["grid"]
        for model_name, result in comparison_results.items():
            comparison_trajs[f"pred_{model_name}"] = result["pred"][:comparison_steps]
            comparison_trajs[f"loss_rollout_{model_name}"] = result[
                "validation_loss_rollout"
            ]
            comparison_trajs[f"loss_name_{model_name}"] = result["loss_name"]
            comparison_trajs[f"loss_history_{model_name}"] = result["loss_history"]

        comparison_cfg = OmegaConf.create(OmegaConf.to_container(base_cfg, resolve=True))
        comparison_cfg.plotting.nsteps = comparison_steps
        comparison_cfg.plotting.plot = [
            "ke_comparison",
            "multi_loss",
            "loss_rollout",
            "correlation_rollout",
            "data_efficiency",
        ]
        if not single:  # these compare models with each other
            comparison_cfg.plotting.plot += [
                "complexity",
                "pareto_validation",
                "pareto_rollout_accuracy",
            ]
        # These draw a panel per model and layer, so are unreadable for big sweeps
        if len(comparison_results) <= MAX_PV_COMPARISON_MODELS:
            comparison_cfg.plotting.plot += ["pv_rollout", "pv_final_snapshot"]
        comparison_out = os.path.join(
            comparison_cfg.filepaths.out_dir,
            "model_comparison",
        )
        Plotter(
            comparison_cfg,
            trajectories=comparison_trajs,
            out_dir=comparison_out,
        ).plot()




if __name__ == "__main__":
    main()
     
