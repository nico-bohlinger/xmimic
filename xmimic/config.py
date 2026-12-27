"""All options of a run. The defaults are the configuration behind the published H100 results; every option is also a
command-line flag of train.py (``--name value``).

The algorithm block is BlinkMimic's PRESET[main] (pinned commit d264658) and should stay as it is for comparable results.
"""

from __future__ import annotations

import math

import argparse
import dataclasses

LAYOUTS = ("1GPU", "FP1", "FP", "AL", "ALP", "AWL", "AWLP", "AWLL")
GPUS_PER_LAYOUT = {"1GPU": 1, "FP1": 1, "FP": 2, "AL": 2, "ALP": 3, "AWL": 3, "AWLP": 4, "AWLL": 4}


@dataclasses.dataclass
class Config:
    # ---- algorithm (BlinkMimic PRESET[main])
    num_envs: int = 4096  # simulated worlds
    iterations: int = 3500
    buffer_steps: int = 1000  # replay buffer length in control steps (x num_envs transitions)
    # --utd 0.2 holds the target 0.4 min earlier on 4 L40S cards (AWLP) when the actor card idles (NablaEngine physics)
    utd: float = 0.4  # update-to-data ratio: 1 / utd collection steps per iteration on average (2, 3, 2, 3, ...)
    horizon: int = 32  # imagined steps per policy update (backpropagation through time)
    goal_frames: int = 10  # future reference frames in the policy's goal
    hist: int = 10  # observation history of the policy
    repeat_start_obs: int = 0  # replay the same noisy first observation in the padded history, as in collection
    wm_window: int = 8  # world-model loss: open-loop prediction over windows of this many steps
    wm_batches: int = 5  # world-model updates per iteration
    wm_batch: int = 2048
    pi_batch: int = 2048  # imagined rollouts per policy update
    horizon_late: str = ""  # "iteration,horizon,rollouts": from this iteration on the policy update uses this horizon and this pi_batch, e.g. "600,64,1024"
    lr: float = 4e-4
    wm_lr_mult: float = 1.0  # the world-model rate is lr x this (1.0 = the published recipe)
    wm_lr_end: float = 1.0  # linear decay of wm_lr_mult to wm_lr_mult * wm_lr_end over wm_decay_at..+wm_decay_len (1.0 = constant)
    wm_decay_at: int = 200
    wm_decay_len: int = 400
    critic_lr_mult: float = 1.0  # the critic rate is lr x this (1.0 = the published recipe)
    gamma: float = 0.99
    lam: float = 0.95
    action_noise: float = 0.1
    det_env_share: float = 0.0  # >0: first share of collection envs act deterministically (zero action noise)
    action_noise_end: float = -1.0  # >=0: linearly decay action_noise to this value over action_noise_decay_at..+len
    action_noise_decay_at: int = 200
    action_noise_decay_len: int = 400
    wspace_std: float = 0.0  # >0: PSSVF antithetic multiplicative uniform weight-space noise on dec[-1] during collection
    wspace_end: float = -1.0  # >=0: linearly decay wspace_std to this value over action_noise_decay_at..+len
    wspace_radial_cap: float = 0.50
    wspace_resample: int = 100
    critic_epochs: int = 5
    critic_minibatches: int = 4
    critic_rollouts: int = 0  # the critic learns from this many of the imagined rollouts of an update (0: all), evenly spaced over the batch
    wm_hidden: str = "1024,1024,1024"
    enc_hidden: str = "2048,1024,512,256"
    dec_hidden: str = "2048,1024,512,256"
    fail_reset: float = 0.3  # share of resets drawn near recent failures
    # ---- PROBE generation 9: the reset rule as options (defaults = the published program). The simulator reads them at
    #      trace time through the trainer's cfg, so the sweep engine can make them runtime inputs
    max_episode_steps: int = 500  # cap of a training episode in control steps
    ep_long_share: float = 0.0  # this share of the worlds keeps a cap of at least 500 steps when max_episode_steps is lower
    reset_uni: float = 0.5  # reset mixture: share of the uniform part ...
    reset_soft: float = 0.4  # ... and of the low-return softmax (the rest, 0.1, is the softmax's running average)
    reset_temp: float = 25.0  # sharpness of the softmax over the bin returns
    bin_ema: float = 0.8  # weight of the old value in the per-bin return average
    fail_decay: float = 0.999  # decay of the per-bin fall statistic per control step. MEASURED (census): with 0.999 the falls of
    #                            the first 100 iterations hold most of the failure share of the resets for the whole run
    ep_long_cap: int = 500  # the episode cap of the ep_long_share worlds (a large value: they play to the end of the clip)
    free_share: float = 0.0  # this share of the worlds (the last ones by index) starts on any second of motion, all equally likely, and plays until it falls or the clip ends. It reaches hard places with the errors of a long play, as the evaluation does
    soft_k: float = 0.0  # (SCALE_02): 0 = the published low-return part softmax(-25 G / Gmax). k > 0: softmax(k z),
    #                      z = (mean G - G) / std G over the start bins, cut at soft_zmax (the published part collapses onto one bin)
    soft_zmax: float = 3.0
    # ---- PROBE generation 10: source worlds (defaults = the published program)
    src_share: float = 0.0  # this share of the worlds (the last ones by index) resets ONLY near current falls and probe focus
    src_cap: int = 500  # the episode cap of the source worlds (they must reach the fall when max_episode_steps is low)
    fail_lead: int = 1  # the failure part resets 1..fail_lead bins before a fall (1 = the published rule, at most 10)
    prior_share: float = 0.0  # PRE: this share of the source worlds' resets goes near bins with a tilted reference root
    prior_r22: float = -0.3  # ... a bin counts when its lowest reference R22 (1 = upright, below 0 = inverted) is below this
    prior_lead: int = 6  # ... and the resets are spread over the bins 0..prior_lead before it (at most 10)
    def_share: float = 0.0  # ALGO: this share of the base resets goes to bins whose running step reward is below the mean
    def_pow: float = 1.0  # ... weight = (mean - bin reward)^def_pow
    def_clipw: float = 1.0  # ... x (1 / bins of the clip)^def_clipw (1 = the evaluator's measure: every clip weighs the same)
    # (label PRE: a mask from the reference motion alone, built in milliseconds): the learner draws a part of its
    # imagination starts and of its world-model windows from buffer transitions whose reference root is tilted now or within hard_lead frames
    hard_slots: float = 0.0  # static: this share of each batch MAY come from such frames (0 = the published sampler, bit for bit)
    hard_r22: float = 0.3  # static: a frame counts when the reference R22 (1 = upright) is below this within the next hard_lead frames
    hard_lead: int = 50  # static: frames of lead-in (50 = one second)
    hard_pi_p: float = 1.0  # runtime: chance that a hard candidate is preferred for an imagination start (0 = uniform again)
    hard_wm_p: float = 1.0  # runtime: the same for the world-model windows
    hard_follow: float = 0.0  # static: chance that a window candidate in a bin where the policy fails NOW is preferred like a hard frame (0 = off)
    hard_follow_pi: float = 0.0  # static: chance that an imagination-start candidate in a failing bin is preferred like a hard frame (0 = off)
    census: int = 0  # 1 (1GPU layout): log per-bin world-steps, terminations, timeouts, resets and the reset statistics
    pi_beta1: float = 0.9
    pi_mom: float = 0.95  # Muon momentum for policy hidden matrices (0.95 = published)
    wm_ema: float = 0.0  # > 0: imagination and the screen use a running average of the world model's weights (decay per iteration)
    wm_body: str = ""  # further inputs of the world model: heights, contacts, velocities of 23 body points and joint torques (body_features.py); h+pos+vel+near+nvel+pd = measured
    wm_mom: float = 0.95  # Muon momentum for world-model hidden matrices (0.95 = published)
    ns_steps: int = 5  # Muon Newton-Schulz iterations (5 = published; 3..4 faster)
    ns_polar: int = 0  # 1: Polar Express optimal per-step coefficients (faster orthogonalization in 3 steps)
    pi_normuon: int = 0  # 1: NorMuon per-column RMS equalization on policy hidden matrices
    wm_normuon: int = 0  # 1: NorMuon per-column RMS equalization on world-model hidden matrices
    critic_muon: int = 0  # 1: apply Muon (with ns_steps/ns_polar) to critic hidden matrices
    critic_normuon: int = 0  # 1: NorMuon per-column RMS equalization on critic hidden matrices (with critic_muon=1)
    critic_hidden: str = "256,128"  # critic MLP hidden widths
    critic_sym: int = 0  # 1: exact sagittal mirror invariance for the critic (xmimic/sym.py)
    critic_hlg: int = 0  # 1: HL-Gauss distributional critic over [-v_lim, v_lim]
    critic_hlg_atoms: int = 51
    critic_hlg_zero_init: int = 1  # 1: zero last-layer weights & center bias on E[V]=0
    critic_hlg_sigma: float = 0.75
    critic_hlg_vlim: float = 0.0  # 0 = MAX_STEP_REWARD / (1 - gamma)
    critic_vclip_sym: int = 0  # 1: symmetric clip(V, -v_lim, v_lim) instead of one-sided minimum(V, v_lim)
    pi_clip_value: float = 0.1  # elementwise policy-gradient clip
    pi_excursion: str = ""  # enc, dec or both. Alternate along the path from the live to the averaged policy.
    pi_excursion_at: int = 450
    pi_spread: int = 0  # 1 shuffle replay worlds, 2 stratify reference starts, 3 both
    pi_ema: float = 0.995  # weight average of the policy; the average is the deployed and evaluated policy
    pi_ema_warm: float = 0.0  # >0: EMA decay warm-up min(target, (1 + t) / (K + t)) after t policy updates (0: off)
    pi_ema_end: float = -1.0  # >=0 with pi_ema_ramp>0: linearly anneal EMA decay target from pi_ema to pi_ema_end
    pi_ema_ramp: int = 0  # policy updates over which EMA decay ramps linearly from pi_ema to pi_ema_end
    term_rot: float = 0.0  # a TRAINING-ONLY extra termination. A training episode and an imagined rollout also end
    #                        when the root rotation angle against the reference is above this many rad (0: off, the published rule).
    #                        The evaluator and the probe sweeps keep the published rule (height and tilt). WHY: jumps1_subject2 fails
    #                        its backward roll when the robot did not follow the turn on the floor 100 to 300 frames earlier, a miss
    #                        that the tilt and height rule cannot see (MEASURED: xmimic/roll_entry.py, 0 of 232 against 0.52).
    warmup_steps: int = 64  # collection steps before the first update
    warmup_wm_batches: int = 0  # >0: world-model gradient steps on the warmup buffer before iteration 1 (1GPU; 0: off)
    contact_reward: float = 0.25
    wm_mirror: float = 0.5  # share of each world-model batch mirrored left-right
    pi_lr_mult: float = 4.0  # policy LR multiplier until the decay trigger, then ramped down to pi_lr_end over lr_decay_len
    pi_lr_end: float = 1.0  # target policy LR multiplier at end of decay (1.0 = v3 default)
    pi_lr_cos: int = 0  # 1: cosine ramp from pi_lr_mult to pi_lr_end over lr_decay_len (0: linear)
    lr_decay_fix: int = 0  # 1: allow lr_decay_by to fire even when lr_decay_ret == 0 (fixes v3 dead-trigger bug)
    pi_wd: float = 0.0  # >0: decoupled weight decay on 2D policy weight matrices (MuonW/AdamW)
    lr_decay_interval: int = 0  # 0 preserves log_every. Use 50 to reproduce the short-run trigger window.
    lr_decay_ret: float = 0.75  # decay trigger: mean episode return of a decision window reaches this ...
    lr_decay_len: int = 300
    lr_decay_by: int = 1400  # ... or this iteration is reached
    lr_decay_iters: int = 250_000  # cosine LR schedule length
    # ---- evaluation-guided resets: probe sweeps of the averaged policy over all clips under evaluation conditions; the
    #      failures they find become a focus distribution for the training resets (BlinkMimic --eprobe_*)
    eprobe_share: float = 0.15  # share of resets drawn from the focus distribution (0 disables the probes)
    eprobe_tile: int = 300  # one probe world per tile of this many frames (1,489 worlds for the 40 clips)
    eprobe_lead_min: int = 200  # probes start a random lead before their tile
    eprobe_lead_max: int = 450
    eprobe_every: int = 125  # a sweep starts every this many iterations ...
    eprobe_start: int = 1000  # ... from this iteration on
    eprobe_win: int = 10  # failures spread over this many bins before them
    eprobe_decay: float = 0.7  # decay of the failure counts per sweep
    eprobe_async: int = 20  # 1GPU layout: sweep steps per training iteration while a sweep runs
    eprobe_trip: int = 0  # layouts with a prober: 1 = a sweep runs lead + tile steps (what the 1GPU layout's
    #                       in-loop sweep runs) in place of lead_max + tile. The steps that are cut record nothing.
    eprobe_catchup: int = 0  # layouts with a prober: 1 = a sweep that fell due while the prober was busy is not
    #                          skipped, it starts as soon as the prober is idle (ALGO: more sweeps on fast layouts).
    clock_prime: int = 0  # start-up work that upstream runs inside the training clock: 1 = build the run log
    #                       (its test vector, small eager programs) and compile the small rows / flat programs before the
    #                       clock (every layout but FP). 2 (1GPU, AL / ALP, AWL / AWLP) = also run the warm-up program once
    #                       (1GPU: and one iteration program) on a scratch copy before the clock
    #                       (Warp kernel loads, first CUDA graph capture) and touch the replica's memory on the world-model
    #                       card. The training itself is unchanged. The time is printed like the compile time.
    log_thread: int = 0  # AWL / AWLP: 1 = a logger thread reads and stacks the statistics of a log interval and
    #                      writes the row. Upstream does it on the main thread (about 1,300 eager calls per interval), which
    #                      stalls the learner dispatch. The logged values are the same.
    eprobe_lean: int = 0  # 1 = a probe sweep step skips the reward (forward kinematics and reference gathers).
    #                       A sweep reads only the termination, so its result is the same. All layouts.
    eprobe_relay: int = 0  # every layout (1GPU in-loop sweeps and the prober of the others): 1 = relay probes. At every sweep a probe goes on into the next tile
    #                        of its clip from the state it reached (no reset, no lead). The probe of a clip's last tile starts
    #                        the clip again from its first frame, a failed probe restarts on the reference at its new tile.
    #                        A sweep is eprobe_tile steps. The probes then play whole clips, as the evaluator does.
    # ---- run
    log_every: int = 50  # iterations per log line (and per compiled program on one GPU)
    ckpt_every: int = 100
    seed: int = 0
    motion_dir: str = "data/lafan1_g1"
    log_dir: str = "runs/xmimic"
    max_minutes: float = 0.0  # stop after this much training time (0: run all iterations)
    # ---- physics call (machinery, the same MuJoCo Warp step: xmimic/thin.py)
    phys_call: str = "mjx"  # mjx (reference: 4 MJX steps per control step) | thin (one direct MuJoCo Warp call per control step)
    phys_graph: str = "staged"  # thin: staged | staged_ex (graph on Warp's staging buffers, captured once) | warp (per address set)
    phys_fuse: int = 0  # thin: 1 = the three backward tree passes as one kernel each, 2 = also 9 launches per solver trip, 3 = also strided solver row kernels (2 and 3 need --phys_dense 0)
    phys_dense: int = 0  # thin: 1 = dense constraint Jacobian
    phys_cull: int = 0  # thin: 1 = same contacts, short narrow phase (box-against-plane filter, hull walk from a start table)
    # ---- layout and learner
    layout: str = "1GPU"  # 1GPU | FP1 | FP | AL | ALP | AWL | AWLP
    learner: str = "fast"  # fast (xmimic/fast.py) | reference (xmimic/algorithm.py): the same algorithm
    prober_gpu: int = -1  # FP1 / AL / AWL: GPU of the prober process (-1: GPU 0 for FP1, GPU 1 for AL and AWL)
    critic_offload: int = 1  # AWL / AWLP: run the critic fit on the world-model learner's GPU (one iteration older critic)
    learner_xla: str = "xla_gpu_command_buffer_scheduling_mode:CONCURRENT"  # XLA options of the learner programs only
    #                                                                          (AL, ALP, AWL, AWLP; 1GPU: its training program with NablaEngine), "key:value,..."
    # ---- network layers and normalization (the defaults are the published networks)
    pi_norm: str = "none"  # policy encoder and decoder: none | ln | rms | dyt on every hidden layer, ln1 | rms1 | dyt1 on the first only
    wm_norm: str = "ln"  # world model hidden layers: ln | rms | dyt | none (also ln1 | rms1 | dyt1)
    #                      "rms" learns as fast per iteration and costs less
    critic_norm: str = "none"
    pi_act: str = "elu"  # elu | silu | gelu | relu | mish | tanh
    wm_act: str = "silu"
    critic_act: str = "elu"
    pi_gclip: float = 0.0  # robust backward pass of the imagination. At every imagined step the cotangent that a rollout sends back through the step carry is clipped to pi_gclip times the batch median of its norm. 0 = off (published), 4 = measured
    gclip_mode: str = ""  # "" (= env XMIMIC_GCLIP_MODE or "median") | median | ffi | sort | bmed | rms | winsor
    pi_gam: float = 0.0  # the actor's own discount of the imagined rewards. 0 = gamma (published). 1.02 weighs deep imagined rewards more. The terminal value keeps gamma**H
    pi_cvar_beta: float = 0.0  # >0: Soft-CVaR temperature on standardized imagined return Jr (0: standard uniform mean)
    pi_cvar_alpha: float = 0.5  # blend weight of tail-focused softmax vs uniform mean when pi_cvar_beta > 0
    pi_out_gain: float = 0.01  # scale of the decoder's last weight matrix at the start
    pi_sym: int = 0  # 1 = the policy is exactly left-right equivariant by weight ties (xmimic/sym.py)
    wm_sym: int = 0  # 1 = the world model is exactly left-right equivariant (use it with --wm_mirror 0)
    z_dim: int = 32  # width of the goal encoding
    pi_skip: int = 0  # the decoder also reads this many of the next goal frames directly (normalized), beside the goal encoding
    pi_gate: int = 0  # n > 0: the first n hidden layers of the decoder are multiplied, unit by unit, by 1 + tanh(goal part of the decoder's input @ g); g starts at zero (leaf g of the layer, updated by Muon)
    pi_white: float = 0.0  # > 0: every policy matrix is updated in coordinates in which its past inputs are uncorrelated (second moment + pi_white x its mean eigenvalue); the length of the step stays that of Muon
    pi_white_in: int = 0  # 1: only the first layer of the encoder and of the decoder
    pi_white_every: int = 1  # updates between two refreshes of the second moments and their factors (the first 20 updates refresh every time)
    pi_white_mem: float = 0.98  # memory of the second moments, per update
    pi_body: int = 0  # 2: only the encoder's part, 3: only the decoder's, 1: both. Body coordinates for the policy (pi_body.py): points of the reference and of the robot, their errors and heights, as further inputs
    pi_history_muon: int = 0  # 1: double the contrasts between past observations on the decoder's input update
    pi_temporal_adam: int = 0  # 1: separate Adam moments for temporal modes of policy inputs
    pi_muon_in: int = 0  # 1: include policy input weight matrices (i == 0) in Muon (excluded from block-sym NS; post-projected if pi_sym)
    wm_muon_in: int = 0  # 1: include world-model input weight matrix (i == 0) in Muon (excluded from block-sym NS; post-projected if wm_sym)
    wm_unit: int = 0  # 1: after every step project the world model's Muon matrices back to their start Frobenius norm
    wm_low_share: float = 0.0  # chance that a world-model window prefers a start near the ground (root below 0.5 m, the first of 32 draws); 0.3 = measured
    wm_far_share: float = 0.0  # the same for starts whose state has drifted from its reference frame, beyond the start of the penalty near the fall limits (0.08 m or 0.10 tilt)
    wm_low_w: float = 0.0  # >0: extra loss weight for near-ground transitions in wm_loss (0: uniform)
    wm_low_z: float = 0.55  # root-height threshold (m) for near-ground wm_loss reweighting
    pi_unit: int = 0  # the same for the policy's Muon matrices
    # ---- simulation and memory
    physics: str = "mjwarp"  # mjwarp (MJX, MuJoCo Warp: the reference) | nabla (NablaEngine forest engine, training sim only)
    nabla_iters: int = 100  # nabla: Newton iteration cap per substep (the model's own cap)
    nabla_hull: int = 0  # nabla: 1 = start tables for the plane-versus-mesh hull walk (xmimic/nabla_fast.py, same end vertex but for ties)
    nabla_defer: int = 1  # nabla: 0 = -DCV_DEFER=0, the mesh pairs inside k_pre (bitwise the same, pays only with --nabla_hull 1)
    nabla_defs: str = ""  # nabla: more -D options of the forward unit, comma separated (H200: SPLIT_POST_MINB=16, bitwise the same)
    probe_physics: str = "mjwarp"  # mjwarp | nabla: physics of the probe sweeps (evaluation conditions: no CoM offset,
    #                                friction 1, where NablaEngine equals MuJoCo at float32 level)
    njmax: int = 256  # MuJoCo Warp constraint rows per world (BlinkMimic: 500; 256 overflows a few times per run)
    imag_remat: str = "none"  # none | dots | full: recompute imagination activations in the backward pass to save memory
    # ---- opt-in sim2real and shaping (all default 0 / "default" = zero overhead on headline benchmarks)
    trust_xml: int = 0  # 1: keep scene.xml parameters without checking/overwriting from meta["exact"]
    sim2real: int = 0  # 1: enable hardware-ready preset (obs_mode=tilt, settled_starts=1, delay 0-40 ms, speed_limit=1, dr_pd=0.15, smoothness + self-col)
    obs_mode: str = "default"  # default (BlinkMimic global-yaw ref ori) | tilt (yaw-cancelled IMU-only tracking, zero mocap/odometry)
    settled_starts: int = 0  # 1: initialize a_prev = (q - default_q - dq0) / alpha on reset (removes step-0 handover impulse)
    delay_max_substeps: int = 0  # >0: substep-exact action delay U{0..N} substeps (8 = 0..40 ms) + differentiable substep-averaged delay in WM/BPTT
    speed_limit: int = 0  # 1: asymmetric DC motor torque-speed curve (rolls off motoring torque, preserves full regenerative braking)
    dr_pd: float = 0.0  # >0: per-episode kp/kd randomization U[1-d, 1+d] + true floor+robot friction randomization [0.4, 1.25]
    track_dense: float = 0.0  # >0: pseudo-Huber dense body/root tracking aid in imagination
    td_fade_it: int = 0  # >0: linearly fade track_dense from 1 to 0 over the first td_fade_it policy updates (0: constant)
    w_q_track: float = 0.0  # >0: direct joint-position tracking exp(-mean((q - ref_q)^2) / 0.25) in imagination
    w_action_jerk: float = 0.0  # <0: 2nd-order action smoothness sum((a_t - 2 a_{t-1} + a_{t-2})^2) in imagination
    w_qacc: float = 0.0  # <0: joint velocity-delta (accel) penalty sum((qd_t - qd_{t-1})^2) in imagination
    w_torque_lim: float = 0.0  # <0: pre-clip torque-near-limit penalty sum(relu(|tau|/effort - 0.85)^2) in imagination
    w_self_col: float = 0.0  # <0: differentiable JAX FK non-adjacent body-sphere self-collision penalty in imagination
    # ---- zero-overhead stability & accuracy options (all default 0 = bitwise unchanged)
    critic_vmax: int = 0  # 1: clamp critic bootstrap & GAE targets to MAX_STEP_REWARD/(1-gamma) and skip critic fit on non-finite actor grad
    reset_keep_sq: int = 0  # 1: effort-squared rehearsal memory (soft^2 instead of soft) in reset mixture
    wm_huber: float = 0.0  # >0: pseudo-Huber delta in wm_loss (0 = MSE; dampens rare contact-spike outliers)
    wm_step_gamma: float = 1.0  # geometric weight wm_step_gamma**j across wm_window steps (1.0 = uniform)
    wm_strapdown: int = 0  # 1: singularity-free SO(3) body-frame strapdown world model (policy obs/goal untouched)
    st_term: int = 0  # 1: straight-through forward-sharp / backward-smooth sigmoid in mdp.soft_termination
    st_term_sharp: float = 0.25  # forward temp / backward temp ratio for st_term=1
    pi_term_credit: int = 1  # 0: stop_gradient(d) in imagined actor return (critic still sees d)
    # ---- v5 options (all default 0 / "median" = bitwise unchanged v1..v4 behavior)
    cot_clip: float = 0.0  # >0: per-sample action-cotangent clip multiplier kappa inside imagine
    cot_clip_mode: str = "median"  # median | rms | bmed | winsor
    term_pen: float = 0.0  # >0: smooth quadratic height/tilt termination-margin penalty weight in actor reward
    soft_tilt: int = 0  # 1: --soft_height_horizon softens the tilt cost in the same way
    lag_starts: float = 0.0  # share of the replayed rollout starts that lie --lag_lead steps before a state in which the robot is more than 6 cm lower than the reference, late in an episode. It learns to catch up again while it is still easy
    lag_lead: int = 16
    reset_push: float = 0.0  # share of the resets, and of the imagined rollouts that begin on the reference, that begin as after a push: with changed speeds of the root and the joints (sim.PUSH)
    reset_push_pi: float = -1.0  # the same share for the imagined rollouts that begin on the reference alone (0: only the real resets are changed); -1: as --reset_push
    reset_push_size: float = 1.0  # the largest change of --reset_push, in units of sim.PUSH
    reset_push_rising: float = -1.0  # the share of --reset_push for starts in which the reference rises, now or soon (sim.RISING); --reset_push is then the share of all others. -1: the same share everywhere
    pi_velocity: int = 0  # enlarge replay velocity errors in a quarter of the starts (1 root, 2 joint, 3 both, 4 shrink both, 5 both in the last quarter, away from --lag_starts)
    soft_height_horizon: int = 0  # minimum horizon for a softer height cost inside the fall limit (0 disables it)
    wm_val_consist: float = 0.0  # >0: value-consistency MSE between V(S_hat) and V(S_true) in WM loss (1GPU)
    wm_val_grad_w: float = 0.0  # >0: |dV/dx| importance weighting of WM state error (1GPU)
    # ---- v6 BONES-SEED / MimicNow parity options (all default off = bitwise unchanged v1..v5 behavior)
    bones_store: str = ""  # path to the verified g1_50hz_129514 store (loads 166 B/frame CompactMotion)
    bones_clip_list: str = ""  # must stay empty for the author benchmark
    bones_limit: int = 0  # must stay zero for the author benchmark
    full_sc: int = 0  # 1: compile robot with contype=1 + 7 welded excludes (exact 402 MimicNow self-collision pairs)
    sc_start_sec: float = 0.0  # Physics Curriculum ablation hook (0.0 = full SC from t=0)
    newton_contacts: int = 0  # 1: contacts as in MimicNow's simulator (newton_contacts.py: hulls of 64 vertices, one contact per pair of meshes)
    joint_torque_limit: int = 0  # 1: torque limit at the joints only, as in MimicNow's simulator (the motors keep their damping at the limit)
    train_friction: float = -1.0  # >=0: override ground + robot training friction (0.3 for MimicNow parity)
    action_prior_rho: float = 0.0  # 0.0 = XMimic q_ref; 0.25 = MimicNow q_ref + 0.25*(kd/kp)*qd_ref
    p_init_gap: float = 0.0  # >0 (e.g. 0.01): P_init leg separation on frame==0 resets via gap_nets.npz
    gap_nets_path: str = ""  # default: assets/g1/gap_nets.npz when gap nets enabled
    leg_gap_lead: float = 0.0  # extrapolate a closing leg gap this many control frames
    body_gap_lead: float = 0.0  # independently extrapolate non-leg gaps
    leg_gap_w: float = 0.0  # MimicNow LegClearance penalty weight (1.0 in MimicNow)
    leg_gap_margin: float = 0.05
    leg_gap_ref_cap: int = 0  # 1: cap LegClearance target at clip(leg_gap(q_ref), leg_gap_floor, leg_gap_margin)
    leg_gap_floor: float = 0.01
    critic_term_pen: int = 0  # 1: the critic's reward contains the penalty near the fall limits (--term_pen), so that it also counts after the imagined steps
    critic_gap_pen: int = 0  # 1: apply leg/body gap & term_pen before r_crit = stop_gradient(r) for critic GAE
    body_gap_w: float = 0.0  # MimicNow Admissibility penalty weight (0.1 in MimicNow)
    body_gap_margin: float = 0.01
    body_gap_floor: float = 0.01
    gap_stride: int = 1  # >1: evaluate gap nets every gap_stride imagined steps (scaled by gap_stride)
    wm_screen_path: str = ""  # optional override path to tools/bones_screen.py
    skip_r22: int = 0  # 1: skip unconditional r22min bin scan (auto-on when bones_store != "")
    fix_terminal_boot: int = 0  # 1: use emitted S_all[-1] for both bootstrap paths
    body_every: int = 1  # nabla: 2 or 4: contacts between bodies are searched in every 2nd or 4th physics step, and move with the bodies in between; 0: never (training only)
    body_margin: int = 0  # --body_every 2, 4: the search also hands over pairs of bodies closer than this many mm, which can touch before the next search
    nabla_max_contacts: int = 0  # 0 = auto (64 foot-only, 128 full_sc)
    nabla_max_rows: int = 0  # 0 = auto (320 foot-only, 576 full_sc)
    # ---- v6 BONES-SEED O(1) curriculum + screen.py + StartMemory (all default 0/off = bitwise unchanged)
    bones_curriculum: int = 0  # 1: pool+Thompson review; 2: xmimic/practice.py per-clip + family prior + calibrated screen
    practice_share: float = 0.4
    practice_size: float = 1.0
    practice_risk: float = 1.0
    practice_ascent_share: float = 0.0  # extra share of starts in motions that rise from a low pose
    practice_low_end_share: float = 0.0  # extra share of starts in motions whose last 32 frames stay below 45 cm
    practice_deep_share: float = 0.0  # share of all starts for clips whose first frame lies deep in the floor (the simulator throws the robot up there)
    practice_deep: float = 0.10  # how deep in metres
    practice_margin_power: int = 0  # successful episodes contribute half the peak error fraction to this power
    practice_decay: float = 0.9995
    practice_clip_prior: float = 1.0
    practice_repeat: float = 0.0  # >0: cap each clip's practice prob at repeat / N (overflow back to uniform; 0: uncapped)
    practice_next: str = ""  # optional later phases "iteration,share,risk,size", e.g. "700,0.4,3,0.5;900,0,3,0.5"
    practice_screen_at: str = ""  # optional comma-separated update numbers in place of wall time
    practice_screen_sec: float = 0.0  # screen pass interval (s) from review_min_sec on when bones_curriculum=2 (0: never)
    practice_screen_short: int = 0  # 1: the passes after the first one play the worst fifth so far and a random twentieth of the others; 2: and the first one a tenth of every family and all of the suspicious families
    practice_screen_fresh: int = 0  # 1: the first pass replaces the falls that the practice rule has booked so far (those of a beginner) instead of adding to them
    practice_watch_every: int = 0  # iterations between two short passes over the worst spots of the riskiest clips (0: never)
    practice_even: float = 0.0  # >0: from the first screen on, practice starts go in equal parts to this share of the library, the clips with the highest scores of all screens so far
    practice_moments: str = ""  # "0:0.3,1200:0.2": from iteration 0 on 30 % of all starts, from 1,200 on 20 %, lie shortly before a moment of the kinds at which policies fall most (moment_kinds.py; needs no screen)
    practice_moment_tail: int = 0  # so many control steps after the end of a stretch on the floor or near it still belong to that moment: robots also fall on their way up, long after the last contact
    practice_postures: str = ""  # the same for starts spread evenly over the postures of the library, however rare (postures.py; needs no screen); both shares together at most 1
    practice_real_at: str = ""  # iterations ("1200" or "1200,1450") at which the clips with the highest scores of the screens play once in the real simulator
    practice_real_rare: int = 0  # 1: the clips with the rarest postures play there (the list of --practice_postures), one of every mirrored pair for both; this needs no screen. 2: in later passes those with the most moments of --practice_moments that have not played yet
    practice_real_all: int = 0  # 1: every clip with a moment of --practice_moments plays there, one of every mirrored pair, until 30 control steps after its last moment. Each world plays several clips in a row; this needs no screen, and --practice_real_clips does not count
    practice_real_kinds: str = ""  # "1,2,3": --practice_real_all plays both clips of every mirrored pair that has a moment of these kinds (its numbers in the list of moments) and no others, because the simulator, unlike the networks, does not treat mirror images alike
    practice_real_min_steps: int = 0  # minimum total duration of marked motion for the practice pass. Deep starts always qualify.
    practice_real_part: float = 1.0  # share of the played control steps of that pass that stays, e.g. .9. The mirrored pairs are ranked by three numbers of the reference motion alone, never by falls: the peak of its roll and pitch speed (five-frame mean) and the control steps of its moments, both high first, and the steps the pair takes, few first. The three ranks are added with equal weight. The same pairs stay out in every run, so a weakness there is not seen. Needs tip_speed.npy in --bones_store
    practice_real_mirrors: int = 0  # 1: a mirrored clip of at most 600 steps plays only if its original fell or reached a margin of .16, and a world that is free takes the next clip of all
    practice_real_floor_tail: int = 30  # keep playing this many steps past a floor or low moment, within the clip and pass limits
    pi_hold: float = 0.0  # after a pass in the real simulator: weight, in the loss of the policy, of the mean squared distance (in units of --action_noise) between its actions and those of the averaged policy that played there, on replayed observations of the clips that are not in the practice list
    pi_hold_batch: int = 2048  # how many observations
    pi_offset_share: float = 0.0  # share of the imagined rollouts whose actions carry random offsets, each held for 8, 12 or 16 steps, three in a row (pull.py; only in programs with at least 48 imagined steps). The policy's gradient then sees more than the closest surroundings of its action
    pi_offset_where: int = 0  # 0: only rollouts that start on a clip of the list of --practice_real_at. 1: any rollout
    pi_offset_size: float = 1.0  # standard deviation of these offsets, in units of the action
    pi_pull: float = 0.0  # >0: search a way out where the imagined policy falls (pull.py; only in programs with at least 48 imagined steps). Weight, in the loss of the policy, of the mean squared distance between its actions and those of the best rollout with held random offsets
    pi_pull_where: int = 0  # 0: only shortly before a fall that --practice_real_at saw. 1: wherever a rollout falls that starts close to the reference
    pi_pull_starts: int = 8  # at most so many starts per policy update
    pi_pull_tries: int = 32  # rollouts from each of them, forward only, the first one without an offset
    pi_pull_size: float = 1.0  # standard deviation of the offsets, in units of the action
    pi_pull_cap: float = 0.0  # >0: the pull's gradient is at most so many times as long as the ordinary one
    practice_real_clips: int = 4096  # how many clips play there (at most num_envs)
    practice_real_steps: int = 600  # control steps after which such a play ends (--practice_real_all: that of a clip, not of the world)
    practice_real_share: float = 0.1  # share of all starts from then on for the clips that fell there
    practice_real_lead: str = ""  # "75,145": these starts lie that many control steps before the clip's fall, those of imagined rollouts 0 to 145 (empty: half on the first frame, half anywhere)
    practice_real_aim: int = 0  # with --practice_real_lead: the starts count back from this many control steps after the fall, for falls after step 32 and at most from the end of the clip
    practice_real_from_avg: int = 0  # 1: after the pass the policy goes on from its average, which played there, with the state of its optimiser. The last weights may have lost clips that the average still holds
    practice_first_pose: int = 0  # 1: from the first pass on, a start on the first frame of a clip whose legs touch there begins with the legs apart, as in the pass and in the evaluation. The noise of a reset spares the leg joints of these starts
    practice_real_near: float = 1.0  # below 1: also for clips that came this close to a fall there (1: the limit), with a weight that grows to that of a fall
    practice_real_close: str = ""  # "64,32": also for the 64 passing clips that came closest to a fall later than 32 control steps, one of every mirrored pair. They share a third of this practice
    practice_real_by_margin: float = 0.0  # e.g. .3: the falls and the clips of --practice_real_close share their part of this practice by ((margin - .3) / .7)^2, 1 for a fall, instead of two thirds for the falls. Every other clip of the list keeps its share
    practice_real_body: int = 0  # extra passing takes with the largest body error, sharing half the near-miss weight
    practice_real_arms: int = 0  # so many clips with the fastest arm swings that are not in the list join it, played or not. They take 3/26 of the starts of the near misses, whose number it must divide. Needs arm_speed.npy in --bones_store
    practice_real_second: str = ""  # "950,600": a second look at this iteration with at most so many control steps per world, about 2.2 ms each. The pass of --practice_real_all plays again for the clips of the list, those with the largest body errors and some that --practice_real_min_steps left out. Only the list changes
    practice_imagined_lead: str = ""  # "24,72": imagined rollouts start that many control steps before a risky moment or a posture, close enough to reach it (empty: 0 to 145)
    practice_fail_lead: int = 0  # >0: localize 45% of practiced starts [lead/2 .. lead+25] frames before clip fail_off
    practice_buf_slots: float = 0.0  # >0: Gumbel-risk-prioritized share of WM windows and imagination starts on 1GPU
    pi_ref_share: float = 0.0  # share of the imagined rollouts that begin on the reference (practice rule, reset noise) instead of a replayed state
    pi_fall_share: float = 0.0  # share of the imagined rollouts (of pi_batch) that begin 4 to 48 steps before a real fall in the buffer; 0.125 = measured
    pi_fall_repeat: float = 8.0  # with pi_fall_share: at most this many of them per fall in the buffer, so that the last few falls do not fill the slots
    pi_fall_extra: int = 0  # this many fall starts on top of pi_batch (the batch then has pi_batch + pi_fall_extra rollouts); 128 = measured
    pi_fall_fade: str = ""  # START,LENGTH in policy updates: the number of fall starts is full until START and falls linearly to 0 at START + LENGTH; their slots go back to ordinary replayed starts. "": never
    pi_fall_grad_ratio: float = 0.0  # >0 (e.g. 0.3): scale fall-start policy gradient norm to this ratio of non-fall gradient norm
    bones_categories: str = ""
    review_start_sec: float = 180.0
    review_min_sec: float = 45.0
    review_start_ret: float = 0.85
    review_share: float = 0.60
    review_carried_share: float = 0.25
    review_pool_cap: int = 8192
    screen_every_sec: float = 45.0
    screen_lead_frames: int = 150
    start_mem_cap: int = 16384

    # Unified 4-GPU and LAFAN1 options (from xmimic_v6_q59r / xmimic_v6_q57_lafan)
    wm_excursion: float = 0.0  # fraction of the distance from the averaged model to the live model
    wm_excursion_at: int = 450
    pi_in_polar: int = 0  # 1: 5-Polar+1-NS+2-ExactQuintic on enc[0]/dec[0] only; 2: 5-Polar+2-NS+2-ExactQuintic
    pi_in_blocks: int = 0  # split mirror-tied input updates into two signed blocks for FP16 polar iteration
    pi_res: int = 0  # 1: every hidden layer of the decoder after the first adds its input, folded to its width (no new weights)
    practice_deep_first: int = 0  # 1: collect the first frame of a deep start every time. Imagination still varies the frame.
    practice_real_also: str = ""  # optional extra comma-separated iterations (backward compatibility; requires --practice_real_at)
    practice_real_top: int = 0  # give a third of real practice to this many passing clips closest to a fall
    practice_real_cap: float = 0.0  # >0: cap per-clip probability in real_pass (returns excess to regular mix)
    practice_real_min_step: int = 0  # >0: in top_weights, only pick passing clips whose peak occurred strictly after this step
    practice_real_dedup: int = 0  # 1: in top_weights, at most one passing top-K clip per twin mirror pair (skipping mirrors of failures)
    practice_real_imag_lead: str = ""  # optional "low,high" control steps for imagined starts before measured real-pass peaks ("": [0, real_lead[1]])
    practice_real_mode: str = ""  # "": legacy; "distinct": deduplicate mirrors; "moments": all marked non-mirror clips (<=practice_real_steps, last+30); "moments+wm": pad spare chunk slots with WM-ranked unmarked clips
    practice_real_multi_gpu: int = 0  # 1: shard chunked RealPass across Screen.library devices concurrently
    practice_real_close_mode: str = "even"  # even | prop | prop2 | margin (top-K close weighting; margin removes fall-vs-close cliff while preserving body/arms mass)
    practice_moment_path: str = ""  # path to uint8 per-frame moment marks (kinds.npy, 0=none, 1..6=moment kinds)
    practice_moment_share: float = 0.0  # share of all starts drawn before marked moments from iteration 0
    practice_moment_lead: str = "75,145"  # control steps before anchor frame (imagined starts cover [0, high])
    practice_moment_imag_lead: str = ""  # optional "low,high" control steps for imagined starts before moment anchors ("": [0, moment_lead[1]])
    practice_moment_weights: str = "10,6,18,29,1,15"  # 6 nonnegative kind weights for kinds 1..6 (default: 4-card empirical shares)
    practice_posture_path: str = ""  # path to int32 (K, 4) rare-posture visits (postures.npy: posture, clip, first_step, last_step)
    practice_posture_share: float = 0.0  # share of all starts spread evenly over rare postures from iteration 0
    pi_lag_lead: int = -1  # start some imagined rollouts this many steps before the pelvis lags behind in height (-1 disables)
    pi_lag_share: float = 0.0  # >0: share of ordinary replay slots using before_height_deficit (0 keeps 1/32 when pi_lag_lead >= 0)
    ens_members: int = 1  # AWLL-Ens: number of independent policy+critic members (1 = standard, 2 or 4 = zero-sync multi-policy)
    ens_collect: str = "mean"  # AWLL-Ens actor action mode: "mean" (average actions), "split" (strided), or "split_contig" (contiguous)
    real_vel_kick: float = 0.0  # >0: fraction of real sim resets getting bounded velocity perturbation (std 0.35 m/s, 0.69, 0.87 rad/s)
    imag_vel_kick: float = 0.0  # >0: fraction of imagined reference_starts getting bounded velocity perturbation (std 0.35 m/s, 0.69, 0.87 rad/s)
    vel_kick_scale: float = 1.0  # >0: multiplier on reset/imagined velocity kick magnitudes (std 0.35/0.69/0.87 * scale)
    vel_kick_rise: float = 0.0  # >0: kick 100% of resets/imagined starts whose clean ref root_vz > vel_kick_rise (m/s)
    pi_hold_off: float = 0.0  # >0: fraction of imagined ref starts receiving a detached uniform [-1,1] action offset held 8..16 steps
    pi_hold_scale: float = 1.0  # >0: amplitude of pi_hold_off uniform action offset [-scale, scale]
    pi_white_parity: int = 0  # use signed-block Cholesky for the policy input polar iterations
    pi_body_stencil: int = 0  # decoder-only imagination: stream the height minimum over fixed offsets in the goal


    @property
    def pi_rows(self):
        """Imagined rollouts per policy update."""
        return self.pi_batch + self.pi_fall_extra

    @property
    def fall_slots(self):
        """Those of them that begin before a real fall (as long as pi_fall_fade does not lower the number)."""
        return round(self.pi_fall_share * self.pi_batch) + self.pi_fall_extra

    def late_horizon(self) -> tuple[int, int, int] | None:
        """--horizon_late as (iteration, horizon, rollouts), None without the option."""
        if not self.horizon_late:
            return None
        try:
            at, horizon, rollouts = map(int, self.horizon_late.split(","))
        except ValueError as exc:
            raise ValueError('--horizon_late expects iteration,horizon,rollouts, such as "600,64,1024"') from exc
        if self.layout != "1GPU" or min(at, horizon, rollouts) <= 0 or at % self.log_every:
            raise ValueError("--horizon_late needs --layout 1GPU, three positive numbers and an iteration that is a multiple of --log_every")
        return at, horizon, rollouts

    def fall_fade(self):
        """--pi_fall_fade as (start, length)."""
        try:
            start, length = map(int, self.pi_fall_fade.split(","))
        except ValueError as exc:
            raise ValueError("--pi_fall_fade expects START,LENGTH") from exc
        if start < 0 or length <= 0:
            raise ValueError("--pi_fall_fade needs START >= 0 and LENGTH > 0")
        return start, length

    @property
    def practice_screen_enabled(self) -> bool:
        return bool(self.practice_screen_at) or self.practice_screen_sec > 0

    def practice_updates(self) -> tuple[int, ...]:
        """Validate the host schedule before the first compile."""
        if not self.practice_screen_at:
            return ()
        if self.bones_curriculum != 2 or self.layout not in ("1GPU", "AWLL"):
            raise ValueError("--practice_screen_at needs curriculum 2 on 1GPU or AWLL")
        if self.practice_screen_sec != 0:
            raise ValueError("Choose either --practice_screen_at or --practice_screen_sec")
        if self.log_every <= 0 or (self.layout == "AWLL" and self.log_every % 2):
            raise ValueError("Fixed screens need a positive log interval, even on AWLL")
        try:
            steps = tuple(int(k) for k in self.practice_screen_at.split(","))
        except ValueError as exc:
            raise ValueError("--practice_screen_at expects comma-separated update numbers") from exc
        if steps != tuple(sorted(set(steps))) or any(k <= 0 or k % self.log_every for k in steps):
            raise ValueError("Screen updates must increase strictly and align with --log_every")
        return steps

    def real_passes(self) -> tuple[int, ...]:
        """The iterations of the passes in the real simulator."""
        try:
            return tuple(int(k) for k in self.practice_real_at.split(",")) if self.practice_real_at else ()
        except ValueError as exc:
            raise ValueError("--practice_real_at expects comma-separated update numbers") from exc

    def real_second(self) -> tuple[int, int]:
        """--practice_real_second as (iteration, control steps per world), (-1, 0) without the option."""
        if not self.practice_real_second:
            return -1, 0
        try:
            at, budget = (int(k) for k in self.practice_real_second.split(","))
        except ValueError as exc:
            raise ValueError("--practice_real_second expects an iteration and a number of control steps, such as 950,600") from exc
        return at, budget

    @property
    def real_alone(self) -> bool:
        """The passes in the real simulator choose their clips without a screen."""
        return self.practice_real_rare > 0 or self.practice_real_all > 0

    def real_kinds(self) -> tuple[int, ...]:
        """The kinds of --practice_real_kinds."""
        try:
            return tuple(int(k) for k in self.practice_real_kinds.split(",")) if self.practice_real_kinds else ()
        except ValueError as exc:
            raise ValueError("--practice_real_kinds expects comma-separated numbers, such as 1,2,3") from exc

    def real_lead(self) -> tuple[int, int]:
        """Least and greatest distance of a start from the fall, (0, 0) without the option."""
        try:
            low, high = (int(k) for k in self.practice_real_lead.split(",")) if self.practice_real_lead else (0, 0)
        except ValueError as exc:
            raise ValueError("--practice_real_lead expects two numbers of control steps, such as 75,145") from exc
        if self.practice_real_lead and not 0 <= low < high:
            raise ValueError("--practice_real_lead needs 0 <= least < greatest")
        return low, high

    def real_close(self) -> tuple[int, int]:
        """--practice_real_close as (clips, control steps), (0, 0) without the option."""
        if not self.practice_real_close:
            return 0, 0
        try:
            count, after = (int(k) for k in self.practice_real_close.split(","))
        except ValueError as exc:
            raise ValueError("--practice_real_close expects a number of clips and of control steps, such as 64,32") from exc
        if count <= 0 or after < 0 or not self.practice_real_at or self.practice_real_near < 1:
            raise ValueError("--practice_real_close needs a positive number of clips and --practice_real_at, without --practice_real_near")
        return count, after

    def imagined_lead(self) -> tuple[int, int] | None:
        """--practice_imagined_lead as (least, greatest), None without the option."""
        if not self.practice_imagined_lead:
            return None
        try:
            low, high = (int(k) for k in self.practice_imagined_lead.split(","))
        except ValueError as exc:
            raise ValueError("--practice_imagined_lead expects two numbers of control steps, such as 24,72") from exc
        if not 0 <= low < high or not (self.practice_moments or self.practice_postures):
            raise ValueError("--practice_imagined_lead needs 0 <= least < greatest and --practice_moments or --practice_postures")
        return low, high

    def start_phases(self, name: str) -> tuple[tuple[int, float], ...]:
        """((iteration, share), ...) of --practice_moments ("moment") or --practice_postures ("posture")."""
        flag = f"practice_{name}s"
        text = getattr(self, flag)
        try:
            phases = tuple((int(at), float(share)) for at, share in (p.split(":") for p in text.split(","))) if text else ()
        except ValueError as exc:
            raise ValueError(f'--{flag} expects iteration:share pairs, such as "0:0.3,1200:0.2"') from exc
        at = [p[0] for p in phases]
        if at != sorted(set(at)) or len(at) > 4 or any(k < 0 for k in at) or any(not 0 <= p[1] <= 1 for p in phases):
            raise ValueError(f"--{flag} needs at most four growing iterations and shares in [0, 1]")
        return phases

    def practice_due(self, iteration: int, elapsed: float, last: float) -> bool:
        """Screen once before the next collection, after the indicated update."""
        if self.practice_screen_at:
            return iteration in self.practice_updates()
        return self.practice_screen_sec > 0 and elapsed >= max(self.review_min_sec, last + self.practice_screen_sec)

    def screen_due(self, iteration: int, elapsed: float, last: float, last_it: int) -> str:
        """Which pass of the world-model screen comes before the next collection: "full", "first", "again", "watch" or none.
        ``last``: time of the last pass that was no watch pass, ``last_it``: iteration of the last pass of any kind (-1: none yet)."""
        if self.practice_due(iteration, elapsed, last):
            return "again" if self.practice_screen_short and last_it >= 0 else "first" if self.practice_screen_short == 2 else "full"
        return "watch" if 0 < self.practice_watch_every <= iteration - last_it and last_it >= 0 else ""

    def real_imag_lead(self) -> tuple[int, int] | None:
        """Optional (low, high) lead range for imagined starts before measured real-pass peaks."""
        if not self.practice_real_imag_lead:
            return None
        try:
            low, high = (int(k.strip()) for k in self.practice_real_imag_lead.split(","))
        except ValueError as exc:
            raise ValueError("--practice_real_imag_lead expects two numbers of control steps, such as 4,32") from exc
        if not 0 <= low <= high:
            raise ValueError("--practice_real_imag_lead needs 0 <= least <= greatest")
        return low, high


    def moment_lead(self) -> tuple[int, int]:
        """Least and greatest control steps before a moment anchor."""
        try:
            low, high = (int(k.strip()) for k in self.practice_moment_lead.split(","))
        except ValueError as exc:
            raise ValueError("--practice_moment_lead expects two numbers of control steps, such as 75,145") from exc
        if not 0 <= low <= high:
            raise ValueError("--practice_moment_lead needs 0 <= least <= greatest")
        return low, high


    def moment_imag_lead(self) -> tuple[int, int] | None:
        """Optional (low, high) lead range for imagined starts before moment anchors."""
        if not self.practice_moment_imag_lead:
            return None
        try:
            low, high = (int(k.strip()) for k in self.practice_moment_imag_lead.split(","))
        except ValueError as exc:
            raise ValueError("--practice_moment_imag_lead expects two numbers of control steps, such as 24,72") from exc
        if not 0 <= low <= high:
            raise ValueError("--practice_moment_imag_lead needs 0 <= least <= greatest")
        return low, high


    def moment_weights(self) -> tuple[float, ...]:
        """Six or seven nonnegative weights for moment kinds 1..6 (or 1..7)."""
        try:
            vals = tuple(float(k.strip()) for k in self.practice_moment_weights.split(","))
        except ValueError as exc:
            raise ValueError("--practice_moment_weights expects 6 or 7 comma-separated nonnegative numbers") from exc
        if len(vals) not in (6, 7) or any((not math.isfinite(v)) or v < 0 for v in vals) or sum(vals) <= 0:
            raise ValueError("--practice_moment_weights needs 6 or 7 finite nonnegative numbers with positive sum")
        return vals


    def kick_settings(self) -> dict[str, float]:
        """Pass noise levels through the same inputs as the sampling weights."""
        if (self.bones_curriculum != 2 or not self.bones_store or self.layout != "AWLL"
                or self.physics != "nabla" or self.learner != "fast" or self.ens_members != 1
                or self.eprobe_share > 0 or self.real_vel_kick <= 0 or self.imag_vel_kick <= 0):
            return {}
        return dict(real_vel_kick=self.real_vel_kick, imag_vel_kick=self.imag_vel_kick, vel_kick_scale=self.vel_kick_scale)


    @property
    def gpus(self) -> int:
        return GPUS_PER_LAYOUT[self.layout]


SIM2REAL_DEFAULTS = {
    "obs_mode": "tilt",
    "settled_starts": 1,
    "delay_max_substeps": 8,
    "speed_limit": 1,
    "dr_pd": 0.15,
    "w_q_track": 0.3,
    "w_action_jerk": -0.07,
    "w_qacc": -0.004,
    "w_torque_lim": -0.25,
    "w_self_col": -2.0,
}


def parse_args(argv=None) -> Config:
    p = argparse.ArgumentParser(description="Train XMimic (all options: xmimic/config.py).", allow_abbrev=False)
    for f in dataclasses.fields(Config):
        p.add_argument("--" + f.name, type=type(f.default), default=f.default)
    ns = p.parse_args(argv)
    # Apply --sim2real 1 bundle only to fields that were not explicitly overridden on the CLI
    raw = list(argv) if argv is not None else None
    if ns.sim2real:
        import sys

        toks = {a.partition("=")[0] for a in (sys.argv[1:] if raw is None else raw)}
        for k, v in SIM2REAL_DEFAULTS.items():
            if f"--{k}" not in toks:
                setattr(ns, k, v)
    cfg = Config(**vars(ns))
    cfg.practice_updates()
    cfg.late_horizon()
    if not 0 <= cfg.free_share < 1 or (cfg.free_share and (cfg.bones_curriculum or cfg.src_share)):
        raise ValueError("--free_share is a share and needs --bones_curriculum 0 and --src_share 0")
    cfg.imagined_lead()
    cfg.real_close()
    if not 0 <= cfg.practice_real_by_margin < 1 or (cfg.practice_real_by_margin and not cfg.practice_real_close):
        raise ValueError("--practice_real_by_margin is in [0, 1) and needs --practice_real_close")
    if cfg.practice_real_body < 0 or (cfg.practice_real_body and not ((cfg.practice_real_all and cfg.practice_real_close) or cfg.practice_real_mode)):
        raise ValueError("--practice_real_body must be nonnegative and needs (--practice_real_all 1 and --practice_real_close) or --practice_real_mode")
    assert cfg.layout in LAYOUTS, f"--layout must be one of {LAYOUTS}"
    assert cfg.learner in ("fast", "reference"), "--learner must be fast or reference"
    assert cfg.learner == "fast" or (cfg.pi_gclip == 0 and cfg.pi_gam == 0), "--pi_gclip and --pi_gam are read by --learner fast only"
    assert cfg.imag_remat in ("none", "dots", "full"), "--imag_remat must be none, dots or full"
    assert cfg.obs_mode in ("default", "tilt"), "--obs_mode must be default or tilt"
    assert cfg.gclip_mode in ("", "median", "ffi", "sort", "bmed", "rms", "winsor"), "--gclip_mode invalid"
    assert 0 <= cfg.delay_max_substeps <= 8, "--delay_max_substeps must be in [0, 8] (0..40 ms)"
    norms = ("none", "ln", "rms", "dyt", "ln1", "rms1", "dyt1")
    acts = ("elu", "silu", "gelu", "relu", "mish", "tanh")
    assert cfg.pi_norm in norms and cfg.wm_norm in norms and cfg.critic_norm in norms, f"norms must be one of {norms}"
    assert cfg.pi_act in acts and cfg.wm_act in acts and cfg.critic_act in acts, f"activations must be one of {acts}"
    assert cfg.pi_wd >= 0.0 and cfg.pi_lr_end >= 0.0 and cfg.critic_hlg_atoms >= 3, "invalid pi_wd/pi_lr_end/critic_hlg_atoms"
    assert cfg.st_term_sharp > 0.0 and cfg.wspace_std >= 0.0 and cfg.wspace_radial_cap > 0.0, "invalid st_term_sharp/wspace"
    if cfg.pi_excursion_at < 0:
        raise ValueError("--pi_excursion_at must be nonnegative")
    if cfg.pi_excursion and (cfg.learner != "fast" or cfg.layout not in ("1GPU", "AWLL") or cfg.pi_excursion not in ("enc", "dec", "both")):
        raise ValueError("pi_excursion needs one fast learner and enc, dec, or both")
    assert (cfg.pi_ema_end < 0.0 or cfg.pi_ema_end < 1.0) and cfg.pi_ema_ramp >= 0, "invalid pi_ema_end/pi_ema_ramp"
    assert cfg.cot_clip >= 0.0 and cfg.term_pen >= 0.0, "invalid cot_clip/term_pen"
    if cfg.soft_tilt not in (0, 1) or (cfg.soft_tilt and not cfg.soft_height_horizon):
        raise ValueError("--soft_tilt is 0 or 1 and needs --soft_height_horizon")
    if not 0 <= cfg.lag_starts < 1 or cfg.lag_lead < 0 or (cfg.lag_starts and cfg.learner != "fast"):
        raise ValueError("--lag_starts must be in [0, 1) and needs --learner fast, --lag_lead must not be negative")
    if not 0 <= cfg.reset_push <= 1 or not all(x == -1 or 0 <= x <= 1 for x in (cfg.reset_push_pi, cfg.reset_push_rising)):
        raise ValueError("--reset_push, --reset_push_pi and --reset_push_rising are shares")
    if not cfg.reset_push_size > 0:
        raise ValueError("--reset_push_size must be positive")
    if cfg.pi_velocity not in range(6) or (cfg.pi_velocity and cfg.fall_slots):
        raise ValueError("--pi_velocity is 0 to 5 and needs replay starts without fall injection")
    if cfg.soft_height_horizon < 0 or (cfg.soft_height_horizon and cfg.learner != "fast"):
        raise ValueError("--soft_height_horizon must be nonnegative and requires the fast learner")
    if cfg.critic_term_pen not in (0, 1) or (cfg.critic_term_pen and (cfg.term_pen == 0.0 or cfg.critic_gap_pen)):
        raise ValueError("--critic_term_pen is 0 or 1 and needs --term_pen, without --critic_gap_pen (which contains it)")
    if cfg.pi_history_muon and (not cfg.pi_muon_in or cfg.learner != "fast" or cfg.hist < 2):
        raise ValueError("--pi_history_muon needs the fast learner, --pi_muon_in 1 and at least two observations")
    if cfg.pi_temporal_adam and (cfg.pi_muon_in or cfg.learner != "fast"):
        raise ValueError("--pi_temporal_adam requires the fast learner and Adam on the input matrices")
    assert cfg.pi_cvar_beta >= 0.0 and 0.0 <= cfg.pi_cvar_alpha <= 1.0 and cfg.warmup_wm_batches >= 0, "invalid pi_cvar/warmup_wm_batches"
    assert cfg.wm_low_w >= 0.0 and cfg.wm_low_z > 0.0, "invalid wm_low_w/wm_low_z"
    assert cfg.cot_clip_mode in ("median", "rms", "bmed", "winsor"), "--cot_clip_mode invalid"
    assert cfg.wm_val_consist >= 0.0 and cfg.wm_val_grad_w >= 0.0, "invalid wm_val_consist/wm_val_grad_w"
    assert cfg.action_prior_rho >= 0.0 and cfg.p_init_gap >= 0.0 and cfg.leg_gap_w >= 0.0 and cfg.body_gap_w >= 0.0, "invalid v6 BONES flag"
    if cfg.pi_spread not in (0, 1, 2, 3) or (cfg.pi_spread and cfg.learner != "fast"):
        raise ValueError("--pi_spread expects 0..3 with the fast learner")
    assert 0.0 <= cfg.pi_ref_share <= 0.5, "--pi_ref_share: at most half of the imagined rollouts"
    if min(cfg.leg_gap_lead, cfg.body_gap_lead) < 0 or ((cfg.leg_gap_lead or cfg.body_gap_lead) and cfg.gap_stride != 1):
        raise ValueError("Gap lookahead needs nonnegative leads and --gap_stride 1")
    assert cfg.gap_stride >= 1 and 0.0 <= cfg.det_env_share <= 1.0, "invalid gap_stride/det_env_share"
    if cfg.critic_rollouts and (cfg.critic_rollouts < 0 or cfg.pi_rows % cfg.critic_rollouts or cfg.layout not in ("1GPU", "AWLL") or cfg.learner != "fast"):
        raise ValueError("--critic_rollouts must divide the imagined rollouts (--pi_batch + --pi_fall_extra), with --layout 1GPU/AWLL and --learner fast")
    if cfg.pi_fall_fade:
        cfg.fall_fade()  # raises for a malformed value
        if cfg.pi_fall_share == 0 and cfg.pi_fall_extra == 0:
            raise ValueError("--pi_fall_fade needs --pi_fall_share or --pi_fall_extra")
    if cfg.pi_fall_share != 0 or cfg.pi_fall_extra != 0:
        if not 0 <= cfg.pi_fall_share <= 0.5 or cfg.pi_fall_extra < 0 or cfg.pi_fall_repeat <= 0:
            raise ValueError("--pi_fall_share must be in [0, 0.5], --pi_fall_extra not negative and --pi_fall_repeat positive")
        if cfg.layout not in ("1GPU", "AWLL") or cfg.learner != "fast":
            raise ValueError("--pi_fall_share and --pi_fall_extra are tested with --layout 1GPU or AWLL and --learner fast only")
    if cfg.pi_fall_grad_ratio < 0.0 or not float(cfg.pi_fall_grad_ratio) == float(cfg.pi_fall_grad_ratio) or float(cfg.pi_fall_grad_ratio) == float("inf"):
        raise ValueError("--pi_fall_grad_ratio must be finite and nonnegative")
    if cfg.pi_fall_grad_ratio > 0.0:
        if cfg.fall_slots <= 0 or cfg.pi_rows <= cfg.fall_slots:
            raise ValueError("--pi_fall_grad_ratio requires fall slots and non-fall rollouts in the batch")
        if cfg.pi_rows - round(cfg.pi_ref_share * cfg.pi_batch) < cfg.fall_slots:
            raise ValueError("--pi_fall_grad_ratio: fall slots exceed replayed rollouts after --pi_ref_share")
        if cfg.layout not in ("1GPU", "AWLL") or cfg.learner != "fast":
            raise ValueError("--pi_fall_grad_ratio is tested with --layout 1GPU or AWLL and --learner fast only")
    if cfg.wm_body and (cfg.layout not in ("1GPU", "AWLL") or cfg.learner != "fast" or not cfg.wm_strapdown):
        raise ValueError("--wm_body is tested with --layout 1GPU or AWLL, --learner fast and --wm_strapdown 1 only")
    if cfg.wm_low_share and (not 0 < cfg.wm_low_share <= 1 or cfg.learner != "fast" or cfg.hard_slots or cfg.practice_buf_slots):
        raise ValueError("--wm_low_share must be in [0, 1], needs --learner fast and excludes --hard_slots and --practice_buf_slots")
    if cfg.wm_far_share and (not 0 < cfg.wm_far_share <= 1 - cfg.wm_low_share or cfg.learner != "fast" or cfg.layout != "1GPU" or cfg.hard_slots or cfg.practice_buf_slots):
        raise ValueError("--wm_far_share must be in [0, 1 - wm_low_share], needs --layout 1GPU and --learner fast and excludes --hard_slots and --practice_buf_slots")
    if cfg.wm_ema and (not 0 < cfg.wm_ema < 1 or cfg.layout not in ("1GPU", "AWLL")):
        raise ValueError("--wm_ema must be in [0, 1) and runs with --layout 1GPU or AWLL only")
    if not (0 <= cfg.practice_ascent_share <= 1 and 0 <= cfg.practice_low_end_share <= 1 and cfg.practice_ascent_share + cfg.practice_low_end_share <= 1) or cfg.practice_margin_power not in (0, 2, 4):
        raise ValueError("practice_ascent_share/practice_low_end_share must be in [0, 1] with sum <= 1 and practice_margin_power in {0, 2, 4}")
    if not 0 <= cfg.practice_deep_share <= 1 or cfg.practice_deep <= 0:
        raise ValueError("practice_deep_share must be in [0, 1] and practice_deep positive")
    if cfg.practice_deep_share and not (cfg.bones_curriculum == 2 and cfg.bones_store):
        raise ValueError("practice_deep_share requires --bones_curriculum 2 and --bones_store")
    if (cfg.practice_ascent_share or cfg.practice_low_end_share or cfg.practice_margin_power) and not (cfg.bones_curriculum == 2 and cfg.bones_store):
        raise ValueError("These practice options require a BONES store and --bones_curriculum 2")
    if cfg.practice_next and cfg.bones_curriculum != 2:
        raise ValueError("--practice_next requires --bones_curriculum 2")
    if cfg.practice_screen_fresh not in (0, 1) or (cfg.practice_screen_fresh and (cfg.bones_curriculum != 2 or not cfg.practice_screen_enabled)):
        raise ValueError("--practice_screen_fresh 1 needs --bones_curriculum 2 and a screen (--practice_screen_at)")
    if cfg.practice_even and (not 0 < cfg.practice_even <= 1 or cfg.bones_curriculum != 2 or not cfg.practice_screen_enabled):
        raise ValueError("--practice_even must be in [0, 1] and needs --bones_curriculum 2 and a screen (--practice_screen_at)")
    if (cfg.start_phases("moment") or cfg.start_phases("posture")) and (cfg.layout != "1GPU" or cfg.bones_curriculum != 2 or not cfg.bones_store or cfg.bones_clip_list or cfg.bones_limit):
        raise ValueError("--practice_moments and --practice_postures need --layout 1GPU, --bones_curriculum 2 and the whole --bones_store")
    share_at = lambda name, it: ([0.0] + [s for at, s in cfg.start_phases(name) if at <= it])[-1]  # noqa: E731
    if any(share_at("moment", it) + share_at("posture", it) > 1 for name in ("moment", "posture") for it, _ in cfg.start_phases(name)):
        raise ValueError("--practice_moments and --practice_postures must not add up to more than 1")
    if cfg.practice_moment_tail < 0 or (cfg.practice_moment_tail and not cfg.start_phases("moment")):
        raise ValueError("--practice_moment_tail must not be negative and needs --practice_moments")
    if cfg.practice_real_rare not in (0, 1, 2) or (cfg.practice_real_rare and not cfg.practice_real_at):
        raise ValueError("--practice_real_rare is 0, 1 or 2 and needs --practice_real_at")
    if cfg.practice_real_all not in (0, 1) or (cfg.practice_real_all and (not cfg.practice_real_at or cfg.practice_real_rare or not cfg.start_phases("moment"))):
        raise ValueError("--practice_real_all is 0 or 1 and needs --practice_real_at and --practice_moments, without --practice_real_rare")
    if cfg.practice_real_min_steps < 0 or cfg.practice_real_floor_tail < 30:
        raise ValueError("--practice_real_min_steps must be nonnegative and --practice_real_floor_tail at least 30")
    if (cfg.practice_real_min_steps or cfg.practice_real_floor_tail != 30) and not cfg.practice_real_all:
        raise ValueError("--practice_real_min_steps and --practice_real_floor_tail need --practice_real_all 1")
    if cfg.real_kinds() and (not cfg.practice_real_all or min(cfg.real_kinds()) < 1):
        raise ValueError("--practice_real_kinds needs --practice_real_all 1 and kinds from 1 on")
    if not 0 < cfg.practice_real_part <= 1 or (cfg.practice_real_part < 1 and not cfg.practice_real_all):
        raise ValueError("--practice_real_part is in (0, 1] and needs --practice_real_all 1")
    if cfg.practice_real_mirrors not in (0, 1) or (cfg.practice_real_mirrors and (not cfg.real_kinds() or cfg.practice_real_second)):
        raise ValueError("--practice_real_mirrors is 0 or 1 and needs --practice_real_kinds, without --practice_real_second")
    if cfg.practice_real_aim < 0 or (cfg.practice_real_aim and not cfg.practice_real_lead):
        raise ValueError("--practice_real_aim must not be negative and needs --practice_real_lead")
    if cfg.practice_real_arms < 0 or (cfg.practice_real_arms and not (cfg.practice_real_body and (cfg.practice_real_lead or cfg.practice_real_mode))):
        raise ValueError("--practice_real_arms must be nonnegative and needs --practice_real_body and --practice_real_lead")
    if cfg.practice_first_pose not in (0, 1) or (cfg.practice_first_pose and not (cfg.practice_real_at and cfg.p_init_gap > 0)):
        raise ValueError("--practice_first_pose is 0 or 1 and needs --practice_real_at and --p_init_gap")
    if cfg.practice_real_second:
        at, budget = cfg.real_second()
        if not (cfg.real_kinds() and cfg.practice_real_body and len(cfg.real_passes()) == 1) or cfg.pi_hold:
            raise ValueError("--practice_real_second needs --practice_real_all 1, --practice_real_kinds, --practice_real_body and one iteration in --practice_real_at, without --pi_hold")
        if budget <= 0 or at % cfg.log_every or at <= cfg.real_passes()[0]:
            raise ValueError("--practice_real_second needs a multiple of --log_every after --practice_real_at and a positive number of control steps")
    if cfg.practice_real_from_avg not in (0, 1) or (cfg.practice_real_from_avg and not cfg.practice_real_at):
        raise ValueError("--practice_real_from_avg is 0 or 1 and needs --practice_real_at")
    if cfg.pi_hold < 0 or cfg.pi_hold_batch <= 0 or (cfg.pi_hold and (not cfg.practice_real_at or cfg.learner != "fast" or cfg.action_noise <= 0)):
        raise ValueError("--pi_hold must not be negative, --pi_hold_batch must be positive, and they need --practice_real_at, --learner fast and --action_noise")
    if not 0 <= cfg.pi_offset_share <= 1 or cfg.pi_offset_where not in (0, 1) or cfg.pi_offset_size <= 0:
        raise ValueError("--pi_offset_share is between 0 and 1, --pi_offset_where 0 or 1, --pi_offset_size positive")
    if cfg.pi_offset_share and (cfg.layout != "1GPU" or cfg.learner != "fast" or cfg.pi_fall_grad_ratio or (cfg.pi_offset_where == 0 and not cfg.practice_real_at)):
        raise ValueError("--pi_offset_share needs --layout 1GPU and --learner fast, excludes --pi_fall_grad_ratio, and --pi_offset_where 0 needs --practice_real_at")
    if cfg.pi_pull < 0 or cfg.pi_pull_cap < 0 or cfg.pi_pull_where not in (0, 1):
        raise ValueError("--pi_pull and --pi_pull_cap must not be negative, --pi_pull_where is 0 or 1")
    if cfg.pi_pull:
        if cfg.layout != "1GPU" or cfg.learner != "fast" or cfg.pi_fall_grad_ratio or (cfg.pi_pull_where == 0 and not cfg.practice_real_at):
            raise ValueError("--pi_pull needs --layout 1GPU and --learner fast, excludes --pi_fall_grad_ratio, and --pi_pull_where 0 needs --practice_real_at")
        if cfg.pi_pull_starts < 1 or cfg.pi_pull_tries < 2 or cfg.pi_pull_size <= 0:
            raise ValueError("--pi_pull needs at least one start, two tries and a positive size")
    if cfg.practice_real_at:
        if cfg.layout not in ("1GPU", "AWLL") or cfg.physics != "nabla" or cfg.bones_curriculum != 2 or cfg.speed_limit:
            raise ValueError("--practice_real_at runs with --layout 1GPU/AWLL, --physics nabla and --bones_curriculum 2 only, without --speed_limit")
        passes, _ = cfg.real_passes(), cfg.real_lead()
        if passes != tuple(sorted(set(passes))) or any(k <= 0 or k % cfg.log_every for k in passes) or not (cfg.real_alone or any(k <= passes[0] for k in cfg.practice_updates())):
            raise ValueError("--practice_real_at needs growing multiples of --log_every, none before the first --practice_screen_at")
        if cfg.practice_real_rare and not cfg.start_phases("posture"):
            raise ValueError("--practice_real_rare needs --practice_postures")
        if cfg.practice_real_rare == 2 and (len(passes) < 2 or not cfg.start_phases("moment")):
            raise ValueError("--practice_real_rare 2 needs --practice_moments and at least two passes (--practice_real_at)")
        if not 0 < cfg.practice_real_clips <= cfg.num_envs or cfg.practice_real_steps <= 0 or not 0 <= cfg.practice_real_share <= 1 or not 0 < cfg.practice_real_near <= 1:
            raise ValueError("--practice_real_clips must be in [1, num_envs], --practice_real_steps positive, --practice_real_share in [0, 1] and --practice_real_near in (0, 1]")
    assert cfg.practice_repeat >= 0.0 and cfg.leg_gap_floor >= 0.0, "invalid practice_repeat/leg_gap_floor"
    assert cfg.practice_fail_lead >= 0 and 0.0 <= cfg.practice_buf_slots < 1.0, "invalid practice_fail_lead/practice_buf_slots"
    assert cfg.body_every in (0, 1, 2, 4), "--body_every 0, 1, 2 or 4"
    assert 0 <= cfg.body_margin <= 100 and (cfg.body_every in (2, 4) or not cfg.body_margin), "--body_margin 0 to 100 (mm), with --body_every 2 or 4"
    assert cfg.body_every == 1 or (cfg.physics == "nabla" and cfg.full_sc and cfg.nabla_defer), "--body_every needs --physics nabla --full_sc 1 --nabla_defer 1"
    assert cfg.nabla_max_contacts >= 0 and cfg.nabla_max_rows >= 0, "invalid nabla capacity"
    if (cfg.wm_val_consist > 0.0 or cfg.wm_val_grad_w > 0.0) and cfg.layout != "1GPU":
        raise ValueError("--wm_val_consist and --wm_val_grad_w require --layout 1GPU")
    if cfg.pi_body_stencil and (cfg.pi_body_stencil != 1 or cfg.pi_body != 3 or cfg.learner != "fast" or cfg.goal_frames < 10):
        raise ValueError("--pi_body_stencil 1 requires --pi_body 3, --learner fast and at least 10 goal frames")
    if cfg.pi_in_polar not in (0, 1, 2):
        raise ValueError("--pi_in_polar must be 0, 1, or 2")
    if cfg.pi_in_blocks not in (0, 1):
        raise ValueError("--pi_in_blocks must be 0 or 1")
    if cfg.pi_white_parity:
        if cfg.pi_white_parity != 1 or not (cfg.pi_white > 0 and cfg.pi_in_blocks and cfg.pi_white_every > 0):
            raise ValueError("--pi_white_parity 1 requires pi_in_blocks, positive whitening and a positive cadence")
        if cfg.layout not in ("1GPU", "AWLL") or cfg.ens_members != 1:
            raise ValueError("--pi_white_parity supports 1GPU or paired AWLL with one policy")
        if cfg.layout == "AWLL" and cfg.pi_white_every % 2:
            raise ValueError("Choose an even whitening cadence for paired AWLL")
    if cfg.pi_in_blocks:
        if not (cfg.pi_in_polar and cfg.pi_sym and cfg.pi_muon_in and cfg.learner == "fast"):
            raise ValueError("--pi_in_blocks needs input polar, mirror symmetry and input Muon on the fast learner")
        if cfg.pi_history_muon or cfg.pi_temporal_adam or cfg.pi_fall_grad_ratio:
            raise ValueError("--pi_in_blocks needs the standard policy gradient and input parameterization")
    return cfg
