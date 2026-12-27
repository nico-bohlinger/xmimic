"""Train XMimic.

    python train.py                       # one GPU
    python train.py --layout AWLP         # four GPUs (layouts: 1GPU, FP1, FP, AL, ALP, AWL, AWLP)
    python train.py --form lafan1       # presets: lafan1, lafan4, bones1, bones4 (see FORMS and run_best.sh)

Every option of xmimic/config.py is a flag (--name value); the defaults are the published H100 configuration. Checkpoints,
train_log.csv and args.json go to --log_dir; evaluate them with python -m xmimic.evaluate <log_dir>.
"""

from concurrent.futures import ThreadPoolExecutor
import gc
import os
import subprocess
import sys


def _gpu_info():
    """Return first visible GPU's ((major, minor), vram_mb, name) from the driver or, if that fails, nvidia-smi (index or UUID safe), or ((0, 0), 0, '')."""
    from xmimic import early

    with ThreadPoolExecutor(1) as beside:
        asked = beside.submit(early.card_info)
        import numpy  # noqa: F401  (JAX needs it anyway: while the driver answers. Its small types, ml_dtypes, cost 0.4 s more, and those pass beside ahead.py)
    if info := asked.result():
        return info
    try:
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
        cmd = ["nvidia-smi", "--query-gpu=compute_cap,memory.total,name", "--format=csv,noheader,nounits"]
        if vis:
            cmd[1:1] = ["-i", vis]
        with ThreadPoolExecutor(1) as beside:
            asked = beside.submit(subprocess.check_output, cmd, stderr=subprocess.DEVNULL, timeout=2, text=True)
            import ml_dtypes  # noqa: F401
        parts = asked.result().splitlines()[0].split(",", 2)
        maj, mn = parts[0].strip().split(".")
        nm = parts[2].strip() if len(parts) > 2 else ""
        return (int(maj), int(mn)), int(float(parts[1].strip())), nm
    except Exception:
        return (0, 0), 0, ""


def _gpu_arch_tag(cc, name: str = "") -> str:
    import re

    raw = f"sm{cc[0]}{cc[1]}_{name}" if cc != (0, 0) else (name or "unknown")
    return re.sub(r"[^a-z0-9]+", "_", raw.lower()).strip("_") or "unknown"


# XLA's device description as a launch setting (native/xmdev.cpp). XMIMIC_XLA_DESC=<name> or a list
# "36=9001000,37=384" of CUDA device attributes (36 memory clock kHz, 37 memory bus bits, 13 clock kHz, 38 L2 bytes).
# XLA's fusion cost model reads these numbers. With the memory bandwidth of an L40S ("bw"), XLA fuses more aggressively
# on Hopper GPUs and every XLA program runs a few percent faster with bitwise identical numerics. Default off.
XLA_DESCS = {
    "bw": {36: 9001000, 37: 384},
    "bwclk": {36: 9001000, 37: 384, 13: 2520000},
    "halfbw": {36: 4500000, 37: 384},
    "qtrbw": {36: 2250000, 37: 384},
}


def xla_description():
    """XMIMIC_XLA_DESC: start this process again with native/bin/libxmdev.so preloaded (its dlsym hook hands XLA the changed
    attributes), and give the description its own persistent cache folder (JAX's cache key does not know the description,
    and a program compiled under one description must not be loaded under another)."""
    name = os.environ.get("XMIMIC_XLA_DESC", "")
    if name in ("", "none", "0"):
        return
    attrs = XLA_DESCS.get(name) or {int(k): int(v) for k, v in (kv.split("=") for kv in name.split(","))}
    tag = "desc" + "_".join(f"{k}-{v}" for k, v in sorted(attrs.items()))
    lib = os.path.join(os.path.dirname(os.path.abspath(__file__)), "native", "bin", "libxmdev.so")
    if not os.path.exists(lib):
        print(f"XMIMIC_XLA_DESC={name}: {lib} is missing (bash native/build_xmk.sh), the card's own description is used", flush=True)
        os.environ["XMIMIC_XLA_DESC"] = "none"
        return
    # Keep explicit overrides. runtime_defaults chooses the per-GPU XDG path otherwise.
    cache = os.environ.get("JAX_COMPILATION_CACHE_DIR")
    if cache and not cache.rstrip("/").endswith(tag):
        os.environ["JAX_COMPILATION_CACHE_DIR"] = cache.rstrip("/") + "_" + tag
    if lib in os.environ.get("LD_PRELOAD", "") and os.environ.get("XM_CUATTR_ON") == "1":
        return
    env = dict(os.environ, LD_PRELOAD=(lib + " " + os.environ.get("LD_PRELOAD", "")).strip(), XM_CUATTR_ON="1")
    env.update({f"XM_CUATTR_{k}": str(v) for k, v in attrs.items()})
    sys.stdout.flush()
    os.execve(sys.executable, list(sys.orig_argv), env)


# Named presets (--form NAME): sets the layout, environment variables, and CLI flags for a measured configuration.
# Any explicit CLI flag overrides the preset (whether placed before or after --form), and already-set env vars are kept.
# bones1 / bones4 = BONES-SEED (129,514 motions, pass --bones_store $STORE) on 1 or 4 GPUs.
# lafan1 / lafan4 = LAFAN1 (40 motions; omits self-collision gap penalties for BlinkMimic parity) on 1 or 4 GPUs.
_BONES1_ENV = 'XLA_PYTHON_CLIENT_MEM_FRACTION=0.88 XMIMIC_ACTOR_SHARE_PI=1 XMIMIC_AOT_CACHE=1 XMIMIC_AOT_LOAD_WORKERS=2 XMIMIC_AOT_MESSAGE_SHAPES=1 XMIMIC_BIN_SAMPLER=icdf XMIMIC_COMPILE_LPT=1 XMIMIC_COMPILE_WORKERS=8 XMIMIC_CRITIC_ALIGN=128 XMIMIC_CROSS_NODE_CACHE=1 XMIMIC_FAST_OPTS=ffistep,cbsplit4,ffiwm,ffiwmfit,elubf16,hnbf16,chain,native,once XMIMIC_GAP_SPARSE=1 XMIMIC_GCLIP_MODE=rms XMIMIC_IMAG_SOA=1 XMIMIC_JIT_RESET=1 XMIMIC_KIN_SOA=1 XMIMIC_LEAN_COLLECT=1 XMIMIC_LEAN_SIM=1 XMIMIC_LLVM_PAR=0 XMIMIC_LOG_BG=1 XMIMIC_PERSIST_AUTOTUNE=1 XMIMIC_PREFETCH=1 XMIMIC_QUICK_START=1 XMIMIC_RN_FUSE=1 XMIMIC_SAVE_READY=1 XMIMIC_SCREEN_SYM=1 XMIMIC_SCREEN_WIDTH=16384 XMIMIC_SC_STAY=1 XMIMIC_SKIP_PI_SORT=1 XMIMIC_STEP_WM=1 XMIMIC_SYM_CHECK=cache XMIMIC_TAIL_LEAN=1 XMIMIC_XLA_DESC=auto XMK_FASTMATH=1 XMK_FMAD=1 XMK_VEC8=2'
_BONES1_FLAGS = '--action_prior_rho 0.25 --body_every 4 --body_gap_lead 1.0 --body_gap_w 0.1 --body_margin 8 --bones_curriculum 2 --buffer_steps 300 --ckpt_every 50 --contact_reward 0.0 --cot_clip 3.0 --cot_clip_mode rms --critic_epochs 2 --critic_hidden 512,256 --critic_hlg 1 --critic_hlg_atoms 32 --critic_lr_mult 4.0 --critic_minibatches 3 --critic_muon 1 --critic_norm rms --critic_normuon 1 --critic_rollouts 1024 --critic_sym 1 --critic_vclip_sym 1 --critic_vmax 1 --dec_hidden 2048,1024,1024,512,256 --enc_hidden 1024,512,256 --ep_long_share 0.25 --eprobe_share 0.0 --fail_reset 0.0 --full_sc 1 --horizon_late 650,64,1024 --iterations 1150 --joint_torque_limit 1 --lag_starts 0.03125 --leg_gap_w 1.0 --lr_decay_by 383 --lr_decay_fix 1 --lr_decay_len 797 --lr_decay_ret 0.0 --max_episode_steps 150 --nabla_defs SPLIT_POST_MINB=16,SPLIT_NCON=32,SPLIT_NEFC=128 --nabla_hull 1 --nabla_iters 30 --nabla_max_contacts 96 --nabla_max_rows 448 --newton_contacts 1 --ns_polar 1 --ns_steps 3 --p_init_gap 0.01 --physics nabla --pi_beta1 0.85 --pi_body 3 --pi_ema 0.9868 --pi_ema_end 0.997 --pi_ema_ramp 1150 --pi_ema_warm 8.0 --pi_gam 1.02 --pi_gclip 2.0 --pi_lr_cos 1 --pi_lr_end 0.4 --pi_lr_mult 9.31 --pi_mom 0.88 --pi_muon_in 1 --pi_normuon 1 --pi_offset_share 0.25 --pi_ref_share 0.25 --pi_skip 3 --pi_sym 1 --pi_wd 0.01 --pi_white 0.2 --pi_white_every 10 --practice_deep_share 0.02 --practice_first_pose 1 --practice_moments 0:0.3,850:0.2 --practice_postures 0:0.15 --practice_real_aim 16 --practice_real_all 1 --practice_real_arms 8 --practice_real_at 850 --practice_real_body 64 --practice_real_close 64,32 --practice_real_floor_tail 120 --practice_real_from_avg 1 --practice_real_kinds 1,2,3,4,5,6,7 --practice_real_lead 75,145 --practice_real_min_steps 51 --practice_real_mirrors 1 --practice_real_part 0.9 --practice_real_steps 1000 --practice_risk 3.0 --practice_share 0.0 --practice_size 0.5 --reset_push 0.25 --reset_push_size 1.6 --skip_r22 1 --soft_height_horizon 64 --soft_tilt 1 --term_pen 2.0 --train_friction 0.3 --utd 0.303 --warmup_steps 32 --wm_batch 1024 --wm_batches 4 --wm_body h+pos+vel+near+nvel+pd --wm_decay_at 2500 --wm_decay_len 2000 --wm_ema 0.9 --wm_huber 3.0 --wm_low_share 0.3 --wm_lr_end 0.4 --wm_lr_mult 4.5 --wm_mirror 0.0 --wm_mom 0.9 --wm_muon_in 1 --wm_norm rms --wm_normuon 1 --wm_step_gamma 0.96 --wm_strapdown 1 --wm_sym 1'
_BONES4_ENV = 'XLA_PYTHON_CLIENT_MEM_FRACTION=0.88 XMIMIC_ACTOR_HOLD=3 XMIMIC_ACTOR_SHARE_PI=1 XMIMIC_AOT_CACHE=1 XMIMIC_AOT_LOAD_WORKERS=4 XMIMIC_AOT_MESSAGE_SHAPES=1 XMIMIC_ARENA_MB=0 XMIMIC_BIN_SAMPLER=icdf XMIMIC_COMPILE_LPT=1 XMIMIC_COMPILE_WORKERS=8 XMIMIC_CRITIC_ALIGN=128 XMIMIC_CRIT_DEV=1,1 XMIMIC_CRIT_FEAT_W=1 XMIMIC_CROSS_NODE_CACHE=1 XMIMIC_DISPATCH_THREADS=1 XMIMIC_DUMP_WM=0 XMIMIC_DYNAMIC_DECAY=1 XMIMIC_FAST_OPTS=ffistep,cbsplit4,ffiwm,ffiwmfit,elubf16,hnbf16,chain,window,once XMIMIC_FLAT_CONSTS=1 XMIMIC_GAP_BF16_OUT=0 XMIMIC_GAP_SPARSE=1 XMIMIC_GCLIP_MODE=rms XMIMIC_IMAG_SOA=1 XMIMIC_JIT_RESET=1 XMIMIC_KIN_SOA=1 XMIMIC_LEAN_COLLECT=1 XMIMIC_LEAN_SIM=1 XMIMIC_LLVM_PAR=0 XMIMIC_LOG_BG=3 XMIMIC_PACK_CARRY_W=1 XMIMIC_PACK_MSGS=1 XMIMIC_PAIR=1 XMIMIC_PAIR_AHEAD=1 XMIMIC_PAIR_LWP=1 XMIMIC_PAIR_SERIAL=0 XMIMIC_PAIR_START=1 XMIMIC_PERSIST=1 XMIMIC_PERSIST_AUTOTUNE=1 XMIMIC_PREFETCH=1 XMIMIC_PTX_CACHE=1 XMIMIC_PUT_ASYNC=1 XMIMIC_QUICK_START=1 XMIMIC_RN_FUSE=1 XMIMIC_ROWS_BG=1 XMIMIC_SCREEN_DEVS=0,2,3 XMIMIC_SCREEN_RANK=default XMIMIC_SCREEN_SYM=1 XMIMIC_SCREEN_WIDTH=16384 XMIMIC_SC_STAY=1 XMIMIC_SKIP_PI_SORT=1 XMIMIC_STATS_HOST=1 XMIMIC_STATS_RIDE=1 XMIMIC_STEP_WM=1 XMIMIC_SYM_AT=grad XMIMIC_SYM_CHECK=cache XMIMIC_TAIL_LEAN=1 XMIMIC_TOUCH=1 XMIMIC_TOUCH_WM=1 XMIMIC_UNIFY_PAIR_GRADS=1 XMIMIC_XLA_DESC=none XMIMIC_XMF_OLD_WARM=0 XMK_FASTMATH=1 XMK_FMAD=1 XMK_VEC8=2 XMK_W1=0 XMK_XMF_SH=0'
_BONES4_FLAGS = '--action_prior_rho 0.25 --body_every 4 --body_gap_lead 1.0 --body_gap_w 0.1 --body_margin 8 --bones_curriculum 2 --buffer_steps 107 --ckpt_every 1800 --contact_reward 0.0 --cot_clip 3.0 --cot_clip_mode rms --critic_epochs 2 --critic_hidden 512,256 --critic_hlg 1 --critic_hlg_atoms 32 --critic_lr_mult 4.0 --critic_minibatches 3 --critic_muon 1 --critic_norm rms --critic_normuon 1 --critic_rollouts 832 --critic_sym 1 --critic_vclip_sym 1 --critic_vmax 1 --dec_hidden 2048,2048,1024,512,256 --det_env_share 0.25 --enc_hidden 1024,512,256 --ep_long_cap 1000 --ep_long_share 0.25 --eprobe_share 0.0 --fail_reset 0.0 --full_sc 1 --horizon 40 --imag_vel_kick 0.35 --iterations 1800 --joint_torque_limit 1 --leg_gap_w 1.0 --log_every 100 --lr_decay_by 600 --lr_decay_fix 1 --lr_decay_len 1100 --lr_decay_ret 0.0 --max_episode_steps 150 --nabla_defs SPLIT_POST_MINB=16,SPLIT_NCON=32,SPLIT_NEFC=128 --nabla_hull 1 --nabla_iters 30 --nabla_max_contacts 160 --nabla_max_rows 704 --newton_contacts 1 --ns_polar 1 --ns_steps 3 --num_envs 15360 --p_init_gap 0.01 --physics nabla --pi_batch 1664 --pi_beta1 0.85 --pi_ema 0.99 --pi_ema_end 0.995 --pi_ema_ramp 1000 --pi_ema_warm 20.0 --pi_gam 1.02 --pi_gclip 2.0 --pi_in_blocks 1 --pi_in_polar 2 --pi_lag_lead 16 --pi_lr_cos 1 --pi_lr_end 0.4 --pi_lr_mult 8.0 --pi_mom 0.88 --pi_muon_in 1 --pi_normuon 1 --pi_ref_share 0.25 --pi_skip 3 --pi_spread 3 --pi_sym 1 --pi_velocity 5 --pi_wd 0.01 --practice_ascent_share 0.1 --practice_deep_first 1 --practice_deep_share 0.04 --practice_margin_power 2 --practice_moment_share 0.4 --practice_next 1500,0,3,0.5,0.15 --practice_real_arms 8 --practice_real_at 900,1400 --practice_real_body 64 --practice_real_cap 0.02 --practice_real_clips 1728 --practice_real_lead 75,145 --practice_real_mode distinct --practice_real_multi_gpu 1 --practice_real_share 0.16 --practice_real_top 64 --practice_risk 3.0 --practice_screen_at 500,900,1400 --practice_screen_fresh 1 --practice_screen_short 1 --practice_share 0.35 --practice_size 0.5 --real_vel_kick 0.25 --repeat_start_obs 1 --review_min_sec 25.0 --skip_r22 1 --term_pen 2.0 --train_friction 0.3 --utd 1.0 --vel_kick_scale 1.6 --warmup_steps 14 --warmup_wm_batches 128 --wm_batch 1536 --wm_body h+pos+vel+near+nvel+pd --wm_decay_at 500 --wm_decay_len 1000 --wm_ema 0.9 --wm_excursion 0.25 --wm_excursion_at 600 --wm_huber 3.0 --wm_low_share 0.3 --wm_lr_end 0.4 --wm_lr_mult 4.5 --wm_mirror 0.0 --wm_mom 0.9 --wm_muon_in 1 --wm_norm rms --wm_normuon 1 --wm_step_gamma 0.92 --wm_strapdown 1 --wm_sym 1'
_LAFAN1_ENV = (
    "XLA_FLAGS=--xla_disable_hlo_passes=triton-softmax-rewriter "
    "XLA_PYTHON_CLIENT_MEM_FRACTION=0.88 "
    "XMIMIC_ACTOR_SHARE_PI=1 XMIMIC_AOT_CACHE=1 XMIMIC_AOT_LOAD_WORKERS=2 "
    "XMIMIC_AOT_MESSAGE_SHAPES=1 XMIMIC_BIN_SAMPLER=icdf XMIMIC_COMPILE_LPT=1 "
    "XMIMIC_COMPILE_WORKERS=8 XMIMIC_CRITIC_ALIGN=128 XMIMIC_CROSS_NODE_CACHE=1 "
    "XMIMIC_FAST_OPTS=ffistep,cbsplit4,ffiwm,ffiwmfit,elubf16,hnbf16,chain,native,once "
    "XMIMIC_GAP_SPARSE=1 XMIMIC_GCLIP_MODE=rms XMIMIC_IMAG_SOA=1 XMIMIC_JIT_RESET=1 "
    "XMIMIC_KIN_SOA=1 XMIMIC_LEAN_COLLECT=1 XMIMIC_LEAN_SIM=1 XMIMIC_LLVM_PAR=0 "
    "XMIMIC_LOG_BG=1 XMIMIC_PERSIST_AUTOTUNE=1 XMIMIC_PREFETCH=1 XMIMIC_QUICK_START=1 "
    "XMIMIC_RN_FUSE=1 XMIMIC_SAVE_READY=1 XMIMIC_SCREEN_SYM=1 XMIMIC_SCREEN_WIDTH=16384 "
    "XMIMIC_SC_STAY=1 XMIMIC_SKIP_PI_SORT=1 XMIMIC_STEP_WM=1 XMIMIC_SYM_CHECK=cache "
    "XMIMIC_TAIL_LEAN=1 XMIMIC_XLA_DESC=auto XMK_FASTMATH=1 XMK_FMAD=1 XMK_VEC8=2"
)
_LAFAN1_FLAGS = (
    "--bones_store data/lafan1_compact "
    "--physics nabla --nabla_hull 1 --nabla_iters 30 --nabla_defs SPLIT_POST_MINB=16 "
    "--bones_curriculum 0 --full_sc 0 --body_every 1 --body_margin 0 "
    "--nabla_max_contacts 0 --nabla_max_rows 0 --newton_contacts 1 --joint_torque_limit 1 "
    "--train_friction 0.3 --p_init_gap 0.0 --leg_gap_w 0.0 --body_gap_w 0.0 --body_gap_lead 0.0 "
    "--contact_reward 0.0 --eprobe_share 0.0 --skip_r22 1 --action_prior_rho 0.25 "
    "--buffer_steps 300 --iterations 600 --ckpt_every 50 --utd 0.303 "
    "--fail_reset 0.3 --fail_lead 1 --fail_decay 0.99 --def_share 0.8 --soft_k 2.0 --reset_keep_sq 1 "
    "--max_episode_steps 125 --ep_long_share 0.25 --free_share 0.1 "
    "--reset_push 0.25 --reset_push_size 1.6 "
    "--hard_slots 0.25 --hard_follow 1.0 --hard_r22 0.6 --hard_lead 35 --wm_low_share 0.0 "
    "--practice_share 0.0 --practice_risk 3.0 --practice_size 0.5 --practice_real_steps 1000 "
    "--enc_hidden 1024,512,256 --dec_hidden 2048,1024,1024,512,256 "
    "--wm_norm rms --wm_sym 1 --wm_mirror 0.0 --wm_window 8 --wm_step_gamma 0.96 "
    "--wm_lr_mult 10.0 --wm_lr_end 0.4 --wm_decay_at 2500 --wm_decay_len 2000 "
    "--wm_huber 3.0 --wm_mom 0.9 --wm_normuon 1 --wm_muon_in 1 --wm_strapdown 1 "
    "--wm_ema 0.9 --wm_body h+pos+vel+near+nvel+pd --wm_batch 1024 --wm_batches 4 "
    "--critic_epochs 2 --critic_minibatches 3 --critic_lr_mult 4.0 --critic_vmax 1 "
    "--critic_sym 1 --critic_hlg 1 --critic_hlg_atoms 32 --critic_hlg_zero_init 1 "
    "--critic_vclip_sym 1 --critic_norm rms --critic_hidden 512,256 --critic_muon 1 "
    "--critic_normuon 1 --critic_rollouts 512 "
    "--pi_sym 1 --pi_body 3 --pi_skip 3 --pi_muon_in 1 --pi_normuon 1 "
    "--pi_beta1 0.85 --pi_mom 0.88 --ns_steps 3 --ns_polar 1 "
    "--pi_gclip 2.0 --pi_gam 1.02 --cot_clip 3.0 --cot_clip_mode rms --term_pen 2.0 "
    "--soft_height_horizon 64 --soft_tilt 1 --pi_white 0.2 --pi_white_every 10 --pi_wd 0.01 "
    "--pi_lr_mult 13.0 --pi_lr_end 3.0 --pi_lr_cos 1 --lr_decay_fix 1 --lr_decay_ret 0.0 "
    "--lr_decay_by 250 --lr_decay_len 150 --warmup_steps 32 "
    "--pi_ema 0.9868 --pi_ema_end 0.997 --pi_ema_ramp 600 --pi_ema_warm 8.0 "
    "--pi_batch 1024 --horizon_late 200,64,1024"
)
_LAFAN4_ENV = (
    "XLA_PYTHON_CLIENT_MEM_FRACTION=0.88 "
    "XMIMIC_ACTOR_HOLD=3 XMIMIC_ACTOR_SHARE_PI=1 XMIMIC_AOT_CACHE=1 XMIMIC_AOT_LOAD_WORKERS=4 "
    "XMIMIC_AOT_MESSAGE_SHAPES=1 XMIMIC_ARENA_MB=0 XMIMIC_BIN_SAMPLER=icdf XMIMIC_COMPILE_LPT=1 "
    "XMIMIC_COMPILE_WORKERS=4 XMIMIC_CRITIC_ALIGN=128 XMIMIC_CRIT_DEV=1,1 XMIMIC_CRIT_FEAT_W=1 "
    "XMIMIC_CROSS_NODE_CACHE=1 XMIMIC_DISPATCH_THREADS=1 XMIMIC_DUMP_WM=0 XMIMIC_DYNAMIC_DECAY=1 "
    "XMIMIC_FAST_OPTS=ffistep,cbsplit4,ffiwm,ffiwmfit,elubf16,hnbf16,chain,window,once "
    "XMIMIC_FLAT_CONSTS=1 XMIMIC_GAP_BF16_OUT=0 XMIMIC_GAP_SPARSE=1 XMIMIC_GCLIP_MODE=rms "
    "XMIMIC_HARD_FOLLOW_THR=0.1 XMIMIC_IMAG_SOA=1 XMIMIC_JIT_RESET=1 XMIMIC_KIN_SOA=1 "
    "XMIMIC_LEAN_COLLECT=1 XMIMIC_LEAN_SIM=1 XMIMIC_LLVM_PAR=0 XMIMIC_LOG_BG=3 "
    "XMIMIC_PACK_CARRY_W=1 XMIMIC_PACK_MSGS=1 XMIMIC_PAIR=1 XMIMIC_PAIR_AHEAD=1 "
    "XMIMIC_PAIR_LWP=1 XMIMIC_PAIR_SERIAL=0 XMIMIC_PAIR_START=1 XMIMIC_PERSIST=1 "
    "XMIMIC_PERSIST_AUTOTUNE=1 XMIMIC_PREFETCH=1 XMIMIC_PTX_CACHE=1 XMIMIC_PUT_ASYNC=1 "
    "XMIMIC_QUICK_START=1 XMIMIC_RN_FUSE=1 XMIMIC_ROWS_BG=1 XMIMIC_SC_STAY=1 "
    "XMIMIC_SKIP_PI_SORT=1 XMIMIC_STATS_HOST=1 XMIMIC_STATS_RIDE=1 XMIMIC_STEP_WM=1 "
    "XMIMIC_SYM_AT=grad XMIMIC_SYM_CHECK=cache XMIMIC_TAIL_LEAN=1 XMIMIC_TEST_ACT_AOT=1 "
    "XMIMIC_TOUCH=1 XMIMIC_TOUCH_WM=1 XMIMIC_UNIFY_PAIR_GRADS=1 XMIMIC_XLA_DESC=none "
    "XMIMIC_XMF_OLD_WARM=0 XMK_FASTMATH=1 XMK_FMAD=1 XMK_VEC8=2 XMK_W1=0 XMK_XMF_SH=0"
)
_LAFAN4_FLAGS = (
    "--bones_store data/lafan1_compact "
    "--physics nabla --probe_physics nabla --nabla_hull 1 --nabla_defer 0 --nabla_iters 30 "
    "--nabla_defs SPLIT_POST_MINB=16 --nabla_max_contacts 0 --nabla_max_rows 0 "
    "--full_sc 0 --body_every 1 --body_margin 0 --bones_curriculum 0 "
    "--fail_reset 0.3 --soft_k 2.0 --fail_lead 1 --fail_decay 0.99 --reset_keep_sq 1 "
    "--def_share 0.8 --max_episode_steps 125 --ep_long_share 0.25 --src_share 0.0 "
    "--hard_slots 0.25 --hard_follow 1.0 --hard_r22 0.6 --hard_lead 35 --hard_pi_p 0.0 "
    "--wm_low_share 0.0 --enc_hidden 1024,512,256 --dec_hidden 2048,1024,1024,512,256 "
    "--wm_norm rms --wm_sym 1 --wm_mirror 0.0 --wm_window 8 --wm_huber 3.0 --wm_strapdown 1 "
    "--wm_lr_mult 4.5 --wm_lr_end 0.4 --wm_decay_at 2500 --wm_decay_len 2000 "
    "--wm_mom 0.9 --wm_normuon 1 --wm_muon_in 1 --wm_ema 0.9 --wm_body h+pos+vel+near+nvel+pd "
    "--wm_step_gamma 0.96 --wm_batch 1024 --wm_batches 4 "
    "--critic_epochs 2 --critic_minibatches 3 --critic_lr_mult 4.0 --critic_vmax 1 "
    "--critic_sym 1 --critic_hlg 1 --critic_hlg_atoms 32 --critic_hlg_zero_init 1 "
    "--critic_vclip_sym 1 --critic_norm rms --critic_hidden 512,256 --critic_muon 1 "
    "--critic_normuon 1 --critic_rollouts 768 "
    "--pi_sym 1 --pi_gclip 2.0 --pi_gam 1.02 --pi_beta1 0.85 --pi_mom 0.88 "
    "--ns_polar 1 --ns_steps 3 --pi_normuon 1 --pi_muon_in 1 --pi_skip 3 --pi_body 3 "
    "--pi_in_blocks 1 --pi_in_polar 2 --pi_white 0.0 --pi_wd 0.01 "
    "--pi_lr_cos 1 --lr_decay_fix 1 --lr_decay_ret 0.0 --lr_decay_interval 50 "
    "--lr_decay_by 200 --lr_decay_len 416 --pi_lr_mult 9.31 --pi_lr_end 0.4 "
    "--pi_ema 0.92 --pi_ema_end 0.985 --pi_ema_ramp 400 --pi_ema_warm 4.0 "
    "--term_rot 1.5 --horizon 24 --horizon_late= --eprobe_share 0.0 --prober_gpu 0 "
    "--max_minutes 0 --log_every 50 --ckpt_every 50 --iterations 600 --num_envs 4096 "
    "--buffer_steps 300 --newton_contacts 0 --joint_torque_limit 0 --train_friction -1.0 "
    "--action_prior_rho 0.25 --cot_clip 3.0 --cot_clip_mode rms --term_pen 2.0 "
    "--pi_term_credit 1 --soft_tilt 1 --soft_height_horizon 64 "
    "--p_init_gap 0.0 --leg_gap_w 0.0 --body_gap_w 0.0 --body_gap_lead 1.0 "
    "--reset_push 0.0 --reset_push_size 1.6 --warmup_steps 16 "
    "--pi_batch 1536 --utd 0.303"
)
FORMS = {
    "bones1": ("1GPU", _BONES1_ENV, _BONES1_FLAGS),
    "bones4": ("AWLL", _BONES4_ENV, _BONES4_FLAGS),
    "lafan1": ("1GPU", _LAFAN1_ENV, _LAFAN1_FLAGS),
    "lafan4": ("AWLL", _LAFAN4_ENV, _LAFAN4_FLAGS),
}


def form(argv):
    """--form NAME: set the switches of the form (unless set already) and put its layout and flags in front of the other flags."""
    if "--form" not in argv:
        return argv
    i = argv.index("--form")
    layout, env, flags = FORMS[argv[i + 1]]
    for kv in env.split():
        k, v = kv.split("=", 1)
        os.environ.setdefault(k, v)
    print(f"form {argv[i + 1]}: layout {layout} | " + " ".join(f"{kv.split('=')[0]}={os.environ[kv.split('=')[0]]}" for kv in env.split()) + f" | {flags}", flush=True)
    # --iterations 100000: the forms stop by --max_minutes (the default of 3500 iterations would end a fast form after a minute)
    return ["--layout", layout, "--iterations", "100000"] + flags.split() + argv[:i] + argv[i + 2:]


def runtime_defaults():
    """XLA and JAX settings, unless set already (they must be in place before JAX starts, and spawned prober processes
    inherit them): cuBLAS for every GEMM (Triton GEMM fusions are slower for these sizes on Hopper), 90 % of the GPU memory
    preallocated, and a persistent compilation cache (with XLA's autotuning cache) so that later runs load their programs
    instead of compiling them. Python tracebacks are left out of the compiled programs' metadata, which halves cache loads."""
    from xmimic import ahead, early

    # Hopper (sm_90) wants L40S-bw spoof + cuBLAS; Blackwell (sm_120), Ada (sm_89) & Ampere sm_86 want native desc + Triton GEMM.
    if os.environ.get("XMIMIC_XLA_DESC") != "auto":
        xla_description()  # starts this process again, so before the card is asked
    early.memory()
    early.modules()
    ahead.look()  # the code as this launch finds it
    cc, vram_mb, gpu_name = _gpu_info()
    arch_tag = _gpu_arch_tag(cc, gpu_name)
    if os.environ.get("XMIMIC_XLA_DESC") == "auto":
        os.environ["XMIMIC_XLA_DESC"] = "bw" if cc == (9, 0) else "none"
        xla_description()
    desc_name = os.environ.get("XMIMIC_XLA_DESC", "")
    desc_tag = ""
    if desc_name not in ("", "none", "0"):
        attrs = XLA_DESCS.get(desc_name) or {int(k): int(v) for k, v in (kv.split("=") for kv in desc_name.split(","))}
        desc_tag = "desc" + "_".join(f"{k}-{v}" for k, v in sorted(attrs.items()))
    flags = os.environ.get("XLA_FLAGS", "")
    if "xla_gpu_enable_triton_gemm" not in flags and cc not in ((8, 6), (8, 9)) and cc[0] < 12:
        flags = (flags + " --xla_gpu_enable_triton_gemm=false").strip()
    # XOmnia verified 3.00x pol compile recipe: default llvm_par=0 (never set xla_gpu_force_compilation_parallelism=1).
    llvm_par = os.environ.get("XMIMIC_LLVM_PAR", "0").strip()
    if llvm_par == "0" and "xla_gpu_enable_llvm_module_compilation_parallelism" not in flags:
        flags = (flags + " --xla_gpu_enable_llvm_module_compilation_parallelism=false").strip()
    base_cache = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "xmimic")
    # Safe per-GPU-arch persistent autotune cache; NEVER enable xla_gpu_kernel_cache_file (cross-arch/NVLink poisoning).
    if os.environ.get("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "").strip().lower() in ("", "all"):
        os.environ["JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES"] = "xla_gpu_per_fusion_autotune_cache_dir"
    if os.environ.get("XMIMIC_PERSIST_AUTOTUNE", "1") != "0" and "xla_gpu_per_fusion_autotune_cache_dir" not in flags:
        at_dir = os.environ.get("XLA_AUTOTUNE_CACHE_DIR") or os.path.join(base_cache, f"autotune_{arch_tag}")
        if desc_tag and not at_dir.rstrip("/").endswith(desc_tag):
            at_dir = at_dir.rstrip("/") + "_" + desc_tag
        os.environ["XLA_AUTOTUNE_CACHE_DIR"] = at_dir
        try:
            os.makedirs(at_dir, exist_ok=True)
        except OSError:
            pass
        flags = (flags + f" --xla_gpu_per_fusion_autotune_cache_dir={at_dir}").strip()
    os.environ["XLA_FLAGS"] = flags
    if 0 < vram_mb <= 14000:
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    else:
        os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.9")
    os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "1")
    os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "0")
    if "JAX_COMPILATION_CACHE_DIR" not in os.environ:
        jdir = os.path.join(base_cache, f"jax_{arch_tag}")
        if desc_tag:
            jdir = jdir + "_" + desc_tag
        os.environ["JAX_COMPILATION_CACHE_DIR"] = jdir
    aot_mode = os.environ.get("XMIMIC_AOT_CACHE", "0").strip().lower()
    if aot_mode not in ("", "0", "off", "false"):
        # Keep JAX's persistent cache enabled for setup JITs (saves ~5-6s warm startup); AOTCache skips main lowering/compile.
        os.environ.setdefault("JAX_ENABLE_COMPILATION_CACHE", "true")
        aot_dir = os.environ.get("XMIMIC_AOT_CACHE_DIR") or os.path.join(base_cache, f"aot_v1_{arch_tag}")
        if desc_tag and not aot_dir.rstrip("/").endswith(desc_tag):
            aot_dir = aot_dir.rstrip("/") + "_" + desc_tag
        os.environ["XMIMIC_AOT_CACHE_DIR"] = aot_dir
    os.environ.setdefault("JAX_INCLUDE_FULL_TRACEBACKS_IN_LOCATIONS", "false")
    os.environ.setdefault("JAX_SKIP_CUDA_CONSTRAINTS_CHECK", "1")
    os.environ.setdefault("MUJOCO_GL", "disable")  # no window: MuJoCo looks for one in a process of its own
    return arch_tag, vram_mb


def main(argv=None):
    user_argv = sys.argv[1:] if argv is None else list(argv)
    argv = form(user_argv)
    card, vram_mb = runtime_defaults()
    explicit = {a.partition("=")[0] for a in user_argv}
    if 0 < vram_mb <= 14000:
        low = []
        for k, v in (("--num_envs", "2048"), ("--buffer_steps", "500"), ("--pi_batch", "512"), ("--wm_batch", "512")):
            if k not in explicit:
                low += [k, v]
        if low:
            print(f"low-VRAM GPU ({vram_mb} MiB): applying {' '.join(low)} (override with explicit flags)", flush=True)
            argv = argv + low
    from xmimic import ahead, early
    from xmimic.config import parse_args

    cfg = parse_args(argv)
    early.cards(cfg.gpus)
    if cfg.layout in ("1GPU", "AWLL"):
        if ahead.find(argv, card):  # does everything match an earlier launch? If not, no thread
            ahead.start()
    from xmimic.compact_io import prefetch

    gc.disable()  # until runtime.freeze_gc: a start-up only allocates, and every pass over it costs 0.1 to 0.5 s
    read = prefetch(cfg)  # the motion library is read while Python imports JAX
    if cfg.layout in ("1GPU", "AWLL"):
        ahead.give_to_jax()
    if cfg.layout == "1GPU":
        if read is not None:
            from xmimic.card_copy import first_use, to_card

            first_use()
            read.place(to_card)  # and goes to the card while Python imports the trainer
        from xmimic import single_gpu

        single_gpu.run(cfg, read)
    else:
        from xmimic import multi_gpu

        multi_gpu.run(cfg, read)


if __name__ == "__main__":
    main()
