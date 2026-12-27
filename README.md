# XMimic: Learning Humanoid Motion Tracking in Under a Minute

This repository provides the implementation of XMimic for the paper:

[XMimic and XSoma: Learning Humanoid Motion Tracking and Locomotion in Under a Minute](https://nico-bohlinger.github.io/papers/2026_xmimic_xsoma.pdf)\
Nico Bohlinger, Jan Peters

[Paper](https://nico-bohlinger.github.io/papers/2026_xmimic_xsoma.pdf) / [XSoma](https://github.com/nico-bohlinger/xsoma) / [Everything we tried](TRIED.md)

<img src="figures/xmimic.gif" width="100%" alt="XMimic motion tracking on the Unitree G1">

## Overview

XMimic learns to track all 129,514 motions of the BONES-SEED dataset without a failure in 58 seconds on one H100, and in 35 seconds on four. The policy is optimized with analytic gradients through imagined rollouts in a learned world model, and the complete training loop is compiled with JAX and custom GPU kernels.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/bones_dark.png">
  <img alt="Failed motions and return on BONES-SEED over the training time" src="figures/bones.png">
</picture>

[TRIED.md](TRIED.md) lists every experiment since the first version, including the ones that did not work. You can also give it to your coding agent.

## Getting Started

You need Linux, an NVIDIA GPU and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/nico-bohlinger/xmimic.git
cd xmimic
uv venv --seed --python 3.11 .venv
source .venv/bin/activate
pip install -r requirements.txt
source tools/fast_env.sh
bash tools/download_data.sh
```

Train on LAFAN1 with one or four GPUs:

```bash
bash run_best.sh lafan1 runs/lafan1 0
bash run_best.sh lafan4 runs/lafan4 0
```

Here, the arguments are the preset, a new folder for the run, and the seed. The policies are evaluated automatically after the training. The first run compiles for a few minutes, every run after it starts fast.

Train on BONES-SEED with one or four GPUs:

```bash
bash run_best.sh bones1 runs/bones1 0 --bones_store $STORE
bash run_best.sh bones4 runs/bones4 0 --bones_store $STORE
```

The BONES-SEED dataset is not included and has to be obtained separately under its own license. [BONES.md](BONES.md) explains how to prepare it in `$STORE` and how to evaluate the policies. All presets and further options are in [docs/details.md](docs/details.md).

## Citation

```bibtex
@article{bohlinger2026xmimic,
  title={XMimic and XSoma: Learning Humanoid Motion Tracking and Locomotion in Under a Minute},
  author={Bohlinger, Nico and Peters, Jan},
  journal={arXiv preprint arXiv:2611.20452},
  year={2026}
}
```

## License

This code is released under the MIT license and builds on several other projects, see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The GIF and policies trained on LAFAN1 are only for non-commercial use (CC BY-NC-ND 4.0).

Training data includes Motion Data by Bones Studio (https://bones.studio/). Use of the underlying dataset is subject to the BONES Motion Capture Dataset License Agreement.
