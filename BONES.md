# BONES-SEED with XMimic

This page explains how to prepare BONES-SEED, train on it and evaluate the policies. First follow [Getting Started](README.md#getting-started), then run all steps in the same terminal, from the folder of this repository.

You need glibc 2.35 or newer, an NVIDIA driver 580 or newer, and about 100 GB of free space, preferably on a local disk. We tested these steps on Ubuntu 22.04. On older systems, use a container.

## 1. Install MimicNow

We use the data tools and the evaluation of [MimicNow](https://github.com/wangyenjen/MimicNow) without changes.

```bash
MN="$PWD/../MimicNow"
MPY="$MN/.venv/bin/python"
git clone https://github.com/wangyenjen/MimicNow.git "$MN"
git -C "$MN" checkout --detach 5b88138e0ceebb16f29b692da0d216090c216c86
git clone https://github.com/isaac-sim/IsaacLab.git "$MN/IsaacLab"
git -C "$MN/IsaacLab" checkout --detach 46d6cc3d7b115906fad12efd372fbf69f4e3d3ed
uv venv --python 3.12 "$MN/.venv"
(cd "$MN" && uv pip install --python .venv/bin/python --no-deps \
  --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  --extra-index-url https://pypi.nvidia.com -r requirements.lock.txt)
```

If the commit of MimicNow is no longer available, use its newest `main`.

## 2. Download the motions

Request access to [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) on Hugging Face, accept its license and set your token as `HF_TOKEN`. The download has 23.5 GB.

```bash
umask 077     # new files are only readable for you
(cd "$MN" && "$MPY" tools/download_bones_seed.py)
```

## 3. Prepare the motions

```bash
META="$MN/data/bones_seed/metadata/seed_metadata_v004.parquet"
INDICES="$MN/configs/bones_seed_paper_129514_indices.txt"
STORE="$PWD/data/bones_seed"
"$MPY" "$MN/tools/prepare_bones_seed.py" --clip-indices "$INDICES" --output-dir "$STORE" --workers 8
"$MPY" "$MN/tools/prepare_curricula.py" --motion-dir "$STORE" --metadata "$META" --out-dir "$STORE/curricula"
"$MPY" tools/author_mask.py "$META" "$INDICES" --verify-store "$STORE" > "$STORE/selection.json"
"$PY_TRAIN" tools/pack_bones.py "$STORE"
```

The first two commands convert the motions to 50 frames per second and group similar ones. The third one checks that these are the 129,514 motions of the MimicNow paper, and ends with an error if they are not. The last one packs them for the GPU. This is only needed once and takes about 6 minutes on a local disk.

## 4. Train

```bash
bash run_best.sh bones1 runs/bones1 0 --bones_store $STORE     # one GPU
bash run_best.sh bones4 runs/bones4 0 --bones_store $STORE     # four GPUs
```

The first run compiles for a few minutes, every run after it starts fast.

## 5. Evaluate

```bash
"$MPY" tools/eval_bones.py runs/bones1 $STORE runs/bones1/newton --mimicnow "$MN" --selection "$META" "$INDICES"
```

This runs the unmodified Newton evaluation of MimicNow on the last checkpoint and takes about 10 minutes on an H100. Every motion is tracked once from its first frame. It counts as failed if the height of the pelvis is off by more than 0.25 m or the robot is tilted too far from the reference. With `--baseline`, the released policy of MimicNow is evaluated as well.

## License

Training data includes Motion Data by Bones Studio (https://bones.studio/). Use of the underlying dataset is subject to the BONES Motion Capture Dataset License Agreement. We do not redistribute the motions or their names. Please also keep the converted motions, their names and evaluation files with results of single motions private.
