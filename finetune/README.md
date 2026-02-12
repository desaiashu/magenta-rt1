# Magenta RT Fine-Tuning

Fine-tune Magenta RT on your own music.

## Setup

Make sure you're in the `magenta-rt` conda environment:
```bash
conda activate magenta-rt
```

## Directory Structure

```
finetune/
├── finetune.py           # Main script
├── data/
│   ├── raw/              # Your audio files (organized by dataset name)
│   │   ├── dj-intros/
│   │   ├── loops/
│   │   └── tracks/
│   └── prepared/         # Tokenized TFRecords (auto-generated)
└── checkpoints/          # Fine-tuned model checkpoints
```

## Step 1: Add Audio

Put your audio files (`.wav`, `.mp3`, `.flac`, `.ogg`) into a subfolder under `data/raw/`:
```bash
mkdir -p data/raw/my-dataset
cp ~/music/*.wav data/raw/my-dataset/
```

> **Tip:** ~30 minutes of consistent audio is the recommended minimum.

## Step 2: Prepare (Tokenize)

```bash
python finetune.py prepare --dataset my-dataset
```

This runs your audio through SpectroStream and MusicCoCa to create training tokens. Takes ~9s per file. Already-processed files are skipped on re-runs.

Options:
- `--force` — Re-prepare all files from scratch
- `--filter-quiet` — Skip quiet audio clips

## Step 3: Train

```bash
python finetune.py train --dataset my-dataset --tag=base --batch-size=1
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--dataset` | *(required)* | One or more prepared datasets |
| `--tag` | `base` | Model size (`base` or `large`) |
| `--batch-size` | `2` | Reduce to `1` if OOM on RTX 4090 |
| `--steps` | `6000` | Total training steps |
| `--save-every` | `1000` | Checkpoint save interval |
| `--experiment-name` | `default` | Subfolder name for checkpoints |

### Multi-Dataset Training

Combine multiple prepared datasets in one run:
```bash
python finetune.py train --dataset dj-intros loops tracks --tag=base
```

### Monitoring

Loss and accuracy are printed every 100 steps. Watch for:
- **Accuracy 40-60%** — Learning your style (good)
- **Accuracy >80%** — Overfitting / memorizing your tracks (try an earlier checkpoint)

## Step 4: Generate

Generate with a text prompt:
```bash
python finetune.py generate --dataset my-dataset --prompt "deep house" --duration 30
```

Use one of your own tracks as a style reference:
```bash
python finetune.py generate --dataset my-dataset --prompt /path/to/your/track.wav --duration 30
```

Output is saved to `output.wav` in your current directory by default. Use `--output` to change:
```bash
python finetune.py generate --dataset my-dataset --prompt "deep house" --output ~/music/generated.wav
```

### Comparing Checkpoints

Checkpoints are saved every 1000 steps. Earlier checkpoints = more creative, later = more like your training data:
```bash
# More creative (learned less of your style)
python finetune.py generate --dataset my-dataset --prompt "deep house" \
  --checkpoint checkpoints/my-dataset/default/checkpoint_2000

# More faithful (deeper fine-tune)
python finetune.py generate --dataset my-dataset --prompt "deep house" \
  --checkpoint checkpoints/my-dataset/default/checkpoint_6000
```

Options:
- `--output` — Output file path (default: `output.wav` in current directory)
- `--duration` — Length in seconds (default: `30`)
- `--tag` — Must match the tag used for training
- `--checkpoint` — Path to a specific checkpoint (default: latest)

## Troubleshooting

### GPU not detected
```bash
python -c "import jax; print(jax.devices())"
```
Should show `[CudaDevice(id=0)]`. If it shows `CpuDevice`, re-activate your conda env:
```bash
conda deactivate && conda activate magenta-rt
```

### OOM during training
- Use `--batch-size=1`
- Use `--tag=base` (not `large`)
- Make sure no other GPU processes are running: `nvidia-smi`
