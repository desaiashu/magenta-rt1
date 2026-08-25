#!/usr/bin/env python3
"""Local fine-tuning script for Magenta RT.

Usage:
  # Step 1: Prepare training data (put audio files in data/raw/)
  python finetune.py prepare

  # Step 2: Train the model
  python finetune.py train

  # Step 3: Generate with your fine-tuned model
  python finetune.py generate --prompt "your prompt here"

Directory structure:
  finetune/
  ├── finetune.py          (this script)
  ├── data/
  │   ├── raw/             (put your audio files here: wav, mp3, flac, ogg)
  │   └── prepared/        (tokenized TFRecords will be written here)
  └── checkpoints/         (fine-tuned model checkpoints saved here)
"""

import argparse
import os
import pathlib
import sys

# Add parent directory to path so we can import magenta_rt
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np
import tqdm

# Lazy imports to avoid loading heavy libraries before needed
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
DATA_RAW_DIR = SCRIPT_DIR / "data" / "raw"
DATA_PREPARED_DIR = SCRIPT_DIR / "data" / "prepared"
CHECKPOINTS_DIR = SCRIPT_DIR / "checkpoints"

AUDIO_EXTENSIONS = ("wav", "mp3", "flac", "ogg", "aif", "aiff")


def find_audio_files(audio_dir: pathlib.Path) -> list[pathlib.Path]:
    """Recursively find all audio files in the given directory."""
    files = []
    for ext in AUDIO_EXTENSIONS:
        files.extend(audio_dir.glob(f"**/*.{ext}"))
    return sorted(files)


def _prepare_one_dataset(dataset_name, args):
    """Prepare a single dataset: tokenize audio files into TFRecords."""
    import json
    import tensorflow as tf
    from magenta_rt.finetune import data as data_lib
    from magenta_rt import audio as audio_lib

    raw_dir = DATA_RAW_DIR / dataset_name
    prepared_dir = DATA_PREPARED_DIR / dataset_name
    prepared_dir.mkdir(parents=True, exist_ok=True)

    audio_files = find_audio_files(raw_dir)
    if not audio_files:
        print(f"No audio files found in {raw_dir}")
        print(f"Supported formats: {', '.join(AUDIO_EXTENSIONS)}")
        sys.exit(1)

    # Load manifest of already-prepared files
    manifest_path = prepared_dir / "prepared_files.json"
    if manifest_path.exists() and not args.force:
        with open(manifest_path) as f:
            manifest = json.load(f)
    else:
        manifest = {}

    # Filter to only new/modified files
    files_to_process = []
    for audio_path in audio_files:
        key = str(audio_path.relative_to(raw_dir))
        mtime = str(audio_path.stat().st_mtime)
        if key in manifest and manifest[key] == mtime and not args.force:
            continue
        files_to_process.append((audio_path, key, mtime))

    if not files_to_process:
        print(f"All {len(audio_files)} files already prepared. Use --force to re-prepare.")
        return

    skipped = len(audio_files) - len(files_to_process)
    print(f"Found {len(audio_files)} audio files total ({skipped} already prepared, {len(files_to_process)} new)")
    for f, _, _ in files_to_process[:10]:
        print(f"  {f.name}")
    if len(files_to_process) > 10:
        print(f"  ... and {len(files_to_process) - 10} more")

    # Create featurizer
    print("\nLoading codec and style models for tokenization...")
    featurizer = data_lib.Featurizer(
        filter_quiet=args.filter_quiet,
        min_clip_seconds=2,
        include_style_embeddings=True,
    )

    # Process audio files into TFRecords (append if existing)
    output_path = str(prepared_dir / "training_examples.recordio")
    records_count = 0

    # If force or first run, overwrite; otherwise append
    if args.force or not os.path.exists(output_path):
        write_mode = "w"
    else:
        write_mode = "a"

    print(f"\nTokenizing audio files... ({'overwriting' if write_mode == 'w' else 'appending to'} TFRecords)")
    writer = tf.io.TFRecordWriter(output_path)
    for audio_path, key, mtime in tqdm.tqdm(files_to_process, desc="Processing"):
        try:
            audio_input = audio_lib.Waveform.from_file(str(audio_path))
            for example in featurizer.process(audio_input):
                records_count += 1
                writer.write(example.SerializeToString())
            manifest[key] = mtime
        except Exception as e:
            print(f"\n  Skipping {audio_path.name}: {e}")
    writer.close()

    # Save updated manifest
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n{records_count} new training examples written to {output_path}")
    print(f"Total files prepared: {len(manifest)}")

    if records_count == 0 and write_mode == "w":
        print("No examples were generated. Check your audio files.")
        sys.exit(1)

    # Compute and save style embeddings for in-distribution steering
    print("\nComputing style embedding statistics...")

    def decode_fn(record_bytes):
        return tf.io.parse_single_example(
            record_bytes,
            {"style_embeddings": tf.io.FixedLenFeature([], dtype=tf.string)},
        )

    style_embeddings = []
    for batch in tf.data.TFRecordDataset([output_path]).map(decode_fn):
        embed = tf.io.parse_tensor(
            batch["style_embeddings"], out_type=tf.float32
        ).numpy()
        style_embeddings.append(np.mean(embed, axis=0))

    style_embeddings = np.array(style_embeddings)
    mean_embed = np.mean(style_embeddings, axis=0)

    from sklearn.cluster import KMeans

    n_clusters = min(5, len(style_embeddings))
    kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init=10)
    kmeans.fit(style_embeddings)

    np.save(str(prepared_dir / "style_embeddings.npy"), style_embeddings)
    np.save(str(prepared_dir / "mean_style_embed.npy"), mean_embed)
    np.save(str(prepared_dir / "cluster_centroids.npy"), kmeans.cluster_centers_)

    print(f"Saved style embeddings to {prepared_dir}")


def cmd_prepare(args):
    """Prepare training data: tokenize audio files into TFRecords."""
    datasets = args.dataset
    print(f"Preparing {len(datasets)} dataset(s): {', '.join(datasets)}")
    for i, ds in enumerate(datasets):
        print(f"\n{'='*60}")
        print(f"[{i+1}/{len(datasets)}] Preparing dataset: {ds}")
        print(f"{'='*60}")
        _prepare_one_dataset(ds, args)
    dataset_flag = ' '.join(datasets)
    print(f"\nAll datasets prepared! Run: python finetune.py train --dataset {dataset_flag}")


def cmd_train(args):
    """Fine-tune the Magenta RT model on prepared data."""
    import os
    # Prevent TensorFlow from pre-allocating GPU memory (leave it for JAX)
    os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
    import seqio
    import t5x
    import clu.data
    import tensorflow as tf
    import tensorflow.data as tf_data
    # Hide GPUs from TF so it doesn't compete with JAX for VRAM
    tf.config.set_visible_devices([], 'GPU')
    from magenta_rt.finetune import finetuner
    from magenta_rt.finetune import tasks

    datasets = args.dataset

    # Validate all datasets exist and collect TFRecord paths
    tfrecord_paths = []
    for ds in datasets:
        prepared_dir = DATA_PREPARED_DIR / ds
        tfrecord_path = str(prepared_dir / "training_examples.recordio")
        if not os.path.exists(tfrecord_path):
            print(f"No prepared data found at {tfrecord_path}")
            print(f"Run 'python finetune.py prepare --dataset {ds}' first.")
            sys.exit(1)
        tfrecord_paths.append(tfrecord_path)

    combined_name = "+".join(sorted(datasets))
    task_name = f"magenta_rt_finetune_{combined_name.replace('-', '_').replace('+', '_')}"
    run_name = args.experiment_name or combined_name
    output_dir = str(CHECKPOINTS_DIR / run_name)

    print(f"Training on {len(datasets)} dataset(s): {', '.join(datasets)}")
    print(f"TFRecord files: {len(tfrecord_paths)}")

    # Register SeqIO task
    print("Registering training task...")
    if task_name in seqio.TaskRegistry.names():
        seqio.TaskRegistry.remove(task_name)
        seqio.TaskRegistry.remove(task_name + "_eval")

    # SeqIO's TFExampleDataSource expects a glob pattern, not comma-separated
    # paths. When training on multiple datasets, symlink all recordio files
    # into a single directory so a glob pattern can match them all.
    if len(tfrecord_paths) == 1:
        combined_filepattern = tfrecord_paths[0]
    else:
        import tempfile
        combined_dir = pathlib.Path(
            tempfile.mkdtemp(prefix="magenta_rt_combined_", dir=str(DATA_PREPARED_DIR))
        )
        for i, src in enumerate(tfrecord_paths):
            dst = combined_dir / f"training_examples_{i}.recordio"
            dst.symlink_to(src)
        combined_filepattern = str(combined_dir / "*.recordio")
        print(f"Combined data via symlinks: {combined_filepattern}")

    tasks.register_task(
        name=task_name,
        split_to_filepattern={
            "train": combined_filepattern,
            "validation": combined_filepattern,
        },
        reader_cls=tf_data.TFRecordDataset,
        acoustic_key="acoustic_tokens",
        style_key="style_tokens",
        encoder_codec_rvq_depth=4,
        decoder_codec_rvq_depth=16,
        max_prompt_secs=10,
    )

    # Create data iterator
    print("Creating data iterator...")
    train_dataset_cfg = t5x.utils.DatasetConfig(
        mixture_or_task_name=task_name,
        task_feature_lengths={"inputs": 1006, "targets": 800},
        split="train",
        batch_size=args.batch_size,
        shuffle=True,
        use_cached=False,
        pack=True,
        module=None,
        seed=42,
    )

    train_ds = t5x.utils.get_dataset(
        cfg=train_dataset_cfg,
        shard_id=0,
        num_shards=1,
        feature_converter_cls=seqio.EncDecFeatureConverter,
    )
    train_iter = clu.data.dataset_iterator.TfDatasetIterator(
        train_ds, checkpoint=False
    )

    # Initialize finetuner
    print(f"\nInitializing finetuner (tag={args.tag}, batch_size={args.batch_size})...")
    ft = finetuner.MagentaRTFinetuner(
        tag=args.tag,
        output_dir=output_dir,
        batch_size=args.batch_size,
    )

    # Save run metadata
    from datetime import datetime
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "run-info.txt"), "w") as f:
        f.write(f"date: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
        f.write(f"datasets: {', '.join(datasets)}\n")
        f.write(f"tag: {args.tag}\n")
        f.write(f"batch_size: {args.batch_size}\n")
        f.write(f"steps: {args.steps}\n")
        f.write(f"save_every: {args.save_every}\n")

    # Train
    print(f"Training for {args.steps} steps (saving every {args.save_every} steps)...")
    print(f"Checkpoints will be saved to: {output_dir}")
    ft.train(
        train_iter=train_iter,
        num_steps=args.steps,
        save_ckpt_period=args.save_every,
    )

    # Save style embeddings from all datasets alongside checkpoint
    import shutil
    for ds in datasets:
        prepared_dir = DATA_PREPARED_DIR / ds
        for fname in ["mean_style_embed.npy", "cluster_centroids.npy"]:
            src = prepared_dir / fname
            if src.exists():
                dst_name = f"{ds}_{fname}" if len(datasets) > 1 else fname
                shutil.copy(str(src), os.path.join(output_dir, dst_name))

    print(f"\nTraining complete!")
    print(f"Final loss: {ft.loss[-1]}")
    print(f"Final accuracy: {ft.accuracy[-1]}")
    dataset_flag = ' '.join(f'--dataset {ds}' for ds in datasets)
    print(f"\nTo generate with this model:")
    print(f"  python finetune.py generate {dataset_flag} --prompt 'your prompt'")


def _find_checkpoint(name):
    """Find the latest checkpoint for a given run name. Returns None if not specified."""
    if not name:
        return None
    ckpt_dir = CHECKPOINTS_DIR / name
    if not ckpt_dir.exists():
        print(f"No checkpoint folder found at {ckpt_dir}")
        available = sorted(d.name for d in CHECKPOINTS_DIR.iterdir() if d.is_dir()) if CHECKPOINTS_DIR.exists() else []
        if available:
            print(f"Available: {', '.join(available)}")
        else:
            print("Run 'python finetune.py train' first.")
        sys.exit(1)
    ckpts = sorted(
        [d for d in ckpt_dir.iterdir() if d.name.startswith("checkpoint_")],
        key=lambda d: int(d.name.split("_")[1]),
    )
    if not ckpts:
        print(f"No checkpoints found in {ckpt_dir}")
        sys.exit(1)
    return str(ckpts[-1])


def _run_generation(mrt, args, label_prefix, dataset_name, training_style=None):
    """Run the generation loop and save output files."""
    import re
    from datetime import datetime
    from magenta_rt import audio as audio_lib, audio

    # Parse prompts
    prompts = []
    for p in args.prompt:
        path = pathlib.Path(p)
        if path.exists():
            prompts.append(audio_lib.Waveform.from_file(str(path)))
        else:
            prompts.append(p)

    styles = np.array([mrt.embed_style(p) for p in prompts])
    style = styles.mean(axis=0)

    # Blend with training data's style embedding if available
    style_mix = getattr(args, 'style_mix', 0.0) or 0.0
    if training_style is not None and style_mix > 0:
        base_style = (1.0 - style_mix) * style + style_mix * training_style
        print(f"Style mix: {style_mix:.0%} training data + {1.0 - style_mix:.0%} prompt")
    else:
        base_style = style

    num_chunks = int(np.ceil(args.duration / mrt.config.chunk_length))
    num_samples = round(args.duration * mrt.sample_rate)

    # Sampling parameters
    gen_kwargs = {}
    if args.temperature is not None:
        gen_kwargs["temperature"] = args.temperature
    if args.topk is not None:
        gen_kwargs["topk"] = args.topk
    if args.guidance_weight is not None:
        gen_kwargs["guidance_weight"] = args.guidance_weight
    if gen_kwargs:
        print(f"Sampling params: {gen_kwargs}")

    # Variation controls
    style_noise = getattr(args, 'style_noise', 0.0) or 0.0
    vary_temp = getattr(args, 'vary_temp', 0.0) or 0.0
    if style_noise > 0 or vary_temp > 0:
        print(f"Variation: style_noise={style_noise}, vary_temp={vary_temp}")

    # Build prompt slug for filename
    text_prompts = [p for p in args.prompt if not pathlib.Path(p).exists()]
    prompt_slug = "_".join(text_prompts)[:40] if text_prompts else "audio"
    prompt_slug = re.sub(r'[^\w\-]', '_', prompt_slug).strip('_')

    for i in range(args.count):
        if args.output and args.count == 1 and not label_prefix:
            output_path = args.output
        else:
            gen_dir = SCRIPT_DIR / "generated" / dataset_name
            gen_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%m%d_%H%M%S")
            output_path = str(gen_dir / f"{prompt_slug}_{dataset_name}_{timestamp}.wav")

        label = f"[{label_prefix}{i+1}/{args.count}] " if args.count > 1 or label_prefix else ""

        # Apply per-clip variations
        current_style = base_style.copy()
        current_kwargs = gen_kwargs.copy()

        if style_noise > 0:
            noise = np.random.normal(0, style_noise, size=current_style.shape)
            current_style = current_style + noise
            # Normalize if needed, though typically not strictly required for style embeddings here
        
        if vary_temp > 0:
            base_temp = gen_kwargs.get("temperature", 1.1) 
            delta = np.random.uniform(-vary_temp, vary_temp)
            new_temp = max(0.1, base_temp + delta)
            current_kwargs["temperature"] = new_temp
            print(f"{label}Temp: {new_temp:.2f}")

        print(f"\n{label}Generating {args.duration}s of audio ({num_chunks} chunks)...")

        chunks = []
        state = None
        for _ in tqdm.tqdm(range(num_chunks)):
            chunk, state = mrt.generate_chunk(state=state, style=current_style, **current_kwargs)
            chunks.append(chunk)

        generated = audio.concatenate(chunks)[:num_samples]
        generated.write(output_path)
        print(f"{label}Saved to {output_path}")


def _load_training_style(checkpoint_dir):
    """Load the mean style embedding from a checkpoint's parent folder."""
    if not checkpoint_dir:
        return None
    # Style embed files are in the run folder (parent of checkpoint_NNNN)
    run_dir = pathlib.Path(checkpoint_dir).parent
    # Single-dataset case
    single = run_dir / "mean_style_embed.npy"
    if single.exists():
        return np.load(str(single))
    # Multi-dataset case: average all per-dataset embeddings
    multi = sorted(run_dir.glob("*_mean_style_embed.npy"))
    if multi:
        embeds = [np.load(str(f)) for f in multi]
        return np.mean(embeds, axis=0)
    return None


def cmd_generate(args):
    """Generate audio using the fine-tuned model."""
    from magenta_rt import system

    # Resolve checkpoint: explicit path > experiment name > dataset name
    run_name = args.experiment_name or args.dataset
    checkpoint_dir = args.checkpoint or _find_checkpoint(run_name)
    dataset_name = run_name or "base"

    if checkpoint_dir:
        print(f"Loading fine-tuned checkpoint: {checkpoint_dir}")
    else:
        print("Using pre-trained base model")

    # Load training data's style embedding for blending
    training_style = _load_training_style(checkpoint_dir)
    if training_style is not None and args.style_mix:
        print(f"Loaded training style embedding for {args.style_mix:.0%} mix")
    elif args.style_mix and training_style is None:
        print("Warning: --style-mix specified but no mean_style_embed.npy found in checkpoint folder")

    print(f"Model size: {args.tag}")

    mrt = system.MagentaRT(
        tag=args.tag,
        lazy=False,
        checkpoint_dir=checkpoint_dir,
        device="gpu",
    )

    _run_generation(mrt, args, "", dataset_name, training_style=training_style)

    # Generate control set with base model if requested
    if args.control and args.dataset:
        print(f"\n{'='*60}")
        print("Generating control set with pre-trained base model...")
        print(f"{'='*60}")

        mrt_base = system.MagentaRT(
            tag=args.tag,
            lazy=False,
            checkpoint_dir=None,
            device="gpu",
        )

        _run_generation(mrt_base, args, "control ", "base")


def main():
    parser = argparse.ArgumentParser(
        description="Magenta RT fine-tuning script",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # -- prepare --
    prep = subparsers.add_parser("prepare", help="Tokenize audio files for training")
    prep.add_argument(
        "--dataset",
        nargs="+",
        required=True,
        help="Name(s) of dataset folder(s) inside data/raw/ (e.g. --dataset dj-intros loops tracks)",
    )
    prep.add_argument(
        "--filter-quiet", action="store_true", help="Filter out quiet audio clips"
    )
    prep.add_argument(
        "--force", action="store_true", help="Re-prepare all files, ignoring cache"
    )

    # -- train --
    train = subparsers.add_parser("train", help="Fine-tune the model")
    train.add_argument(
        "--dataset",
        nargs="+",
        required=True,
        help="Name(s) of dataset(s) to train on (e.g. --dataset dj-intros loops tracks)",
    )
    train.add_argument(
        "--tag",
        default="base",
        choices=["base", "large"],
        help="Model size (default: base, recommended for RTX 4090)",
    )
    train.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Batch size (default: 2, reduce to 1 if OOM)",
    )
    train.add_argument(
        "--steps", type=int, default=6000, help="Number of training steps"
    )
    train.add_argument(
        "--save-every", type=int, default=1000, help="Save checkpoint every N steps"
    )
    train.add_argument(
        "--experiment-name",
        default=None,
        help="Name for this run (checkpoint folder name, defaults to dataset name)",
    )

    # -- generate --
    gen = subparsers.add_parser("generate", help="Generate with fine-tuned model")
    gen.add_argument(
        "--dataset",
        default=None,
        help="Name of dataset (omit to use pre-trained base model)",
    )
    gen.add_argument(
        "--prompt", nargs="+", required=True, help="Text prompt(s) or audio file path(s)"
    )
    gen.add_argument(
        "--output", default=None, help="Output file path (default: generated/<dataset>/<timestamp>.wav)"
    )
    gen.add_argument(
        "--duration", type=float, default=30.0, help="Duration in seconds"
    )
    gen.add_argument(
        "--tag",
        default="base",
        choices=["base", "large"],
        help="Model size (must match what was used for training)",
    )
    gen.add_argument(
        "--experiment-name",
        default=None,
        help="Name of experiment within dataset (e.g. tosh-2-11)",
    )
    gen.add_argument(
        "--checkpoint", default=None, help="Path to specific checkpoint directory"
    )
    gen.add_argument(
        "--count", type=int, default=1, help="Number of samples to generate"
    )
    gen.add_argument(
        "--temperature", type=float, default=None,
        help="Sampling temperature (default: 1.1, higher=more random, lower=more conservative)",
    )
    gen.add_argument(
        "--topk", type=int, default=None,
        help="Top-k sampling (default: 40, higher=more variety, lower=more focused)",
    )
    gen.add_argument(
        "--guidance-weight", type=float, default=None,
        help="Classifier-free guidance weight (default: 5.0, higher=stronger style adherence)",
    )
    gen.add_argument(
        "--style-mix", type=float, default=0.0,
        help="Blend training data style with prompt (0.0=prompt only, 1.0=training data only, 0.5=50/50)",
    )
    gen.add_argument(
        "--control", action="store_true",
        help="Also generate with base model for A/B comparison"
    )
    gen.add_argument(
        "--style-noise", type=float, default=0.0,
        help="Add Gaussian noise to style embedding for variety (e.g. 0.1)"
    )
    gen.add_argument(
        "--vary-temp", type=float, default=0.0,
        help="Randomly vary temperature by +/- this amount for each clip (e.g. 0.2)"
    )

    args = parser.parse_args()

    if args.command == "prepare":
        cmd_prepare(args)
    elif args.command == "train":
        cmd_train(args)
    elif args.command == "generate":
        cmd_generate(args)


if __name__ == "__main__":
    main()
