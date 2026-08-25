# Magenta RT Studio

> This is a fork of [magenta/magenta-realtime](https://github.com/magenta/magenta-realtime)
> that adds a fine-tuning workflow (`finetune/`) and a local web UI for driving
> it (`server/`). The original upstream README follows
> [below](#magenta-rt-streaming-music-generation).

`server/` is a browser front-end for `finetune/finetune.py`. Instead of
hand-writing `python finetune.py generate ...` invocations, you pick a
fine-tuned checkpoint, type a prompt, drag in reference audio, move some
sliders, and hit generate — then audition the results in-page as they land.

## How it works

There are two processes, started together by `server/start.sh`:

```
browser ──▶ Vite dev server (:5173) ──/api/*──▶ FastAPI (:9000) ──▶ subprocess
                React UI                          server/api.py       finetune.py generate
                                                                            │
                                                          stdout ◀──────────┘
                                                            │
                        rendered live in the UI ◀── SSE ◀────┘
```

The API is a thin shell around the CLI — it does not import the model. Each
generation spawns `python finetune.py generate` with the flags built from the
form, streams that process's stdout back as Server-Sent Events, and scrapes
`Saved to <path>` lines to learn what was written. Model loading therefore
happens per request (expect a warm-up delay on each generate), but the server
stays cheap and never holds TPU/GPU memory between runs.

Everything reads and writes the `finetune/` directories directly, so the UI and
the CLI stay in sync with no separate database:

| Path | Role |
|------|------|
| `finetune/checkpoints/<name>/` | One directory per experiment; populates the experiment dropdown |
| `finetune/generated/<name>/` | Output `.wav` files, grouped by experiment in the results panel |
| `finetune/data/uploaded/` | Scratch space for browser uploads, deleted after the run that uses them |

### API endpoints

| Method | Route | Behavior |
|--------|-------|----------|
| `GET` | `/api/experiments` | Lists checkpoint directory names |
| `GET` | `/api/generated` | Lists generated `.wav`s grouped by experiment, newest first |
| `GET` | `/api/generated/{path}` | Streams a `.wav` (supports range requests, so the player can seek) |
| `POST` | `/api/upload` | Saves reference audio, de-duplicating colliding filenames |
| `POST` | `/api/generate` | Runs generation, streaming logs as SSE; 10-minute timeout |

### UI panels

- **Experiment** — choose a fine-tuned checkpoint, or *Base Model* to run the
  stock weights for A/B comparison.
- **Audio Samples** — drag-and-drop reference audio; uploaded paths are passed
  to `--prompt` alongside any text.
- **Prompt** — free text; text and audio prompts can be combined.
- **Generation Parameters** — see the table below.
- **Output log** — raw `finetune.py` stdout, live.
- **Generated Files** — in-page playback of results, refreshed automatically
  when a run finishes.

### Parameters

Each control maps to a `finetune.py generate` flag:

| Control | Flag | Notes |
|---------|------|-------|
| Duration | `--duration` | Seconds of audio to generate |
| Temperature | `--temperature` | Higher is more random |
| Top-K | `--topk` | Sampling pool size |
| Guidance Weight | `--guidance-weight` | Higher tracks the prompt more closely |
| Style Mix | `--style-mix` | Blend fraction between the prompt style and the checkpoint's mean training-style embedding. `0.0` is prompt only, `1.0` is training data only |
| Style Noise | `--style-noise` | Std-dev of Gaussian noise added to the style embedding, resampled per clip |
| Vary Temp | `--vary-temp` | Jitters temperature by ±this amount per clip |
| Count | `--count` | Clips per run; combine with the two controls above for a varied batch |
| Model Size | `--tag` | `base` or `large` |

`--style-noise` and `--vary-temp` exist to make `--count > 1` produce a batch of
genuinely different takes rather than near-duplicates.

## Running it

Requires the `finetune/` workflow to be set up first — see
[`finetune/README.md`](finetune/README.md).

```sh
# one-time
cd server
npm install
pip install -r requirements.txt   # fastapi, uvicorn, python-multipart

# every time
./start.sh
```

Then open http://localhost:5173.

`start.sh` hardcodes absolute paths to a specific node install, conda env, and
checkout location — edit the variables at the top to match your machine, or run
the two processes yourself:

```sh
python server/api.py            # API on :9000
cd server && npm run dev        # UI on :5173
```

### Exposing it beyond localhost

Vite always permits `localhost` and raw IP addresses, so LAN access works out of
the box. To reach it through a tunnel or a real hostname, add that hostname to
`server.allowedHosts` in `server/vite.config.ts`.

Note that `api.py` binds `0.0.0.0` with permissive CORS and no authentication,
and `/api/generate` runs a subprocess on your machine. Only expose it on a
network you trust, or put it behind an authenticating proxy.

---

# Magenta RT: Streaming music generation!

Magenta RealTime is a Python library for live music audio generation on your
local device. It is the open source / on device companion to
[MusicFX DJ Mode](https://labs.google/fx/tools/music-fx-dj) and the
[Lyria RealTime API](https://ai.google.dev/gemini-api/docs/music-generation).
Magenta RT allows for both [text](https://www.youtube.com/watch?v=Ae1Kz2zmh9M)
and [audio](https://www.youtube.com/watch?v=vHIf2UKXmp4) prompting.

See our
[blog post](https://g.co/magenta/rt),
[paper](https://arxiv.org/abs/2508.04651), and
[model card](https://github.com/magenta/magenta-realtime/blob/main/MODEL.md) for
more info.

![Animation of chunk-by-chunk generation in Magenta RT](notebooks/diagram.gif)

## Getting started

<a target="_blank" href="https://colab.research.google.com/github/magenta/magenta-realtime/blob/main/notebooks/Magenta_RT_Demo.ipynb">
  <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open Notebook In Colab"/>
</a>

The fastest way to get started with Magenta RT is to try our official
[Colab Demo](https://colab.research.google.com/github/magenta/magenta-realtime/blob/main/notebooks/Magenta_RT_Demo.ipynb)
which runs in real time on freely available TPUs! Here is a quick
[video walkthrough](https://www.youtube.com/watch?v=SVTuEdeepVs).

**Update**: We now have two additional Colab demos supporting
[live audio input](https://colab.research.google.com/github/magenta/magenta-realtime/blob/main/notebooks/Magenta_RT_Audio_Injection.ipynb)
and [customization via finetuning](https://colab.research.google.com/github/magenta/magenta-realtime/blob/main/notebooks/Magenta_RT_Finetune.ipynb)!

If you have a machine with a TPU or GPU, you may also following the installation
instructions below for running locally.

## Running locally via Docker

You can also try generating music via Magenta RealTime locally on your hardware
using the following commands. This requires: (1) a powerful GPU w/ 40GB memory,
(2) Linux, and (3) [Docker](https://www.docker.com/get-started/).

Run the following commands to **run Magenta RT on your local GPU**. Then,
[**open the web demo**](https://localhost:8000) to play with Magenta RT!

```sh
mkdir -p ~/.cache/magenta_rt
docker run -it \
  --gpus device=0 \
  -v ~/.cache/magenta_rt:/magenta-realtime/cache \
  -p 8000:8000 \
  us-docker.pkg.dev/brain-magenta/magenta-rt/magenta-rt:gpu
```

If you prefer, you can build the Docker container locally using:

```sh
docker build -t magenta-rt .
```

## Local installation

If you prefer to run Magenta RT natively rather than
[using Docker](#running-locally-via-docker), follow these instructions!

### Step 1: install Python 3.12

We recommend Python 3.12, as it's the version Magenta RT is tested with.

```sh
sudo apt update
sudo apt install software-properties-common -y
sudo add-apt-repository ppa:deadsnakes/ppa
sudo apt install python3.12 python3.12-venv python3.12-dev -y
```

### Step 2: install Magenta RT for GPU

```sh
# Clone Magenta RT
git clone https://github.com/magenta/magenta-realtime.git
cd magenta-realtime
# Create a virtual environment
python3.12 -m venv .venv
source .venv/bin/activate
# Patch and install t5x
git clone https://github.com/google-research/t5x.git && \
  pushd t5x && \
  git checkout 7781d16 && \
  patch setup.py < ../patch/t5x_setup.py.patch && \
  patch t5x/partitioning.py < ../patch/t5x_partitioning.py.patch && \
  pip install .[gpu] && \
  popd
# Install Magenta RT
pip install -e .[gpu] && pip install tf2jax==0.3.8
# Patch seqIO to remove tensorflow-text dependency
patch .venv/lib/python3.12/site-packages/seqio/vocabularies.py < patch/seqio_vocabularies.py.patch
```

### Step 2 (alternative): install Magenta RT for TPU

```sh
# Create a virtual environment
python3.12 -m venv .venv
source .venv/bin/activate
# Install Magenta RT
git clone https://github.com/magenta/magenta-realtime.git
pip install -e magenta-realtime/[tpu] && pip install tf2jax==0.3.8 huggingface_hub
```

### Step 3: generate!

```sh
python -m magenta_rt.generate \
  --prompt="blissful ambient synth" \
  --output="./output.mp3"
```

## Examples

### Generating audio with Magenta RT

Magenta RT generates audio in short chunks (2s) given a finite amount of past
context (10s). We use crossfading to mitigate boundary artifacts between chunks.
More details on our model are coming soon in a technical report!

```py
from magenta_rt import audio, system
from IPython.display import display, Audio

num_seconds = 10
mrt = system.MagentaRT()
style = system.embed_style('funk')

chunks = []
state = None
for i in range(round(num_seconds / mrt.config.chunk_length)):
  state, chunk = mrt.generate_chunk(state=state, style=style)
  chunks.append(chunk)
generated = audio.concatenate(chunks)
display(Audio(generated.samples.swapaxes(0, 1), rate=mrt.sample_rate))
```

### Blending text and audio styles with MusicCoCa

MusicCoCa is a joint embedding model of text and audio styles. Magenta RT is
conditioned on MusicCoCa embeddings allowing for seamless blending of styles
using any number of text and audio prompts.

```py
from magenta_rt import audio, musiccoca

style_model = musiccoca.MusicCoCa()
my_audio = audio.Waveform.from_file('myjam.mp3')
weighted_styles = [
  (2.0, my_audio),
  (1.0, 'heavy metal'),
]
weights = np.array([w for w, _ in weighted_styles])
styles = style_model.embed([s for _, s in weighted_styles])
weights_norm = weights / weights.sum()
blended = (weights_norm[:, np.newaxis] * styles).mean(axis=0)
```

### Tokenizing audio with SpectroStream

SpectroStream is a discrete audio codec model operating on high-fidelity music
audio (stereo, 48kHz). Under the hood, Magenta RT models SpectroStream audio
tokens using a language model.

```py
from magenta_rt import audio, spectrostream

codec = spectrostream.SpectroStream()
my_audio = audio.Waveform.from_file('jam.mp3')
my_tokens = codec.encode(my_audio)
my_audio_reconstruction = codec.decode(tokens)
```

## Running tests

Unit tests:

```sh
pip install -e .[test]
pytest .
```

Integration tests:

```sh
python test/musiccoca_end2end_test.py
python test/spectrostream_end2end_test.py
python test/magenta_rt_end2end_test.py
```

## Citing this work

Please cite our [technical report](https://arxiv.org/abs/2508.04651):

**BibTeX:**

```
@article{gdmlyria2025live,
    title={Live Music Models},
    author={Caillon, Antoine and McWilliams, Brian and Tarakajian, Cassie and Simon, Ian and Manco, Ilaria and Engel, Jesse and Constant, Noah and Li, Pen and Denk, Timo I. and Lalama, Alberto and Agostinelli, Andrea and Huang, Anna and Manilow, Ethan and Brower, George and Erdogan, Hakan and Lei, Heidi and Rolnick, Itai and Grishchenko, Ivan and Orsini, Manu and Kastelic, Matej and Zuluaga, Mauricio and Verzetti, Mauro and Dooley, Michael and Skopek, Ondrej and Ferrer, Rafael and Borsos, Zal{\'a}n and van den Oord, {\"A}aron and Eck, Douglas and Collins, Eli and Baldridge, Jason and Hume, Tom and Donahue, Chris and Han, Kehang and Roberts, Adam},
    journal={arXiv:2508.04651},
    year={2025}
}
```

## License and disclaimer

Magenta RealTime is offered under a combination of licenses: the codebase is
licensed under
[Apache 2.0](https://github.com/magenta/magenta-realtime/blob/main/LICENSE),
and the model weights under
[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/legalcode).

In addition, we specify the following usage terms:

Copyright 2025 Google LLC

Use these materials responsibly and do not generate content, including outputs,
that infringe or violate the rights of others, including rights in copyrighted
content.

Google claims no rights in outputs you generate using Magenta RealTime. You and
your users are solely responsible for outputs and their subsequent uses.

Unless required by applicable law or agreed to in writing, all software and
materials distributed here under the Apache 2.0 or CC-BY licenses are
distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
either express or implied. See the licenses for the specific language governing
permissions and limitations under those licenses. You are solely responsible for
determining the appropriateness of using, reproducing, modifying, performing,
displaying or distributing the software and materials, and any outputs, and
assume any and all risks associated with your use or distribution of any of the
software and materials, and any outputs, and your exercise of rights and
permissions under the licenses.
