"""FastAPI backend for Magenta RT Studio.

Provides endpoints for:
- Listing experiments (fine-tuned checkpoints)
- Listing and downloading generated audio files
- Uploading audio samples
- Running generation via finetune.py subprocess
"""

import os
import sys
import glob
import pathlib
import subprocess
import shutil
from datetime import datetime
from typing import Optional

import json
import asyncio
import select

from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Magenta RT Studio API")

# CORS for Vite dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Paths
PROJECT_ROOT = pathlib.Path(__file__).parent.parent
FINETUNE_DIR = PROJECT_ROOT / "finetune"
CHECKPOINTS_DIR = FINETUNE_DIR / "checkpoints"
GENERATED_DIR = FINETUNE_DIR / "generated"
UPLOADS_DIR = FINETUNE_DIR / "data" / "uploaded"
FINETUNE_SCRIPT = FINETUNE_DIR / "finetune.py"

# Ensure directories exist
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
GENERATED_DIR.mkdir(parents=True, exist_ok=True)


@app.get("/api/experiments")
async def list_experiments():
    """List available experiment folders from finetune/checkpoints/."""
    experiments = []
    if CHECKPOINTS_DIR.exists():
        for item in sorted(CHECKPOINTS_DIR.iterdir()):
            if item.is_dir():
                experiments.append(item.name)
    return {"experiments": experiments}


@app.get("/api/generated")
async def list_generated():
    """List generated .wav files grouped by experiment folder."""
    files: dict[str, list] = {}
    if GENERATED_DIR.exists():
        for exp_dir in sorted(GENERATED_DIR.iterdir()):
            if exp_dir.is_dir():
                exp_files = []
                for wav in sorted(exp_dir.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True):
                    stat = wav.stat()
                    exp_files.append({
                        "name": wav.name,
                        "path": f"{exp_dir.name}/{wav.name}",
                        "experiment": exp_dir.name,
                        "size": stat.st_size,
                        "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                    })
                if exp_files:
                    files[exp_dir.name] = exp_files
    return {"files": files}


@app.get("/api/generated/{path:path}")
async def download_generated(path: str):
    """Download or stream a generated audio file."""
    file_path = GENERATED_DIR / path
    if not file_path.exists() or not file_path.is_file():
        return JSONResponse(status_code=404, content={"error": "File not found"})
    # Security: ensure the resolved path is within GENERATED_DIR
    try:
        file_path.resolve().relative_to(GENERATED_DIR.resolve())
    except ValueError:
        return JSONResponse(status_code=403, content={"error": "Access denied"})
    return FileResponse(
        path=str(file_path),
        media_type="audio/wav",
        filename=file_path.name,
    )


@app.post("/api/upload")
async def upload_files(files: list[UploadFile] = File(...)):
    """Upload audio samples to the server."""
    saved_paths = []
    for file in files:
        if file.filename:
            # Sanitize filename
            safe_name = file.filename.replace("/", "_").replace("\\", "_")
            dest = UPLOADS_DIR / safe_name
            # Handle name collisions
            counter = 1
            while dest.exists():
                stem = pathlib.Path(safe_name).stem
                suffix = pathlib.Path(safe_name).suffix
                dest = UPLOADS_DIR / f"{stem}_{counter}{suffix}"
                counter += 1
            with open(dest, "wb") as f:
                content = await file.read()
                f.write(content)
            saved_paths.append(str(dest))
    return {"paths": saved_paths, "count": len(saved_paths)}


@app.post("/api/generate")
async def generate(request: dict):
    """Run generation using finetune.py, streaming output via SSE."""
    prompts: list[str] = request.get("prompts", [])
    experiment: Optional[str] = request.get("experiment")
    duration: float = request.get("duration", 30.0)
    temperature: float = request.get("temperature", 1.1)
    topk: int = request.get("topk", 40)
    guidance_weight: float = request.get("guidance_weight", 5.0)
    guidance_weight: float = request.get("guidance_weight", 5.0)
    style_mix: float = request.get("style_mix", 0.0)
    style_noise: float = request.get("style_noise", 0.0)
    vary_temp: float = request.get("vary_temp", 0.0)
    count: int = request.get("count", 1)
    tag: str = request.get("tag", "base")

    if not prompts:
        return JSONResponse(status_code=400, content={"error": "No prompts provided"})

    # Build the command
    cmd = [
        sys.executable, "-u", str(FINETUNE_SCRIPT), "generate",
        "--prompt", *prompts,
        "--duration", str(duration),
        "--temperature", str(temperature),
        "--topk", str(topk),
        "--guidance-weight", str(guidance_weight),
        "--style-mix", str(style_mix),
        "--style-mix", str(style_mix),
        "--style-noise", str(style_noise),
        "--vary-temp", str(vary_temp),
        "--count", str(count),
        "--tag", tag,
    ]

    if experiment:
        cmd.extend(["--experiment-name", experiment])

    # Collect uploaded file paths for cleanup
    uploaded_paths = [p for p in prompts if str(UPLOADS_DIR) in p]

    async def event_stream():
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=str(FINETUNE_DIR),
            env=env,
            bufsize=1,  # line-buffered
        )

        generated_files = []
        try:
            for line in iter(proc.stdout.readline, ""):
                line = line.rstrip("\n")
                if "Saved to" in line:
                    path = line.split("Saved to")[-1].strip()
                    if os.path.exists(path):
                        generated_files.append(path)
                # Send each line as an SSE event
                yield f"data: {json.dumps({'type': 'log', 'line': line})}\n\n"

            proc.wait(timeout=600)

            # Clean up uploaded files
            for path in uploaded_paths:
                try:
                    os.remove(path)
                except OSError:
                    pass

            if proc.returncode == 0:
                yield f"data: {json.dumps({'type': 'done', 'success': True, 'files': generated_files})}\n\n"
            else:
                yield f"data: {json.dumps({'type': 'done', 'success': False, 'error': f'Process exited with code {proc.returncode}'})}\n\n"

        except subprocess.TimeoutExpired:
            proc.kill()
            yield f"data: {json.dumps({'type': 'done', 'success': False, 'error': 'Generation timed out (10 min limit)'})}\n\n"
        except Exception as e:
            proc.kill()
            yield f"data: {json.dumps({'type': 'done', 'success': False, 'error': str(e)})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=9000)
