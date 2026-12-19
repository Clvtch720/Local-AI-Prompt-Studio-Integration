# FrameForge — FreeVideo Edition

A local-first story-to-video pre-production studio built with React/Vite, FastAPI and Ollama. It creates a story breakdown, reviews and selectively repairs scenes, generates clip prompts, and exports them in the text format supported by the **FreeVideo Windows desktop application**.

## FreeVideo integration model

This edition does **not** use ComfyUI, ComfyUI API workflows, node IDs, or a ComfyUI queue. FreeVideo is a separate Windows desktop application that opens its own browser interface. FrameForge prepares prompts for FreeVideo's documented **Create → One prompt per line** workflow.

The export contains one prompt per line. Each line ends with a duration marker such as `[8s]`, which FreeVideo uses to set that video's length. If a prompt has a negative prompt, FrameForge folds it into the line as an `Avoid:` instruction; this is a text adaptation, not a separate native negative-prompt field. Add image, video, and audio references directly in FreeVideo.

## Features

- Story-to-scene breakdown with content-driven durations.
- Independent story/scene quality audit and targeted repair loop.
- Per-scene issue tracking across rounds: new, persistent, and resolved findings.
- Repair history panel showing which scene numbers were flagged in each round and which targets were repaired.
- Character bible with identity and wardrobe consistency instructions.
- Clip prompt generation with positive and negative guidance.
- Export all clips as a FreeVideo-ready `.txt` file.
- Copy an individual prompt as a FreeVideo line.
- Local project save/load and JSON import/export.
- Up to 10 reference images stored with the local project.
- Optional Electron desktop shell.

## Requirements

- Windows 10/11
- Python 3.10+
- Node.js 20+
- Ollama installed and running
- A local Ollama model (default: `qwen3:8b`)
- FreeVideo installed separately for video generation

## Start

1. Install dependencies:
   - Backend: `cd backend` then `python -m pip install -r requirements.txt`
   - Frontend: `cd frontend` then `npm install`
2. Copy `backend/.env.example` to `backend/.env` and adjust `OLLAMA_MODEL` if needed.
3. Make sure Ollama is running and the selected model is available, e.g. `ollama pull qwen3:8b`.
4. Run `scripts/start-backend.bat`.
5. Run `scripts/start-frontend.bat`.
6. Open the local FrameForge frontend shown by Vite.

You can also use `scripts/start-desktop.bat` after installing the desktop dependencies in `desktop/`.

## Use with FreeVideo

1. In FrameForge, enter your story and run story analysis.
2. Review the scene breakdown and character bible.
3. Generate clip prompts for each scene.
4. Click **FreeVideo TXT** in the top bar, or use **Copy FreeVideo line** on an individual clip.
5. Open the FreeVideo Windows desktop application and go to **Create**.
6. Enable **One prompt per line**, then paste the exported lines into the prompt field.
7. FreeVideo reads the duration marker at the end of each line (for example `[8s]`).
8. Add any image/video/audio references in FreeVideo's own interface and generate.

## Ollama configuration

Edit `backend/.env`:

```env
OLLAMA_URL=http://127.0.0.1:11434
OLLAMA_MODEL=qwen3:8b
HOST=127.0.0.1
PORT=8000
```

## Important limitations

- FrameForge prepares and exports prompts; it does not directly control FreeVideo's generation queue or claim to submit jobs to FreeVideo.
- Character consistency instructions improve prompt consistency but cannot guarantee identical faces or clothing in generated frames. Use FreeVideo's reference inputs where appropriate.
- The `.txt` export uses one prompt per line. Negative prompt text is merged into natural-language `Avoid:` guidance because this documented input format is a single prompt line.
- FreeVideo and its model files are installed and managed independently from FrameForge.

## Project layout

- `backend/` — FastAPI, Ollama integration, local projects and references
- `frontend/` — React/Vite interface
- `desktop/` — optional Electron shell
- `scripts/` — Windows launch scripts
