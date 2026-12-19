# FrameForge — Local AI Video Prompt Studio

A local-first story-to-video prompt workspace built with React/Vite, FastAPI, Ollama, and ComfyUI. Includes a desktop shell using Electron.

## Included
- Story analysis and scene splitting (1–100 scenes, 0.1–60 minutes)
- Character bible and strict identity/wardrobe continuity instructions
- Up to 10 reference images; select a reference/start image for ComfyUI queueing
- Configurable clip count and clip duration per scene
- Positive/negative prompts, editable prompts, clipboard copy
- Local project save/load and JSON import/export
- Ollama model listing and service health checks
- ComfyUI API workflow import, prompt-node mapping, optional image-node mapping, queueing
- Web UI and Electron desktop wrapper

## Requirements
- Windows 10/11 (scripts provided), macOS/Linux can use the commands below
- Python 3.10+
- Node.js 20+
- Ollama installed and running; example model: `qwen3:8b`
- ComfyUI for video generation (optional until you queue a prompt)

## First-time setup (Windows)
1. Install Python, Node.js, and Ollama.
2. In a terminal run `ollama pull qwen3:8b`.
3. Start ComfyUI separately if you want to queue prompts to it.
4. Double-click `scripts/start-backend.bat` and leave its window running.
5. Double-click `scripts/start-frontend.bat` and leave its window running.
6. Open `http://127.0.0.1:5173` in your browser.

The first backend launch creates `backend/.venv`, installs Python dependencies, and copies `.env.example` to `.env`.

## Desktop mode
Keep the backend and frontend running. In `desktop/`, run:

```bash
npm install
npm start
```

Or double-click `scripts/start-desktop.bat`. The Electron app loads the local Vite UI at `http://127.0.0.1:5173`.

## macOS/Linux commands
Backend:
```bash
cd backend
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
cp .env.example .env
python main.py
```
Frontend (new terminal):
```bash
cd frontend
npm install
npm run dev
```

## Ollama configuration
Edit `backend/.env`:
```env
OLLAMA_URL=http://127.0.0.1:11434
OLLAMA_MODEL=qwen3:8b
COMFYUI_URL=http://127.0.0.1:8188
HOST=127.0.0.1
PORT=8000
```
Set `OLLAMA_MODEL` to a model installed on your machine. The app calls Ollama's local `/api/chat` endpoint.

## ComfyUI / FreeVideo / MiniMax H3 workflow setup
The app deliberately does **not** guess the node IDs for a particular FreeVideo/MiniMax H3 custom-node graph. ComfyUI workflows differ by version and custom nodes.

1. Open your working FreeVideo/MiniMax H3 workflow in ComfyUI.
2. Use ComfyUI's **Save (API Format)** / **Export (API)** command. The exported file is the API prompt graph, not the regular UI workflow JSON.
3. Open FrameForge → Settings → ComfyUI API workflow and import that JSON.
4. In the workflow graph, identify the node whose `inputs` contains the positive text prompt. Enter its node ID and input key (often `text`).
5. Identify the negative prompt node and map it too, if the workflow has one.
6. If the workflow uses a start-image node, map its node ID and input key (often `image`).
7. Save configuration. Select a reference image in Settings. From Prompts, click **Queue in ComfyUI**.

The backend uploads the selected image to ComfyUI's `/upload/image`, replaces the mapped inputs, and posts the API graph to `/prompt`. If your workflow uses a different image-conditioning path, multiple text encoders, or additional required parameters, map the correct text node(s) or adapt the API graph before using it. The current mapper handles one positive node, one optional negative node, and one optional image node.

## Project data and privacy
Projects, uploaded references, and workflow settings are stored locally under `backend/data/`. No cloud account is required. The frontend uses a Google Fonts stylesheet by default; remove the `@import` at the top of `frontend/src/style.css` for a fully offline UI (system fonts will be used).

## API overview
- `GET /api/health`
- `GET /api/settings`
- `GET /api/models`
- `POST /api/analyze`
- `POST /api/generate-clips`
- `POST /api/references`
- `GET/POST /api/projects`
- `GET/DELETE /api/projects/{id}`
- `GET/PUT /api/comfyui/config`
- `POST /api/comfyui/queue`

Interactive API docs: `http://127.0.0.1:8000/docs`

## Notes
- Ollama model quality and context limits affect scene and prompt output. Large stories can take several minutes.
- The character lock strengthens the prompt instructions; image/video model consistency still depends on the selected workflow, reference conditioning, and model capabilities. Text prompts alone cannot guarantee pixel-identical faces or clothing.
- ComfyUI must be reachable at the configured URL, and the required custom nodes/models for your video workflow must already be installed.

## Content-driven scene timing (updated)

Scene durations are estimated independently from each scene's content. The model is instructed not to divide the total runtime evenly. Dialogue, emotional beats, suspense, complex action and visual holds can receive more time; simple transitions and brief beats receive less. Each scene includes a timing rationale, and its duration can be edited in the Scenes tab. The total runtime shown is the sum of the scene durations.

The requested project duration is treated as an approximate target. If the story cannot naturally fill that runtime, the app should preserve believable pacing rather than pad scenes artificially.


## Story quality audit and automatic revision

After the first scene breakdown, the backend now runs a separate, strict Ollama review. It evaluates ten dimensions: story fidelity, causal logic, character consistency, scene purpose, pacing, duration fit, continuity, visual clarity, completeness, and scene distinction. When the review finds problems, Ollama receives the original story, current scenes, and concrete review findings and is asked to revise the scene breakdown. The final scene set is then independently reviewed again.

The Scenes page displays the final score, dimension scores, unresolved issues, and suggested fixes. Use **Re-analyze & review** to run the complete process again after changing the story. The API accepts `review_rounds` (1–5; default 5) on `/api/analyze`.

A score of 100 is deliberately strict: every dimension must receive 10/10 and the final reviewer must report no issues. The score is an LLM editorial assessment, not an objective guarantee of story quality. Ollama may disagree with a human editor, and a result below 100 is not silently promoted to 100. Review/revision requires multiple Ollama calls and can take several minutes, especially with larger stories or local models.
