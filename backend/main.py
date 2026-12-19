from __future__ import annotations
import json, os, uuid, shutil
from pathlib import Path
from typing import Any
import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / '.env')
DATA = ROOT / 'data'
REFS = DATA / 'references'
PROJECTS = DATA / 'projects'
for folder in (REFS, PROJECTS): folder.mkdir(parents=True, exist_ok=True)
OLLAMA_URL = os.getenv('OLLAMA_URL', 'http://127.0.0.1:11434').rstrip('/')
OLLAMA_MODEL = os.getenv('OLLAMA_MODEL', 'qwen3:8b')
COMFYUI_URL = os.getenv('COMFYUI_URL', 'http://127.0.0.1:8188').rstrip('/')
CONFIG_PATH = DATA / 'comfyui_config.json'

app = FastAPI(title='Local AI Video Prompt Studio API', version='1.0.0')
app.add_middleware(CORSMiddleware, allow_origins=['http://localhost:5173','http://127.0.0.1:5173','http://localhost:4173'], allow_credentials=True, allow_methods=['*'], allow_headers=['*'])

class AnalyzeRequest(BaseModel):
    story: str = Field(min_length=10)
    duration_minutes: float = Field(default=2, ge=0.1, le=60)
    scene_count: int = Field(default=8, ge=1, le=100)
    visual_style: str = 'cinematic photorealism'
    resolution: str = '1080p'
    character_bible: str = ''

class ClipsRequest(BaseModel):
    scene: dict[str, Any]
    story: str = ''
    character_bible: str = ''
    clip_count: int = Field(default=3, ge=1, le=30)
    clip_seconds: int = Field(default=6, ge=1, le=30)
    visual_style: str = 'cinematic photorealism'
    resolution: str = '1080p'
    character_lock: bool = True

class ProjectRequest(BaseModel):
    project: dict[str, Any]

class WorkflowConfig(BaseModel):
    positive_node_id: str = ''
    positive_input_key: str = 'text'
    negative_node_id: str = ''
    negative_input_key: str = 'text'
    image_node_id: str = ''
    image_input_key: str = 'image'
    workflow: dict[str, Any] | None = None

class QueueRequest(BaseModel):
    positive_prompt: str
    negative_prompt: str = ''
    workflow: dict[str, Any] | None = None
    image_filename: str | None = None

async def ollama_chat(system: str, prompt: str, json_mode: bool = True) -> Any:
    payload = {'model': OLLAMA_MODEL, 'stream': False, 'messages': [{'role':'system','content':system},{'role':'user','content':prompt}], 'options': {'temperature':0.45}}
    if json_mode: payload['format'] = 'json'
    try:
        async with httpx.AsyncClient(timeout=240) as client:
            response = await client.post(f'{OLLAMA_URL}/api/chat', json=payload)
            response.raise_for_status()
            content = response.json().get('message',{}).get('content','')
    except httpx.ConnectError as exc:
        raise HTTPException(503, f'Cannot connect to Ollama at {OLLAMA_URL}. Start Ollama and try again.') from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(exc.response.status_code, f'Ollama error: {exc.response.text[:500]}') from exc
    if not json_mode: return content
    try: return json.loads(content)
    except json.JSONDecodeError as exc:
        raise HTTPException(502, f'Ollama returned invalid JSON. Try a different model or simplify the request. Output: {content[:400]}') from exc

@app.get('/api/health')
async def health():
    checks = {'backend': True, 'ollama': False, 'comfyui': False}
    try:
        async with httpx.AsyncClient(timeout=3) as c:
            r = await c.get(f'{OLLAMA_URL}/api/tags'); checks['ollama'] = r.is_success
    except Exception: pass
    try:
        async with httpx.AsyncClient(timeout=3) as c:
            r = await c.get(f'{COMFYUI_URL}/system_stats'); checks['comfyui'] = r.is_success
    except Exception: pass
    return checks

@app.get('/api/settings')
async def settings():
    return {'ollama_url': OLLAMA_URL, 'ollama_model': OLLAMA_MODEL, 'comfyui_url': COMFYUI_URL}

@app.get('/api/models')
async def models():
    try:
        async with httpx.AsyncClient(timeout=10) as c:
            r = await c.get(f'{OLLAMA_URL}/api/tags'); r.raise_for_status()
            return {'models':[m.get('name') for m in r.json().get('models',[])]}
    except Exception as exc: raise HTTPException(503, f'Unable to list Ollama models: {exc}')

@app.post('/api/analyze')
async def analyze(req: AnalyzeRequest):
    system = '''You are a professional film writer, editor, storyboard artist and AI video prompt engineer. Return valid JSON only. Create a practical, filmable scene breakdown. Scene duration MUST be content-driven and varied, never divided evenly by scene count. Estimate how long each scene actually needs on screen based on the events, dialogue, action, emotional beats, pauses, transitions and visual complexity. A brief reveal or establishing shot may be short; dialogue, suspense, choreography or a multi-step action may need longer. Do not pad a simple scene just to make durations equal. Keep named characters visually consistent. Never change a character's clothing, hair, skin tone, age, facial features, or accessories unless the story explicitly requires a change. Keep scene descriptions filmable and specific.'''
    target_seconds = int(round(req.duration_minutes * 60))
    prompt = f'''Analyze this story and divide it into EXACTLY {req.scene_count} scenes. The requested total runtime is approximately {target_seconds} seconds ({req.duration_minutes} minutes); treat this as a target for the complete film, not a per-scene duration. Style: {req.visual_style}. Resolution: {req.resolution}. Character bible: {req.character_bible or 'Derive from story.'}

STORY:\n{req.story}

CRITICAL DURATION ALLOCATION RULES:
1. Estimate each scene duration independently from its actual content. Do NOT assign the same duration to every scene and do NOT calculate target runtime divided by scene count.
2. Give more time to substantial dialogue, emotional reactions, suspense, complex movement, choreography, reveals that need a visual hold, and multi-step actions. Give less time to simple transitions, establishing shots, brief reactions, and straightforward visual beats.
3. Use plausible screen time. As a rough guide, spoken dialogue usually needs about 2-2.5 words per second, plus natural pauses and reactions. Action duration must allow the described action to be seen clearly rather than rushed.
4. Make the scene durations meaningfully varied when the story content warrants it. Avoid arbitrary variation: every duration must be justified by the scene.
5. Include a concise duration_reason for every scene explaining why that amount of screen time is appropriate.
6. Make the sum of duration_seconds across scenes as close as practical to the requested total of {target_seconds} seconds. If the story's content genuinely cannot fill that runtime without padding, preserve natural pacing and report the realistic estimated_duration_seconds instead of stretching scenes unnaturally.
7. Use positive integer seconds. Do not make every scene equal just to hit the target. estimated_duration_seconds must equal the sum of the scene durations.

Return JSON with keys title, logline, genre, estimated_duration_seconds, pacing_note, characters (array of objects with name, appearance, clothing, hair, accessories, consistency_rules), and scenes (array of EXACTLY {req.scene_count} objects with id, scene_number, title, duration_seconds, duration_reason, location, time_of_day, description, action, camera, lighting, mood, characters_present, continuity_notes, start_frame_prompt, negative_prompt). Include strong continuity notes and repeat exact wardrobe details where relevant.'''
    data = await ollama_chat(system, prompt)
    scenes = data.get('scenes', [])
    if len(scenes) != req.scene_count: raise HTTPException(502, f'Model returned {len(scenes)} scenes; requested {req.scene_count}. Retry or use a model with stronger instruction following.')
    for i, scene in enumerate(scenes, 1):
        scene.setdefault('id', str(uuid.uuid4())); scene['scene_number'] = i
        try:
            scene['duration_seconds'] = max(1, int(round(float(scene.get('duration_seconds', 1)))))
        except (TypeError, ValueError):
            scene['duration_seconds'] = 1
        scene.setdefault('duration_reason', 'Duration estimated from the scene content and pacing.')
    data['scenes'] = scenes
    # Always report the actual sum of the returned scene timings.
    data['estimated_duration_seconds'] = sum(s['duration_seconds'] for s in scenes)
    return data

@app.post('/api/generate-clips')
async def generate_clips(req: ClipsRequest):
    lock = '''STRICT CHARACTER LOCK: preserve each character's exact identity and appearance across every clip: same face, facial structure, age, skin tone, eye color, hairstyle, hair color, body proportions, and especially the EXACT same clothing, colors, fabrics, layers, shoes and accessories. Do not redesign, replace, add, remove, or recolor garments. No wardrobe variation. Maintain screen direction and scene continuity.''' if req.character_lock else 'Maintain reasonable continuity with the character bible and scene.'
    system = 'You are an expert AI video prompt engineer. Return valid JSON only. Produce clear, directly usable text-to-video prompts. Do not invent visual changes that conflict with the story.'
    prompt = f'''Create EXACTLY {req.clip_count} sequential video clip prompts for this scene. Each clip is {req.clip_seconds} seconds. Visual style: {req.visual_style}. Resolution: {req.resolution}.\n{lock}\nCHARACTER BIBLE:\n{req.character_bible}\nSTORY:\n{req.story}\nSCENE:\n{json.dumps(req.scene, ensure_ascii=False)}\nReturn JSON: {{"clips":[{{"id":"clip-1","clip_number":1,"title":"...","duration_seconds":{req.clip_seconds},"positive_prompt":"...","negative_prompt":"...","camera_motion":"...","continuity":"..."}}]}}. Make clip action progress naturally from one to the next. Every positive prompt must restate important character identity and exact outfit details instead of saying 'same as before'.'''
    data = await ollama_chat(system, prompt)
    clips = data.get('clips', [])
    if len(clips) != req.clip_count: raise HTTPException(502, f'Model returned {len(clips)} clips; requested {req.clip_count}. Retry.')
    for i, clip in enumerate(clips, 1): clip.setdefault('id', str(uuid.uuid4())); clip['clip_number'] = i
    return {'clips': clips}

@app.post('/api/references')
async def upload_reference(file: UploadFile = File(...)):
    ext = Path(file.filename or '').suffix.lower()
    if ext not in {'.png','.jpg','.jpeg','.webp'}: raise HTTPException(400, 'Only PNG, JPG, JPEG and WEBP images are supported.')
    content = await file.read()
    if len(content) > 15 * 1024 * 1024: raise HTTPException(413, 'Image exceeds 15 MB limit.')
    name = f'{uuid.uuid4().hex}{ext}'; (REFS/name).write_bytes(content)
    return {'id': name, 'filename': file.filename, 'url': f'/references/{name}'}

@app.get('/references/{filename}')
async def get_reference(filename: str):
    path = (REFS / Path(filename).name).resolve()
    if not path.is_relative_to(REFS.resolve()) or not path.exists(): raise HTTPException(404, 'Reference image not found.')
    return FileResponse(path)

@app.delete('/api/references/{filename}')
async def delete_reference(filename: str):
    path = REFS / Path(filename).name
    if path.exists(): path.unlink()
    return {'ok': True}

@app.get('/api/projects')
async def list_projects():
    out=[]
    for p in PROJECTS.glob('*.json'):
        try:
            d=json.loads(p.read_text('utf-8')); out.append({'id':p.stem,'title':d.get('title','Untitled'),'updated_at':d.get('updated_at')})
        except Exception: pass
    return {'projects':sorted(out,key=lambda x:x.get('updated_at') or '',reverse=True)}

@app.post('/api/projects')
async def save_project(req: ProjectRequest):
    project = req.project.copy(); pid = str(project.get('id') or uuid.uuid4()); project['id']=pid
    from datetime import datetime, timezone
    project['updated_at']=datetime.now(timezone.utc).isoformat()
    (PROJECTS/f'{pid}.json').write_text(json.dumps(project,ensure_ascii=False,indent=2),'utf-8')
    return {'id':pid,'updated_at':project['updated_at']}

@app.get('/api/projects/{project_id}')
async def load_project(project_id: str):
    path=PROJECTS/f'{Path(project_id).name}.json'
    if not path.exists(): raise HTTPException(404,'Project not found.')
    return json.loads(path.read_text('utf-8'))

@app.delete('/api/projects/{project_id}')
async def delete_project(project_id: str):
    path=PROJECTS/f'{Path(project_id).name}.json'
    if path.exists(): path.unlink()
    return {'ok':True}

@app.get('/api/comfyui/config')
async def get_workflow_config():
    if CONFIG_PATH.exists(): return json.loads(CONFIG_PATH.read_text('utf-8'))
    return WorkflowConfig().model_dump()

@app.put('/api/comfyui/config')
async def save_workflow_config(config: WorkflowConfig):
    CONFIG_PATH.write_text(json.dumps(config.model_dump(),indent=2),'utf-8')
    return {'ok':True}

@app.post('/api/comfyui/queue')
async def queue_comfy(req: QueueRequest):
    config = json.loads(CONFIG_PATH.read_text('utf-8')) if CONFIG_PATH.exists() else {}
    workflow = req.workflow or config.get('workflow')
    if not workflow: raise HTTPException(400,'No ComfyUI API workflow configured. Import your workflow JSON in Settings first.')
    workflow = json.loads(json.dumps(workflow))
    pos_id, pos_key = config.get('positive_node_id'), config.get('positive_input_key','text')
    neg_id, neg_key = config.get('negative_node_id'), config.get('negative_input_key','text')
    if not pos_id or str(pos_id) not in workflow: raise HTTPException(400,'Positive prompt node ID is missing or not found in the workflow configuration.')
    try: workflow[str(pos_id)]['inputs'][pos_key] = req.positive_prompt
    except Exception: raise HTTPException(400,f'Positive prompt input {pos_key} was not found in node {pos_id}.')
    if neg_id:
        try: workflow[str(neg_id)]['inputs'][neg_key] = req.negative_prompt
        except Exception: raise HTTPException(400,f'Negative prompt input {neg_key} was not found in node {neg_id}.')
    if req.image_filename:
        image_id=config.get('image_node_id'); image_key=config.get('image_input_key','image')
        if not image_id: raise HTTPException(400,'An image was selected but no image node is configured.')
        local=REFS/Path(req.image_filename).name
        if not local.exists(): raise HTTPException(404,'Selected reference image not found.')
        try:
            async with httpx.AsyncClient(timeout=60) as c:
                with local.open('rb') as f:
                    up=await c.post(f'{COMFYUI_URL}/upload/image',files={'image':(local.name,f,'application/octet-stream')},data={'type':'input','overwrite':'true'})
                up.raise_for_status(); uploaded=up.json()['name']
            workflow[str(image_id)]['inputs'][image_key]=uploaded
        except httpx.HTTPStatusError as e: raise HTTPException(502,f'ComfyUI image upload failed: {e.response.text[:300]}')
        except Exception as e: raise HTTPException(502,f'ComfyUI image upload failed: {e}')
    try:
        async with httpx.AsyncClient(timeout=30) as c:
            r=await c.post(f'{COMFYUI_URL}/prompt',json={'prompt':workflow}); r.raise_for_status(); return r.json()
    except httpx.ConnectError as e: raise HTTPException(503,f'Cannot connect to ComfyUI at {COMFYUI_URL}.') from e
    except httpx.HTTPStatusError as e: raise HTTPException(502,f'ComfyUI rejected the workflow: {e.response.text[:500]}') from e

if __name__ == '__main__':
    import uvicorn
    uvicorn.run('main:app',host=os.getenv('HOST','127.0.0.1'),port=int(os.getenv('PORT','8000')),reload=True)
