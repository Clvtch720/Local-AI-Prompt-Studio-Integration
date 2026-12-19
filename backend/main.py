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
    review_rounds: int = Field(default=5, ge=1, le=5)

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

async def ollama_chat(
    system: str,
    prompt: str,
    json_mode: bool = True,
    *,
    num_predict: int = 4096,
    temperature: float = 0.25,
) -> Any:
    """Call Ollama with repetition controls and a bounded retry for repeat-limit aborts."""
    attempts = [
        {'temperature': temperature, 'repeat_penalty': 1.15, 'repeat_last_n': 128, 'num_predict': num_predict},
        {'temperature': 0.15, 'repeat_penalty': 1.25, 'repeat_last_n': 192, 'num_predict': max(2048, min(num_predict, 4096))},
        {'temperature': 0.1, 'repeat_penalty': 1.3, 'repeat_last_n': 256, 'num_predict': 2048},
    ]
    last_error = None
    async with httpx.AsyncClient(timeout=300) as client:
        for attempt_no, options in enumerate(attempts, 1):
            payload = {
                'model': OLLAMA_MODEL,
                'stream': False,
                'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': prompt}],
                'options': options,
            }
            if json_mode:
                payload['format'] = 'json'
            try:
                response = await client.post(f'{OLLAMA_URL}/api/chat', json=payload)
                if response.is_error:
                    body = response.text[:1200]
                    last_error = f'Ollama HTTP {response.status_code}: {body}'
                    repeat_abort = 'repeat limit' in body.lower() or 'prediction aborted' in body.lower()
                    if repeat_abort and attempt_no < len(attempts):
                        continue
                    raise HTTPException(response.status_code, last_error)
                result = response.json()
                content = result.get('message', {}).get('content', '')
                if not content.strip():
                    last_error = 'Ollama returned an empty response.'
                    if attempt_no < len(attempts):
                        continue
                    raise HTTPException(502, last_error)
                if not json_mode:
                    return content
                try:
                    return json.loads(content)
                except json.JSONDecodeError as exc:
                    last_error = f'Ollama returned invalid JSON: {content[:300]}'
                    if attempt_no < len(attempts):
                        continue
                    raise HTTPException(502, last_error) from exc
            except httpx.ConnectError as exc:
                raise HTTPException(503, f'Cannot connect to Ollama at {OLLAMA_URL}. Start Ollama and try again.') from exc
            except httpx.TimeoutException as exc:
                last_error = 'Ollama request timed out. Try fewer scenes or a smaller review workload.'
                if attempt_no == len(attempts):
                    raise HTTPException(504, last_error) from exc
    raise HTTPException(502, last_error or 'Ollama generation failed after retries.')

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

REVIEW_DIMENSIONS = {
    'story_fidelity': 'Every scene is supported by the supplied story; no invented events or omitted essential beats.',
    'causal_logic': 'Events follow a clear cause-and-effect chain; motivations and transitions make sense.',
    'character_consistency': 'Character identities, knowledge, motivations, relationships, and wardrobe continuity remain consistent.',
    'scene_purpose': 'Every scene has a distinct dramatic purpose and advances plot, character, atmosphere, or theme.',
    'pacing': 'The sequence has appropriate escalation, breathing room, and variation; no rushed or padded scenes.',
    'duration_fit': 'Each duration is plausible for the described action/dialogue and the total runtime is handled honestly.',
    'continuity': 'Locations, time, props, character positions, and state changes are coherent between adjacent scenes.',
    'visual_clarity': 'Scenes are concrete, filmable, visually specific, and suitable for video generation.',
    'completeness': 'The beginning, development, turning points, climax, and ending are represented when present in the story.',
    'scene_distinction': 'Scenes are not redundant, duplicated, or arbitrarily split; each has a clear boundary.'
}


def _score_review(review: dict[str, Any]) -> tuple[int, dict[str, int], list[Any]]:
    raw = review.get('scores', {}) if isinstance(review, dict) else {}
    scores: dict[str, int] = {}
    for key in REVIEW_DIMENSIONS:
        try:
            scores[key] = max(0, min(10, int(round(float(raw.get(key, 0))))))
        except (TypeError, ValueError):
            scores[key] = 0
    issues = review.get('issues', []) if isinstance(review, dict) else []
    if not isinstance(issues, list):
        issues = [{'severity': 'major', 'description': 'Reviewer returned an invalid issues list.'}]
    score = int(round(sum(scores.values()) / len(REVIEW_DIMENSIONS) * 10))
    # Perfect requires every dimension at 10 and no unresolved issues.
    if any(v < 10 for v in scores.values()) or issues:
        score = min(score, 99)
    return score, scores, issues


@app.post('/api/analyze')
async def analyze(req: AnalyzeRequest):
    system = '''You are a professional screenwriter, film editor, storyboard artist and AI video prompt engineer. Return valid JSON only. Build a practical, filmable scene breakdown. Scene duration is content-driven, never divided evenly by scene count. Preserve story facts and character identity. Never change clothing, hair, skin tone, age, facial features or accessories unless the story explicitly says so.'''
    target_seconds = int(round(req.duration_minutes * 60))
    prompt = f'''Analyze this story and divide it into EXACTLY {req.scene_count} scenes. Requested runtime target: approximately {target_seconds} seconds. This is a target, not a requirement to pad the story. Style: {req.visual_style}. Resolution: {req.resolution}. Character bible: {req.character_bible or 'Derive only what the story supports.'}

STORY:
{req.story}

Rules:
- Preserve every essential plot beat and the actual ending. Do not invent major events, motivations, relationships, dialogue, or facts.
- Each scene must have a distinct dramatic purpose. Avoid duplicate scenes and arbitrary fragmentation.
- Durations must be independently estimated from action, dialogue, emotional beats, pauses, suspense, transitions, and visual complexity. Never divide runtime evenly.
- Dialogue generally needs about 2-2.5 spoken words/second plus pauses and reactions. Do not rush physical actions.
- Do not pad to reach target runtime. If the requested runtime is incompatible with the story, prioritize natural pacing and report the actual sum.
- Include duration_reason, story_beat (the story beat this scene serves), dramatic_purpose, and transition_from_previous for every scene.
- Maintain chronology, locations, time, props, character knowledge, emotional states, and exact wardrobe consistency.
- Make descriptions and actions concrete and filmable.

Return JSON keys: title, logline, genre, estimated_duration_seconds, pacing_note, characters (objects with name, appearance, clothing, hair, accessories, consistency_rules), scenes (EXACTLY {req.scene_count} objects with id, scene_number, title, story_beat, dramatic_purpose, duration_seconds, duration_reason, location, time_of_day, description, action, camera, lighting, mood, characters_present, continuity_notes, transition_from_previous, start_frame_prompt, negative_prompt).'''
    initial_budget = max(4096, min(16384, 1200 + req.scene_count * 300))
    data = await ollama_chat(system, prompt, num_predict=initial_budget, temperature=0.2)
    scenes = data.get('scenes', [])
    if not isinstance(scenes, list) or len(scenes) != req.scene_count:
        count = len(scenes) if isinstance(scenes, list) else 0
        raise HTTPException(502, f'Model returned {count} scenes; requested {req.scene_count}. Retry or use a model with stronger instruction following.')
    for i, scene in enumerate(scenes, 1):
        if not isinstance(scene, dict):
            raise HTTPException(502, f'Model returned an invalid scene at position {i}.')
        scene.setdefault('id', str(uuid.uuid4()))
        scene['scene_number'] = i
        try: scene['duration_seconds'] = max(1, int(round(float(scene.get('duration_seconds', 1)))))
        except (TypeError, ValueError): scene['duration_seconds'] = 1
        scene.setdefault('duration_reason', 'Duration estimated from scene content and pacing.')
        scene.setdefault('story_beat', '')
        scene.setdefault('dramatic_purpose', '')
        scene.setdefault('transition_from_previous', '')

    history = []
    reviewer_system = '''You are an independent, exceptionally strict screenplay script supervisor and story editor. You did NOT write the scene breakdown. Your job is to find flaws, not praise it. Return JSON only. Do not give 10/10 for vague, unsupported, incomplete, contradictory, repetitive, or merely plausible work. A score of 10 means no meaningful defect remains in that dimension. Identify concrete problems with scene numbers and explain why they conflict with the supplied story. Do not invent story facts. If no issue exists, use an empty issues array.'''
    latest_review: dict[str, Any] = {}
    for round_no in range(1, req.review_rounds + 1):
        review_prompt = f'''Independently audit the story and current scene breakdown.

ORIGINAL STORY:
{req.story}

CHARACTER BIBLE:
{req.character_bible or 'No additional character bible supplied.'}

REQUESTED SCENE COUNT: {req.scene_count}
TARGET RUNTIME: {target_seconds} seconds (natural pacing takes priority over padding)

CURRENT SCENES:
{json.dumps(scenes, ensure_ascii=False)}

Score each dimension from 0 to 10 using this rubric:
{json.dumps(REVIEW_DIMENSIONS, ensure_ascii=False)}

Check carefully for omitted story beats, invented facts, causal gaps, character/wardrobe drift, repeated scenes, confusing scene boundaries, implausible durations, rushed dialogue/action, padded runtime, missing climax/ending, and weak visual descriptions.
Return JSON: {{"scores":{{{', '.join(json.dumps(k)+': 0' for k in REVIEW_DIMENSIONS)}}},"issues":[{{"severity":"critical|major|minor","scene_numbers":[1],"category":"...","description":"specific defect","suggested_fix":"specific correction"}}],"overall_assessment":"..."}}. Be rigorous and evidence-based.'''
        # Review only the fields needed for editorial checks; avoid resending verbose image prompts.
        review_scenes = [{k: scene.get(k) for k in ('scene_number','title','story_beat','dramatic_purpose','duration_seconds','duration_reason','location','time_of_day','description','action','characters_present','continuity_notes','transition_from_previous')} for scene in scenes]
        review_prompt = review_prompt.replace(json.dumps(scenes, ensure_ascii=False), json.dumps(review_scenes, ensure_ascii=False))
        latest_review = await ollama_chat(reviewer_system, review_prompt, num_predict=1800, temperature=0.15)
        score, dimension_scores, issues = _score_review(latest_review)
        history.append({'round': round_no, 'score': score, 'scores': dimension_scores, 'issue_count': len(issues)})
        if score == 100 or round_no == req.review_rounds:
            break
        revision_system = '''You are a senior screenplay doctor revising a scene breakdown against a fixed source story. Return valid JSON only. Fix every issue that can be fixed without inventing story facts. Preserve exact scene count and natural content-driven durations. Do not make superficial edits merely to appear improved.'''
        revision_prompt = f'''Revise the scene breakdown to fix the independent review findings.

ORIGINAL STORY:
{req.story}

CHARACTER BIBLE:
{req.character_bible or 'No additional character bible supplied.'}

REVIEW SCORE: {score}/100
DIMENSION SCORES: {json.dumps(dimension_scores)}
REVIEW ISSUES: {json.dumps(issues, ensure_ascii=False)}

CURRENT SCENES: {json.dumps(scenes, ensure_ascii=False)}

Keep EXACTLY {req.scene_count} scenes. Preserve all story facts and the ending. Improve story fidelity, causal flow, distinct dramatic purpose, pacing, duration fit, continuity and filmability. Use unequal durations where the content requires it. Add/repair story_beat, dramatic_purpose, duration_reason, and transition_from_previous. Return JSON only with key scenes containing the revised scene array. Do not return commentary outside JSON.'''
        revision_budget = max(4096, min(12000, 1000 + req.scene_count * 220))
        revised = await ollama_chat(revision_system, revision_prompt, num_predict=revision_budget, temperature=0.2)
        revised_scenes = revised.get('scenes', []) if isinstance(revised, dict) else []
        if not isinstance(revised_scenes, list) or len(revised_scenes) != req.scene_count:
            break
        valid = True
        for i, scene in enumerate(revised_scenes, 1):
            if not isinstance(scene, dict):
                valid = False
                break
            scene.setdefault('id', scenes[i-1].get('id', str(uuid.uuid4())))
            scene['scene_number'] = i
            try: scene['duration_seconds'] = max(1, int(round(float(scene.get('duration_seconds', 1)))))
            except (TypeError, ValueError): scene['duration_seconds'] = scenes[i-1]['duration_seconds']
            scene.setdefault('duration_reason', 'Duration estimated from scene content and pacing.')
        if not valid:
            break
        scenes = revised_scenes

    # Audit the final scene version, not an earlier draft.
    final_review_scenes = [{k: scene.get(k) for k in ('scene_number','title','story_beat','dramatic_purpose','duration_seconds','duration_reason','location','time_of_day','description','action','characters_present','continuity_notes','transition_from_previous')} for scene in scenes]
    final_prompt = f'''Audit this FINAL scene breakdown against the ORIGINAL STORY. Apply the exact rubric and strict scoring rules. Story: {req.story}
Character bible: {req.character_bible or 'None'}
Scenes: {json.dumps(final_review_scenes, ensure_ascii=False)}
Return JSON with scores for all dimensions ({', '.join(REVIEW_DIMENSIONS)}), issues array (empty only if no defects remain), and overall_assessment. Be strict; never award 10 without evidence.'''
    latest_review = await ollama_chat(reviewer_system, final_prompt, num_predict=1800, temperature=0.15)
    final_score, final_dimensions, final_issues = _score_review(latest_review)
    data['scenes'] = scenes
    data['estimated_duration_seconds'] = sum(s['duration_seconds'] for s in scenes)
    data['quality_review'] = {
        'score': final_score,
        'target_score': 100,
        'passed': final_score == 100,
        'dimensions': final_dimensions,
        'issues': final_issues,
        'overall_assessment': latest_review.get('overall_assessment', ''),
        'rounds_completed': len(history) + 1,
        'history': history,
        'note': 'This is an Ollama-based editorial assessment, not an objective guarantee. A score below 100 means unresolved issues remain or the reviewer did not validate every rubric dimension at 10/10.'
    }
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
