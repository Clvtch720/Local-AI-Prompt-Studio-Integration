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
    reviewer_system = '''You are an independent, exceptionally strict screenplay script supervisor and story editor. You did not write the scene breakdown. Diagnose defects only; never rewrite scenes during an audit. Return valid JSON only. Score honestly. A 10/10 means no meaningful defect remains. Every issue must identify affected scene numbers, category, evidence from the original story, observed problem, and an exact repair instruction. Do not invent story facts.'''
    repair_system = '''You are a precise screenplay repair editor. Repair ONLY the supplied target scenes, using the original story as the immutable source of truth. Do not rewrite unaffected scenes or add unsupported story facts. Preserve each target scene's scene_number and id. Preserve exact character identity and wardrobe. Return valid JSON only as {"scenes":[...]} with exactly one repaired scene for each supplied target, in the same order.'''
    latest_review: dict[str, Any] = {}
    stalled = False

    def compact_scene(scene: dict[str, Any]) -> dict[str, Any]:
        fields = ('scene_number', 'title', 'story_beat', 'dramatic_purpose', 'duration_seconds', 'duration_reason', 'location', 'time_of_day', 'description', 'action', 'characters_present', 'continuity_notes', 'transition_from_previous')
        return {key: scene.get(key) for key in fields}

    def audit_prompt(round_no: int) -> str:
        return f'''AUDIT ROUND {round_no}. Diagnose the current draft against the original story. Do not propose a wholesale rewrite.
ORIGINAL STORY:\n{req.story}
CHARACTER BIBLE:\n{req.character_bible or 'No additional character bible supplied.'}
REQUESTED SCENE COUNT: {req.scene_count}
RUNTIME TARGET: {target_seconds} seconds; natural content-driven pacing takes priority.
CURRENT SCENES:\n{json.dumps([compact_scene(s) for s in scenes], ensure_ascii=False)}
RUBRIC:\n{json.dumps(REVIEW_DIMENSIONS, ensure_ascii=False)}
Check story fidelity, causal logic, character/wardrobe consistency, distinct scene purpose, pacing, duration fit, continuity, visual clarity, completeness, and scene distinction. Return JSON with scores for every rubric dimension (0-10), issues array, and overall_assessment. Each issue must contain severity, scene_numbers (one or more valid scene numbers), category, evidence_from_story, observed_problem, and exact_repair_instruction. If no defects remain, return an empty issues array. Do not list preferences as defects.'''

    for round_no in range(1, req.review_rounds + 1):
        latest_review = await ollama_chat(reviewer_system, audit_prompt(round_no), num_predict=2200, temperature=0.1)
        score, dimension_scores, issues = _score_review(latest_review)
        history.append({'round': round_no, 'stage': 'diagnosis', 'score': score, 'scores': dimension_scores, 'issue_count': len(issues), 'issues': issues})
        if score == 100 and not issues:
            break
        affected_numbers = sorted({int(n) for issue in issues if isinstance(issue, dict) for n in (issue.get('scene_numbers') or []) if str(n).isdigit() and 1 <= int(n) <= len(scenes)})
        if not affected_numbers:
            stalled = True
            history[-1]['repair_status'] = 'stopped: reviewer did not identify valid affected scene numbers'
            break
        issue_signature = json.dumps({'numbers': affected_numbers, 'issues': issues}, sort_keys=True, ensure_ascii=False)
        if len(history) > 1 and history[-2].get('issue_signature') == issue_signature:
            stalled = True
            history[-1]['repair_status'] = 'stopped: same unresolved diagnosis repeated'
            break
        history[-1]['issue_signature'] = issue_signature
        targets = [s for s in scenes if int(s.get('scene_number', 0)) in affected_numbers]
        relevant_issues = [issue for issue in issues if isinstance(issue, dict) and any(str(n).isdigit() and int(n) in affected_numbers for n in (issue.get('scene_numbers') or []))]
        repair_prompt = f'''REPAIR PASS after audit round {round_no}.
IMMUTABLE ORIGINAL STORY:\n{req.story}
CHARACTER BIBLE:\n{req.character_bible or 'No additional character bible supplied.'}
AUDIT FINDINGS (fix these, not imagined issues):\n{json.dumps(relevant_issues, ensure_ascii=False)}
ONLY THESE SCENES MAY BE CHANGED:\n{json.dumps(targets, ensure_ascii=False)}
Repair the exact defects. Keep the same number of target scenes, same scene_number and id, and retain sound content. Do not modify other scenes. Keep durations content-driven; do not force equal durations or pad runtime. Return {{"scenes":[repaired target scenes]}} only.'''
        budget = max(3000, min(9000, 1800 + len(targets) * 900))
        repaired = await ollama_chat(repair_system, repair_prompt, num_predict=budget, temperature=0.15)
        repaired_scenes = repaired.get('scenes', []) if isinstance(repaired, dict) else []
        if not isinstance(repaired_scenes, list) or len(repaired_scenes) != len(targets) or any(not isinstance(s, dict) for s in repaired_scenes):
            stalled = True
            history[-1]['repair_status'] = 'stopped: model returned an invalid targeted repair'
            break
        valid = True
        for old, new in zip(targets, repaired_scenes):
            if str(new.get('scene_number')) != str(old.get('scene_number')):
                valid = False
                break
            new['id'] = old.get('id', new.get('id', str(uuid.uuid4())))
            new['scene_number'] = old['scene_number']
            try:
                new['duration_seconds'] = max(1, int(round(float(new.get('duration_seconds', old.get('duration_seconds', 1))))))
            except (TypeError, ValueError):
                new['duration_seconds'] = old.get('duration_seconds', 1)
            new.setdefault('duration_reason', old.get('duration_reason', 'Duration estimated from scene content and pacing.'))
        if not valid:
            stalled = True
            history[-1]['repair_status'] = 'stopped: repaired scene numbering did not match targets'
            break
        replacements = {int(s['scene_number']): s for s in repaired_scenes}
        scenes = [replacements.get(int(s['scene_number']), s) for s in scenes]
        history[-1]['repair_status'] = 'targeted repair applied'
        history[-1]['repaired_scene_numbers'] = affected_numbers

    # A fresh final audit is mandatory after the last repair or early stop.
    final_prompt = f'''FINAL INDEPENDENT VERIFICATION. Audit the final scenes against the immutable original story. Do not assume earlier findings were fixed. Score every dimension strictly.
ORIGINAL STORY:\n{req.story}
CHARACTER BIBLE:\n{req.character_bible or 'None'}
FINAL SCENES:\n{json.dumps([compact_scene(s) for s in scenes], ensure_ascii=False)}
RUBRIC:\n{json.dumps(REVIEW_DIMENSIONS, ensure_ascii=False)}
Return JSON with scores for every dimension, issues array using severity, scene_numbers, category, evidence_from_story, observed_problem, exact_repair_instruction, and overall_assessment. Empty issues only if no meaningful defects remain.'''
    latest_review = await ollama_chat(reviewer_system, final_prompt, num_predict=2200, temperature=0.1)
    final_score, final_dimensions, final_issues = _score_review(latest_review)
    passed = final_score == 100 and not final_issues and all(int(final_dimensions.get(k, 0)) == 10 for k in REVIEW_DIMENSIONS)
    data['scenes'] = scenes
    data['estimated_duration_seconds'] = sum(s['duration_seconds'] for s in scenes)
    data['quality_review'] = {
        'score': 100 if passed else final_score,
        'target_score': 100,
        'passed': passed,
        'dimensions': final_dimensions,
        'issues': final_issues,
        'overall_assessment': latest_review.get('overall_assessment', ''),
        'rounds_completed': len(history),
        'history': history,
        'stalled': stalled,
        'note': '100/100 is reported only when the final independent audit gives every dimension 10/10 and reports no issues. Repairs are limited to diagnosed scenes; unaffected scenes are preserved. This remains an Ollama-based editorial assessment, not an objective guarantee.'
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
