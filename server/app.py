"""FastAPI server — serves UI and manages pipeline via WebSocket."""
import os
import sys
import json
import asyncio
import threading
from pathlib import Path

# On Windows, default stdout encoding is cp1252 — breaks Chinese prints from
# worker threads (cast_fetcher, enhance, etc.). Force UTF-8 before anything
# else imports or writes to stdout.
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from jerry.config import PROJECTS_DIR
from jerry.pipeline import Pipeline, PIPELINE_STEPS, StepStatus

DEMO_MODE = os.getenv("DEMO", "0") == "1"

# Captured at startup for thread-safe broadcasts
_main_loop: asyncio.AbstractEventLoop | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _main_loop
    _main_loop = asyncio.get_running_loop()
    yield


app = FastAPI(title="Jerry AI", lifespan=lifespan)

from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Per-connection state
connections: set[WebSocket] = set()
active_pipeline: Pipeline | None = None
_running_thread: threading.Thread | None = None


async def broadcast(data: dict):
    msg = json.dumps(data, ensure_ascii=False)
    dead = []
    for ws in connections:
        try:
            await ws.send_text(msg)
        except Exception:
            dead.append(ws)
    for ws in dead:
        connections.discard(ws)


def sync_broadcast(data: dict):
    if _main_loop and _main_loop.is_running():
        asyncio.run_coroutine_threadsafe(broadcast(data), _main_loop)


@app.get("/")
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/projects")
async def list_projects():
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    projects = []
    for d in sorted(PROJECTS_DIR.iterdir()):
        if not d.is_dir():
            continue
        state_file = d / "state.json"
        settings = {}
        if state_file.exists():
            try:
                settings = json.loads(state_file.read_text(encoding="utf-8")).get("settings", {})
            except (json.JSONDecodeError, OSError):
                pass
        projects.append({"name": d.name, "path": str(d), "settings": settings})
    return projects


@app.post("/api/projects/create")
async def create_project(body: dict):
    name = body.get("name", "untitled").strip()
    safe_name = "".join(c for c in name if c.isalnum() or c in " _-").strip() or "untitled"
    project_dir = PROJECTS_DIR / safe_name
    project_dir.mkdir(parents=True, exist_ok=True)
    p = Pipeline(str(project_dir))
    p.settings = {
        "name": name,
        "url": body.get("url", ""),
        "target_minutes": body.get("target_minutes", 30),
    }
    p.save_state()
    return {"name": safe_name, "path": str(project_dir)}


SETTINGS_FILE = Path(__file__).parent.parent / "settings.json"


@app.get("/api/settings")
async def get_settings():
    if SETTINGS_FILE.exists():
        try:
            data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            # Mask keys for display (show first 8 + last 4 chars)
            def mask(key):
                if not key or len(key) < 16:
                    return key
                return key[:8] + "..." + key[-4:]
            return {
                "gemini_key": mask(data.get("gemini_key", "")),
                "openrouter_key": mask(data.get("openrouter_key", "")),
                "tmdb_api_key": mask(data.get("tmdb_api_key", "")),
                "qwen_api_key": mask(data.get("qwen_api_key", "")),
                "primary_model": data.get("primary_model", "deepseek/deepseek-chat"),
                "fallback_model": data.get("fallback_model", "google/gemini-2.5-flash"),
                "has_gemini": bool(data.get("gemini_key")),
                "has_openrouter": bool(data.get("openrouter_key")),
                "has_tmdb": bool(data.get("tmdb_api_key")),
                "has_qwen": bool(data.get("qwen_api_key")),
            }
        except (json.JSONDecodeError, OSError):
            pass
    return {"gemini_key": "", "openrouter_key": "", "tmdb_api_key": "", "qwen_api_key": "",
            "has_gemini": False, "has_openrouter": False, "has_tmdb": False, "has_qwen": False}


@app.post("/api/settings")
async def save_settings(body: dict):
    import jerry.config as cfg
    import jerry.llm as llm

    # Load existing to preserve keys not being updated
    existing = {}
    if SETTINGS_FILE.exists():
        try:
            existing = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        except:
            pass

    # Only overwrite keys if a real value was provided (not masked)
    for key_name in ("gemini_key", "openrouter_key", "tmdb_api_key", "qwen_api_key"):
        val = body.get(key_name, "")
        if val and "..." not in val:
            existing[key_name] = val

    # Always save model preferences
    if body.get("primary_model"):
        existing["primary_model"] = body["primary_model"]
    if body.get("fallback_model"):
        existing["fallback_model"] = body["fallback_model"]

    SETTINGS_FILE.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    # Hot-reload into config + llm module
    if existing.get("gemini_key"):
        cfg.GEMINI_API_KEY = existing["gemini_key"]
        from google import genai
        llm._gemini = genai.Client(api_key=cfg.GEMINI_API_KEY)
    if existing.get("openrouter_key"):
        cfg.OPENROUTER_API_KEY = existing["openrouter_key"]
    if existing.get("primary_model"):
        cfg.PRIMARY_MODEL = existing["primary_model"]
    if existing.get("fallback_model"):
        cfg.FALLBACK_MODEL = existing["fallback_model"]
    if existing.get("tmdb_api_key"):
        cfg._saved["tmdb_api_key"] = existing["tmdb_api_key"]
    if existing.get("qwen_api_key"):
        cfg.QWEN_API_KEY = existing["qwen_api_key"]

    return {"ok": True}


@app.get("/api/projects/status")
async def projects_status():
    """List all projects with video status — used by the Chrome extension."""
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    projects = []
    for d in sorted(PROJECTS_DIR.iterdir()):
        if not d.is_dir():
            continue
        state_file = d / "state.json"
        settings = {}
        has_video = (d / "video" / "movie.mp4").exists()
        if state_file.exists():
            try:
                settings = json.loads(state_file.read_text(encoding="utf-8")).get("settings", {})
            except:
                pass
        projects.append({
            "name": settings.get("name", d.name),
            "path": str(d),
            "has_video": has_video,
            "url": settings.get("url", ""),
        })
    return projects


@app.post("/api/capture")
async def capture_url(body: dict):
    """Receive m3u8 URL from Chrome extension. Can target a specific project by path."""
    url = body.get("url", "")
    project_path = body.get("project_path", "")
    if not url:
        return {"ok": False, "error": "No URL provided"}

    # Target a specific project, or fall back to active
    if project_path:
        p = Pipeline(project_path)
        p.settings["url"] = url
        p.save_state()
        # If this is also the active project, broadcast update
        if active_pipeline and str(active_pipeline.project_dir) == project_path:
            active_pipeline.settings["url"] = url
            active_pipeline.save_state()
            sync_broadcast({"type": "state", "data": active_pipeline.get_state_dict()})
        return {"ok": True, "project": p.settings.get("name", "")}
    elif active_pipeline:
        active_pipeline.settings["url"] = url
        active_pipeline.save_state()
        sync_broadcast({"type": "state", "data": active_pipeline.get_state_dict()})
        return {"ok": True, "project": active_pipeline.settings.get("name", "")}
    return {"ok": False, "error": "No project specified and no active project."}


@app.get("/api/file")
async def read_file(path: str):
    """Read a text file from the active project for review."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return {"error": "File not found"}
    # Only allow reading files within the projects directory
    try:
        p.resolve().relative_to(PROJECTS_DIR.resolve())
    except ValueError:
        return {"error": "Access denied"}
    try:
        content = p.read_text(encoding="utf-8")
        return {"content": content, "size": p.stat().st_size}
    except Exception as e:
        return {"error": str(e)}


@app.post("/api/open-folder")
async def open_folder(body: dict):
    """Open a folder in the OS file explorer."""
    import subprocess as sp
    folder = Path(body.get("path", ""))
    if folder.is_dir():
        sp.Popen(["explorer", str(folder.resolve())])
        return {"ok": True}
    return {"ok": False}


@app.post("/api/projects/delete")
async def delete_project(body: dict):
    import shutil
    path = Path(body.get("path", ""))
    if path.is_dir() and PROJECTS_DIR in path.parents:
        shutil.rmtree(path, ignore_errors=True)
        return {"ok": True}
    return {"ok": False, "error": "Invalid path"}


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    connections.add(ws)
    try:
        while True:
            data = await ws.receive_json()
            action = data.get("action")
            global active_pipeline

            if action == "load_project":
                path = data.get("path")
                if path and Path(path).is_dir():
                    # Reuse existing pipeline if same project — preserves the
                    # on_update callback for any background thread already
                    # running. Creating a fresh Pipeline here would orphan
                    # the thread's progress updates and make the UI stale.
                    if (active_pipeline is None
                            or str(active_pipeline.project_dir).replace("\\", "/")
                            != str(Path(path)).replace("\\", "/")):
                        active_pipeline = Pipeline(
                            path,
                            on_update=lambda: sync_broadcast(
                                {"type": "state", "data": active_pipeline.get_state_dict()}
                            ),
                        )
                    else:
                        # Same project, just reload state from disk in case
                        # something external modified it.
                        active_pipeline._load_state()
                    await ws.send_json({"type": "state", "data": active_pipeline.get_state_dict()})

            elif action == "get_state" and active_pipeline:
                await ws.send_json({"type": "state", "data": active_pipeline.get_state_dict()})

            elif action == "run_step" and active_pipeline:
                step_name = data.get("step")
                if step_name in PIPELINE_STEPS:
                    global _running_thread
                    # Block if a thread is still running (e.g. stopping)
                    if _running_thread and _running_thread.is_alive():
                        await ws.send_json({"type": "state", "data": active_pipeline.get_state_dict()})
                        continue
                    _running_thread = threading.Thread(
                        target=_run_step_worker,
                        args=(active_pipeline, step_name),
                        daemon=True,
                    )
                    _running_thread.start()

            elif action == "approve_step" and active_pipeline:
                step_name = data.get("step")
                if step_name:
                    active_pipeline.approve_step(step_name)

            elif action == "skip_step" and active_pipeline:
                # Generate stub outputs + mark step as approved without
                # running the real LLM-heavy work. Currently only 'enhance'
                # and 'face_recog' support skipping.
                step_name = data.get("step")
                if step_name == "enhance":
                    try:
                        from jerry.steps.enhance_skip import run_skip
                        summary = run_skip(active_pipeline)
                        active_pipeline.update_step(
                            step_name,
                            status=StepStatus.SKIPPED,
                            progress=100,
                            output_summary=summary,
                            message="Skipped — downstream uses stub outputs",
                            error="",
                        )
                    except Exception as e:
                        active_pipeline.update_step(
                            step_name,
                            status=StepStatus.FAILED,
                            error=f"Skip failed: {e}",
                        )
                elif step_name == "face_recog":
                    active_pipeline.update_step(
                        step_name,
                        status=StepStatus.SKIPPED,
                        progress=100,
                        output_summary="Skipped — analyze will use raw chunks",
                        message="Skipped",
                        error="",
                    )

            elif action == "reset_step" and active_pipeline:
                step_name = data.get("step")
                if step_name:
                    _clean_step_outputs(active_pipeline, step_name)
                    active_pipeline.reset_step(step_name)

            elif action == "stop_step" and active_pipeline:
                step_name = data.get("step")
                if step_name:
                    active_pipeline.update_step(
                        step_name,
                        status=StepStatus.STOPPING,
                        message="Stopping... waiting for current API call to finish",
                    )

            elif action == "reset_from" and active_pipeline:
                step_name = data.get("step")
                if step_name and step_name in PIPELINE_STEPS:
                    idx = PIPELINE_STEPS.index(step_name)
                    for s in PIPELINE_STEPS[idx:]:
                        _clean_step_outputs(active_pipeline, s)
                        active_pipeline.reset_step(s)

            elif action == "update_settings" and active_pipeline:
                active_pipeline.settings.update(data.get("settings", {}))
                active_pipeline.save_state()

    except WebSocketDisconnect:
        connections.discard(ws)


def _validate_step(pipeline: Pipeline, step_name: str) -> str | None:
    """Check prerequisites before running. Returns error message or None."""
    from jerry import config

    # Steps that need the previous step approved
    prev_map = {
        "split": "download", "face_recog": "split", "analyze": "face_recog",
        "merge_scenes": "analyze",
        "enhance": "merge_scenes", "bible": "enhance", "guide": "bible",
        "narrate": "guide", "advise": "narrate", "edit": "advise",
        "final_merge": "edit",
    }
    prev = prev_map.get(step_name)
    if prev and pipeline.steps[prev].status.value not in ("approved", "skipped"):
        labels = {
            "download": "Download", "split": "Split",
            "face_recog": "Facial Recognition",
            "analyze": "Analysis",
            "merge_scenes": "Merge", "bible": "Bible", "guide": "Guide",
            "narrate": "Narration", "advise": "Advisor", "edit": "Editing",
        }
        return f"Complete and approve '{labels.get(prev, prev)}' first."

    # Download needs URL or local path
    if step_name == "download":
        url = pipeline.settings.get("url", "").strip()
        local = pipeline.settings.get("local_path", "").strip()
        if not url and not local:
            return "Set a video URL or local file path in Settings."

    # Steps that need Gemini key
    if step_name == "analyze" and not config.GEMINI_API_KEY:
        return "Gemini API key required for video analysis. Set it in ⚙️ Settings."

    # Steps that need OpenRouter key
    llm_steps = {"bible", "guide", "narrate", "advise"}
    if step_name in llm_steps and not config.OPENROUTER_API_KEY:
        return "OpenRouter API key required for text generation. Set it in ⚙️ Settings."

    return None


def _clean_step_outputs(pipeline: Pipeline, step_name: str):
    """Delete a step's output files so it can run fresh."""
    import shutil
    import glob

    p = pipeline
    clean_map = {
        "download": [p.video_dir],
        "split": [p.chunks_dir],
        # face_recog cleanup is surgical: only wipe downstream artifacts that
        # get re-derived from extraction + matching. Keeps crops/,
        # all_faces.pkl, and cluster_index.json so retries skip the slow
        # extraction/clustering steps.
        "face_recog": [
            p.project_dir / "face_recog" / "cast_headshots",
            p.project_dir / "face_recog" / "match_candidates.json",
            p.project_dir / "face_recog" / "face_timeline.json",
            p.project_dir / "face_recog" / "timeline_stats.json",
            # Labeled chunks depend on the timeline — wipe them too so
            # next run rebuilds labels consistently with new cast/matches.
            *glob.glob(str(p.chunks_dir / "chunk_*_labeled.mp4")),
        ],
        "analyze": [
            # Wipe all variant scene outputs on re-run (labeled, Qwen, OLD, etc.)
            *glob.glob(str(p.scenes_dir / "chunk_*_scenes*.json")),
            *glob.glob(str(p.scenes_dir / "chunk_*_raw*.txt")),
            *glob.glob(str(p.scenes_dir / "chunk_*_labeled*")),
            *glob.glob(str(p.scenes_dir / "chunk_*_gem*")),
            *glob.glob(str(p.scenes_dir / "chunk_*_qwen*")),
        ],
        "merge_scenes": [p.scenes_dir / "scenes_full.json"],
        "enhance": [
            p.scenes_dir / "master_analysis.txt",
            p.scenes_dir / "scenes_enhanced.json",
            p.scenes_dir / "topic_timeline.json",
            *glob.glob(str(p.scenes_dir / "chunk_*_enhanced.json")),
        ],
        "bible": [p.narration_dir / "story_bible.json"],
        "guide": [p.narration_dir / "narration_guide.json"],
        "narrate": glob.glob(str(p.narration_dir / "act*_narration.txt")),
        "advise": glob.glob(str(p.narration_dir / "act*_edl.json")),
        "edit": [p.output_dir],
        "final_merge": [p.output_dir / "final.mp4"],
    }

    targets = clean_map.get(step_name, [])
    for target in targets:
        target = Path(target)
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
            target.mkdir(parents=True, exist_ok=True)
        elif target.is_file():
            target.unlink(missing_ok=True)


def _run_step_worker(pipeline: Pipeline, step_name: str):
    # Validate prerequisites
    error = _validate_step(pipeline, step_name)
    if error:
        pipeline.start_step(step_name)
        pipeline.fail_step(step_name, error)
        return

    # Always clean old outputs before running (fresh start every time)
    _clean_step_outputs(pipeline, step_name)

    if DEMO_MODE:
        from jerry.steps.demo import run_demo_step
        try:
            run_demo_step(pipeline, step_name)
        except Exception as e:
            pipeline.fail_step(step_name, str(e))
        return

    from jerry.steps import download, split, face_recog, analyze, merge_scenes, enhance
    from jerry.steps import bible, guide, narrate, advise, edit, final_merge

    step_map = {
        "download": download.run,
        "split": split.run,
        "face_recog": face_recog.run,
        "analyze": analyze.run,
        "merge_scenes": merge_scenes.run,
        "enhance": enhance.run,
        "bible": bible.run,
        "guide": guide.run,
        "narrate": narrate.run,
        "advise": advise.run,
        "edit": edit.run,
        "final_merge": final_merge.run,
    }
    fn = step_map.get(step_name)
    if not fn:
        pipeline.fail_step(step_name, f"Unknown step: {step_name}")
        return
    try:
        fn(pipeline)
    except Exception as e:
        pipeline.fail_step(step_name, str(e))
    finally:
        # If step was stopped mid-run, transition stopping → failed now that thread is done
        if pipeline.steps[step_name].status == StepStatus.STOPPING:
            pipeline.fail_step(step_name, "Stopped by user")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
