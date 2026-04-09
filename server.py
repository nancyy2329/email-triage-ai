"""
emailtriageenv/server.py
-------------------------
FastAPI server exposing:
  POST /reset            – start / restart episode
  POST /step             – submit one action
  GET  /state            – current env state
  GET  /grade            – grade the completed episode
  GET  /inbox            – all emails with their triage results (for UI)
  GET  /                 – serve the frontend

Manages one global env instance per session (single-user demo).
For multi-user, wrap in a session dict keyed by session_id.
"""

from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

from email_env import EmailTriageEnv, EmailAction
from graders import grade
class ResetRequest(BaseModel):
    task_id: str = "easy_triage"
    seed: int | None = None

app = FastAPI(title="EmailTriageEnv", version="1.0.0")
@app.get("/", response_class=HTMLResponse)
def serve_frontend():
    return FileResponse("index.html")

# Allow browser requests from any origin during development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static assets
app.mount("/static", StaticFiles(directory="frontend/static"), name="static")

# ── Global env state ──────────────────────────────────────────────────────────
_env: Optional[EmailTriageEnv] = None
_task_id: str = "medium_triage"


def _get_env() -> EmailTriageEnv:
    global _env
    if _env is None:
        raise HTTPException(status_code=400, detail="Environment not initialised. Call POST /reset first.")
    return _env


# ── Request / response models ─────────────────────────────────────────────────

class ResetRequest(BaseModel):
    task_id: str = "medium_triage"
    seed: int = 42


class ActionRequest(BaseModel):
    email_id: str
    priority: str        # "urgent" | "normal" | "low"
    mark_processed: bool = True


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main frontend HTML."""
    html_path = pathlib.Path("frontend/templates/index.html")
    return HTMLResponse(html_path.read_text())


@app.post("/openenv/reset")
async def reset(req: ResetRequest):
    """Initialise (or restart) the environment for the given task."""
    global _env, _task_id
    _task_id = req.task_id
    _env = EmailTriageEnv(task_id=req.task_id, seed=req.seed)
    obs = _env.reset()
    return {"observation": obs.model_dump(), "message": f"Episode started for task '{req.task_id}'"}


@app.post("/step")
async def step(req: ActionRequest):
    """Submit a triage decision for the current email."""
    env = _get_env()
    action = EmailAction(
        email_id=req.email_id,
        priority=req.priority,
        mark_processed=req.mark_processed,
    )
    result = env.step(action)
    return {
        "observation": result.observation.model_dump() if result.observation else None,
        "reward": result.reward,
        "done": result.done,
        "info": result.info,
    }


@app.get("/state")
async def state():
    """Return full environment state."""
    env = _get_env()
    return env.state()


@app.get("/grade")
async def get_grade():
    """Grade the current episode results."""
    env = _get_env()
    s = env.state()
    result = grade(_task_id, s)
    return {"task_id": _task_id, **result, "state_summary": s}


@app.get("/inbox")
async def inbox():
    """
    Return all emails with triage results so far – used by the UI
    to populate inbox sections (urgent / normal / low / unprocessed).
    """
    env = _get_env()
    s = env.state()
    current_idx = s["current_index"]

    # Emails already triaged
    triaged = s["results_so_far"]

    # Emails not yet seen by agent
    pending = [
        {
            "email_id": e["email_id"],
            "subject": e["subject"],
            "sender": e["sender"],
            "body": e["body"],
            "timestamp": e["timestamp"],
            "status": "pending",
        }
        for e in env._emails[current_idx:]
    ]

    return {
        "triaged": triaged,
        "pending": pending,
        "stats": {
            "total": s["total_emails"],
            "processed": s["processed_count"],
            "accuracy": round(s["accuracy"], 3),
            "mean_reward": round(s["mean_reward"], 3),
        },
    }


@app.get("/tasks")
async def list_tasks():
    """List available tasks."""
    return {
        "tasks": [
            {"id": "easy_triage",   "difficulty": "easy",   "n_emails": 5,  "pass_threshold": 0.80},
            {"id": "medium_triage", "difficulty": "medium",  "n_emails": 10, "pass_threshold": 0.70},
            {"id": "hard_triage",   "difficulty": "hard",   "n_emails": 20, "pass_threshold": 0.65},
        ]
    }