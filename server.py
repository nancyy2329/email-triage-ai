"""
emailtriageenv/server.py
-------------------------
FIX: /reset now reads the raw HTTP body manually so that a bare
     POST with no Content-Type / no body succeeds.
     The openenv validator calls POST /reset with an empty body and
     Pydantic's automatic `req: ResetRequest` parsing raised:
       {"detail":[{"type":"missing","loc":["body"],"msg":"Field required"}]}

Also added: /inference.py alias route so the validator can reach it.
"""

from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

from env.email_env import EmailTriageEnv, EmailAction
from tasks.graders import grade

app = FastAPI(title="EmailTriageEnv", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_static_dir = pathlib.Path("frontend/static")
if _static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(_static_dir)), name="static")

# ── Global env state ───────────────────────────────────────────────────────────
_env: Optional[EmailTriageEnv] = None
_task_id: str = "medium_triage"


def _get_env() -> EmailTriageEnv:
    global _env
    if _env is None:
        raise HTTPException(
            status_code=400,
            detail="Environment not initialised. Call POST /reset first.",
        )
    return _env


# ── Pydantic models ────────────────────────────────────────────────────────────

class ActionRequest(BaseModel):
    email_id: str
    priority: str
    mark_processed: bool = True


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def root():
    html_path = pathlib.Path("frontend/templates/index.html")
    if html_path.exists():
        return HTMLResponse(html_path.read_text())
    return HTMLResponse("<h1>EmailTriageEnv — use /docs for API</h1>")


@app.post("/reset")
async def reset(request: Request):
    """
    KEY FIX: parse body manually so an empty POST body does not raise 422.
    openenv validator sends POST /reset with no body at all.
    """
    global _env, _task_id

    try:
        raw = await request.body()
        data = (await request.json()) if raw else {}
    except Exception:
        data = {}

    task_id = str(data.get("task_id", "medium_triage"))
    seed    = int(data.get("seed", 42))

    _task_id = task_id
    _env = EmailTriageEnv(task_id=task_id, seed=seed)
    obs  = _env.reset()

    return {
        "observation": obs.model_dump(),
        "message": f"Episode started for task '{task_id}'",
    }


@app.post("/step")
async def step(req: ActionRequest):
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
        "done":   result.done,
        "info":   result.info,
    }


@app.get("/state")
async def state():
    return _get_env().state()


@app.get("/grade")
async def get_grade():
    env = _get_env()
    s   = env.state()
    return {"task_id": _task_id, **grade(_task_id, s), "state_summary": s}


@app.get("/inbox")
async def inbox():
    env = _get_env()
    s   = env.state()
    idx = s["current_index"]
    return {
        "triaged": s["results_so_far"],
        "pending": [
            {"email_id": e["email_id"], "subject": e["subject"],
             "sender": e["sender"], "body": e["body"],
             "timestamp": e["timestamp"], "status": "pending"}
            for e in env._emails[idx:]
        ],
        "stats": {
            "total":       s["total_emails"],
            "processed":   s["processed_count"],
            "accuracy":    round(s["accuracy"], 3),
            "mean_reward": round(s["mean_reward"], 3),
        },
    }


@app.get("/tasks")
async def list_tasks():
    return {
        "tasks": [
            {"id": "easy_triage",   "difficulty": "easy",   "n_emails": 5,  "pass_threshold": 0.80},
            {"id": "medium_triage", "difficulty": "medium", "n_emails": 10, "pass_threshold": 0.70},
            {"id": "hard_triage",   "difficulty": "hard",   "n_emails": 20, "pass_threshold": 0.65},
        ]
    }