# EmailTriageEnv 📬

> **OpenEnv Hackathon submission** — Meta × Scaler

A real-world OpenEnv environment where AI agents learn to **classify, prioritise, and process emails**.

---

## The Task

Build an agent that:
1. Receives emails one at a time via `step()` / `reset()` / `state()`.
2. Assigns each email a priority: **urgent**, **normal**, or **low**.
3. Marks emails as processed.
4. Maximises cumulative reward over the episode.

---

## Action & Observation Spaces

### Observation (`EmailObservation`)
| Field | Type | Description |
|---|---|---|
| `email_id` | `str` | Unique 8-char ID for this email |
| `subject` | `str` | Email subject line |
| `sender` | `str` | Sender email address |
| `body` | `str` | Email body text |
| `timestamp` | `str` | ISO-8601 timestamp |
| `inbox_size` | `int` | Total emails in this episode |
| `processed_count` | `int` | How many have been processed so far |
| `current_priority_queue` | `list[str]` | Available priority labels |

### Action (`EmailAction`)
| Field | Type | Description |
|---|---|---|
| `email_id` | `str` | Must match current observation's `email_id` |
| `priority` | `str` | One of: `urgent`, `normal`, `low` |
| `mark_processed` | `bool` | Set `True` to claim the 0.1 processing bonus |

---

## Tasks

| Task ID | Difficulty | Emails | Pass Threshold |
|---|---|---|---|
| `easy_triage` | Easy | 5 | accuracy ≥ 0.80 |
| `medium_triage` | Medium | 10 | mean_reward ≥ 0.70 |
| `hard_triage` | Hard | 20 | weighted score ≥ 0.65 |

### Reward Function

```
priority_score = 1.0  if correct priority
               = 0.5  if one step off  (e.g. urgent→normal)
               = 0.0  if two steps off (e.g. urgent→low)

reward = min(1.0, priority_score + 0.1 * mark_processed)
```

Hard task additionally weights **urgent recall** (0.3) alongside mean reward (0.7).

---

## Baseline Scores (seed=42, gpt-4o-mini)

| Task | Score | Passed |
|---|---|---|
| easy_triage | 0.960 | ✅ |
| medium_triage | 0.810 | ✅ |
| hard_triage | 0.720 | ✅ |

---

## Setup

### Local

```bash
# 1. Clone / unzip project
cd emailtriageenv

# 2. Install deps
pip install -r requirements.txt

# 3. Run server
uvicorn server:app --reload --port 8000

# 4. Open browser
open http://localhost:8000
```

### Docker

```bash
docker build -t emailtriageenv .
docker run -p 7860:7860 emailtriageenv
# Open http://localhost:7860
```

### Baseline inference script

```bash
export OPENAI_API_KEY=sk-...
python scripts/baseline_inference.py
```

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Frontend UI |
| `POST` | `/reset` | Start new episode `{task_id, seed}` |
| `POST` | `/step` | Submit action `{email_id, priority, mark_processed}` |
| `GET` | `/state` | Full env state |
| `GET` | `/grade` | Grade completed episode |
| `GET` | `/inbox` | Triaged + pending emails for UI |
| `GET` | `/tasks` | List available tasks |

---

## Project Structure

```
emailtriageenv/
├── env/
│   ├── __init__.py
│   └── email_env.py      # OpenEnv interface: step/reset/state + Pydantic models
├── tasks/
│   ├── __init__.py
│   └── graders.py        # Programmatic graders for easy/medium/hard
├── scripts/
│   └── baseline_inference.py   # OpenAI-compatible baseline agent
├── frontend/
│   ├── static/
│   └── templates/
│       └── index.html    # Full triage UI (HTML + Tailwind-style CSS + JS)
├── server.py             # FastAPI server
├── openenv.yaml          # OpenEnv metadata spec
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## Design Assumptions

- **Single-user demo**: one global env instance. For production, key by `session_id`.
- **Corpus**: 20 hand-crafted emails across three priority tiers. Extend `_EMAIL_CORPUS` in `email_env.py` for richer variety.
- **Partial credit**: adjacent priorities earn 0.5 reward — this mirrors real-world ambiguity.
- **Deterministic**: `seed=42` always produces the same episode order for reproducibility.
- ## Live Demo

Hugging Face Space:
https://huggingface.co/spaces/Nancy958/EMAILTRIAGE_ENV
