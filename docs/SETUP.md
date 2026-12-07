# Local setup (macOS, including a 2015 Intel MacBook Pro)

Runs natively; no Docker needed. You need your Anthropic API key and a running MongoDB.

## 1. Prerequisites

| Tool | Version | Install |
|---|---|---|
| Python 3.11+ via uv (recommended) or your own venv | uv latest, or Python 3.12 | `curl -LsSf https://astral.sh/uv/install.sh \| sh` then open a new terminal; uv downloads Python 3.12 by itself. Or see "Without uv" below. |
| Node.js | 22 LTS (20.19+ works) | Installer from nodejs.org (macOS x64 `.pkg`), or `nvm install 22` |
| MongoDB | 6.0 or newer, running on `localhost:27017` | You already have it. Check with `mongosh --eval "db.runCommand({ping:1})"` |
| GNU make | built into macOS (Xcode command line tools) | `xcode-select --install` if `make` is missing |

## 2. Install and configure

```bash
git clone <your repo url> AI_Calling_Engine
```

```bash
cd AI_Calling_Engine
```

```bash
make setup
```

`make setup` installs backend and frontend dependencies and creates `.env` from `.env.example`.

### Without uv: your own virtual environment

uv is optional. If it isn't installed, `make` uses whichever Python virtual environment is active.
The backend needs **Python 3.11 or newer**; the `python3` that ships with macOS is usually 3.9, so
install Python 3.12 from python.org (macOS 64-bit universal2 installer) first. Then, from `backend/`:

```bash
python3.12 -m venv venv_ai_calling_agent
```

```bash
source venv_ai_calling_agent/bin/activate
```

```bash
python --version
```

```bash
pip install -r requirements-dev.txt
```

`requirements.txt` has only what the app needs to run; `requirements-dev.txt` adds the test and
lint tools. Activate the venv in every terminal where you run the backend or `make` targets.
Open `.env` and set at least:

```
ANTHROPIC_API_KEY=your-key
MONGODB_URI=mongodb://localhost:27017
```

To use Claude through Amazon Bedrock instead, set `LLM_PROVIDER=bedrock` and `AWS_REGION` (and
`AWS_PROFILE` if you use named profiles); credentials come from your normal AWS setup.

## 3. Run

```bash
make dev
```

Or run the two parts in separate terminals. Backend, from `backend/` with the venv active:

```bash
python -m uvicorn app.main:app --reload --reload-dir app --port 8000
```

Frontend, from `frontend/`:

```bash
npm run dev
```

Open http://localhost:5173. The dashboard shows whether MongoDB and Claude are configured. On
first start the backend imports the agents in `domains/` into MongoDB (database `calling_engine`).

API docs: http://localhost:8000/docs.

## 4. Try it

1. **Test call:** pick *Partnerships outreach (payments)*, keep the sample contact, press *Start
   call* and reply as the person being called. The right panel shows the stage, collected details,
   counters and per-turn latency. *View call record* shows the transcript and post-call analysis.
2. **Simulator:** run the *Skeptical tester* persona (the behaviour from the reference demo) and read
   the judge's scores. Or from the terminal:

   ```bash
   make simulate
   ```

   ```bash
   make simulate AGENT=clinic-appointments PERSONA=busy
   ```

   ```bash
   make simulate-all AGENT=fintech-partnerships
   ```

3. **Make your own domain:** *Agents → New agent*, start from an existing one, change the persona,
   goal, stages, objections, knowledge and outcome fields, then *Create agent*. Or add a YAML file
   to `domains/` and restart the backend (files are imported only for ids that don't exist yet;
   after that, edit in the UI, where every save is a new version).

## Costs and models

Every agent turn, simulated caller turn, judge score and post-call analysis is a Claude API call.
The default model for everything is `claude-opus-5-5` at low effort. To trade quality for speed and
cost, set `llm.model` per agent (for example `claude-sonnet-5-5` or `claude-haiku-5-5`) and compare
them in the simulator; or change `SIMULATOR_MODEL`, `JUDGE_MODEL` and `ANALYSIS_MODEL` in `.env`.
The agent's system prompt is cached, so later turns in a call cost less (the transcript shows
cached tokens per turn).

## Tests

```bash
make test
```

The backend tests use a scripted stand-in for Claude and an in-memory MongoDB, so they need no key
and cost nothing.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Dashboard: "MongoDB not reachable" | Start MongoDB, or fix `MONGODB_URI` in `.env`, then restart `make dev` |
| Dashboard: "No API key found" | Set `ANTHROPIC_API_KEY` in `.env` (repo root) and restart |
| Test call shows "Model not found" | Your account can't use that model; set `llm.model` in the agent, or `DEFAULT_LLM_MODEL` |
| `make dev` says port in use | Stop the other process on 8000 or 5173 |
| `npm install` fails on an old Node | Install Node 22 LTS |
