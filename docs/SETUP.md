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
pip install -r requirements-dev.txt -r requirements-voice.txt
```

`requirements.txt` has only what the app needs to run, `requirements-dev.txt` adds the test and
lint tools, and `requirements-voice.txt` adds the local speech engines for voice calls
(faster-whisper and Piper, about 300 MB). Activate the venv in every terminal where you run the
backend or `make` targets.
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

1. **Test call:** choose **💬 Text** (or **🎙 Voice**, see [Voice calls](#voice-calls)), pick
   *Partnerships outreach (payments)*, keep the sample contact, press *Start call* and reply as
   the person being called. The right panel shows the stage, collected details,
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

## Voice calls

Voice calls run entirely on your machine except Claude: your browser sends microphone audio to the
backend, which detects when you stop talking (Silero VAD), transcribes you (faster-whisper),
asks Claude, and speaks the reply (Piper). You can interrupt the agent by talking over it.

1. Download the speech models once (about 200 MB; otherwise the first voice call does it):

   ```bash
   make voice-models
   ```

   Without make, from `backend/` with the venv active:

   ```bash
   python -m app.voice.prepare
   ```

2. Check the speed on your machine:

   ```bash
   make bench-speech
   ```

   It prints how long speech-to-text takes for each Whisper model (`tiny.en`, `base.en`,
   `small.en`) and how long the voices take to speak a sentence. On an older Mac, if `base.en`
   shows "slow", use `tiny.en`: set `stt.model: tiny.en` in the agent (Agents page) to make
   replies faster.

3. Open **Test call**, choose **🎙 Voice**, pick an agent and press **Start voice call**. Allow the
   microphone when the browser asks. Use headphones: with speakers, the agent can hear its own
   voice and interrupt itself.

What you'll see: a status light (green = listening, amber = transcribing/thinking, blue = agent
speaking), the live transcript, and under each agent reply the delay broken down into
speech-to-text, Claude and voice. You can still type in the box during a voice call.

Speech settings per agent (in the agent's YAML, see `domains/fintech-partnerships.yaml`):

| Setting | Meaning |
|---|---|
| `stt.model` | `tiny.en` (fastest), `base.en` (default on `SPEECH_PROFILE=low`), `small.en` (most accurate) |
| `stt.custom_vocabulary` | Names the recogniser should expect, e.g. your company and products |
| `tts.voices.piper` | A Piper voice, e.g. `en_US-lessac-medium`, `en_US-amy-medium`, `en_GB-cori-medium` |
| `tts.voices.macos` | A built-in Mac voice (no download), e.g. `Samantha`, or Indian English `Veena` / `Isha` once added in System Settings → Accessibility → Spoken Content |
| `tts.provider` | `auto` (from `SPEECH_PROFILE`), `piper`, `macos`, or `kokoro` (more natural; needs macOS 13+ or Apple Silicon and `pip install kokoro-onnx`) |
| `tts.speed` | 0.5 to 2.0 |
| `call_rules.end_of_turn_silence_ms` | Pause that means "I've finished speaking" (default 700). Lower = snappier but may cut you off |
| `call_rules.allow_interruptions` | `false` stops the agent being interrupted (useful without headphones) |
| `call_rules.silence_timeout_s` | Silence before the agent asks "are you still there?"; after a second silence it ends the call |

Licences: Piper (piper-tts) is GPL-3.0 and the Piper voices each have their own licence (see the
voice's model card on Hugging Face); faster-whisper is MIT. Check these before shipping a product.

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
| Voice: "Speech engines are not installed" | In `backend/`: `pip install -r requirements-voice.txt` (or `make setup`), restart the backend |
| Voice: "Microphone not available" | Allow the microphone for localhost in the browser (address-bar icon) and in macOS System Settings → Privacy & Security → Microphone for your browser |
| Voice: agent stops talking by itself | It hears itself through the speakers: use headphones, or set `call_rules.allow_interruptions: false` |
| Voice: agent cuts you off mid-sentence | Raise `call_rules.end_of_turn_silence_ms` (e.g. 1000) |
| Voice: replies feel slow | Run `make bench-speech`; switch the agent to `stt.model: tiny.en`, and try `claude-haiku-5-5` for `llm.model` |
| Voice: model download fails | The first call downloads from huggingface.co; check your internet connection, then run `make voice-models` |
| Voice: `pip install` fails on onnxruntime | Use Python 3.11 or 3.12; on Intel Macs the requirements pin onnxruntime 1.19.2, which supports macOS 11+ |
