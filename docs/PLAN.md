# AI Calling Engine: build plan

A reusable, domain-configurable AI voice calling engine (outbound and inbound) of the kind shown
in the reference demo (`docs/reference/demo-call-analysis.md`). One engine, many domains: a new
domain is **configuration and knowledge, not new code**.

- **Stack:** React (frontend), Python (backend and realtime voice), MongoDB (data)
- **AI:** Claude through the **Anthropic API key (default)** or **AWS Bedrock**, one setting switches
- **Speech:** **open-source and local by default** (no per-minute cost); cloud providers are a
  config switch per agent
- **Rollout:** local self-testing → India → global. Phase 1 is **English only**.
- **Dev machine:** 2015 Intel MacBook Pro, so Phase 1 runs **natively without Docker** and uses
  lightweight speech models (section 2.3)
- **Phase 1 goal:** the complete solution runs locally with one command (`make dev`). You create a
  domain agent in the UI, then **simulate inbound and outbound calls in the browser** (ringing,
  answer, hang up, phone-quality audio), review the transcript, recording and outcome. Real
  phone lines (inbound and outbound) come in Phase 2, once the core works.

## Status

| Milestone | State |
|---|---|
| M0 Foundations | **Done**: native setup (`make setup`, `make dev`), FastAPI + MongoDB + React, tests and lint |
| M1 Conversation brain (text) | **Done**: agent profiles (YAML), conversation engine with tools and stage tracking, text test console, persona simulator with judge, post-call analysis, two domain templates |
| M2 Voice in the browser | **Done**: two-way voice calls in the browser with local speech (Silero VAD, Moonshine or faster-whisper, Piper; macOS voices and Kokoro optional), barge-in, silence check-in and hang-up, per-turn voice latency, `make voice-models`, `make bench-speech` |
| M3 Builder + knowledge | Next |

**Change from the original plan (M2):** the voice loop is our own small asyncio pipeline
(`backend/app/voice/`), not Pipecat, and Moonshine runs through our own small ONNX decoder
rather than its Python package. Reasons: current Pipecat and the Moonshine package pull in builds of
onnxruntime that no longer support Intel Macs on macOS 12, and wiring our conversation engine
(tools, call state, interruption notes) into Pipecat cost more than the ~600 lines of our own
loop. Speech-to-text starts when the caller pauses (300 ms) and is used if they stay quiet, which
hides part of its time inside the end-of-turn pause. The audio protocol is plain WebSocket PCM, which is also what Exotel, Plivo and Twilio media
streams use, so Phase 2 phone lines add a transport adapter (8 kHz mu-law in and out) to the same
loop. Pipecat stays an option if we later need WebRTC or its smart-turn model.

The full example profile is `domains/fintech-partnerships.yaml`; setup steps are in `docs/SETUP.md`.

---

## 1. How a call works

```
           ┌──────────────────────────── Voice pipeline (Python, one per call) ─────────────────────────────┐
 Caller ──►│ Transport ─► VAD + turn ─► STT (streaming) ─► Conversation ─► Claude LLM ─► Sentence ─► TTS ─►│──► Caller
 (phone /  │ (WebRTC,      detection     partial and      manager          (streaming,    splitter    (streaming)
  browser) │  Twilio/                    final text       state, stage,    tools)                       │
           │  Exotel/Plivo)                               guardrails                                    │
           │        ▲  barge-in: caller speaks → stop TTS, cancel LLM, listen                            │
           └────────┼─────────────────────────────────────────────────────────────────────────────────────┘
                    │ events (transcript, tool calls, latency)          ▲ agent config + knowledge
                    ▼                                                   │
            FastAPI backend  ◄──── REST / WebSocket ────►  React dashboard
                    │
                 MongoDB  (agents, knowledge, contacts, campaigns, calls, transcripts, outcomes)
                    │
            Post-call worker: Claude structured output → summary, outcome, fields, score
```

The key requirements for a natural call:

1. **Streaming everywhere.** STT partials, LLM tokens and TTS audio all stream. TTS starts
   speaking on the **first complete sentence** from the LLM, not the full reply.
2. **Turn detection.** Silero VAD plus an end-of-turn model, so the agent neither talks over
   the caller nor waits awkwardly.
3. **Barge-in.** When the caller starts speaking, TTS stops, the in-flight LLM request is
   cancelled, and the conversation history records only what was actually spoken.
4. **Latency budget** (voice-to-voice, production target p50 under about 1.2 s; local CPU speech
   in Phase 1 will be slower, see section 2.1):

   | Step | Budget |
   |---|---|
   | End-of-turn detection | 200–400 ms |
   | STT final transcript | 100–300 ms |
   | LLM first sentence (time to first visible text) | 300–700 ms |
   | TTS first audio byte | 100–300 ms |
   | Transport / network | 50–150 ms |

   Every turn's timings are logged, so we tune with measurements.

---

## 2. Technology choices

| Concern | Choice for Phase 1 | Why / alternatives |
|---|---|---|
| Realtime voice framework | **Pipecat** (open-source Python) | Provides the hard parts: frame pipeline, VAD, interruptions, WebRTC transport for the browser, and serializers for Twilio, Plivo and Exotel media streams. Writing this from scratch takes months. Alternative: LiveKit Agents. |
| LLM | **Claude** through the official `anthropic` Python SDK and the Messages API. `LLM_PROVIDER=anthropic` (default) uses `Anthropic()` with `ANTHROPIC_API_KEY`; `LLM_PROVIDER=bedrock` uses `AnthropicBedrockMantle(aws_region=...)` with your AWS credentials | One code path for both providers. We plug our own small Claude LLM service into Pipecat so we control prompt caching, tools and mid-call instructions. Not the Claude Agent SDK: see section 2.2. |
| LLM model per agent | Configurable per agent: Claude Haiku 5.5, Sonnet 5.5 or Opus 5.5 (Bedrock IDs take an `anthropic.` prefix) | Live turns need a fast first sentence, so we benchmark all three at low effort in the simulator (M1/M2) and choose per domain on measured latency and quality. Post-call analysis is not latency-sensitive and can use a stronger model. |
| STT (speech to text) | **Open source, local: Moonshine** (default on your Mac; faster-whisper on faster machines) | Pluggable per agent; full option list in section 2.1. |
| TTS (text to speech) | **Open source, local: Piper** (default on your Mac; Kokoro on faster machines) | Pluggable per agent; full option list in section 2.1. |
| Backend API | **FastAPI** + Pydantic v2, async | Same process family as the voice workers; WebSocket support for live transcripts. |
| Database | **MongoDB** through PyMongo's async API. On your Mac: your local MongoDB install (or a MongoDB Atlas cluster), chosen by `MONGODB_URI` | See section 2.3. Knowledge-base search works on any MongoDB: brute-force cosine search in Python for small knowledge bases, Atlas `$vectorSearch` when available. |
| Embeddings (knowledge base) | Open source, local: `bge-small-en-v1.5` via fastembed (default); Titan v2 on Bedrock or other API as options | Only needed when a domain's knowledge is too large to sit in the prompt (see section 4). |
| Background jobs | asyncio tasks in Phase 1; Redis + arq when we scale | Keep Phase 1 simple. |
| Frontend | **React + Vite + TypeScript**, Tailwind + shadcn/ui, TanStack Query | Browser softphone uses WebRTC to the voice pipeline. |
| Call simulation (Phase 1) | Browser softphone over WebRTC: simulated inbound (agent "rings" you) and outbound (you dial the agent), optional **8 kHz phone-line audio mode** | Tests the whole engine without a phone line, with audio quality close to a real call. |
| Telephony (Phase 2) | Exotel or Plivo for India, Twilio/Telnyx/Vonage for global, SIP later | Pipecat ships audio adapters for all of these, so adding a phone line is a new transport, not a rewrite. |
| Packaging | Native: `uv` for Python, Node 22 LTS for React, a `Makefile` (`make setup`, `make dev`). `docker compose` provided as an option for newer machines and Phase 2 | Docker Desktop on a 2015 Intel Mac is slow and memory-hungry, and current versions do not support its macOS. |

### 2.1 Speech providers: open source by default, any provider later

Every agent profile picks its speech engines, for example
`stt: { provider: faster_whisper, model: small.en }` and `tts: { provider: kokoro, voice: af_heart }`.
The backend has one `STTFactory` and one `TTSFactory`. Pipecat already includes all of these
engines, so adding a provider is a small adapter plus config, and the rest of the engine never
changes.

**Speech to text**

| Provider | Type | Notes |
|---|---|---|
| **faster-whisper** (default on `standard` and `gpu`) | Open source (MIT), local | Good English accuracy. Model size by hardware: `base.en`/`small.en` on CPU, `large-v3-turbo` on an NVIDIA GPU. On Apple Silicon use the MLX build. Transcribes after each utterance (VAD-segmented), not word by word. |
| **Moonshine** (default on your Mac: `base`, or `tiny` if slow) | Open source (MIT), local | Very small and fast on CPU, English only. Its cost grows with the length of what was said, while Whisper always processes a 30 s window, which is why Whisper was slow on the 2015 Mac (1.8 s for a 5 s sentence). Run through onnxruntime 1.19.2, which still supports Intel Macs. |
| NVIDIA Parakeet | Open source, local or NVIDIA-hosted | Highly accurate English; best with an NVIDIA GPU. |
| Deepgram | Cloud API | Real streaming, very low latency; strong production choice. |
| Amazon Transcribe | Cloud (AWS) | en-IN / hi-IN support, custom vocabulary. |
| Sarvam | Cloud API (India) | For Hindi, Hinglish and regional languages in a later phase. |

**Text to speech**

| Provider | Type | Notes |
|---|---|---|
| **Kokoro** (default on faster machines) | Open source (Apache-2.0), local | Natural voices from an 82M-parameter model; real-time on a modern CPU. |
| **Piper** (default on your Mac) | Open source (MIT), local | Fastest and lightest, faster than real time even on old CPUs; slightly more robotic. Check each voice's license. |
| XTTS-v2 | Open source, local | Voice cloning, but **non-commercial license**: testing only. |
| ElevenLabs / Cartesia | Cloud API | Most natural voices, lowest-latency streaming. |
| Amazon Polly | Cloud (AWS) | Indian English voices; one AWS bill. |
| Sarvam | Cloud API (India) | Indian languages in a later phase. |

**Voice activity and end-of-turn detection** are open source in all modes: Silero VAD (the model
bundled with faster-whisper) plus a configurable end-of-turn pause (`call_rules.end_of_turn_silence_ms`).

Things to know about local speech: latency depends on your hardware. A laptop CPU will likely
land at about 1.5–2.5 s voice-to-voice, a GPU or Apple Silicon at about 1 s. The per-turn
latency meter shows where the time goes. Cloud speech providers are the main way to reach the
lowest latency in production, and switching an agent to one is a config change.

### 2.2 Why not the Claude Agent SDK

The Claude Agent SDK is Claude Code packaged as a library. It is built for long autonomous tasks
that use files, a shell and many tool calls over seconds or minutes. A phone call needs
the opposite: a reply that starts speaking within a few hundred milliseconds, that can be
cancelled instantly when the caller interrupts, with a small fixed set of tools. So the live call
uses the **Messages API directly** (streaming and tool use through the `anthropic` SDK) with our
own small turn loop. It is also the path that works the same on the Anthropic API and on Bedrock.
Managed Agents (Anthropic-hosted agents) do not fit live calls either, for the same latency reasons.

Where Claude is used, all through the same `anthropic` SDK:

| Use | Call type |
|---|---|
| Live conversation turns | Streaming Messages API + tool use, prompt caching |
| Post-call summary and outcome | One Messages API call with structured outputs (JSON schema from the agent profile) |
| Simulator caller personas and judge | Messages API calls |
| "Draft an agent from my website/docs" helper in the agent builder (later) | Messages API with web fetch; the Agent SDK could be reconsidered here because it is offline work, not a live call |

### 2.3 Running on your machine (2015 Intel MacBook Pro)

That machine has an older 2–4 core Intel CPU with no GPU acceleration for AI models, and
officially goes up to macOS 12 Monterey. Claude runs in the cloud, so the LLM is unaffected; the
limits are speech models and tooling. The plan adapts like this:

- **No Docker needed.** Python (via `uv`), Node 22 LTS and the app run natively. `make setup`
  installs everything and downloads models; `make dev` starts backend and frontend.
- **MongoDB:** your local MongoDB install (`MONGODB_URI=mongodb://localhost:27017`). A MongoDB
  Atlas cluster also works by changing `MONGODB_URI`.
- **Speech profile setting** `SPEECH_PROFILE=low | standard | gpu` picks default models:

  | Profile | STT | TTS | Meant for |
  |---|---|---|---|
  | `low` (your Mac) | Moonshine `base` (`tiny` if slow) | Piper (medium voice); macOS voices are faster | Old/low-power CPUs |
  | `standard` | faster-whisper `small.en` | Kokoro | Modern laptops, Apple Silicon |
  | `gpu` | faster-whisper `large-v3-turbo` / Parakeet | Kokoro | NVIDIA GPU servers |

- **Expected latency on your Mac with local speech:** about 2–3.5 s from when you stop
  speaking to when the agent starts talking. Fine for building and testing conversation logic;
  slower than a real product.
- **`make bench-speech`** (part of M2) times every local speech engine on your machine with
  sample audio and recommends the fastest setup that keeps accuracy acceptable.
- **When you want realistic latency**, switch an agent to cloud speech (for example Deepgram for
  STT and Cartesia or ElevenLabs for TTS, which have free trial credits). That is a config change,
  and latency should drop to about 1–1.5 s.
- **Memory:** with 8 GB RAM, close heavy apps while testing; 16 GB is comfortable. Local models
  use well under 1 GB in the `low` profile.

---

## 3. Domain customisation: the core idea

Everything domain-specific lives in an **Agent Profile** (stored in MongoDB, editable in the UI,
importable and exportable as YAML). Shipping a new domain means writing a profile and uploading
knowledge. Example, recreating the demo:

```yaml
name: Partnerships outreach
domain: fintech-partnerships
language: en
llm: { model: claude-opus-5-5, effort: low }   # provider (anthropic | bedrock) is set in .env
stt: { provider: faster_whisper, model: small.en, custom_vocabulary: [Acme Payments, POS, payment gateway] }
tts: { provider: kokoro, voice: af_heart, speed: 1.0 }
persona:
  agent_name: Priya
  company: Acme Payments
  role: virtual assistant on the partnerships team
  tone: warm, concise, professional; one or two sentences per turn
  disclose_ai: opening            # opening | when_asked (opening is the default)
goal:
  primary: Book a callback with a partnerships specialist
  success_criteria: caller agrees to a callback and gives a time window
opening: >
  Hi {{contact.first_name}}, this is Priya, an AI assistant from Acme Payments' partnerships team.
  I looked at {{contact.company}}'s website and have a partnership idea. Do you have two minutes?
stages:
  - id: permission
    goal: Get permission to talk; if busy, offer a callback time
  - id: confirm_context
    goal: Confirm what the prospect's company sells and to whom
  - id: pitch
    goal: Explain the referral program in at most two sentences
  - id: qualify
    collect: [monthly_merchants_onboarded, current_payment_partner]
  - id: close
    goal: Book the specialist callback or agree on another next step
objections:
  - when: Will it cost our customers more?
    answer: No. Your clients pay standard pricing; you earn a recurring commission on their payments.
guardrails:
  off_topic: briefly acknowledge, say it's outside what you can help with, steer back; vary the wording
  max_deflections: 3                     # then offer to end or send details
  respect_preferences: true              # e.g. "I don't want a human" → don't push the handoff
  never: [promise pricing not in the knowledge base, collect card or bank details]
tools: [end_call, schedule_callback, transfer_to_human, send_details, save_field, search_knowledge]
call_rules: { max_duration_s: 300, silence_timeout_s: 8, voicemail: leave_message }
outcome_fields:                          # filled by post-call analysis (structured outputs)
  - { name: interested, type: boolean }
  - { name: callback_time, type: string }
  - { name: next_step, type: enum, options: [specialist_callback, send_details, not_interested, wrong_person] }
```

Phase 1 ships **domain templates** alongside the demo one, for example: appointment
reminders/booking (clinics), lead qualification (real estate), payment reminder (collections),
and inbound support FAQ. Each one is a working profile and a test persona set.

---

## 4. Conversation engine design

- **Prompt builder** compiles the profile into a stable system prompt: persona, goal, stages,
  objections, guardrails, tool usage and spoken-style rules (short sentences, no markdown,
  numbers written the way they are spoken). The stable part goes first and is **prompt-cached**,
  so each turn only pays for the new conversation. Per-call data (contact name, company, time)
  goes after the cache breakpoint.
- **Knowledge.** Small knowledge bases (FAQ, pricing sheet, a few pages) go **inside the cached
  prompt**: fastest and most reliable. Large ones are chunked, embedded and searched through a
  `search_knowledge` tool with MongoDB vector search. The agent profile decides which mode.
- **Stage tracking.** The model works toward the current stage goal. The conversation manager
  tracks stage, collected fields, deflection count and caller preferences, and injects a short
  status update between turns (Claude supports mid-conversation system messages without
  breaking the prompt cache).
- **Tools** (Claude tool use, `strict` schemas):
  `end_call(reason, summary)`, `schedule_callback(time_window)`, `transfer_to_human(reason)`,
  `send_details(channel)`, `save_field(name, value)`, `search_knowledge(query)`, and
  `press_dtmf` / `wait_for_dtmf` for IVR-style menus.
- **Filler and latency masking.** For slow tools (knowledge search, booking), the agent says a
  short filler ("Let me check that") while the tool runs.
- **Safety and compliance built in:** AI disclosure in the opening, recording disclosure,
  do-not-call on request (adds the number to a DNC list), hard limits on duration and silence,
  no sensitive data collection unless the profile allows it.
- **Post-call analysis.** After hang-up a worker sends the transcript to Claude with
  **structured outputs** using the profile's `outcome_fields` and gets a summary, outcome,
  collected fields, objections and a quality score with reasons. The result is stored on the call.

---

## 5. Data model (MongoDB collections)

| Collection | Key fields |
|---|---|
| `agents` | profile (section 3), `version`, `status` (draft/published). Every published version is kept so calls reference the exact config they ran with. |
| `knowledge_sources` | agent_id, type (file/url/text), status, original file reference |
| `knowledge_chunks` | source_id, agent_id, text, embedding (vector index) |
| `contacts` | phone (E.164), name, company, custom fields, tags, dnc flag, timezone |
| `campaigns` | agent_id + version, contact list, calling window, concurrency, retry policy, status |
| `calls` | direction, channel (web/phone), agent version, contact, campaign, status, timestamps, duration, recording path, outcome, analysis, cost estimate |
| `call_events` | call_id, ordered turns (speaker, text, start/end), tool calls, interruptions, per-turn latency breakdown |
| `dnc_list` | phone, reason, added_at |
| `simulation_runs` | agent version, persona, transcript, judge scores (from the test harness) |

---

## 6. Frontend (React) screens

1. **Dashboard:** calls today, connect rate, goal conversion, average duration, p50/p95 latency.
2. **Agents:** list, create from template, import/export YAML.
3. **Agent builder:** tabs for Persona and Voice (with voice preview), Script and Stages,
   Objections and FAQ, Guardrails, Tools, Outcome schema, Knowledge (upload/URL/text), Versions.
4. **Test console:** talk to the agent in the browser (mic), or chat in text mode. Live
   transcript, current stage, tool calls and a latency waterfall per turn.
5. **Simulator:** run persona scripts (for example the "skeptical tester" from the demo) against
   an agent version and view judge scores.
6. **Contacts:** CSV import with field mapping, DNC flag.
7. **Campaigns:** choose agent, contacts, calling window and concurrency; start, pause, monitor.
8. **Calls:** filterable list; call detail with audio player, synced transcript, events
   timeline, outcome and analysis.
9. **Settings:** provider keys (LLM, STT, TTS, telephony), defaults.

---

## 7. Repository layout

```
AI_Calling_Engine/
├── backend/
│   ├── app/
│   │   ├── main.py                 # FastAPI app
│   │   ├── core/                   # settings, db, logging, auth (single-user in Phase 1)
│   │   ├── models/                 # Beanie documents (section 5)
│   │   ├── api/                    # routers: agents, knowledge, contacts, campaigns, calls, sessions
│   │   ├── agent/                  # prompt_builder, stages, guardrails, tools, conversation manager
│   │   ├── llm/                    # Claude client factory (Anthropic | Bedrock), Pipecat LLM service
│   │   ├── voice/
│   │   │   ├── pipeline.py         # builds a Pipecat pipeline from an agent profile
│   │   │   ├── transports/         # webrtc browser softphone (Phase 1); exotel, plivo, twilio (Phase 2)
│   │   │   ├── services/           # stt_factory, tts_factory (open-source local + cloud providers)
│   │   │   └── processors/         # transcript recorder, latency meter, silence watchdog, DTMF
│   │   ├── knowledge/              # ingest, chunk, embed, search
│   │   ├── analysis/               # post-call structured analysis
│   │   ├── dialer/                 # campaign scheduler, retries, calling windows, AMD handling
│   │   └── simulator/              # persona-driven text simulations + LLM judge
│   ├── tests/
│   └── pyproject.toml
├── frontend/                       # Vite + React + TS
├── domains/                        # YAML templates: fintech-partnerships, clinic-appointments, ...
├── Makefile                        # setup, dev, test, bench-speech (native run, default)
├── docker-compose.yml              # optional: mongo (atlas-local), backend, frontend
├── models/                         # downloaded local speech/embedding models (git-ignored)
├── .env.example
└── docs/
```

---

## 8. Phase 1 milestones (local, complete)

Estimates assume one full-time developer working with Claude Code; they shrink with more people.

| # | Milestone | Deliverables | Done when |
|---|---|---|---|
| **M0** | Foundations (2–3 days) | Monorepo, native setup (`uv`, Node 22, `Makefile`), MongoDB connection (local install), settings and `.env.example`, health checks, lint and test setup; optional docker compose | `make dev` on your Mac shows the React shell talking to FastAPI and MongoDB |
| **M1** | Conversation brain, text mode (week 1) | Agent profile schema, prompt builder, Claude client switchable between Bedrock and Anthropic, tools, stage tracking, text chat in the test console, **simulator** with personas and LLM judge, demo domain as the first template | The demo scenario, including the "skeptical tester" persona, passes in text with a judge score above the threshold, and fixes the weaknesses listed in the demo analysis |
| **M2** | Voice in the browser (week 2) | Pipecat pipeline, WebRTC transport, STT/TTS factories with speech profiles (**Moonshine + Piper** on your Mac; faster-whisper + Kokoro on faster machines), `make bench-speech`, VAD and turn detection, barge-in, silence handling, end call, live transcript over WebSocket, per-turn latency metrics | Natural two-way voice call from the browser with fully local speech; interruptions work; latency measured per turn on your machine |
| **M3** | Domain customisation and knowledge (week 3) | Agent builder UI, voice preview, versioning, YAML import/export, knowledge ingestion (PDF/URL/text) with inline or vector-search mode, 3–4 domain templates | A new domain agent is created from the UI only (no code), and answers from its uploaded knowledge |
| **M4** | Records and analytics (week 4) | Call recording (stereo WAV), transcript and event storage, post-call structured analysis, calls list and detail page with playback, dashboard | Every test call has a recording, synced transcript, outcome fields and a summary |
| **M5** | Simulated calling and campaigns (week 5) | Browser softphone with **simulated inbound** (you call an agent "number") and **simulated outbound** (a campaign "rings" your browser per contact: ringing, answer, decline, no-answer, voicemail), phone-line audio mode (8 kHz), simulated DTMF keypad, simulated transfer, contact CSV import, campaign runner with calling window, concurrency, retries and DNC | You run a campaign of simulated calls end to end and see outcomes in the dashboard; the same campaign code will drive real calls in Phase 2 |
| **M6** | Hardening (week 6) | Regression suite per domain (simulator in CI), error handling and reconnects, concurrency test of several simultaneous calls, cost-per-call estimate, docs | All domain templates pass the regression suite; setup guide lets a new person run it locally in under 30 minutes |

**Phase 1 is done** when you can: create an agent for a new domain in the UI, upload its
knowledge, run simulated inbound and outbound calls by voice in the browser with local
open-source speech, run the persona simulator, and review recordings, transcripts and
structured outcomes, all running locally with only a Claude API key.

---

## 9. Testing strategy

- **Unit tests:** prompt builder, tool handlers, stage transitions, schema validation.
- **Simulator (the main quality gate):** Claude plays a caller persona (busy, interested,
  skeptical, off-topic tester, wrong person, angry, non-native speaker) against the agent in
  text mode. A judge model scores each conversation against a rubric: goal reached, facts only
  from the knowledge base, guardrails held, no repeated phrasing, polite close. Runs per domain
  in CI and before publishing an agent version.
- **Audio tests:** recorded caller audio clips played through the pipeline to check STT
  accuracy on brand names, barge-in and turn detection.
- **Latency tracking:** every turn records VAD, STT, LLM first-sentence, TTS first-byte and
  total; the dashboard shows p50/p95.

---

## 10. After Phase 1 (deployment and scale)

- **Phase 2, real calls (India first):** Exotel or Plivo transport (Pipecat adapters exist),
  inbound number routing to agents, outbound dialer on real numbers, answering-machine
  detection, real DTMF and warm transfer, Indian-English speech options (Sarvam, Transcribe
  en-IN, Polly Indian voices), TRAI/DLT compliance checks.
- **Phase 2, production on AWS:** containers on ECS Fargate (or EKS), MongoDB Atlas,
  Redis-backed job queue, horizontal scaling of voice workers, S3 recordings, auth and
  multi-tenant organisations, secrets in AWS Secrets Manager, monitoring and alerting.
- **Phase 3, global and scale:** Twilio/Telnyx/Vonage for other countries, SIP trunking (LiveKit SIP or Asterisk) for lower telephony
  cost, multilingual (Hindi, Hinglish and regional languages), CRM integrations (HubSpot,
  Salesforce, Zoho) and webhooks, A/B testing of scripts, cost dashboards.
- **Compliance before real campaigns:** India: TRAI/DLT registration, approved caller
  headers, DND scrubbing, calling hours. US: TCPA requires prior express consent for
  AI-voice calls. Recording-consent rules per region. Built into the dialer as hard checks.

---

## 11. Decisions

| Topic | Decision |
|---|---|
| Who uses it now | You, locally, for building and testing |
| Rollout | India first, then global |
| Language (Phase 1) | English only |
| Calling (Phase 1) | No phone lines; simulated inbound and outbound calls in the browser |
| Calling (Phase 2) | Real inbound and outbound, India first (Exotel/Plivo) |
| Speech | Open-source local engines by default (Moonshine + Piper on your Mac); cloud providers selectable per agent |
| Dev machine | 2015 Intel MacBook Pro: native run without Docker, `low` speech profile, local MongoDB |
| Default Claude model | `claude-opus-5-5` at low effort for every role; per-agent `llm.model` can switch to Sonnet 5.5 or Haiku 5.5 after comparing them in the simulator |
| LLM provider | Anthropic API key by default; Bedrock selectable with one setting |
| Claude Agent SDK | Not used for live calls (section 2.2) |
