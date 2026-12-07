# AI Calling Engine: build plan

A reusable, domain-configurable AI voice calling engine (outbound and inbound) of the kind shown
in the reference demo (`docs/reference/demo-call-analysis.md`). One engine, many domains: a new
domain is **configuration and knowledge, not new code**.

- **Stack:** React (frontend), Python (backend and realtime voice), MongoDB (data)
- **AI:** Claude through **AWS Bedrock** or the **Anthropic API** (switchable by config)
- **Phase 1 goal:** the complete solution runs locally with `docker compose up`. You create a
  domain agent in the UI, talk to it in the browser (no phone line needed), review the
  transcript, recording and outcome, and optionally call a real phone through a telephony
  provider and a tunnel.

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
4. **Latency budget** (voice-to-voice, target p50 under about 1.2 s):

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
| LLM | **Claude** through the official `anthropic` Python SDK: `Anthropic()` for the direct API or `AnthropicBedrockMantle(aws_region=...)` for Bedrock, chosen by `LLM_PROVIDER` | One code path for both providers. We plug our own small Claude LLM service into Pipecat so we control prompt caching, tools and mid-call instructions. |
| LLM model per agent | Configurable per agent: Claude Haiku 5.5, Sonnet 5.5 or Opus 5.5 (Bedrock IDs take an `anthropic.` prefix) | Live turns need a fast first sentence, so we benchmark all three at low effort in the simulator (M1/M2) and choose per domain on measured latency and quality. Post-call analysis is not latency-sensitive and can use a stronger model. |
| STT | **Amazon Transcribe Streaming** (you already have AWS) | Supports en-IN and hi-IN and custom vocabulary for brand names. Pluggable: Deepgram, or Sarvam for Indian languages and Hinglish. |
| TTS | **Amazon Polly** (neural / generative voices) | Pluggable: ElevenLabs or Cartesia for more natural voices, Sarvam for Indian languages. Voice is chosen per agent. |
| Backend API | **FastAPI** + Pydantic v2, async | Same process family as the voice workers; WebSocket support for live transcripts. |
| Database | **MongoDB** (Docker image `mongodb/mongodb-atlas-local`) with **Beanie** ODM / Motor | The Atlas Local image supports `$vectorSearch` on your laptop, so the knowledge base needs no extra vector DB. |
| Embeddings (knowledge base) | Amazon Titan Text Embeddings v2 on Bedrock | Only needed when a domain's knowledge is too large to sit in the prompt (see section 4). |
| Background jobs | asyncio tasks in Phase 1; Redis + arq when we scale | Keep Phase 1 simple. |
| Frontend | **React + Vite + TypeScript**, Tailwind + shadcn/ui, TanStack Query | Browser softphone uses WebRTC to the voice pipeline. |
| Local phone testing | Twilio, Plivo or Exotel number + `ngrok`/`cloudflared` tunnel | Exotel or Plivo if calling Indian numbers. |
| Packaging | `docker compose` (mongo, backend, frontend) | One command to run locally. |

---

## 3. Domain customisation: the core idea

Everything domain-specific lives in an **Agent Profile** (stored in MongoDB, editable in the UI,
importable and exportable as YAML). Shipping a new domain means writing a profile and uploading
knowledge. Example, recreating the demo:

```yaml
name: Partnerships outreach
domain: fintech-partnerships
language: en-IN
voice: { provider: polly, voice_id: Kajal, engine: neural }
llm: { model: claude-haiku-5-5, effort: low }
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
stt: { custom_vocabulary: [Acme Payments, POS, payment gateway] }
call_rules: { max_duration_s: 300, silence_timeout_s: 8, voicemail: leave_message }
outcome_schema:                          # filled by post-call analysis
  interested: boolean
  callback_time: string | null
  objections: string[]
  next_step: enum[callback, send_details, not_interested, wrong_person, call_later]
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
  **structured outputs** using the profile's `outcome_schema` and gets a summary, outcome,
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
│   │   │   ├── transports/         # webrtc (browser), twilio, plivo, exotel
│   │   │   ├── services/           # stt_factory, tts_factory
│   │   │   └── processors/         # transcript recorder, latency meter, silence watchdog, DTMF
│   │   ├── knowledge/              # ingest, chunk, embed, search
│   │   ├── analysis/               # post-call structured analysis
│   │   ├── dialer/                 # campaign scheduler, retries, calling windows, AMD handling
│   │   └── simulator/              # persona-driven text simulations + LLM judge
│   ├── tests/
│   └── pyproject.toml
├── frontend/                       # Vite + React + TS
├── domains/                        # YAML templates: fintech-partnerships, clinic-appointments, ...
├── docker-compose.yml              # mongo (atlas-local), backend, frontend
├── .env.example
└── docs/
```

---

## 8. Phase 1 milestones (local, complete)

Estimates assume one full-time developer working with Claude Code; they shrink with more people.

| # | Milestone | Deliverables | Done when |
|---|---|---|---|
| **M0** | Foundations (2–3 days) | Monorepo, docker compose (Mongo Atlas Local, backend, frontend), settings and `.env.example`, health checks, lint and test setup | `docker compose up` shows the React shell talking to FastAPI and Mongo |
| **M1** | Conversation brain, text mode (week 1) | Agent profile schema, prompt builder, Claude client switchable between Bedrock and Anthropic, tools, stage tracking, text chat in the test console, **simulator** with personas and LLM judge, demo domain as the first template | The demo scenario, including the "skeptical tester" persona, passes in text with a judge score above the threshold, and fixes the weaknesses listed in the demo analysis |
| **M2** | Voice in the browser (week 2) | Pipecat pipeline, WebRTC transport, Transcribe STT, Polly TTS, VAD and turn detection, barge-in, silence handling, end call, live transcript over WebSocket, per-turn latency metrics | Natural two-way voice call from the browser; interruptions work; p50 voice-to-voice under about 1.2–1.5 s measured locally |
| **M3** | Domain customisation and knowledge (week 3) | Agent builder UI, voice preview, versioning, YAML import/export, knowledge ingestion (PDF/URL/text) with inline or vector-search mode, 3–4 domain templates | A new domain agent is created from the UI only (no code), and answers from its uploaded knowledge |
| **M4** | Records and analytics (week 4) | Call recording (stereo WAV), transcript and event storage, post-call structured analysis, calls list and detail page with playback, dashboard | Every test call has a recording, synced transcript, outcome fields and a summary |
| **M5** | Real phone calls and outbound campaigns (week 5) | Telephony transport (Exotel/Plivo/Twilio) through a local tunnel, inbound number routing to an agent, contact CSV import, campaign dialer (window, concurrency, retries), voicemail detection, DTMF, warm transfer, DNC | You place a campaign of a few calls to real phones from your laptop and see outcomes in the dashboard |
| **M6** | Hardening (week 6) | Regression suite per domain (simulator in CI), error handling and reconnects, concurrency test of several simultaneous calls, cost-per-call estimate, docs | All domain templates pass the regression suite; setup guide lets a new person run it locally in under 30 minutes |

**Phase 1 is done** when you can: create an agent for a new domain in the UI, upload its
knowledge, test it by voice in the browser, run the simulator, call real phones, and review
recordings, transcripts and structured outcomes, all running locally.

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

- **Phase 2, production on AWS:** containers on ECS Fargate (or EKS), MongoDB Atlas,
  Redis-backed job queue, horizontal scaling of voice workers, S3 recordings, auth and
  multi-tenant organisations, secrets in AWS Secrets Manager, monitoring and alerting.
- **Phase 3, scale and features:** SIP trunking (LiveKit SIP or Asterisk) for lower telephony
  cost, multilingual (Hindi, Hinglish and regional languages), CRM integrations (HubSpot,
  Salesforce, Zoho) and webhooks, A/B testing of scripts, cost dashboards.
- **Compliance before real campaigns:** India: TRAI/DLT registration, approved caller
  headers, DND scrubbing, calling hours. US: TCPA requires prior express consent for
  AI-voice calls. Recording-consent rules per region. Built into the dialer as hard checks.

---

## 11. Decisions needed from you

1. **Calling region and telephony provider** (Exotel/Plivo for India, Twilio for US/EU).
2. **Languages** for Phase 1: English only, or Hindi/Hinglish too (affects STT/TTS vendor).
3. **Outbound first, inbound first, or both** in Phase 1.
4. **Voice quality vs. staying all-AWS:** Polly/Transcribe (one bill, simpler) or
   ElevenLabs/Cartesia/Deepgram (more natural voice, extra vendors).
5. **Default LLM provider** for local runs: Bedrock (needs model access enabled in your AWS
   region) or the Anthropic API key.
