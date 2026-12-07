# AI Calling Engine

A domain-configurable AI voice calling engine (outbound and inbound). One engine, many domains:
each domain is an agent profile (persona, goal, script stages, objections, knowledge, rules,
outcome fields) plus its knowledge, not new code.

- **Stack:** React + Vite (frontend), Python + FastAPI (backend), MongoDB
- **AI:** Claude through your Anthropic API key (default) or Amazon Bedrock
- **Status:** Phase 1, milestones M0 and M1 done: text-mode calls, persona simulator with an
  automated judge, post-call analysis. Voice in the browser (M2) is next.

## Quick start

```bash
make setup
```

Add `ANTHROPIC_API_KEY` to `.env`, make sure MongoDB is running locally, then:

```bash
make dev
```

Open http://localhost:5173. Full instructions: [docs/SETUP.md](docs/SETUP.md).

## Layout

```
backend/app/
  agent/        conversation engine, prompt builder, call tools, templates
  llm/          Claude client (Anthropic API or Bedrock) and streamed turns
  simulator/    Claude-played caller personas, judge, CLI
  analysis/     post-call structured analysis
  api/          REST + WebSocket endpoints
domains/        agent profiles (YAML), one per domain
frontend/src/   dashboard, agents editor, test call console, simulator, call log
```

## Docs

- [Setup guide](docs/SETUP.md)
- [Build plan](docs/PLAN.md): architecture, technology choices, milestones
- [Reference demo analysis](docs/reference/demo-call-analysis.md): what the demo call does and what we improve
