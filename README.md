# AI Calling Engine

A domain-configurable AI voice calling engine (outbound and inbound). One engine, many domains:
each domain is an agent profile plus its knowledge, not new code.

- Stack: React, Python (FastAPI + Pipecat), MongoDB
- AI: Claude via AWS Bedrock or the Anthropic API

## Docs

- [Build plan](docs/PLAN.md): architecture, tech choices, domain customisation, milestones
- [Reference demo analysis](docs/reference/demo-call-analysis.md): what the demo call does and what we improve
