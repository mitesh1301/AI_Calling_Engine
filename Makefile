# AI Calling Engine: local developer commands (macOS / Linux, GNU make).
AGENT ?= fintech-partnerships
PERSONA ?= skeptical_tester

# Use uv when it's installed; otherwise use the active Python virtual environment (python -m venv).
ifneq ($(shell command -v uv 2>/dev/null),)
  RUN := uv run --extra voice
  BACKEND_INSTALL := uv sync --extra voice
else
  RUN :=
  BACKEND_INSTALL := python -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else "Python 3.11+ needed: activate a venv made with Python 3.12")' && python -m pip install -r requirements-dev.txt -r requirements-voice.txt
endif

.PHONY: help setup dev backend frontend test lint format simulate simulate-all voice-models bench-speech

help:
	@echo "make setup         install backend (uv) and frontend (npm) dependencies, create .env"
	@echo "make dev           run backend (:8000) and frontend (:5173) together"
	@echo "make test          backend tests + frontend type check"
	@echo "make lint          ruff lint and format check"
	@echo "make simulate      run one simulated call in the terminal (AGENT=..., PERSONA=...)"
	@echo "make simulate-all  run every persona against AGENT"
	@echo "make voice-models  download the speech models the agents use (about 200 MB, once)"
	@echo "make bench-speech  time speech-to-text and text-to-speech on this machine"

setup:
	cd backend && $(BACKEND_INSTALL)
	cd frontend && npm install --no-audit --no-fund
	@test -f .env || (cp .env.example .env && echo "Created .env: add your ANTHROPIC_API_KEY to it.")

backend:
	cd backend && $(RUN) python -m uvicorn app.main:app --reload --reload-dir app --port 8000

frontend:
	cd frontend && npm run dev

dev:
	@echo "Backend  http://localhost:8000/docs"
	@echo "Frontend http://localhost:5173   (Ctrl-C stops both)"
	@$(MAKE) -j2 backend frontend

test:
	cd backend && $(RUN) python -m pytest -q
	cd frontend && npm run typecheck

lint:
	cd backend && $(RUN) python -m ruff check app tests && $(RUN) python -m ruff format --check app tests

format:
	cd backend && $(RUN) python -m ruff format app tests && $(RUN) python -m ruff check --fix app tests

simulate:
	cd backend && $(RUN) python -m app.simulator.cli --agent $(AGENT) --persona $(PERSONA)

simulate-all:
	cd backend && $(RUN) python -m app.simulator.cli --agent $(AGENT) --all

voice-models:
	cd backend && $(RUN) python -m app.voice.prepare

bench-speech:
	cd backend && $(RUN) python -m app.voice.bench
