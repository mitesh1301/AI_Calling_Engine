# AI Calling Engine: local developer commands (macOS / Linux, GNU make).
AGENT ?= fintech-partnerships
PERSONA ?= skeptical_tester

.PHONY: help setup dev backend frontend test lint format simulate simulate-all

help:
	@echo "make setup         install backend (uv) and frontend (npm) dependencies, create .env"
	@echo "make dev           run backend (:8000) and frontend (:5173) together"
	@echo "make test          backend tests + frontend type check"
	@echo "make lint          ruff lint and format check"
	@echo "make simulate      run one simulated call in the terminal (AGENT=..., PERSONA=...)"
	@echo "make simulate-all  run every persona against AGENT"

setup:
	cd backend && uv sync
	cd frontend && npm install --no-audit --no-fund
	@test -f .env || (cp .env.example .env && echo "Created .env: add your ANTHROPIC_API_KEY to it.")

backend:
	cd backend && uv run uvicorn app.main:app --reload --port 8000

frontend:
	cd frontend && npm run dev

dev:
	@echo "Backend  http://localhost:8000/docs"
	@echo "Frontend http://localhost:5173   (Ctrl-C stops both)"
	@$(MAKE) -j2 backend frontend

test:
	cd backend && uv run pytest -q
	cd frontend && npm run typecheck

lint:
	cd backend && uv run ruff check app tests && uv run ruff format --check app tests

format:
	cd backend && uv run ruff format app tests && uv run ruff check --fix app tests

simulate:
	cd backend && uv run python -m app.simulator.cli --agent $(AGENT) --persona $(PERSONA)

simulate-all:
	cd backend && uv run python -m app.simulator.cli --agent $(AGENT) --all
