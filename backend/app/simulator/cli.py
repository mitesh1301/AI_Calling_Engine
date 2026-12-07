"""Run persona simulations from the terminal, straight from a domain YAML (no database needed).

uv run python -m app.simulator.cli --agent fintech-partnerships --persona skeptical_tester
uv run python -m app.simulator.cli --agent fintech-partnerships --all
"""

import argparse
import asyncio
import sys
from pathlib import Path

import anthropic

from app.core.config import get_settings
from app.llm.client import get_client, resolve_model
from app.llm.turn import ClaudeBackend
from app.repositories.agents import profile_from_yaml
from app.simulator.simulation import load_personas, run_simulation

COLORS = {"agent": "\033[36m", "caller": "\033[33m"}
RESET = "\033[0m"


def load_profile(agent: str):
    path = Path(agent)
    if not path.exists():
        path = get_settings().domains_dir / f"{agent}.yaml"
    if not path.exists():
        sys.exit(f"No agent YAML found for '{agent}' (looked in {get_settings().domains_dir})")
    return profile_from_yaml(path.read_text(encoding="utf-8"))


async def main() -> int:
    parser = argparse.ArgumentParser(description="Simulate calls against an agent with Claude-played callers")
    parser.add_argument("--agent", required=True, help="Domain id (domains/<id>.yaml) or a YAML path")
    parser.add_argument("--persona", action="append", help="Persona id (repeatable)")
    parser.add_argument("--all", action="store_true", help="Run every persona")
    parser.add_argument("--max-turns", type=int, default=14)
    parser.add_argument("--no-judge", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    profile = load_profile(args.agent)
    personas = load_personas()
    if not args.all:
        wanted = args.persona or ["skeptical_tester"]
        personas = [p for p in personas if p.id in wanted]
        if not personas:
            sys.exit(f"Unknown persona(s): {wanted}. Options: {[p.id for p in load_personas()]}")

    client = get_client()
    failures = 0
    for persona in personas:
        print(f"\n=== {profile.name}  vs  {persona.name} ===")

        async def show(speaker: str, text: str) -> None:
            print(f"{COLORS.get(speaker, '')}{speaker.upper():>6}{RESET}: {text}", flush=True)

        out = await run_simulation(
            profile=profile,
            persona=persona,
            agent_llm=ClaudeBackend(),
            agent_model=resolve_model(profile.llm.model, settings),
            client=client,
            caller_model=resolve_model(settings.simulator_model, settings),
            judge_model=None if args.no_judge else resolve_model(settings.judge_model, settings),
            max_caller_turns=args.max_turns,
            state_injection=settings.state_injection,
            on_progress=show,
        )
        latencies = [
            t.metrics.first_text_ms for t in out.engine.transcript if t.metrics and t.metrics.first_text_ms
        ]
        print(
            f"-- ended: {out.engine.state.end_reason or 'n/a'}; state: {out.engine.state.model_dump_json()}"
        )
        if latencies:
            latencies.sort()
            median = latencies[len(latencies) // 2]
            print(f"-- first-text latency: median {median:.0f} ms, max {latencies[-1]:.0f} ms")
        if out.judge:
            verdict = "PASS" if out.passed else "FAIL"
            failures += 0 if out.passed else 1
            print(
                f"-- judge: {verdict}  overall {out.judge.overall}/5  goal reached: {out.judge.goal_reached}"
            )
            for s in out.judge.scores:
                print(f"   {s.criterion:<22} {s.score}/5  {s.reason}")
            for v in out.judge.violations:
                print(f"   ! {v}")
    return 1 if failures else 0


def run() -> int:
    try:
        return asyncio.run(main())
    except anthropic.AuthenticationError:
        print("Claude rejected the credentials: set ANTHROPIC_API_KEY in .env (or AWS settings for Bedrock).")
    except anthropic.NotFoundError as e:
        print(f"Model not found or not enabled for your account: {e.message}")
    except anthropic.APIConnectionError:
        print("Could not reach the Claude API. Check your internet connection.")
    except KeyboardInterrupt:
        print("\nStopped.")
    return 2


if __name__ == "__main__":
    raise SystemExit(run())
