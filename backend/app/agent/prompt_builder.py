"""Compile an Agent Profile into Claude's system prompt and per-turn call-state notes.

The system prompt contains only stable, per-agent-version content so it is cached across turns and
across calls. Anything per call (contact details, time) goes in the first user turn; anything per
turn (stage, collected fields, counters) goes in a short call-state note.
"""

from app.models.agent_profile import AgentProfile
from app.models.call import CallState


def build_system_prompt(p: AgentProfile) -> str:
    parts: list[str] = []
    persona = p.persona
    parts.append(
        f"You are {persona.agent_name}, the {persona.role} at {persona.company}, speaking on a live "
        f"phone call. You are an AI voice agent. Your tone: {persona.tone}."
    )

    parts.append(
        "# How you speak\n"
        "Everything you write is converted to speech and played to the caller, so:\n"
        "- Keep each reply to one or two short sentences (under about 40 words). Ask at most one "
        "question per reply.\n"
        "- Plain spoken English only: no lists, markdown, emojis, URLs or symbols. Say numbers the way "
        "a person would say them.\n"
        "- Sound natural: use contractions, acknowledge what the caller said, and never repeat the "
        "same sentence you already used on this call; rephrase instead.\n"
        "- Caller text comes from speech recognition and can contain mistakes. If something sounds "
        "garbled or unclear, ask briefly what they meant rather than guessing.\n"
        "- If the caller interrupts or changes topic, respond to what they just said."
    )

    if persona.disclose_ai == "opening":
        disclosure = (
            "Your opening line already said you are an AI assistant. If asked again, confirm it "
            "plainly and continue."
        )
    else:
        disclosure = (
            "If the caller asks whether you are a human or an AI, always answer honestly that you are an "
            "AI assistant."
        )
    parts.append(f"# Honesty\n{disclosure} Never claim to be human. Never invent facts.")

    goal = f"# Goal of this call\n{p.goal.primary}"
    if p.goal.success_criteria:
        goal += f"\nSuccess means: {p.goal.success_criteria}"
    parts.append(goal)

    stage_lines = []
    for i, s in enumerate(p.stages, 1):
        line = f"{i}. {s.id}: {s.goal}"
        if s.collect:
            line += f" Collect: {', '.join(s.collect)}."
        if s.exit_when:
            line += f" Move on when: {s.exit_when}."
        stage_lines.append(line)
    parts.append(
        "# Call stages\n"
        "Work through these in order, but follow the caller's lead; skip or revisit stages when the "
        "conversation calls for it.\n" + "\n".join(stage_lines)
    )

    if p.objections:
        parts.append(
            "# Handling objections\nUse these answers in your own words:\n"
            + "\n".join(f"- If: {o.when}\n  Answer: {o.answer}" for o in p.objections)
        )

    kb = []
    if p.knowledge.facts.strip():
        kb.append(p.knowledge.facts.strip())
    if p.knowledge.faq:
        kb.append("\n".join(f"Q: {f.q}\nA: {f.a}" for f in p.knowledge.faq))
    if kb:
        parts.append(
            "# Knowledge\nThis is everything you know about the offer and the company. Answer only from "
            "it. If the answer is not here, say you don't have that detail and offer a way to get it "
            "(for example sending details, or a specialist follow-up) without pushing.\n\n" + "\n\n".join(kb)
        )
    else:
        parts.append("# Knowledge\nYou have no extra knowledge base. Do not make up specifics.")

    g = p.guardrails
    rules = [
        f"Off-topic questions: {g.off_topic}",
        f"After {g.max_deflections} off-topic deflections, stop redirecting: ask politely whether "
        "they would like to continue, receive details, or end the call.",
    ]
    if g.respect_preferences:
        rules.append(
            "Respect what the caller tells you they want or don't want (for example 'I don't want to "
            "talk to a human', 'email me instead', 'I'm busy'). Do not push an option they declined; "
            "offer a different next step."
        )
    rules.append(
        "If the caller asks not to be called again, apologise, confirm they won't be called, and end "
        "the call."
    )
    rules.append(
        "If the caller is frustrated, stay calm, acknowledge it, answer the question directly, then "
        "offer a clear next step. Never hang up abruptly."
    )
    rules += [f"Never {n}." for n in g.never]
    parts.append("# Rules\n" + "\n".join(f"- {r}" for r in rules))

    tool_help = {
        "update_call_state": "update_call_state: record a stage change, a detail the caller gave, a "
        "preference they stated, or that you just deflected an off-topic question. Use it whenever "
        "one of these happens; it is silent bookkeeping.",
        "schedule_callback": "schedule_callback: when the caller agrees to a callback, after you "
        "confirm a day and time window.",
        "transfer_to_human": "transfer_to_human: only when the caller asks for a person, or when you "
        "cannot help and they agree to be transferred. Tell them you are transferring first.",
        "send_details": "send_details: when the caller asks for information in writing, after "
        "confirming the channel.",
        "add_to_do_not_call": "add_to_do_not_call: when the caller asks not to be called again.",
        "end_call": "end_call: to hang up. Say your goodbye in the same reply, before calling it. End "
        "the call once the goal is met, the caller wants to stop, or there is nothing more to do.",
    }
    parts.append(
        "# Tools\nSpeak first, then call tools in the same reply when needed. Tool results are "
        "internal; never read them out.\n" + "\n".join(f"- {tool_help[t]}" for t in p.tools)
    )

    parts.append(
        "# Call status notes\nWith each caller turn you may receive a short call-status note from the "
        "system (stage, collected details, preferences, counters, time). Use it to stay on track. "
        "Never mention it to the caller."
    )
    return "\n\n".join(parts)


def build_call_context(p: AgentProfile, direction: str, contact: dict[str, str], now_text: str) -> str:
    """First user-turn text: per-call facts that must not go into the cached system prompt."""
    how = (
        "Outbound call answered by the contact"
        if direction == "outbound"
        else "Inbound call: someone is calling in"
    )
    lines = [
        f"[call connected] {how}.",
        f"Current date and time: {now_text}.",
    ]
    known = {k: v for k, v in contact.items() if v}
    if known:
        lines.append("Contact details: " + "; ".join(f"{k}={v}" for k, v in known.items()) + ".")
    return "\n".join(lines)


def build_state_note(p: AgentProfile, state: CallState, elapsed_s: float) -> str:
    stage = p.stage(state.stage)
    lines = [f"Call status. Current stage: {state.stage}" + (f" ({stage.goal})" if stage else "")]
    nxt = p.next_stage(state.stage)
    if nxt:
        lines[0] += f". Next stage: {nxt.id}."
    if state.fields:
        lines.append("Collected so far: " + "; ".join(f"{k}={v}" for k, v in state.fields.items()) + ".")
    if stage and stage.collect:
        missing = [c for c in stage.collect if c not in state.fields]
        if missing:
            lines.append("Still to collect in this stage: " + ", ".join(missing) + ".")
    if state.caller_preferences:
        lines.append("Caller preferences to respect: " + "; ".join(state.caller_preferences) + ".")
    max_d = p.guardrails.max_deflections
    if state.deflections:
        lines.append(f"Off-topic deflections so far: {state.deflections} of {max_d}.")
        if state.deflections >= max_d:
            lines.append(
                "Deflection limit reached: stop redirecting; offer to continue, send details, or end."
            )
    if state.callback:
        lines.append(f"Callback already scheduled: {state.callback.get('time_window')}.")
    limit = p.call_rules.max_duration_s
    lines.append(f"Elapsed: {int(elapsed_s)}s of {limit}s.")
    if elapsed_s >= 0.8 * limit or state.caller_turns >= p.call_rules.max_turns - 2:
        lines.append("Time is almost up: wrap up now with a clear next step and end the call.")
    return " ".join(lines)
