# Reference demo call: what it does and what we should do better

Source: the 3 min 10 s recording of a real outbound AI call (`...20261206100437.mp3`),
transcribed locally with Whisper. The agent places an **outbound B2B partnership call** on
behalf of a payments company to a restaurant-software vendor.

## Call flow observed

| # | Stage | What the agent did |
|---|-------|--------------------|
| 1 | Opening | Personalised hook ("I went through your website…"), states purpose, asks for permission ("Do you have two minutes?") |
| 2 | Context confirmation | Confirms what the prospect sells ("digital ordering and POS for restaurants and hotels — is that correct?") |
| 3 | Pitch | Explains the referral program in one or two sentences |
| 4 | Objection handling | "Won't it cost our customers more?" → "No, you refer from your dashboard and earn a recurring commission" |
| 5 | AI disclosure | Only when asked: "I'm the virtual assistant on the partnership team" |
| 6 | Off-topic guardrails | Location, weather, cricket → "Sorry, that's not something I have information on" |
| 7 | Goal / handoff | Repeatedly tries to book a callback with a human specialist |
| 8 | Close | Ends the call ("Thank you for your time. Have a good day.") |

So the engine underneath is: **outbound dialer → realtime STT → LLM with a goal-driven script,
a knowledge base and guardrails → TTS**, with one conversion goal (book a specialist callback)
and an end-call tool.

## Weaknesses to fix in our engine

| Observed in demo | What our engine does instead |
|---|---|
| Said it was an AI only when asked | Says it is an AI assistant in the opening line, configurable per domain and required by most regulators |
| Repeated the same fallback sentence 4 times word for word | Varies the wording, acknowledges the question, and after N deflections changes approach or closes politely |
| Could not answer a fair question ("which software are you running on?") | Answers from the domain knowledge base; if the question is ambiguous, asks what the caller means |
| Kept pushing a human callback after the caller said "I don't want to talk to a human" | Tracks stated preferences in the call state; offers other next steps (send details by SMS/WhatsApp/email, keep talking to the AI) |
| Hung up abruptly when the caller pushed back ("Are you the right person or not?") | Closes gracefully: answers, recaps, confirms the next step, then ends |
| STT heard the brand name wrong ("razor paste") | Custom vocabulary / phrase boosting for brand and product names from the domain config |

## Test scenario derived from this call

The caller in the demo behaves like a tester: off-topic questions, "are you human?", refusing
the handoff, pushing back. This becomes the **"skeptical tester" persona** in the simulator
(see the plan, milestone M1) and must pass for every domain before release.
