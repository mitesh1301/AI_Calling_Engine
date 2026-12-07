"""Download and load the speech models every agent needs: `make voice-models`.

Run once after installing, so the first voice call does not wait for downloads.
"""

import sys
import time

from app.core.config import get_settings
from app.repositories.agents import profile_from_yaml
from app.voice import engines


def main() -> int:
    settings = get_settings()
    choices = {}
    for path in sorted(settings.domains_dir.glob("*.yaml")):
        profile = profile_from_yaml(path.read_text())
        try:
            choices[profile.id] = engines.choose(profile.stt, profile.tts, settings)
        except engines.SpeechUnavailable as e:
            print(f"{profile.id}: {e}")
            return 1
    ok = True
    done: set[tuple[str, ...]] = set()
    for agent, c in choices.items():
        for kind, key in (("stt", (c.stt, c.stt_model)), ("tts", (c.tts, c.voice))):
            if (kind, *key) in done:
                continue
            done.add((kind, *key))
            t = time.perf_counter()
            try:
                if kind == "stt":
                    engines.load_stt(c.stt, c.stt_model, settings)
                else:
                    engines.load_tts(c.tts, c.voice, c.speed, settings)
                print(f"ready  {kind}  {':'.join(key):34} ({time.perf_counter() - t:.1f}s)   used by {agent}")
            except Exception as e:
                ok = False
                print(f"FAILED {kind}  {':'.join(key):34} {type(e).__name__}: {e}")
        for note in c.notes:
            print(f"note   {agent}: {note}")
    print(f"\nModels are in {settings.models_dir}" if ok else "\nSome models failed; see above.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
