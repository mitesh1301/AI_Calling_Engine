import sys

if sys.version_info < (3, 11):  # noqa: UP036 - friendly error for users on an old Python
    raise RuntimeError(
        f"AI Calling Engine needs Python 3.11 or newer; this is {sys.version.split()[0]}. "
        "Install Python 3.12 (python.org or uv) and recreate your virtual environment."
    )
