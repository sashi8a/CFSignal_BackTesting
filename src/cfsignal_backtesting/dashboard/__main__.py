"""CLI launcher for the Streamlit dashboard."""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> None:
    try:
        from streamlit.web import cli as stcli
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Streamlit is not installed. Install it with `python3 -m pip install -e .[viz]` and retry."
        ) from exc

    app_path = Path(__file__).with_name("app.py")
    sys.argv = [
        "streamlit",
        "run",
        str(app_path),
        *sys.argv[1:],
    ]
    raise SystemExit(stcli.main())


if __name__ == "__main__":
    main()
