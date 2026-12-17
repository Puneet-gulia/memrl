from __future__ import annotations

import os
from pathlib import Path

from .mcp import main


if not os.environ.get("MEMRL_PROJECT_ROOT"):
    os.environ["MEMRL_PROJECT_ROOT"] = os.getcwd()
if not os.environ.get("MEMRL_TOKEN"):
    os.environ["MEMRL_TOKEN"] = (Path("~/.local/share/memrl/daemon.token").expanduser().read_text().strip())

main()
