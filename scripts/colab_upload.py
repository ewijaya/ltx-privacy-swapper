#!/usr/bin/env python3
"""Robust Colab upload (any size): creates remote dirs, chunks files > 48 MB, SHA-256 verifies.

  uv run python scripts/colab_upload.py SESSION LOCAL_FILE REMOTE_PATH
"""

from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("a05", ROOT / "scripts/05_anonymize_colab.py")
a05 = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(a05)


def main() -> None:
    session, local, remote = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    a05.SESSION = session
    parent = str(Path(remote).parent)
    mk = f'import os\nfor d in ("/content/_upload_parts", {parent!r}):\n    os.makedirs(d, exist_ok=True)\nprint("dirs ok")\n'
    for _ in range(3):
        if a05.colab("exec", "-s", session, "--timeout", "60", input_text=mk, timeout=150, check=False) == 0:
            break
        time.sleep(20)
    else:
        sys.exit("could not create remote directories")
    a05.upload(local, remote)


if __name__ == "__main__":
    main()
