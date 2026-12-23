"""Enable ``python -m sonic_fingerprint``."""

from __future__ import annotations

from sonic_fingerprint.main import main

if __name__ == "__main__":
    raise SystemExit(main())
