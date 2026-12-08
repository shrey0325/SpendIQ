"""Phase 0: verify that the development environment is ready."""

import importlib
import sqlite3
import sys

REQUIRED_PACKAGES = ["pandas", "numpy", "streamlit", "plotly", "sklearn", "pytest"]


def main() -> int:
    print(f"Python  : {sys.version.split()[0]}")
    print(f"SQLite  : {sqlite3.sqlite_version}")
    print("-" * 30)

    missing = []
    for name in REQUIRED_PACKAGES:
        try:
            module = importlib.import_module(name)
            version = getattr(module, "__version__", "unknown")
            print(f"OK       {name} ({version})")
        except ImportError:
            print(f"MISSING  {name}")
            missing.append(name)

    if missing:
        print("\nSome packages are missing. Re-run: python -m pip install -r requirements.txt")
        return 1

    print("\nEnvironment looks good.")
    return 0


if __name__ == "__main__":
    sys.exit(main())