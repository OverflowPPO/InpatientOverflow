"""Report whether dependencies required by each package workflow are importable."""

from __future__ import annotations

import argparse
import importlib
import sys


SCOPES = {
    "published": ("numpy", "scipy", "pandas", "matplotlib"),
    "training": (
        "numpy",
        "scipy",
        "pandas",
        "matplotlib",
        "tensorflow",
        "ray",
        "sklearn",
        "tree",
    ),
    "notebooks": ("IPython", "torch"),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scope", choices=SCOPES, default="published", nargs="?")
    args = parser.parse_args()
    missing = []
    for module_name in SCOPES[args.scope]:
        try:
            module = importlib.import_module(module_name)
        except Exception as error:
            missing.append((module_name, str(error)))
            print(f"MISSING {module_name}: {error}")
        else:
            print(f"OK {module_name} {getattr(module, '__version__', '')}".rstrip())
    if missing:
        print(
            f"\n{len(missing)} dependency/dependencies missing for {args.scope}. "
            "Install the applicable requirements file.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    print(f"\nEnvironment check passed for {args.scope}.")


if __name__ == "__main__":
    main()
