"""Copy the compiled native library into the Python package."""

import argparse
from pathlib import Path
import shutil
import sys


def prepare_runtime(build_dir: Path) -> Path:
    filename = "nn.dll" if sys.platform == "win32" else "nn.so"
    candidates = sorted(build_dir.rglob(filename))
    if not candidates:
        raise FileNotFoundError(f"Build the native library first: {filename} was not found in {build_dir}")

    source = next((path for path in candidates if path.parent.name == "Release"), candidates[0])
    destination = Path(__file__).parent / "nnw" / "libs" / filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build_dir", type=Path, nargs="?", default=Path("build-python"))
    arguments = parser.parse_args()
    print(prepare_runtime(arguments.build_dir))
