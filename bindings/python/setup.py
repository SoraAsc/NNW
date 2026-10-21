"""Package the ctypes runtime as a platform-specific, Python-ABI-independent wheel."""

from pathlib import Path
import sys

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py
from wheel.bdist_wheel import bdist_wheel


class NativeDistribution(Distribution):
    def has_ext_modules(self):
        return True


class BuildWithRuntime(build_py):
    def run(self):
        filename = "nn.dll" if sys.platform == "win32" else "nn.so"
        if not (Path(__file__).parent / "nnw" / "libs" / filename).is_file():
            raise RuntimeError(
                f"Missing nnw/libs/{filename}. Build and copy the native library "
                "before packaging, or run `just python-package` from the repository root."
            )
        super().run()


class NativeWheel(bdist_wheel):
    def get_tag(self):
        _, _, platform = super().get_tag()
        return "py3", "none", platform


setup(
    distclass=NativeDistribution,
    cmdclass={"build_py": BuildWithRuntime, "bdist_wheel": NativeWheel},
)
