"""Build the shared training libraries and three language drivers."""
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_shared(backend="cpu"):
    prefix = Path(sys.prefix)
    directory = ROOT / "build" / f"shared-{backend}"
    directory.mkdir(parents=True, exist_ok=True)
    mac = platform.system() == "Darwin"
    library = directory / ("libstudy.dylib" if mac else "libstudy.so")
    runtime = str(ROOT / "native/runtime.c")
    cc = os.environ.get("CC", "cc")
    if backend == "cpu":
        command = [cc, "-O3", "-ffp-contract=off", "-shared", "-fPIC", "-I", str(prefix / "include"),
                   str(ROOT / "native/trainer.c"), runtime, "-L", str(prefix / "lib"), "-lopenblas",
                   "-lm", f"-Wl,-rpath,{prefix / 'lib'}", "-o", str(library)]
        if not mac:
            command += ["-ldl"]
    elif backend == "metal" and mac:
        air = directory / "trainer.air"
        metallib = directory / "trainer.metallib"
        subprocess.run(["xcrun", "-sdk", "macosx", "metal", "-fmetal-math-mode=safe",
                        "-fmetal-math-fp32-functions=precise", "-c", str(ROOT / "native/trainer.metal"),
                        "-o", str(air)], check=True)
        subprocess.run(["xcrun", "-sdk", "macosx", "metallib", str(air), "-o", str(metallib)], check=True)
        command = ["xcrun", "-sdk", "macosx", "clang", "-O3", "-fobjc-arc", "-dynamiclib",
                   "-framework", "Foundation", "-framework", "Metal", str(ROOT / "native/metal_trainer.m"),
                   runtime, "-o", str(library)]
    else:
        raise ValueError(f"shared backend {backend!r} cannot be built on {platform.system()}")
    subprocess.run(command, check=True)
    subprocess.run(["go", "build", "-trimpath", "-o", str(directory / "go"), "drivers/shared.go"],
                   cwd=ROOT, env={**os.environ, "CGO_ENABLED": "1"}, check=True)
    subprocess.run(["mojo", "build", "-O3", "drivers/shared.mojo", "-o", str(directory / "mojo")],
                   cwd=ROOT, check=True)
    if backend == "metal":
        subprocess.run(["mojo", "build", "-O3", "--fp-mode", "contract=off", "drivers/native_gpu.mojo",
                        "-o", str(directory / "mojo-native")], cwd=ROOT, check=True)
    return library


def build_native():
    directory = ROOT / "build/scalar"
    directory.mkdir(parents=True, exist_ok=True)
    subprocess.run(["go", "build", "-trimpath", "-o", str(directory / "go"), "drivers/scalar.go"],
                   cwd=ROOT, check=True)
    subprocess.run(["mojo", "build", "-O3", "--fp-mode", "contract=off", "drivers/scalar.mojo", "-o",
                    str(directory / "mojo")], cwd=ROOT, check=True)
    return directory


if __name__ == "__main__":
    print(build_shared())
