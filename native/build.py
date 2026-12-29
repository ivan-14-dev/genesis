"""Build the optional Rust kernels in place, for a checkout used without installing it.

    python native/build.py            # cargo build --release, then copy the library to genesis/_rs.*

Needs a Rust toolchain (https://rustup.rs). Without it GENESIS runs on its pure-Python reference; an installed
release wheel already contains the module. ``GENESIS_EXPR_BACKEND=python`` ignores a built module.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import sysconfig

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE = os.path.join(os.path.dirname(HERE), "genesis")


def main() -> int:
    res = subprocess.run(["cargo", "build", "--release", "--manifest-path", os.path.join(HERE, "Cargo.toml")])
    if res.returncode:
        return res.returncode
    target = os.environ.get("CARGO_TARGET_DIR") or os.path.join(HERE, "target")
    names = {"win32": "_rs.dll", "darwin": "lib_rs.dylib"}
    built = os.path.join(target, "release", names.get(sys.platform, "lib_rs.so"))
    suffix = ".pyd" if sys.platform == "win32" else (sysconfig.get_config_var("EXT_SUFFIX") or ".so")
    for old in os.listdir(PACKAGE):
        if old.startswith("_rs.") and old.endswith((".so", ".pyd")):
            os.unlink(os.path.join(PACKAGE, old))
    dest = os.path.join(PACKAGE, "_rs" + suffix)
    shutil.copy2(built, dest)
    print(f"built {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
