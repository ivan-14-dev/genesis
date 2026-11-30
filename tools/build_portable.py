"""Build a relocatable Linux directory from a trusted local Genesis wheel, without an index."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def build(wheel, out):
    wheel = wheel.resolve(strict=True)
    if not wheel.name.startswith("genesis_cognitive-") or wheel.suffix != ".whl" or out.exists():
        raise ValueError("supply a local genesis-cognitive wheel and a new output directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        kit = Path(tmp) / "kit"
        kit.mkdir(mode=0o700)
        subprocess.run([sys.executable, "-m", "pip", "--isolated", "--disable-pip-version-check", "install",
                        "--quiet", "--no-cache-dir", "--no-index", "--no-deps", "--no-compile",
                        "--target", str(kit / "app"), str(wheel)], check=True)
        shutil.copyfile(Path(__file__).with_name("portable_launch.py"), kit / "launch.py")
        if not (kit / "app/share/genesis/pilots/writer/instruction.gnnw").is_file():
            raise ValueError("wheel lacks bundled chat weights")
        kit.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.wheel, args.out)
