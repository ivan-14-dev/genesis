"""Entrypoint copied alongside app/ by tools.build_portable. No installed Genesis required."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def launch(args):
    if not sys.flags.isolated or not sys.flags.no_site:
        sys.exit("Run this launcher with python3 -IS.")
    if not args or args == ["--help"]:
        print("python3 -IS launch.py {init,start,pilot} [options]   (use a command's --help for details)")
        return 0
    if args[0] not in {"init", "start", "pilot"}:
        sys.exit("Portable commands: init, start, pilot.")
    root = Path(__file__).resolve().parent
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root / "app"))
    from genesis.__main__ import main
    from genesis.native import check_private
    os.umask(0o077)
    check_private(str(root))
    state = root / "state"
    if state.is_symlink():
        sys.exit("Portable state must not be a symlink.")
    state.mkdir(mode=0o700, exist_ok=True)
    check_private(str(state))
    if state.stat().st_mode & 0o077:
        sys.exit("Portable state needs private POSIX permissions (0700).")
    os.environ["GENESIS_HOME"] = str(state)
    os.environ["GENESIS_NN_THREADS"] = "1"
    with TemporaryDirectory(prefix="kernels-", dir=state) as cache:
        os.environ["GENESIS_CACHE_DIR"] = cache
        return main([*args, "--home", str(state)] if args[0] in {"start", "init"} else args)


if __name__ == "__main__":
    sys.exit(launch(sys.argv[1:]))
