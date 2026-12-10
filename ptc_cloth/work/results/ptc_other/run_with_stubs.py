"""Run a passed evaluation script with empty stubs for gym, wandb, submitit, skimage and the checkout's env package (Lab 2026-12-08; Coder2). A fallback for the remote hosts (host0,
host4) whose dino_wm env lacks these four packages while Hardware waits for the user's permission to install them. Not used once they are installed.

Why it is safe (checked before writing, 2026-12-08):
  plan.py (DINO-WM checkout) imports gym, wandb and submitit at the top. Its load_model (the only function the evaluations call) uses torch and hydra only.
    wandb and submitit are used inside the planning functions only; gym through env/__init__.py (gym.envs.registration.register at import) and env/venv.py
    (gym.Env, gym.Space in type hints at import; gym.spaces in functions the evaluations never call).
  repro/eval/eval_pour_water.py imports skimage.metrics.structural_similarity at the top and uses it only in acwm_metrics (the ACWM-style SSIM). The Pour
    Water evaluation calls water_mask (cv2 HSV), band_count, to_u8 and water_px_frame0, none of which uses skimage.
  env (the DINO-WM checkout's environment package: env/__init__.py registers the gym environments and imports env.pointmaze, which imports d4rl and
    pybullet_envs, which use gym deeply at import, e.g. gym.__version__): plan.py is the only module on the evaluation paths that imports it (from env.venv
    import SubprocVectorEnv, used only for planning); no dataset, model or metric module imports it. So env is stubbed as a whole, and d4rl and
    pybullet_envs are never imported.
  The test (tests/test_run_with_stubs.py) runs small evaluations with and without the stubs on the lab machine and compares the outputs bit for bit.

What a stub is:
  Every module named gym, wandb, submitit, skimage, env or under them is a stub module, whether or not the real package is installed (the same path on every
  host). An attribute of a stub module or stub class is a stub class (subclassing it works, e.g. class PushTEnv(gym.Env)).
  A use of a stub (a call such as register(...), isinstance / issubclass, in, iteration, len, item get / set) is allowed only while an import runs (a frame
  of importlib._bootstrap on the stack: module-level code and the functions it calls at import). There it returns a stub class (a call), False, an empty
  iterator or 0, and is recorded. Any use outside an import (the evaluation itself) raises StubUsed at once; the use is also recorded, so that a caller
  that catches the exception still ends the run with exit code 97.
  At the end one line "run_with_stubs: ..." on stderr names the stubbed modules and the import-time uses (names only, no values). PO_STUB_LOG=<file.json>
  also writes them to a json file.

Limits: a process started with the spawn method does not get the stubs (fork, the Linux default of DataLoader workers, does). importlib.metadata still
  answers for the real packages.
usage: python run_with_stubs.py <script.py> [script arguments]   (the script runs as __main__ with sys.argv = [script, arguments], sys.path[0] its folder)
  For a runner that calls $PO_PY: PO_PY=<this folder>/py_with_stubs.sh PO_STUB_REAL_PY=<the env's python>.
"""
import importlib.abc
import importlib.machinery
import json
import os
import runpy
import sys
import types

ROOTS = ("gym", "wandb", "submitit", "skimage", "env")
EXIT_USED = 97
REC = {"modules": [], "import_time": [], "used": []}


class StubUsed(RuntimeError):
    pass


def _at_import():
    """True while an import runs: a frame of the import machinery (importlib._bootstrap) is on the stack. Module-level code of an imported module and
    the functions it calls at import (e.g. a registry helper) run under it; the evaluation's own calls after the imports do not."""
    f = sys._getframe(2)
    while f is not None:
        if f.f_code.co_filename.startswith("<frozen importlib._bootstrap"):
            return True
        f = f.f_back
    return False


def _use(name, what):
    if _at_import():
        if (name, what) not in REC["import_time"]:
            REC["import_time"].append((name, what))
        return
    REC["used"].append((name, what))
    msg = f"run_with_stubs: {what} of the stub {name} during the evaluation (the real package would be needed)"
    print(msg, file=sys.stderr, flush=True)
    raise StubUsed(msg)


class StubMeta(type):
    def __getattr__(cls, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return stub_class(f"{cls.__stubname__}.{name}")

    def __call__(cls, *a, **k):
        _use(cls.__stubname__, "call")
        return stub_class(f"{cls.__stubname__}()")

    def __instancecheck__(cls, obj):
        _use(cls.__stubname__, "isinstance")
        return False

    def __subclasscheck__(cls, sub):
        _use(cls.__stubname__, "issubclass")
        return False

    def __contains__(cls, x):
        _use(cls.__stubname__, "in")
        return False

    def __iter__(cls):
        _use(cls.__stubname__, "iteration")
        return iter(())

    def __len__(cls):
        _use(cls.__stubname__, "len")
        return 0

    def __getitem__(cls, k):
        _use(cls.__stubname__, "item")
        return stub_class(f"{cls.__stubname__}[]")

    def __setitem__(cls, k, v):
        _use(cls.__stubname__, "item assignment")

    def __repr__(cls):
        return f"<stub {cls.__stubname__}>"


def stub_class(name):
    return StubMeta(name.rsplit(".", 1)[-1], (), {"__stubname__": name, "__module__": name.rsplit(".", 1)[0]})


class StubModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        c = stub_class(f"{self.__name__}.{name}")
        setattr(self, name, c)
        return c


class StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] not in ROOTS:
            return None
        return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        m = StubModule(spec.name)
        m.__path__ = []
        REC["modules"].append(spec.name)
        return m

    def exec_module(self, module):
        pass


def install():
    loaded = [m for m in sys.modules if m.split(".")[0] in ROOTS]
    if loaded:
        raise SystemExit(f"run_with_stubs: already imported before the stubs: {sorted(loaded)}")
    sys.meta_path.insert(0, StubFinder())


def report():
    line = (f"run_with_stubs: stubbed {sorted(set(REC['modules']))}; import-time uses {[f'{w} {n}' for n, w in REC['import_time']]}; "
            f"uses during the evaluation {len(REC['used'])}")
    print(line, file=sys.stderr, flush=True)
    log = os.environ.get("PO_STUB_LOG")
    if log:
        with open(log, "w") as f:
            json.dump({"script": sys.argv[0], "modules": sorted(set(REC["modules"])), "import_time": [list(x) for x in REC["import_time"]],
                       "used": [list(x) for x in REC["used"]]}, f, indent=1)


def main():
    if len(sys.argv) < 2 or not sys.argv[1].endswith(".py"):
        raise SystemExit("usage: python run_with_stubs.py <script.py> [arguments]")
    script = os.path.abspath(sys.argv[1])
    install()
    sys.argv = [script] + sys.argv[2:]
    sys.path[0] = os.path.dirname(script)
    rc = 0
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        if not isinstance(e.code, (int, type(None))):
            print(e.code, file=sys.stderr)
    finally:
        report()
    if REC["used"]:
        rc = EXIT_USED
    return rc


if __name__ == "__main__":
    sys.exit(main())
