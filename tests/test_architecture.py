"""Planning-side code must not depend on the physics engine (hardware-agnostic rule)."""

import pkgutil
import subprocess
import sys

import knotbot

PLANNING_PACKAGES = ["knotbot.core", "knotbot.topology", "knotbot.planner", "knotbot.control",
                     "knotbot.perception", "knotbot.knots"]
ALLOWED = {"knotbot.perception.synthetic"}  # test-support renderer


def _modules():
    mods = []
    for pkg in PLANNING_PACKAGES:
        mods.append(pkg)
        path = [p for p in knotbot.__path__][0] + "/" + pkg.split(".")[1]
        for info in pkgutil.iter_modules([path]):
            name = f"{pkg}.{info.name}"
            if name not in ALLOWED:
                mods.append(name)
    return mods


def test_planning_code_does_not_import_mujoco():
    mods = _modules()
    code = (
        "import sys, importlib\n"
        f"for m in {mods!r}: importlib.import_module(m)\n"
        "bad = [m for m in sys.modules if m == 'mujoco' or m.startswith('mujoco.') "
        "or m.startswith('knotbot.sim') or m == 'knotbot.hardware.sim_arms']\n"
        "print(','.join(bad))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "", f"planning code pulled in: {out.stdout.strip()}"
