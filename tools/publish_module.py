"""Copies the built BrianVision Maya module to a shared folder for render PCs (FarmerJoe) and writes a
BrianVision.mod that points there.

    python -I tools/publish_module.py "Z:\\_SharedResources\\Programs\\Maya\\Plugins\\BrianVision\\2026"

Then put that folder's BrianVision.mod into each PC's Maya modules (or add the folder to MAYA_MODULE_PATH,
e.g. with FarmerJoe's Admin > Plugins > "On every PC" Maya.env lines). Maya must be closed on the PCs while
the files are replaced (Windows locks a loaded .mll). Nothing is deleted at the destination.
"""
import os
import shutil
import sys

SRC = r"C:\build\BrianVision\maya\BrianVision"


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    dest = os.path.abspath(sys.argv[1])
    if not os.path.exists(os.path.join(SRC, "plug-ins", "BrianVision.mll")):
        print("Build BrianVision first:", SRC)
        return 1
    target = os.path.join(dest, "BrianVision")
    shutil.copytree(SRC, target, dirs_exist_ok=True)
    mod = os.path.join(dest, "BrianVision.mod")
    with open(mod, "w", encoding="utf-8") as f:
        f.write("+ MAYAVERSION:2026 BrianVision 0.1 %s\nMAYA_RENDER_DESC_PATH +:= rendererDesc\n" % target.replace("\\", "/"))
    print("Published to", target)
    print("Module file:", mod)
    return 0


if __name__ == "__main__":
    sys.exit(main())
