"""Makes a copy of the built BrianVision Maya module that can be moved anywhere (a shared folder for the render
PCs, FarmerJoe).

    python -I tools/publish_module.py                   -> C:\\build\\BrianVision\\publish
    python -I tools/publish_module.py "Z:\\some\\folder"
    python -I tools/publish_module.py --zip             -> also C:\\build\\BrianVision\\BrianVision-module-<date>.zip

FarmerJoe (since 2026-12 it hands plug-ins to every PC as Maya modules): Admin > Plugins > Maya > "Module or plug-in",
kind ".mod file", source = this folder or the zip. It copies the folder to each PC and makes the .mod's relative path
absolute there. A developer's own build goes in Documents\\maya\\2026\\dev.env instead (MAYA_MODULE_PATH = <folder>);
leave that PC out of the farm's BrianVision item ("Which PCs"), or the farm's copy, first on MAYA_MODULE_PATH, is the
one Maya loads.

The folder then holds
    BrianVision.mod          the module file; its path is relative, so the folder can be moved or copied as it is
    BrianVision\\             plug-ins (BrianVision.mll, GPU programs, denoisers), scripts, icons, rendererDesc
    BUILD.txt                when it was built, what it needs

Maya finds it when the folder holding BrianVision.mod is on MAYA_MODULE_PATH (a line in each PC's Maya.env, e.g.
with FarmerJoe's Admin > Plugins > "On every PC"). Maya must be closed on a PC while its files are replaced
(Windows locks a loaded .mll): publish into a NEW folder name when render PCs may be using the old one.
Left out: debug files (.pdb), the build's old plugin copies (*.old-*), Python caches. Files already at the
destination that the build no longer has are removed from the BrianVision folder only.
"""
import datetime
import os
import shutil
import sys

SRC = r"C:\build\BrianVision\maya\BrianVision"
DEFAULT = r"C:\build\BrianVision\publish"


def skip(name):
    low = name.lower()
    return low.endswith(".pdb") or ".old-" in low or low == "__pycache__" or low.endswith(".pyc")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    make_zip = "--zip" in sys.argv[1:]
    dest = os.path.abspath(args[0] if args else DEFAULT)
    mll = os.path.join(SRC, "plug-ins", "BrianVision.mll")
    if not os.path.exists(mll):
        print("Build BrianVision first:", SRC)
        return 1
    target = os.path.join(dest, "BrianVision")
    wanted = set()
    count = size = 0
    for root, dirs, files in os.walk(SRC):
        dirs[:] = [d for d in dirs if not skip(d)]
        rel = os.path.relpath(root, SRC)
        out = os.path.normpath(os.path.join(target, rel))
        os.makedirs(out, exist_ok=True)
        for f in files:
            if skip(f):
                continue
            s, d = os.path.join(root, f), os.path.join(out, f)
            wanted.add(os.path.normcase(d))
            st = os.stat(s)
            size += st.st_size
            count += 1
            if os.path.exists(d):
                dt = os.stat(d)
                if dt.st_size == st.st_size and abs(dt.st_mtime - st.st_mtime) < 2.5:
                    continue
            shutil.copy2(s, d)
    removed = 0
    for root, dirs, files in os.walk(target):
        for f in files:
            p = os.path.join(root, f)
            if os.path.normcase(p) not in wanted:
                os.remove(p)
                removed += 1
    stamp = datetime.datetime.fromtimestamp(os.path.getmtime(mll))
    built = stamp.strftime("%Y-%m-%d %H:%M")
    # (The version carries the build date: Maya's moduleInfo then shows which build a PC has.)
    with open(os.path.join(dest, "BrianVision.mod"), "w", encoding="utf-8") as f:
        f.write("+ MAYAVERSION:2026 PLATFORM:win64 BrianVision 0.1.%s ./BrianVision\n"
                "MAYA_RENDER_DESC_PATH +:= rendererDesc\n"
                "MAYA_CUSTOM_TEMPLATE_PATH +:= scripts/NETemplates\n" % stamp.strftime("%Y%m%d%H%M"))
    with open(os.path.join(dest, "BUILD.txt"), "w", encoding="utf-8") as f:
        f.write("BrianVision Maya module, plugin built %s on %s\n"
                "Maya 2026, Windows. NVIDIA RTX 20-series or newer, driver 580 or newer.\n"
                "Put the folder holding BrianVision.mod on MAYA_MODULE_PATH: FarmerJoe > Admin > Plugins > Maya >\n"
                "'Module or plug-in', kind .mod file, this folder or its zip (a developer PC: Documents\\maya\\2026\\dev.env).\n"
                "The first render on each PC after a new build takes a few minutes longer (GPU programs are compiled once).\n"
                % (built, os.environ.get("COMPUTERNAME", "?")))
    print("Published %d files (%.0f MB) to %s%s" % (count, size / 1048576.0, dest,
                                                     (", %d old files removed" % removed) if removed else ""))
    print("Plugin built", built)
    if make_zip:
        # One folder at the top: FarmerJoe unpacks a zip's single top folder, so the .mod is at the module's top.
        import zipfile
        top = "BrianVision-module"
        zpath = os.path.join(os.path.dirname(dest), "BrianVision-module-%s.zip" % stamp.strftime("%Y%m%d-%H%M"))
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
            for root, dirs, files in os.walk(dest):
                for f in files:
                    full = os.path.join(root, f)
                    z.write(full, os.path.join(top, os.path.relpath(full, dest)))
        print("Zip: %s (%.0f MB)" % (zpath, os.path.getsize(zpath) / 1048576.0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
