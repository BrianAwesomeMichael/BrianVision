"""Downloads Microsoft's ONNX Runtime with DirectML (MIT) and DirectML (redistributable) from NuGet into
third_party/onnxruntime-directml, which the build copies next to bvrender.exe and BrianVision.mll so the AI
denoisers (SCUNet, NAFNet) work without After Effects.  Run once:  python -I tools/get_onnxruntime.py"""
import io
import os
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "third_party", "onnxruntime-directml")
PACKAGES = [
    ("https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime.DirectML/1.20.1",
     {"runtimes/win-x64/native/onnxruntime.dll": "onnxruntime.dll", "LICENSE": "ort_LICENSE",
      "ThirdPartyNotices.txt": "ort_ThirdPartyNotices.txt"}),
    ("https://www.nuget.org/api/v2/package/Microsoft.AI.DirectML/1.15.4",
     {"bin/x64-win/DirectML.dll": "DirectML.dll", "LICENSE.txt": "dml_LICENSE.txt",
      "ThirdPartyNotices.txt": "dml_ThirdPartyNotices.txt"}),
]
os.makedirs(OUT, exist_ok=True)
for url, files in PACKAGES:
    print("Downloading", url)
    z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(url).read()))
    for src, dst in files.items():
        with open(os.path.join(OUT, dst), "wb") as f:
            f.write(z.read(src))
        print("  ", dst)
print("Done:", OUT)
