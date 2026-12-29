"""What the installers carry: uv, checked against a fixed hash, and Midas's icons.

    python installers/parts.py windows|macos OUTPUT_FOLDER
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
UV = "0.14.0"
WHEELS = {  # the hashes PyPI publishes for this version
    "win_amd64": "bf2aa77b0798ddc74520593c4a89f37deca603761eec08a792587a934f42ecb3",
    "macosx_11_0_arm64": "facb765f1064d5831935155ff350e181a691aeb57671edac3df03e4fc19c43ee",
    "macosx_10_12_x86_64": "278b26679b8213678e50c675d44fe374086ae4451c10503021fba1745af1317f",
}


def uv(platform: str) -> bytes:
    name = f"uv-{UV}-py3-none-{platform}.whl"
    with urlopen(f"https://pypi.org/pypi/uv/{UV}/json", timeout=60) as answer:
        [url] = [f["url"] for f in json.load(answer)["urls"] if f["filename"] == name]
    with urlopen(url, timeout=300) as answer:
        wheel = answer.read()
    if hashlib.sha256(wheel).hexdigest() != WHEELS[platform]:
        raise SystemExit(f"{name} is not the file this script expects")
    with zipfile.ZipFile(io.BytesIO(wheel)) as files:
        [program] = [n for n in files.namelist() if n.endswith(("/scripts/uv", "/scripts/uv.exe"))]
        return files.read(program)


def main() -> None:
    system, out = sys.argv[1], Path(sys.argv[2])
    sys.path.insert(0, str(ROOT))
    from midas.shortcut import WEB, _icns, _ico

    out.mkdir(parents=True, exist_ok=True)
    if system == "windows":
        (out / "uv.exe").write_bytes(uv("win_amd64"))
        (out / "midas.ico").write_bytes(_ico((WEB / "icon-256.png").read_bytes()))
    else:
        for chip, platform in (("arm64", "macosx_11_0_arm64"), ("x86_64", "macosx_10_12_x86_64")):
            (out / f"uv-{chip}").write_bytes(uv(platform))
        (out / "midas.icns").write_bytes(_icns((WEB / "icon-512.png").read_bytes()))


if __name__ == "__main__":
    main()
