"""
The download package for CheckerBoard: the DLL, the instructions in Italian
and English, the licences.

    python tools/package.py          (after ./build.sh)

Writes dist/PlazDraughts-1.0-CheckerBoard-win64.zip and prints its size and
sha256, for the site's download page and the release.
"""
import hashlib
import os
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = "PlazDraughts-1.0-CheckerBoard-win64"
FILES = [("build/plazdraughts64.dll", "plazdraughts64.dll"),
         ("package/LEGGIMI.txt", "LEGGIMI.txt"), ("package/README.txt", "README.txt"),
         ("package/LICENSE.txt", "LICENSE.txt"), ("package/THIRD-PARTY.txt", "THIRD-PARTY.txt")]

os.makedirs(os.path.join(ROOT, "dist"), exist_ok=True)
out = os.path.join(ROOT, "dist", NAME + ".zip")
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for src, arc in FILES:
        z.write(os.path.join(ROOT, src), f"{NAME}/{arc}")
data = open(out, "rb").read()
print(f"{out}: {len(data)} bytes ({len(data) / 1e6:.1f} MB), sha256 {hashlib.sha256(data).hexdigest()}")
