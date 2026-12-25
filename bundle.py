"""Create separate data and source archives one level up."""

import sys
import zipfile
from pathlib import Path

mode = sys.argv[1]
if mode == "data":
    files = list(Path("data").glob("*/*.parquet")) + [
        Path("data/config.json"),
        Path("reports/checksums.sha256"),
    ]
    assert len(files) == 44
elif mode == "source":
    files = [
        f
        for f in Path(".").iterdir()
        if f.suffix in (".py", ".html", ".txt", ".md", ".png")
        or f.name in (".gitignore", "LICENSE")
    ] + list(Path("reports").glob("*"))
else:
    raise ValueError(mode)
target = Path("../ShelfSwitch-v2-" + mode + ".zip")
with zipfile.ZipFile(
    target,
    "w",
    compression=zipfile.ZIP_STORED if mode == "data" else zipfile.ZIP_DEFLATED,
) as out:
    for f in sorted(files):
        out.write(f)
with zipfile.ZipFile(target) as package:
    assert package.testzip() is None
print(target, len(files), target.stat().st_size)
