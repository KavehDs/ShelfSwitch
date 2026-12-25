"""Stage flat files for the dataset hub. Run after build.py."""

from pathlib import Path
import shutil

folder = Path("../ShelfSwitch-Hub")
folder.mkdir(exist_ok=True)
card = Path("DATASET.md").read_text(encoding="utf8")
files = list(Path("data").glob("*/*.parquet"))
assert len(files) == 42
for src in files:
    dest = folder / ("_".join(src.parts[1:]))
    if not dest.exists():
        shutil.copyfile(src, dest)
    card = card.replace("path: " + src.as_posix(), "path: " + dest.name)
card = (
    card.replace(
        "under `data/<configuration>/`",
        "named `<configuration>_<split>.parquet` on this Hub. The GitHub scripts use `data/<configuration>/<split>.parquet` locally",
    )
    .replace("Open **demo.html** locally", "Use the interactive demo above")
    .replace(
        'f"data/{group}/test.parquet"',
        'f"hf://datasets/KavehDS/ShelfSwitch/{group}_test.parquet"',
    )
    .replace(
        "import pyarrow.parquet as pq",
        "from huggingface_hub import hf_hub_download\nimport pyarrow.parquet as pq",
    )
    .replace(
        'f"hf://datasets/KavehDS/ShelfSwitch/{group}_test.parquet"',
        'hf_hub_download("KavehDS/ShelfSwitch", f"{group}_test.parquet", repo_type="dataset")',
    )
    .replace(
        "Run from the project root.",
        "Run from the GitHub project root. For the snippet above, install huggingface_hub and pyarrow.",
    )
)
(folder / "README.md").write_text(card, encoding="utf8")
shutil.copyfile("cover.png", folder / "cover.png")
