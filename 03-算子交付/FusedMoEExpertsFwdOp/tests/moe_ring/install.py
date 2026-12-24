"""Create a process-local PYTHONPATH overlay. Never modify site-packages."""
import hashlib
import importlib.metadata
from pathlib import Path
import shutil
import sys

src = importlib.metadata.distribution("tilelang").locate_file("tilelang")
if hashlib.sha256((src/"ascend/pipeline.py").read_bytes()).hexdigest() != "d099e7a08b792fc04f605c5ac88b47381a1426a42f8f55c578dc81e3bf37e1ab":
    raise SystemExit("Expected the public TileLang 0.1.15 Ascend pipeline")
out = Path(sys.argv[1]) / "tilelang"
out.mkdir(parents=True, exist_ok=False)
for rel, excluded in [(".", "ascend"), ("ascend", "transform")]:
    for item in (src/rel).iterdir():
        if item.name not in (excluded, "pipeline.py", "__pycache__"):
            (out/rel/item.name).symlink_to(item.resolve())
    (out/rel/excluded).mkdir()
for item in (src/"ascend/transform").iterdir():
    if item.name not in ("__init__.py", "__pycache__"):
        (out/"ascend/transform"/item.name).symlink_to(item.resolve())
init = "ascend/transform/__init__.py"
(out/init).write_text((src/init).read_text() +
    "\nfrom .moe_ring import extract_cube as MoeRingExtract, stitch as MoeRingStitch\n")
shutil.copyfile(Path(__file__).with_name("scoped_mix.py"),out/"ascend/transform/moe_ring.py")
pipe = "ascend/pipeline.py"
text = (src/pipe).read_text().replace(
    "        mod = ascend_transform.NormalizeControlFlowForSchedule()(mod)",
    "        mod, ring = ascend_transform.MoeRingExtract(mod)\n"
    "        mod = ascend_transform.NormalizeControlFlowForSchedule()(mod)"
).replace(
    "        mod = ascend_transform.RestoreWhileLoops()(mod)",
    "        mod = ascend_transform.RestoreWhileLoops()(mod)\n"
    "        mod = ascend_transform.MoeRingStitch(mod, ring)"
)
(out/pipe).write_text(text)
print(out)
