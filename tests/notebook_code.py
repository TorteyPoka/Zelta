"""Makes the code cells of Zelta.ipynb importable, so the tests check the notebook itself.

Only cells tagged "library" are loaded: they define things or hold settings. The others install, download or train.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
_cells = json.loads((Path(__file__).parent.parent / "Zelta.ipynb").read_text())["cells"]
for _number, _cell in enumerate(_cells):
    if "library" in _cell["metadata"].get("tags", []):
        exec(compile("".join(_cell["source"]), f"Zelta.ipynb cell {_number}", "exec"))
