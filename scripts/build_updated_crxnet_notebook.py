"""Convert notebooks/05_updated_crxnet.py (cells split by '# %%') into an .ipynb."""
import re
import sys
from pathlib import Path

import nbformat

src = Path(sys.argv[1] if len(sys.argv) > 1 else "notebooks/05_updated_crxnet.py")
dst = src.with_suffix(".ipynb")
text = src.read_text(encoding="utf-8")
parts = re.split(r"^# %% \[(markdown|code)\]\n", text, flags=re.M)
nb = nbformat.v4.new_notebook()
for kind, body in zip(parts[1::2], parts[2::2]):
    body = body.strip("\n")
    if kind == "markdown":
        body = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in body.splitlines())
        nb.cells.append(nbformat.v4.new_markdown_cell(body))
    else:
        nb.cells.append(nbformat.v4.new_code_cell(body))
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbformat.write(nb, dst)
print(dst, len(nb.cells), "cells")
