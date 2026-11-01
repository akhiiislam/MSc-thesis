"""Compose notebooks/07_padding_artifact_check.py from the Version-7 CRXNet notebook plus the padding analysis."""
import re
from pathlib import Path

root = Path(__file__).resolve().parents[1]
src = (root / "notebooks" / "05_updated_crxnet.py").read_text(encoding="utf-8").splitlines(keepends=True)
analysis = (root / "scripts" / "part07_analysis.py").read_text(encoding="utf-8")


def block(a, b):          # 1-based inclusive line numbers
    return "".join(src[a - 1:b])


header = """# %% [markdown]
# # Padding-artifact check for the CRXNet Grad-CAM border attention
#
# Re-trains CRXNet (same architecture, recipe, duplicate groups, group-aware test fold and 10-fold StratifiedGroupKFold
# split, seed 42, as `Updated CRXNet` Version 7) on the first three grouped folds, **saves the weights**, and tests whether
# the border/top-row over-attention found by Grad-CAM survives when the image is reflect-, replicate- or zero-padded and the
# CAM is cropped back. No dataset file is modified; everything is written to /kaggle/working.
#
# Dataset (mounted read-only): https://www.kaggle.com/datasets/fernando2rad/x-ray-lung-diseases-images-9-classes/versions/1

"""
setup = block(25, 341).replace('RUN_NAME = "Updated_CRXNet"', 'RUN_NAME = "Padding_Artifact_Check"')
cam_helpers = "# %% [code]\n" + block(440, 481)
text = header + setup + "\n" + cam_helpers + "\n" + analysis
out = root / "notebooks" / "07_padding_artifact_check.py"
out.write_text(text, encoding="utf-8")
print(out, len(text.splitlines()), "lines")
