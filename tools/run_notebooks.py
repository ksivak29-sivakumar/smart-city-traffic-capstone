"""Minimal notebook executor + builder (used because Jupyter/nbconvert were not installable in the build environment).

Executes every code cell of each notebook in ONE shared namespace, with the notebook's own folder as working directory, and stores
stdout, the last expression's value (DataFrames as text + HTML), `display(...)` calls and matplotlib figures as standard nbformat-4 outputs.
The result opens in Jupyter like any executed notebook. If you have Jupyter, `jupyter nbconvert --execute --inplace <nb>` does the same.

Usage (repo root):  python tools/run_notebooks.py            # executes all notebooks in place
"""
import ast
import base64
import contextlib
import io
import json
import sys
import traceback
import types
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted(ROOT.glob("part*/notebooks/*.ipynb"))


def _png_output(png: bytes) -> dict:
    return {"output_type": "display_data", "metadata": {}, "data": {"image/png": base64.b64encode(png).decode(), "text/plain": ["<Figure>"]}}


def _value_output(v, kind="execute_result", count=None) -> dict:
    data = {"text/plain": repr(v).splitlines(keepends=True)}
    if isinstance(v, pd.DataFrame):
        data["text/plain"] = v.to_string(max_rows=40, max_cols=30).splitlines(keepends=True)
        data["text/html"] = v.to_html(max_rows=40, max_cols=30).splitlines(keepends=True)
    elif hasattr(v, "_repr_markdown_"):
        data["text/markdown"] = v._repr_markdown_().splitlines(keepends=True)
    elif hasattr(v, "_png"):
        return _png_output(v._png)
    out = {"output_type": kind, "metadata": {}, "data": data}
    if kind == "execute_result":
        out["execution_count"] = count
    return out


class Markdown:
    def __init__(self, text): self.text = text
    def _repr_markdown_(self): return self.text


class Image:
    def __init__(self, filename=None, data=None, **kw):
        self._png = data if data is not None else Path(filename).read_bytes()


def execute(nb_path: Path) -> int:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    ns = {"__name__": "__main__"}
    pending = []                                           # display() output collected during the current cell
    ipy = types.ModuleType("IPython"); disp = types.ModuleType("IPython.display")
    disp.display = lambda *objs: pending.extend(_value_output(o, "display_data") for o in objs)
    disp.Image, disp.Markdown = Image, Markdown
    ipy.display = disp
    ipy.version_info, ipy.get_ipython = (8, 30, 0), (lambda: None)      # so matplotlib's IPython checks pass with this stub
    saved = {k: sys.modules.get(k) for k in ("IPython", "IPython.display")}
    sys.modules["IPython"], sys.modules["IPython.display"] = ipy, disp
    cwd = Path.cwd()
    import os
    os.chdir(nb_path.parent)
    sys.path.insert(0, str(nb_path.parent))
    errors, n = 0, 0
    try:
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            n += 1
            src = "".join(cell["source"])
            outputs, pending[:] = [], []
            out_buf = io.StringIO()
            try:
                tree = ast.parse(src)
                last = None
                if tree.body and isinstance(tree.body[-1], ast.Expr):
                    last = ast.Expression(tree.body.pop().value)
                with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(out_buf):
                    exec(compile(tree, f"<cell {n}>", "exec"), ns)
                    value = eval(compile(last, f"<cell {n}>", "eval"), ns) if last is not None else None
                if out_buf.getvalue():
                    outputs.append({"output_type": "stream", "name": "stdout", "text": out_buf.getvalue().splitlines(keepends=True)})
                outputs.extend(pending)
                for num in plt.get_fignums():
                    buf = io.BytesIO(); plt.figure(num).savefig(buf, format="png", dpi=100, bbox_inches="tight")
                    outputs.append(_png_output(buf.getvalue()))
                plt.close("all")
                if last is not None and value is not None:
                    outputs.append(_value_output(value, count=n))
            except Exception:                                # noqa: BLE001 - a failing cell is recorded as an error output, then reported
                errors += 1
                tb = traceback.format_exc()
                print(f"--- {nb_path.name}: cell {n} failed ---\n{src}\n{tb}", file=sys.stderr)   # visible in CI logs
                outputs.append({"output_type": "error", "ename": "Error", "evalue": "see traceback", "traceback": tb.splitlines()})
            cell["outputs"], cell["execution_count"] = outputs, n
    finally:
        os.chdir(cwd)
        sys.path.pop(0)
        for k, v in saved.items():
            sys.modules.pop(k, None)
            if v is not None:
                sys.modules[k] = v
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{nb_path.relative_to(ROOT)}: {n} code cells executed, {errors} errors")
    return errors


if __name__ == "__main__":
    targets = [Path(a).resolve() for a in sys.argv[1:]] or NOTEBOOKS
    sys.exit(1 if sum(execute(p) for p in targets) else 0)
