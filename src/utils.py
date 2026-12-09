"""Small helpers shared by scripts."""
import hashlib
import numpy as np


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md_table(df, digits=4):
    lines = ["| " + " | ".join(str(c) for c in df.columns) + " |",
             "|" + "---|" * len(df.columns)]
    for r in df.itertuples(index=False):
        cells = [f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
def write_section(path, key, text):
    """Insert or replace one marked section of a Markdown report, leaving other sections untouched."""
    import os
    import re
    begin, end = f"<!-- BEGIN {key} -->", f"<!-- END {key} -->"
    block = f"{begin}\n{text.strip()}\n{end}"
    content = open(path, encoding="utf-8").read() if os.path.exists(path) else "# Part D: Support assistant\n"
    pattern = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.DOTALL)
    if pattern.search(content):
        content = pattern.sub(lambda m: block, content)
    else:
        content = content.rstrip("\n") + "\n\n" + block + "\n"
    open(path, "w", encoding="utf-8").write(content)