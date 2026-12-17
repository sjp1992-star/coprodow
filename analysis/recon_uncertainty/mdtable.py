"""Minimal Markdown table writer (avoids the optional 'tabulate' dependency)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def to_md(df: pd.DataFrame, floatfmt: str = ".3f", index: bool = False) -> str:
    d = df.reset_index() if index else df
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else format(float(v), floatfmt)
        return str(v)
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join([head, sep] + body)
