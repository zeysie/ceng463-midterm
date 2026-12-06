"""
common.py - ONLY the bare minimum shared by every question (Q1-Q5):
constants, folder paths and small helpers (table export, environment summary).

"""
import os
import platform
import sys
from pathlib import Path

import pandas as pd

SEED = 30                      # one seed for subsample, splits, CV, noise, bootstrap
TARGET = "income"
POSITIVE = ">50K"              # becomes class 1; "<=50K" becomes class 0

ROOT = Path(__file__).resolve().parent
DATA_DIR, TABLES, FIGURES = ROOT / "data", ROOT / "tables", ROOT / "figures"
for _d in (DATA_DIR, TABLES, FIGURES):
    _d.mkdir(exist_ok=True)

_SECTION = [""]


def use_section(name):
    """Send all tables/figures of this run to tables/<name>/ and figures/<name>/ (e.g. 'q1')."""
    _SECTION[0] = name
    (TABLES / name).mkdir(exist_ok=True)
    (FIGURES / name).mkdir(exist_ok=True)


def tables_dir():
    return TABLES / _SECTION[0]


def figures_dir():
    return FIGURES / _SECTION[0]


def save_table(df, name, caption=None, index=False):
    """Save a DataFrame as tables/<name>.csv AND tables/<name>.tex (ready for LaTeX)."""
    df = df.copy()
    df.to_csv(tables_dir() / f"{name}.csv", index=index)
    if index:
        df = df.reset_index()

    def esc(x):
        if isinstance(x, float):
            # values of 1000 or more are printed in full (no 1.911e+04); smaller ones keep 4 significant digits
            x = f"{x:.0f}" if abs(x) >= 1000 else f"{x:.4g}"
        return (str(x).replace("\\", "").replace("_", r"\_").replace("$", r"\$")
                .replace("%", r"\%").replace("&", r"\&").replace("#", r"\#"))

    # needs \usepackage{graphicx, booktabs, float}; \resizebox shrinks wide tables to the page
    lines = [r"\begin{table}[H]", r"\centering", r"\small",
             r"\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%",
             r"\begin{tabular}{" + "l" * len(df.columns) + "}", r"\toprule",
             " & ".join(esc(c) for c in df.columns) + r" \\", r"\midrule"]
    for _, row in df.iterrows():
        lines.append(" & ".join(esc(v) for v in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}%", r"}"]
    if caption:
        lines.append(r"\caption{" + esc(caption) + "}")
        lines.append(r"\label{tab:" + name + "}")
    lines.append(r"\end{table}")
    (tables_dir() / f"{name}.tex").write_text("\n".join(lines), encoding="utf-8")


def _ram_gb():
    """Total physical memory in GB (Linux/macOS via sysconf, Windows via the Win32 API)."""
    try:
        return f"{os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9:.1f} GB"
    except (ValueError, OSError, AttributeError):
        pass
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]

        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return f"{st.ullTotalPhys / 1e9:.1f} GB"
    except Exception:
        return "n/a"


def save_environment():
    """Compact hardware/software summary (required deliverable) -> tables/environment.*"""
    import matplotlib, numpy, scipy, sklearn
    rows = [("OS", platform.platform()), ("CPU", platform.processor() or platform.machine()),
            ("logical cores", os.cpu_count()), ("RAM", _ram_gb()),
            ("Python", sys.version.split()[0]),
            ("numpy", numpy.__version__), ("pandas", pd.__version__),
            ("scipy", scipy.__version__), ("scikit-learn", sklearn.__version__),
            ("matplotlib", matplotlib.__version__), ("random seed", SEED)]
    save_table(pd.DataFrame(rows, columns=["component", "value"]), "environment",
               "Hardware and software environment.")