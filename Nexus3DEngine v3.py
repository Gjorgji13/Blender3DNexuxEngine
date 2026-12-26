# =============================================================================
#  NEXUS ENGINE 3.0  -  rule-based 3D data visualisation for Blender 5.x
#  Load a CSV, let the profiler pick the best 3D chart (or choose layers by
#  hand) and get a render-ready scene: axes, colour legend, lights, camera.
#  Run from the Text Editor, then open  N-panel > "Nexus Engine".
# =============================================================================
bl_info = {
    "name": "Nexus Engine",
    "author": "Nexus",
    "version": (3, 0, 0),
    "blender": (5, 1, 0),
    "location": "View3D > Sidebar > Nexus Engine",
    "description": "Rule-based 3D CSV data visualisation",
    "category": "3D View",
}

import csv
import datetime
import functools
import hashlib
import io
import json
import math
import os
import platform
import time
import traceback
import warnings

import bpy
import mathutils
import numpy as np

# -----------------------------------------------------------------------------
# CONFIG
# -----------------------------------------------------------------------------
DEFAULT_CSV_NAME = "3d_visualization_business_data.csv"

COL_GRAPH, COL_AXES, COL_STUDIO = "Nexus_Graph", "Nexus_Axes", "Nexus_Studio"

LAYERS = ("surface", "waterfall", "scatter", "bars", "stems", "path", "voxels")
LAYER_PROP = {
    "surface": "show_surface", "waterfall": "show_waterfall", "scatter": "show_points",
    "bars": "show_bars", "stems": "show_stems", "path": "show_path", "voxels": "show_voxels",
}

# Turbo colour map (sRGB hex) - used for every data layer and the legend bar
TURBO = ("30123b", "4662d7", "36aaf9", "1ae4b6", "72fe5e",
         "c7ef34", "faba39", "f66b19", "ca2a04", "7a0403")

COLOR_X = (1.00, 0.30, 0.30, 1.0)
COLOR_Y = (0.30, 1.00, 0.45, 1.0)
COLOR_Z = (0.35, 0.65, 1.00, 1.0)
COLOR_TEXT = (0.92, 0.94, 1.00, 1.0)
COLOR_GRID = (0.45, 0.52, 0.65, 1.0)


def _find_default_csv() -> str:
    dirs = []
    try:
        dirs.append(os.path.dirname(os.path.abspath(__file__)))
    except NameError:
        pass
    if bpy.data.filepath:
        dirs.append(os.path.dirname(bpy.data.filepath))
    dirs.append(os.getcwd())
    for d in dirs:
        p = os.path.join(d, DEFAULT_CSV_NAME)
        if os.path.isfile(p):
            return p
    return ""


CSV_PATH = _find_default_csv()


class NexusError(Exception):
    """User-facing pipeline error."""


def log(msg: str) -> None:
    print(f"[Nexus] {msg}")


IO_NOTES = []          # file-writing problems of the current run; they appear in the report, not only on the console


# -----------------------------------------------------------------------------
# FORMATTING & TICKS
# -----------------------------------------------------------------------------
def fmt_value(v) -> str:
    """Compact number formatting: 1.5k, 2.3M, 0.025 - never scientific notation."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(v) or v == 0:
        return "0"
    a = abs(v)
    for limit, suffix, nd in ((1e9, "G", 2), (1e6, "M", 1), (1e3, "k", 1)):
        if a >= limit:
            return f"{v / limit:.{nd}f}".rstrip("0").rstrip(".") + suffix
    s = f"{v:.6f}" if a < 0.001 else f"{v:.3f}" if a < 10 else f"{v:.1f}"
    return s.rstrip("0").rstrip(".")


def nice_ticks(lo: float, hi: float, target: int = 6) -> list:
    """Human-friendly tick values (1, 2, 2.5, 5 x 10^k) inside [lo, hi]."""
    span = hi - lo
    if span <= 0:
        return [lo]
    raw = span / max(target - 1, 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = next((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), 10 * mag)
    first = math.ceil(lo / step - 1e-9)
    count = int(math.floor(hi / step + 1e-9)) - first + 1
    return [round((first + i) * step, 10) for i in range(max(count, 1))]


# -----------------------------------------------------------------------------
# CSV LOADING
# -----------------------------------------------------------------------------
CSV_META = {}          # encoding / delimiter of the last file read (for the execution log)


def read_csv(path: str) -> tuple:
    """Return (header, rows). Detects encoding and delimiter."""
    with open(path, "rb") as f:
        raw = f.read()
    text = None
    for enc in ("utf-8-sig", "cp1251", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    first_line = text.split("\n", 1)[0]
    delim = max(",;\t|", key=first_line.count)
    CSV_META.update(encoding=enc, delimiter={"\t": "TAB"}.get(delim, delim))
    reader = csv.reader(io.StringIO(text), delimiter=delim)
    header = [h.strip() for h in next(reader, [])]
    rows = [r for r in reader if any(c.strip() for c in r)]
    return header, rows


_HEADER_CACHE = {}


def csv_header_items(self, context):
    """EnumProperty items callback (module-level cache keeps strings alive)."""
    path = bpy.path.abspath(self.csv_path) if self.csv_path else ""
    if not path or not os.path.isfile(path):
        return [("NONE", "Select a valid CSV", "")]
    key = (path, os.path.getmtime(path))
    if key not in _HEADER_CACHE:
        try:
            header, _ = read_csv(path)
            items = [(h, h, f"Column: {h}") for h in header if h] or [("NONE", "Empty file", "")]
        except Exception as e:
            log(f"Header read failed: {e}")
            items = [("NONE", "Error reading file", "")]
        _HEADER_CACHE.clear()
        _HEADER_CACHE[key] = items
    return _HEADER_CACHE[key]


# -----------------------------------------------------------------------------
# VALUE PARSING & AXIS PREPARATION
# -----------------------------------------------------------------------------
_NULLS = {"", "nan", "none", "null", "n/a", "na", "undefined", "-"}
_STRIP = str.maketrans("", "", "%$\u20ac\u00a3\u00b0\"' ")
_DATE_FORMATS = ("%Y-%m-%d", "%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S",
                 "%d/%m/%Y", "%d-%m-%Y", "%Y/%m/%d", "%d.%m.%Y", "%Y-%m")


def parse_number(text):
    """float or None. Handles $, %, thousands separators and decimal commas."""
    s = str(text).strip()
    try:
        v = float(s)
    except ValueError:
        t = s.translate(_STRIP)
        if "," in t:
            if "." in t:
                t = t.replace(".", "").replace(",", ".") if t.rfind(",") > t.rfind(".") else t.replace(",", "")
            else:
                parts = t.split(",")
                t = t.replace(",", "") if len(parts) > 2 or len(parts[-1]) == 3 else t.replace(",", ".")
        try:
            v = float(t)
        except ValueError:
            return None
    return v if math.isfinite(v) else None


def parse_date(text):
    s = str(text).strip()
    try:
        return datetime.datetime.fromisoformat(s).timestamp()
    except (ValueError, OverflowError, OSError):
        pass
    for fmt in _DATE_FORMATS:
        try:
            return datetime.datetime.strptime(s, fmt).timestamp()
        except (ValueError, OverflowError, OSError):
            continue
    return None


def fill_nan(a: np.ndarray) -> np.ndarray:
    """Forward-fill then back-fill NaNs; all-NaN becomes zeros."""
    valid = ~np.isnan(a)
    if valid.all():
        return a
    if not valid.any():
        return np.zeros_like(a)
    idx = np.where(valid, np.arange(a.size), int(np.argmax(valid)))
    np.maximum.accumulate(idx, out=idx)
    return a[idx]


AUTO_OUTLIER_MAX_FRAC, AUTO_OUTLIER_MIN_EXTREME = 0.05, 6.0


def auto_outlier_mode(a: np.ndarray) -> str:
    """CLAMP only when a few isolated values lie far outside the Tukey fences (likely errors or one-off events);
    LINEAR when beyond-fence values are numerous or only moderately far (they are structure: hot spots, clusters)."""
    if a.size < 20:
        return "LINEAR"
    q1, q3 = np.percentile(a, [25, 75])
    iqr = q3 - q1
    if iqr <= 1e-12:
        return "LINEAR"
    out = (a < q1 - 1.5 * iqr) | (a > q3 + 1.5 * iqr)
    if not out.any():
        return "LINEAR"
    extreme = float(np.max(np.abs(a[out] - np.median(a))) / iqr)
    return "CLAMP" if (out.mean() <= AUTO_OUTLIER_MAX_FRAC and extreme >= AUTO_OUTLIER_MIN_EXTREME) else "LINEAR"


class Axis:
    """One prepared data column.
    true = values exactly as in the file     raw  = values actually plotted
    norm = plotted position 0..1             clipped = points moved by outlier clamping
    mode: CLAMP (IQR fence) | LINEAR (as-is) | SYMLOG (symmetric log, for huge +/- values)"""
    __slots__ = ("name", "true", "raw", "norm", "lo", "hi", "kind", "cats", "mode", "clipped", "_c",
                 "n", "missing", "invalid", "requested")

    def __init__(self, name, values, mode="CLAMP"):
        self.name = name
        cells = ["" if v is None else str(v).strip() for v in values]
        self.n = len(cells)
        self.cats = None
        fast = None                      # fast path: the whole column is plain numbers / null tokens
        try:
            f = np.array([("nan" if c.lower() in _NULLS else c) for c in cells], dtype=float)
            if np.isfinite(f[~np.isnan(f)]).all():
                fast = f
        except (ValueError, TypeError):
            pass
        if fast is not None:
            self.kind, self.missing, self.invalid = "number", int(np.isnan(fast).sum()), 0
            arr = fast
        else:
            parsed = []
            for s in cells:
                if s.lower() in _NULLS:
                    parsed.append((None, None))
                    continue
                v = parse_number(s)
                if v is not None:
                    parsed.append(("number", v))
                    continue
                v = parse_date(s)
                parsed.append(("date", v) if v is not None else ("category", s))

            kinds = [k for k, _ in parsed if k]
            self.kind = max(set(kinds), key=kinds.count) if kinds else "number"
            self.missing = sum(1 for k, _ in parsed if k is None)                       # empty / NaN cells
            self.invalid = 0 if self.kind == "category" else sum(1 for k, _ in parsed if k and k != self.kind)
            arr = np.full(len(cells), np.nan)
            if self.kind == "category":
                codes = {}
                for i, s in enumerate(cells):
                    if s.lower() not in _NULLS:
                        arr[i] = codes.setdefault(s, float(len(codes)))
                self.cats = list(codes)
            else:
                for i, (k, v) in enumerate(parsed):
                    if k == self.kind:
                        arr[i] = v

        arr = fill_nan(arr)
        self.true = arr
        self.requested = mode
        if mode == "AUTO":
            mode = auto_outlier_mode(arr) if self.kind == "number" else "LINEAR"
        self.mode = mode if self.kind == "number" else "LINEAR"
        if self.mode == "CLAMP" and arr.size >= 4:
            q1, q3 = np.percentile(arr, [25, 75])
            iqr = q3 - q1
            if iqr > 1e-12:
                arr = np.clip(arr, q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        self.raw = arr
        self.clipped = arr != self.true
        self.lo, self.hi = float(arr.min()), float(arr.max())
        self._c = 1.0
        if self.mode == "SYMLOG":
            nz = np.abs(arr[arr != 0])
            self._c = float(max(np.percentile(nz, 25) if nz.size else 1.0, (self.hi - self.lo) * 1e-3, 1e-9))
        self.norm = self.frac(arr)

    @property
    def valid_pct(self) -> float:
        return 100.0 * (self.n - self.missing - self.invalid) / max(self.n, 1)

    @property
    def unique(self) -> int:
        return int(np.unique(np.round(self.true, 6)).size)

    def _t(self, v):
        if self.mode == "SYMLOG":
            return np.sign(v) * np.log10(1.0 + np.abs(v) / self._c)
        return v

    def frac(self, v):
        """Value -> 0..1 position along the axis (respects the scale mode)."""
        lo, hi = self._t(self.lo), self._t(self.hi)
        return (self._t(v) - lo) / max(hi - lo, 1e-12)

    def label(self, i) -> str:
        """Text for point i using the TRUE value; '*' marks a clamped outlier."""
        return self.fmt(self.true[i]) + ("*" if self.clipped[i] else "")

    def fmt(self, v) -> str:
        if self.kind == "category" and self.cats:
            label = self.cats[int(np.clip(round(v), 0, len(self.cats) - 1))]
            return label if len(label) <= 11 else label[:10] + "\u2026"
        if self.kind == "date":
            try:
                d = datetime.datetime.fromtimestamp(v)
                timed = (d.hour or d.minute) and self.hi - self.lo <= 172800
                return d.strftime("%m-%d %H:%M" if timed else "%Y-%m-%d")
            except (OverflowError, OSError, ValueError):
                return fmt_value(v)
        return fmt_value(v)

    def _symlog_ticks(self) -> list:
        base = 10 ** round(math.log10(self._c))
        vals = {0.0} if self.lo < 0 < self.hi else set()
        k = 0
        while base * 10 ** k <= max(abs(self.lo), abs(self.hi)) * 1.0001 and k < 14:
            for sgn in (1, -1):
                if self.lo <= sgn * base * 10 ** k <= self.hi:
                    vals.add(sgn * base * 10 ** k)
            k += 1
        vals = sorted(vals)
        return vals if len(vals) >= 3 else nice_ticks(self.lo, self.hi)

    def ticks(self, exact: bool = False) -> list:
        """[(fraction 0..1, label)] for tick marks.
        exact=True puts one tick on every distinct data value when there are few
        of them, so grid lines and labels match the plotted data one-to-one."""
        span = self.hi - self.lo
        if span < 1e-12:
            return [(0.5, self.fmt(self.lo))]
        limit = 6 if self.kind == "date" else 10
        unique = np.unique(np.round(self.raw, 6))
        if self.kind == "category":
            step = max(1, math.ceil(len(self.cats) / limit))
            vals = list(range(0, len(self.cats), step))
        elif exact and unique.size <= limit:
            vals = unique
        elif self.kind == "date":
            vals = np.linspace(self.lo, self.hi, 5)
        elif self.mode == "SYMLOG":
            vals = self._symlog_ticks()
        else:
            vals = nice_ticks(self.lo, self.hi)
        return [(float(self.frac(v)), self.fmt(v)) for v in vals]


# -----------------------------------------------------------------------------
# COLUMN RESOLUTION
# -----------------------------------------------------------------------------
_KEYWORDS = {
    "x": ("x", "date", "time", "timestamp", "month", "year", "day", "longitude", "lon", "index", "epoch"),
    "y": ("y", "latitude", "lat", "units", "count", "quantity", "category", "region", "id", "sensor"),
    "z": ("z", "value", "intensity", "revenue", "profit", "cost", "height", "sales", "amount", "price", "total"),
}


def _tokens(name: str) -> set:
    return set("".join(c if c.isalnum() else " " for c in name.lower()).split())


def suggest_columns(header: list, rows: list) -> tuple:
    """Pick sensible (x, y, z) column names from keywords and numeric content."""
    sample = rows[:60]

    def numeric(i):
        vals = [r[i] for r in sample if i < len(r) and r[i].strip()]
        return bool(vals) and sum(parse_number(v) is not None for v in vals) / len(vals) >= 0.8

    idx = list(range(len(header)))
    nums = [i for i in idx if numeric(i)]

    def pick(axis, pool):
        for i in pool:
            if _tokens(header[i]) & set(_KEYWORDS[axis]):
                return i
        return None

    z = pick("z", nums)
    if z is None:
        z = nums[-1] if nums else idx[-1]
    rest = [i for i in idx if i != z]
    x = pick("x", rest)
    if x is None:
        x = rest[0] if rest else z
    rest = [i for i in rest if i != x]
    y = pick("y", rest)
    if y is None:
        y = rest[0] if rest else z
    return header[x], header[y], header[z]


def resolve_columns(header, rows, want) -> list:
    """Map requested column names to indices, falling back to suggestions."""
    clean = {h: i for i, h in enumerate(header)}
    picks = [clean.get(w) for w in want]
    if None in picks or len(set(picks)) < min(3, len(header)):
        sx, sy, sz = suggest_columns(header, rows)
        auto = [clean[sx], clean[sy], clean[sz]]
        picks = [p if p is not None else a for p, a in zip(picks, auto)]
        if len(set(picks)) < min(3, len(header)):
            picks = auto
    return picks


# -----------------------------------------------------------------------------
# GRID DETECTION & REGULARISATION
# -----------------------------------------------------------------------------
def detect_grid(x: np.ndarray, y: np.ndarray) -> tuple:
    """(is_grid, columns, rows): do the points form a (nearly) complete lattice?

    Needs rx > 1, ry > 1, |rx*ry - n| / n < 0.08 AND at least 92 % of the rx*ry cells occupied by a record, so that a
    square or factorisable number of points, or repeated (x, y) pairs, are not enough."""
    n = len(x)
    if n < 4:
        return False, n, 1
    ux, ix = np.unique(np.round(x, 4), return_inverse=True)
    uy, iy = np.unique(np.round(y, 4), return_inverse=True)
    rx, ry = ux.size, uy.size
    if rx > 1 and ry > 1 and abs(rx * ry - n) / n < 0.08:
        occupied = np.unique(ix.ravel().astype(np.int64) * ry + iy.ravel()).size    # distinct (x, y) cells that hold a record
        if occupied >= 0.92 * rx * ry:                                              # the expected pairs really exist
            return True, rx, ry
    return False, rx, ry


def fill_grid(z: np.ndarray) -> np.ndarray:
    """Fill NaN cells by iterative neighbour averaging."""
    for _ in range(200):
        holes = np.isnan(z)
        if not holes.any():
            break
        p = np.pad(z, 1, constant_values=np.nan)
        neigh = np.stack((p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            m = np.nanmean(neigh, axis=0)
        z = np.where(holes & ~np.isnan(m), m, z)
    return np.nan_to_num(z)


def to_grid(pts: np.ndarray, is_grid: bool, width: int = 0):
    """Resample scattered points onto a regular (rows, cols) grid -> X, Y, Z or None."""
    x, y, z = pts.T
    n = len(pts)
    if width >= 2 and n // width >= 2:                       # user-forced row-major layout
        h = n // width
        shape = (h, width)
        return x[:h * width].reshape(shape), y[:h * width].reshape(shape), z[:h * width].reshape(shape)

    if is_grid:
        px, py = np.unique(np.round(x, 4)), np.unique(np.round(y, 4))
        ix = np.searchsorted(px, np.round(x, 4))
        iy = np.searchsorted(py, np.round(y, 4))
    else:
        r = int(np.clip(math.isqrt(n), 2, 160))
        px, py = np.linspace(x.min(), x.max(), r), np.linspace(y.min(), y.max(), r)
        ix = np.clip(np.rint((x - x.min()) / max(np.ptp(x), 1e-12) * (r - 1)).astype(int), 0, r - 1)
        iy = np.clip(np.rint((y - y.min()) / max(np.ptp(y), 1e-12) * (r - 1)).astype(int), 0, r - 1)
    if px.size < 2 or py.size < 2:
        return None
    acc, cnt = np.zeros((py.size, px.size)), np.zeros((py.size, px.size))
    np.add.at(acc, (iy, ix), z)
    np.add.at(cnt, (iy, ix), 1)
    Z = fill_grid(np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan))
    X, Y = np.meshgrid(px, py)
    return X, Y, Z


# -----------------------------------------------------------------------------
# DATA PROFILER  (rule-based heuristics - not machine learning)
# -----------------------------------------------------------------------------
# RULESET selects the decision logic:
#   "v3"     descriptors that look at axis TYPE, lattice smoothness, record-order continuity and
#            volumetric occupancy; every constant lives in PARAMS (so it can be audited, perturbed and ablated)
#   "legacy" the exact rule set R1-R10 of the first manuscript (v2.0), kept so published numbers can be reproduced
RULESET = "v3"
RULESET_VERSIONS = {"v3": "3.0", "legacy": "2.0"}
MEDIUM_LIMIT, DENSE_LIMIT = 5_000, 20_000
SOFTMAX_T = 4.5          # fixed, hand-chosen temperature (not learned)

# Every tunable constant of the v3 rule set (nothing is hard-coded inside the rules).
PARAMS = {
    # lattice (complete regular grid): surface vs waterfall vs bars
    "surf_floor": 0.20, "surf_gain": 0.75,       # surface = base * (floor + gain * smoothness)
    "cat_surface": 0.35,                          # surface factor when an axis is categorical (no interpolation across categories)
    "wf_floor": 0.30, "wf_gain": 0.65,            # waterfall = base * (floor + gain * series strength)
    "series_min_levels": 6,                       # an ordered axis needs this many levels to read as a time series
    "series_group_max": 40, "series_group_few": 12,   # number of series; categorical axes may have up to series_group_max
    "bars_floor": 0.50, "bars_rough": 0.35, "bars_cat": 0.15,   # bars on a quantised lattice
    "small_lattice_n": 150, "small_lattice_bonus": 0.08,       # tiny lattices read better as separate bars
    # path: record-order continuity
    "path_floor": 0.10, "path_gain": 0.90, "continuity_cut": 0.35,
    # voxels: dense volumetric clouds
    "vox_min_n": 2500, "vox_ppc_lo": 4.0, "vox_ppc_span": 16.0, "vox_floor": 0.30, "vox_gain": 0.62,
    "zpred_max": 0.60, "huge_vox_margin": 0.04,
    # confidence of a decision (normalised margin, percentage points)
    "amb_pp": 8.0, "clear_pp": 20.0, "alt_raw": 0.08,
}


def _entropy(v: np.ndarray, bins: int = 32) -> float:
    if v.size < 2 or np.ptp(v) < 1e-9:
        return 0.0
    hist, _ = np.histogram(v, bins=bins)
    p = hist[hist > 0] / v.size
    if p.size <= 1:
        return 0.0
    return float(np.clip(-(p * np.log2(p)).sum() / math.log2(p.size), 0.0, 1.0))


# ---- legacy rule set (v2.0, unchanged) --------------------------------------------------------------
def profile_dataset_legacy(ax: Axis, ay: Axis, az: Axis) -> dict:
    """Score every chart type for this dataset and pick a winner."""
    x, y, z = ax.norm, ay.norm, az.raw
    n = x.size
    is_grid, rx, ry = detect_grid(x, y)

    z_cv = float(np.std(z) / (abs(np.mean(z)) + 1e-9))
    sparsity = float(np.mean(np.abs(z) < 1e-6))
    entropy = (_entropy(x) + _entropy(y) + _entropy(z)) / 3.0

    ux, uy = np.unique(np.round(x, 5)).size, np.unique(np.round(y, 5)).size
    # 'quantised' = values genuinely repeat (categories / lattice), judged relative to n
    repeat = min(ux, uy) / n
    quantized = repeat < (0.5 if n < 100 else 0.25) or (n >= 100 and min(ux, uy) < 40)
    dx = np.diff(np.sort(x))
    dx = dx[dx > 1e-6]
    regular = dx.size > 1 and float(np.std(dx) / np.mean(dx)) < 0.5

    corr = 0.0
    if np.ptp(x) > 0 and np.ptp(y) > 0:
        with np.errstate(all="ignore"):
            c = np.corrcoef(x, y)[0, 1]
        corr = 0.0 if np.isnan(c) else float(abs(c))

    r2 = 0.0
    if np.ptp(x) > 0:
        try:
            slope, icpt = np.polyfit(x, z, 1)
            tss = float(np.sum((z - z.mean()) ** 2))
            if tss > 0:
                r2 = float(np.clip(1.0 - np.sum((z - (slope * x + icpt)) ** 2) / tss, 0.0, 1.0))
        except Exception:
            pass

    density = 0.35
    try:
        rng = np.random.default_rng(42)
        sel = rng.choice(n, size=min(n, 500), replace=False)
        s = np.column_stack((x[sel], y[sel], az.norm[sel]))
        dist = np.sqrt(((s[:, None, :] - s[None, :, :]) ** 2).sum(-1))
        med = np.median(dist)
        density = float(np.mean(dist < med * 0.75)) if med > 0 else 0.5
    except Exception:
        pass

    S = {g: 0.05 for g in LAYERS}
    rules = []                       # audit trail: every rule, the numbers it saw, every score it changed

    def rule(rid, cond, fired, **new):
        """Apply `new` scores if `fired`; always record the condition (with its values) and the changes."""
        changes = []
        if fired:
            for g, v in new.items():
                v = float(v)
                if abs(S[g] - v) > 1e-12:
                    changes.append((g, S[g], v))
                    S[g] = v
        rules.append({"id": rid, "cond": cond, "fired": bool(fired), "changes": changes})

    base = (1.0 - sparsity * 0.3) * (1.0 if n <= DENSE_LIMIT else 0.45)
    rule("R1", f"base = (1 - 0.3*sparsity) * size factor = (1 - 0.3*{sparsity:.3f}) * "
               f"{1.0 if n <= DENSE_LIMIT else 0.45} = {base:.3f}", True)
    rule("R2", f"lattice: {rx} x {ry} = {rx * ry} cells for n = {n} (tolerance 8 %)", is_grid,
         surface=base * 0.95, waterfall=base * (0.55 + min(z_cv, 1.0) * 0.45))
    rule("R2'", "not a lattice", not is_grid,
         surface=max(0.05, base * 0.10), waterfall=max(0.05, base * 0.05))
    path_raw = float(np.clip(corr * 0.6 + r2 * 0.4, 0.05, 1.0))
    rule("R3", f"path = clip(0.6*|r| + 0.4*R2) = clip(0.6*{corr:.3f} + 0.4*{r2:.3f}) = {path_raw:.3f}; "
               f"x0.3 if quantised (quantised = {quantized})", True, path=path_raw * (0.3 if quantized else 1.0))
    rule("R4", f"quantised ({quantized}) and n < {MEDIUM_LIMIT}; regular spacing = {regular}",
         quantized and n < MEDIUM_LIMIT,
         bars=0.95 if regular else 0.85, stems=np.clip(z_cv * 0.5 + sparsity * 0.5, 0.30, 0.90), scatter=0.20)
    rule("R5", f"not quantised and n < {MEDIUM_LIMIT}; proximity = {density:.3f}, entropy = {entropy:.3f}",
         (not quantized) and n < MEDIUM_LIMIT,
         bars=np.clip((1 - density) * (1 - entropy) * 0.8, 0.10, 0.70),
         stems=np.clip(z_cv * 0.4 + sparsity * 0.4, 0.10, 0.70))
    rule("R6", f"n = {n} >= {MEDIUM_LIMIT}", n >= MEDIUM_LIMIT,
         bars=np.clip(0.20 * (1 - density), 0.01, 0.30), stems=np.clip(0.15 * z_cv, 0.01, 0.25))
    rule("R7a", f"voxels = clip(1.1 * proximity) = clip(1.1 * {density:.3f})", True,
         voxels=np.clip(density * 1.1, 0.05, 0.90))
    rule("R7b", "quantised and lattice: voxels >= 0.75", quantized and is_grid, voxels=max(S["voxels"], 0.75))
    rule("R7c", f"n = {n} < 100: too few points to bin, voxels <= 0.30", n < 100, voxels=min(S["voxels"], 0.30))
    rule("R8a", f"not quantised: scatter = clip(0.6*{entropy:.3f} + 0.4*(1 - {corr:.3f}))", not quantized,
         scatter=np.clip(entropy * 0.6 + (1 - corr) * 0.4, 0.40, 0.85))
    rule("R8b", "quantised: scatter <= 0.25", quantized, scatter=min(S["scatter"], 0.25))
    cloud = float(np.clip(entropy * 0.65 + density * 0.35, 0.10, 0.99))
    cloud = cloud if not is_grid else max(cloud * 0.45, 0.30)
    if n > DENSE_LIMIT:
        cloud = max(cloud, 0.98)
    rule("R8c", f"n = {n} >= {MEDIUM_LIMIT}: point-cloud term = {cloud:.3f}"
                f"{' (very large: >= 0.98)' if n > DENSE_LIMIT else ''}", n >= MEDIUM_LIMIT,
         scatter=max(S["scatter"], cloud))
    lattice_q = is_grid and quantized
    rule("R9a", f"lattice and quantised and n = {n} < 150: bars >= surface + 0.01", lattice_q and n < 150,
         bars=max(S["bars"], S["surface"] + 0.01))
    rule("R9b", f"lattice and quantised and n = {n} >= 150: bars <= surface - 0.01", lattice_q and n >= 150,
         bars=min(S["bars"], S["surface"] - 0.01))
    rule("R10", f"n = {n} <= 60 and not quantised: stems >= 0.90", n <= 60 and not quantized,
         stems=max(S["stems"], 0.90))
    trace = [f"{r['id']}: {r['cond'].split(';')[0]} -> " + ", ".join(f"{g} {o:.2f}>{v:.2f}" for g, o, v in r["changes"])
             for r in rules if r["fired"] and r["changes"]]

    ranked = sorted(S.items(), key=lambda kv: kv[1], reverse=True)
    winner, runner_up = ranked[0][0], ranked[1][0]
    exps = {g: math.exp(SOFTMAX_T * v) for g, v in S.items()}
    total = sum(exps.values())
    compat = {g: e / total for g, e in exps.items()}      # normalised compatibility scores (sum = 1)
    why = {
        "surface": f"the coordinates form a regular {rx}x{ry} grid",
        "waterfall": "the coordinates form a regular grid suited to stacked row profiles",
        "bars": f"axis values are discrete (n={n}), favouring separated bar volumes",
        "stems": "the data has few distinct points, each best read against the floor"
                 if n <= 60 and not quantized else "the data has discrete positions with strongly varying heights",
        "path": "the points follow a sequential, low-quantisation trend",
        "voxels": f"the dataset is dense (density {density:.2f}), favouring aggregated voxel bins",
        "scatter": f"the points are not grid-aligned (entropy {entropy:.2f}), best shown individually",
    }[winner]
    margin = (compat[winner] - compat[runner_up]) * 100
    return {
        "scores": S, "compat": compat, "winner": winner, "runner_up": runner_up,
        "reason": (f"{winner.capitalize()} chosen over {runner_up.capitalize()}: {why}. "
                   f"Raw scores {S[winner]:.2f} vs {S[runner_up]:.2f}."),
        "rules": rules,
        "shaped": {g: [r["id"] for r in rules if any(c[0] == g for c in r["changes"])] for g in (winner, runner_up)},
        "trace": trace,
        "metrics": {"is_grid": is_grid, "entropy": entropy, "correlation": corr,
                    "r2": r2, "density": density},
        "ruleset": "legacy", "confidence": "n/a", "alternatives": [], "descriptors": {},
    }


# ---- v3 descriptors ---------------------------------------------------------------------------------
def _ordered(a: Axis) -> bool:
    return a.kind in ("date", "number")


def _lattice_matrix(x, y, z):
    """z values on the (y rows) x (x columns) lattice; NaN where a cell is empty."""
    px, py = np.unique(np.round(x, 4)), np.unique(np.round(y, 4))
    ix, iy = np.searchsorted(px, np.round(x, 4)), np.searchsorted(py, np.round(y, 4))
    acc, cnt = np.zeros((py.size, px.size)), np.zeros((py.size, px.size))
    np.add.at(acc, (iy, ix), z)
    np.add.at(cnt, (iy, ix), 1)
    with np.errstate(all="ignore"):
        return np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)


def _lag1(M, axis):
    """Lag-1 correlation of neighbouring cells along one lattice axis, each series first centred on its own mean
    (so differences in LEVEL between series do not count as smoothness); clipped to >= 0."""
    with np.errstate(all="ignore"):
        M = M - np.nanmean(M, axis=axis, keepdims=True)
    a, b = (M[:, :-1], M[:, 1:]) if axis == 1 else (M[:-1, :], M[1:, :])
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 4:
        return 0.0
    a, b = a[ok], b[ok]
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(np.clip(np.corrcoef(a, b)[0, 1], 0.0, 1.0))


def _continuity(pts, rng, cut):
    """1 = consecutive records are neighbours in space (a trajectory); 0 = file order is unrelated to position."""
    n = len(pts)
    if n < 6:
        return 0.0
    step = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    m = min(4000, n * 4)
    d = np.linalg.norm(pts[rng.integers(0, n, m)] - pts[rng.integers(0, n, m)], axis=1)
    d = d[d > 1e-12]
    if d.size == 0:
        return 0.0
    return float(np.clip(1.0 - (np.median(step) / np.median(d)) / cut, 0.0, 1.0))


def _sqdist(P):
    """Pairwise squared Euclidean distances via one matrix product (no (m, m, d) temporary)."""
    sq = np.einsum("ij,ij->i", P, P)
    d = sq[:, None] + sq[None, :] - 2.0 * (P @ P.T)
    np.maximum(d, 0.0, out=d)
    return d


def _zpred(x, y, z, rng, m=800, k=3):
    """R2 of predicting z from its k nearest neighbours in the X-Y plane (leave-one-out): ~1 = z is a function of (x, y)."""
    n = len(x)
    if n < k + 3:
        return 0.0
    idx = rng.choice(n, m, replace=False) if n > m else np.arange(n)
    P, Z = np.column_stack((x[idx], y[idx])), z[idx]
    d = _sqdist(P)
    np.fill_diagonal(d, np.inf)
    nn = np.argpartition(d, k, axis=1)[:, :k]
    tss = float(((Z - Z.mean()) ** 2).sum())
    if tss < 1e-12:
        return 0.0
    return float(np.clip(1.0 - ((Z - Z[nn].mean(1)) ** 2).sum() / tss, 0.0, 1.0))


def describe_dataset(ax: Axis, ay: Axis, az: Axis, p: dict = None) -> dict:
    """Every number the v3 rules look at. Separate from the rules so sensitivity studies can re-score instantly."""
    p = {**PARAMS, **(p or {})}
    x, y, z, zn = ax.norm, ay.norm, az.raw, az.norm
    n = x.size
    is_grid, rx, ry = detect_grid(x, y)
    rng = np.random.default_rng(42)

    sparsity = float(np.mean(np.abs(z) < 1e-6))
    z_disp = float(np.clip(2.0 * np.std(zn), 0.0, 1.0))                 # spread relative to the plotted range (zero-mean safe)
    entropy = (_entropy(x) + _entropy(y) + _entropy(z)) / 3.0
    ux, uy = np.unique(np.round(x, 5)).size, np.unique(np.round(y, 5)).size
    quantized = (min(ux, uy) / n) < (0.5 if n < 100 else 0.25) or (n >= 100 and min(ux, uy) < 40)
    dx = np.diff(np.sort(x))
    dx = dx[dx > 1e-6]
    regular = dx.size > 1 and float(np.std(dx) / np.mean(dx)) < 0.5

    corr = 0.0
    if np.ptp(x) > 0 and np.ptp(y) > 0:
        with np.errstate(all="ignore"):
            c = np.corrcoef(x, y)[0, 1]
        corr = 0.0 if np.isnan(c) else float(abs(c))
    r2 = 0.0
    if np.ptp(x) > 0:
        try:
            slope, icpt = np.polyfit(x, z, 1)
            tss = float(np.sum((z - z.mean()) ** 2))
            if tss > 0:
                r2 = float(np.clip(1.0 - np.sum((z - (slope * x + icpt)) ** 2) / tss, 0.0, 1.0))
        except Exception:
            pass

    pts = np.column_stack((x, y, zn))
    density = 0.35
    try:
        sel = rng.choice(n, size=min(n, 500), replace=False)
        dist = np.sqrt(_sqdist(pts[sel]))
        med = np.median(dist)
        density = float(np.mean(dist < med * 0.75)) if med > 0 else 0.5
    except Exception:
        pass

    # lattice structure
    rough, smooth, series, series_axis = None, 0.0, 0.0, ""
    if is_grid:
        M = _lattice_matrix(x, y, zn)
        sd = float(np.nanstd(M))
        diffs = np.concatenate(((np.abs(M[:, 1:] - M[:, :-1])).ravel(), (np.abs(M[1:, :] - M[:-1, :])).ravel()))
        diffs = diffs[~np.isnan(diffs)]
        rough = float(diffs.mean() / sd) if sd > 1e-9 and diffs.size else 1.13
        smooth = float(np.clip(1.0 - rough / 1.128, 0.0, 1.0))           # 1.128 = E|dz|/sigma of white noise
        rows_, cols_ = M.shape
        cand = []
        if _ordered(ax) and cols_ >= p["series_min_levels"] and 2 <= rows_ <= p["series_group_max"] \
                and (ay.kind == "category" or rows_ <= p["series_group_few"]):
            cand.append((_lag1(M, 1), "X"))
        if _ordered(ay) and rows_ >= p["series_min_levels"] and 2 <= cols_ <= p["series_group_max"] \
                and (ax.kind == "category" or cols_ <= p["series_group_few"]):
            cand.append((_lag1(M, 0), "Y"))
        if cand:
            series, series_axis = max(cand)

    continuity = _continuity(pts, rng, p["continuity_cut"])
    zpred = _zpred(x, y, zn, rng)
    cell = np.clip((pts * 8).astype(np.int64), 0, 7)
    occ = int(np.unique(cell[:, 0] * 64 + cell[:, 1] * 8 + cell[:, 2]).size)
    return {
        "n": n, "is_grid": bool(is_grid), "rx": int(rx), "ry": int(ry), "kinds": (ax.kind, ay.kind, az.kind),
        "cat_any": ax.kind == "category" or ay.kind == "category",
        "quantized": bool(quantized), "regular": bool(regular), "sparsity": sparsity, "z_disp": z_disp,
        "entropy": entropy, "corr": corr, "r2": r2, "density": density,
        "roughness": rough, "smooth": smooth, "series": float(series), "series_axis": series_axis,
        "continuity": continuity, "zpred": zpred, "occupied": occ, "ppc": n / max(occ, 1), "fill": occ / 512.0,
    }


def score_descriptors(D: dict, p: dict = None, disabled=()) -> dict:
    """Apply the v3 rules to a descriptor set -> scores, normalised scores, winner, confidence, audit trail."""
    p = {**PARAMS, **(p or {})}
    n, is_grid, quantized = D["n"], D["is_grid"], D["quantized"]
    sparsity, z_disp, entropy, density = D["sparsity"], D["z_disp"], D["entropy"], D["density"]
    corr, r2, rx, ry = D["corr"], D["r2"], D["rx"], D["ry"]
    S = {g: 0.05 for g in LAYERS}
    rules = []

    def rule(rid, cond, fired, **new):
        changes = []
        off = rid in disabled
        if fired and not off:
            for g, v in new.items():
                v = float(v)
                if abs(S[g] - v) > 1e-12:
                    changes.append((g, S[g], v))
                    S[g] = v
        rules.append({"id": rid, "cond": cond + (" [DISABLED]" if off else ""), "fired": bool(fired and not off),
                      "changes": changes})

    base = (1.0 - sparsity * 0.3) * (1.0 if n <= DENSE_LIMIT else 0.45)
    rule("R1", f"base = (1 - 0.3*sparsity) * size factor = (1 - 0.3*{sparsity:.3f}) * "
               f"{1.0 if n <= DENSE_LIMIT else 0.45} = {base:.3f}", True)
    cat_f = p["cat_surface"] if D["cat_any"] else 1.0
    rule("R2", f"lattice {rx} x {ry} for n = {n}; smoothness = {D['smooth']:.3f} (roughness {D['roughness'] if D['roughness'] is not None else 0:.3f}), "
               f"categorical axis = {D['cat_any']}, series strength = {D['series']:.3f} (axis {D['series_axis'] or '-'})",
         is_grid,
         surface=base * (p["surf_floor"] + p["surf_gain"] * D["smooth"]) * cat_f,
         waterfall=base * (p["wf_floor"] + p["wf_gain"] * D["series"]))
    rule("R2'", "not a lattice", not is_grid,
         surface=max(0.05, base * 0.10), waterfall=max(0.05, base * 0.05))
    seq = D["continuity"]
    path_raw = float(np.clip(p["path_floor"] + p["path_gain"] * seq, 0.05, 1.0))
    gate = 0.3 if (quantized or is_grid) else 1.0
    rule("R3", f"path = clip({p['path_floor']} + {p['path_gain']}*continuity) = clip({p['path_floor']} + {p['path_gain']}*{seq:.3f}) = {path_raw:.3f}; "
               f"x0.3 if quantised or lattice (quantised = {quantized})", True, path=path_raw * gate)
    rule("R4", f"quantised ({quantized}) and n < {MEDIUM_LIMIT}; regular spacing = {D['regular']}",
         quantized and n < MEDIUM_LIMIT,
         bars=0.95 if D["regular"] else 0.85, stems=np.clip(z_disp * 0.5 + sparsity * 0.5, 0.30, 0.90), scatter=0.20)
    rule("R5", f"not quantised and n < {MEDIUM_LIMIT}; proximity = {density:.3f}, entropy = {entropy:.3f}",
         (not quantized) and n < MEDIUM_LIMIT,
         bars=np.clip((1 - density) * (1 - entropy) * 0.8, 0.10, 0.70),
         stems=np.clip(z_disp * 0.4 + sparsity * 0.4, 0.10, 0.70))
    rule("R6", f"n = {n} >= {MEDIUM_LIMIT}", n >= MEDIUM_LIMIT,
         bars=np.clip(0.20 * (1 - density), 0.01, 0.30), stems=np.clip(0.15 * z_disp, 0.01, 0.25))
    vol_ok = (not (is_grid and quantized)) and n >= p["vox_min_n"] and D["zpred"] < p["zpred_max"]
    vol = float(np.clip((D["ppc"] - p["vox_ppc_lo"]) / p["vox_ppc_span"], 0.0, 1.0))
    rule("R7a", f"voxels = clip(1.1 * proximity) = clip(1.1 * {density:.3f})", True,
         voxels=np.clip(density * 1.1, 0.05, 0.50))
    rule("R7v", f"volumetric: n = {n} >= {p['vox_min_n']}, z not a function of (x, y) (z-predictability {D['zpred']:.3f} < {p['zpred_max']}), "
                f"{D['ppc']:.1f} points per occupied cell -> occupancy term {vol:.3f}", vol_ok,
         voxels=p["vox_floor"] + p["vox_gain"] * vol)
    rule("R7c", f"n = {n} < 100: too few points to bin, voxels <= 0.30", n < 100, voxels=min(S["voxels"], 0.30))
    rule("R8a", f"not quantised: scatter = clip(0.6*{entropy:.3f} + 0.4*(1 - {corr:.3f}))", not quantized,
         scatter=np.clip(entropy * 0.6 + (1 - corr) * 0.4, 0.40, 0.85))
    cloud = float(np.clip(entropy * 0.65 + density * 0.35, 0.10, 0.99))
    cloud = cloud if not is_grid else max(cloud * 0.45, 0.30)
    if n > DENSE_LIMIT:
        cloud = max(cloud, 0.98)
    rule("R8c", f"n = {n} >= {MEDIUM_LIMIT}: point-cloud term = {cloud:.3f}"
                f"{' (very large: >= 0.98)' if n > DENSE_LIMIT else ''}", n >= MEDIUM_LIMIT,
         scatter=max(S["scatter"], cloud))
    rule("R8d", f"very large volumetric cloud (n = {n} > {DENSE_LIMIT}): aggregated voxels beat {n} individual markers",
         vol_ok and n > DENSE_LIMIT, voxels=max(S["voxels"], min(0.99, S["scatter"] + p["huge_vox_margin"])))
    lattice_q = is_grid and quantized
    bars_l = float(np.clip(p["bars_floor"] + p["bars_rough"] * (1.0 - D["smooth"]) + p["bars_cat"] * D["cat_any"], 0.10, 0.95))
    rule("R9a", f"quantised lattice: bars = clip({p['bars_floor']} + {p['bars_rough']}*(1 - smoothness {D['smooth']:.3f}) + "
                f"{p['bars_cat']}*categorical) = {bars_l:.3f}", lattice_q, bars=bars_l)
    rule("R9b", f"quantised lattice with n = {n} < {p['small_lattice_n']}: small-lattice bonus for bars",
         lattice_q and n < p["small_lattice_n"], bars=min(0.95, S["bars"] + p["small_lattice_bonus"]))
    rule("R10", f"n = {n} <= 60 and not quantised: stems >= 0.90", n <= 60 and not quantized,
         stems=max(S["stems"], 0.90))
    trace = [f"{r['id']}: {r['cond'].split(';')[0]} -> " + ", ".join(f"{g} {o:.2f}>{v:.2f}" for g, o, v in r["changes"])
             for r in rules if r["fired"] and r["changes"]]

    ranked = sorted(S.items(), key=lambda kv: kv[1], reverse=True)
    winner, runner_up = ranked[0][0], ranked[1][0]
    exps = {g: math.exp(SOFTMAX_T * v) for g, v in S.items()}
    total = sum(exps.values())
    compat = {g: e / total for g, e in exps.items()}
    margin = (compat[winner] - compat[runner_up]) * 100
    confidence = "clear" if margin >= p["clear_pp"] else "ambiguous" if margin < p["amb_pp"] else "moderate"
    alts = [g for g, v in ranked[1:] if S[winner] - v <= p["alt_raw"]]
    kx = D["kinds"]
    why = {
        "surface": f"the coordinates form a regular {rx}x{ry} lattice and Z is smooth across it (smoothness {D['smooth']:.2f}), so interpolation is meaningful",
        "waterfall": f"the data are {ry if D['series_axis'] == 'X' else rx} ordered series of {rx if D['series_axis'] == 'X' else ry} steps "
                     f"(series strength {D['series']:.2f}), best read as stacked profiles",
        "bars": f"the lattice is discrete{' with a categorical axis' if D['cat_any'] else ''} (n={n}), so separated bar volumes compare cells fairly"
                if is_grid else f"axis values are discrete (n={n}), favouring separated bar volumes",
        "stems": "the data has few distinct points, each best read against the floor"
                 if n <= 60 and not quantized else "the data has discrete positions with strongly varying heights",
        "path": f"record order follows a continuous trajectory (continuity {D['continuity']:.2f})",
        "voxels": f"the cloud is dense and volumetric ({D['ppc']:.1f} points per occupied cell, n = {n}), favouring aggregated voxel bins",
        "scatter": f"the points are not grid-aligned (entropy {entropy:.2f}) and not dense enough to aggregate, best shown individually",
    }[winner]
    return {
        "scores": S, "compat": compat, "winner": winner, "runner_up": runner_up,
        "reason": (f"{winner.capitalize()} chosen over {runner_up.capitalize()}: {why}. "
                   f"Raw scores {S[winner]:.2f} vs {S[runner_up]:.2f}. Confidence: {confidence} (margin {margin:.1f} pp)."),
        "rules": rules,
        "shaped": {g: [r["id"] for r in rules if any(c[0] == g for c in r["changes"])] for g in (winner, runner_up)},
        "trace": trace,
        "metrics": {"is_grid": is_grid, "entropy": entropy, "correlation": corr, "r2": r2, "density": density},
        "ruleset": "v3", "confidence": confidence, "alternatives": alts, "descriptors": D,
    }


def profile_dataset(ax: Axis, ay: Axis, az: Axis, params: dict = None, disabled=(), ruleset: str = None) -> dict:
    """Score every chart type for this dataset and pick a winner (rule set chosen by RULESET)."""
    if (ruleset or RULESET) == "legacy":
        return profile_dataset_legacy(ax, ay, az)
    return score_descriptors(describe_dataset(ax, ay, az, params), params, disabled)




# ---- series order (view helpers; pure NumPy) ------------------------------------------------------------------
def category_means(cat_axis: Axis, value_axis: Axis) -> np.ndarray:
    """Mean of the value axis for every category of `cat_axis` (index = category code)."""
    k = len(cat_axis.cats or ())
    codes = np.round(cat_axis.true).astype(int)
    z = value_axis.true
    out = np.zeros(k)
    for j in range(k):
        m = codes == j
        out[j] = float(np.nanmean(z[m])) if m.any() else 0.0
    return out


def reorder_categories(ax: Axis, order) -> None:
    """Renumber the categories of a category axis in place. `order` lists the OLD codes in their NEW order."""
    if ax.kind != "category" or not ax.cats:
        return
    order = [int(o) for o in order]
    if sorted(order) != list(range(len(ax.cats))):
        raise ValueError("order must be a permutation of the category codes")
    old_to_new = np.empty(len(order))
    old_to_new[order] = np.arange(len(order))
    new = old_to_new[np.round(ax.true).astype(int)]
    ax.true, ax.raw = new, new.copy()
    ax.cats = [ax.cats[o] for o in order]
    ax.lo, ax.hi = float(new.min()), float(new.max())
    ax.norm = ax.frac(new)
    ax.clipped = np.zeros(new.size, bool)


def series_order(cat_axis: Axis, value_axis: Axis, smallest_in_front: bool, front_is_low_y: bool = True) -> list:
    """Old category codes in the order that puts the smallest (or largest) series in front of the camera."""
    means = category_means(cat_axis, value_axis)
    ascending = np.argsort(means, kind="stable")                 # smallest first
    low_y_first = ascending if smallest_in_front else ascending[::-1]
    return [int(i) for i in (low_y_first if front_is_low_y else low_y_first[::-1])]
# =============================================================================
# GEOMETRY  (pure numpy - every builder returns vertex / face arrays)
# =============================================================================
_CORNERS = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], dtype=float)
_BOX_FACES = np.array([(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)])


def box_batch(lo, hi):
    """Axis-aligned boxes from (m,3) min / max corners -> (V, F quads)."""
    lo, hi = np.atleast_2d(np.asarray(lo, float)), np.atleast_2d(np.asarray(hi, float))
    m = len(lo)
    V = lo[:, None, :] + (hi - lo)[:, None, :] * _CORNERS[None]
    F = _BOX_FACES[None] + (np.arange(m) * 8)[:, None, None]
    return V.reshape(-1, 3), F.reshape(-1, 4)


def _rings(P, T, r, sides):
    """Circles of `sides` points around each P, perpendicular to unit tangent T."""
    ref = np.where(np.abs(T[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
    U = np.cross(T, ref)
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    W = np.cross(T, U)
    a = np.linspace(0, 2 * math.pi, sides, endpoint=False)
    off = U[:, None, :] * np.cos(a)[None, :, None] + W[:, None, :] * np.sin(a)[None, :, None]
    return P[:, None, :] + off * np.reshape(r, (-1, 1, 1))


def _tube_faces(rings_count, sides):
    j = np.arange(sides)
    b = (j + 1) % sides
    quad = np.stack((j, b, b + sides, j + sides), -1)
    return quad[None] + (np.arange(rings_count) * sides)[:, None, None]


def segment_batch(P0, P1, r, sides=6):
    """Thin prisms between point pairs (axis lines, ticks, stems, drop lines)."""
    P0, P1 = np.asarray(P0, float).reshape(-1, 3), np.asarray(P1, float).reshape(-1, 3)
    T = P1 - P0
    length = np.linalg.norm(T, axis=1)
    keep = length > 1e-9
    if not keep.any():
        return None
    r = np.broadcast_to(np.asarray(r, float), (len(P0),))[keep]
    P0, P1, T = P0[keep], P1[keep], T[keep] / length[keep, None]
    m = len(P0)
    V = np.stack((_rings(P0, T, r, sides), _rings(P1, T, r, sides)), axis=1).reshape(-1, 3)
    F = (_tube_faces(1, sides)[None, 0] + (np.arange(m) * 2 * sides)[:, None, None]).reshape(-1, 4)
    return V, F


def polyline_tube(P, r, sides=8):
    P = np.asarray(P, float)
    P = P[np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-9]]
    if len(P) < 2:
        return None
    T = np.gradient(P, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    V = _rings(P, T, r, sides).reshape(-1, 3)
    return V, _tube_faces(len(P) - 1, sides).reshape(-1, 4)


@functools.lru_cache(maxsize=4)
def icosphere(level: int):
    t = (1 + 5 ** 0.5) / 2
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
         (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
         (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
         (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    V = [tuple(np.array(v) / np.linalg.norm(v)) for v in V]
    for _ in range(level):
        cache, nf = {}, []

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                m = (np.array(V[a]) + np.array(V[b])) / 2
                V.append(tuple(m / np.linalg.norm(m)))
                cache[k] = len(V) - 1
            return cache[k]

        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        F = nf
    return np.array(V), np.array(F)


def sphere_batch(centers, radius, level):
    tv, tf = icosphere(level)
    centers = np.asarray(centers, float)
    n, m = len(centers), len(tv)
    r = np.reshape(np.broadcast_to(np.asarray(radius, float), (n,)), (-1, 1, 1))
    V = centers[:, None, :] + tv[None] * r
    F = tf[None] + (np.arange(n) * m)[:, None, None]
    return V.reshape(-1, 3), F.reshape(-1, 3), m


# =============================================================================
# BLENDER HELPERS - collections, meshes, labels
# =============================================================================
CAM_AZ, CAM_EL = -28.0, 28.0          # default camera direction (degrees)


def view_basis(azimuth=None, elevation=None):
    """Unit vectors (towards camera, forward, screen-right, screen-up)."""
    az = math.radians(CAM_AZ if azimuth is None else azimuth)
    el = math.radians(CAM_EL if elevation is None else elevation)
    to_cam = np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])
    fwd = -to_cam
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    return to_cam, fwd, right, np.cross(right, fwd)


def get_col(name: str):
    col = bpy.data.collections.get(name) or bpy.data.collections.new(name)
    if col.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(col)
    return col


def _remove_object(obj) -> None:
    data = obj.data
    bpy.data.objects.remove(obj, do_unlink=True)
    if data is not None and data.users == 0:
        pool = (bpy.data.meshes if isinstance(data, bpy.types.Mesh)
                else bpy.data.curves if isinstance(data, bpy.types.Curve)
                else bpy.data.cameras if isinstance(data, bpy.types.Camera)
                else bpy.data.lights if isinstance(data, bpy.types.Light) else None)
        if pool is not None:
            pool.remove(data)


def purge_collection(col) -> None:
    for obj in list(col.objects):
        _remove_object(obj)


# Leftovers from the previous (pre-rewrite) version of this script
_LEGACY_COLLECTIONS = ("Nexus_Graph_Output", "Environment_Rig", "Studio_Setup", "Layer_Waterfall",
                       "Layer_Bars", "Layer_Scatter", "Layer_Voxels", "Layer_Path", "Layer_Fallback",
                       "Data_Surface", "Data_Stems", "Data_PointCloud")
_LEGACY_PREFIXES = ("Txt_", "Guides_", "Stagger_", "GridLine_", "TickMark_", "Spine_Core_",
                    "Scientific_", "BarLabel_", "Axis_Label", "Journal_", "Studio_Target",
                    "Obj_Nexus_Data_Path", "Nexus_Data_Path", "DataSurface", "Nexus_Cage")


def purge_legacy() -> None:
    for name in _LEGACY_COLLECTIONS:
        col = bpy.data.collections.get(name)
        if col:
            purge_collection(col)
            bpy.data.collections.remove(col)
    for obj in list(bpy.data.objects):
        if obj.name.startswith(_LEGACY_PREFIXES) or obj.name == "Nexus_Cam":
            _remove_object(obj)


def reset_scene() -> None:
    """Remove everything this tool created, including leftovers of older versions."""
    for name in (COL_GRAPH, COL_AXES, COL_STUDIO):
        col = bpy.data.collections.get(name)
        if col:
            purge_collection(col)
    purge_legacy()


def remove_default_startup_objects(scene) -> None:
    if scene.get("nexus_defaults_cleared"):
        return
    for name in ("Cube", "Light", "Camera"):
        obj = bpy.data.objects.get(name)
        if obj and obj.data and obj.data.name == name:
            bpy.data.objects.remove(obj, do_unlink=True)
    scene["nexus_defaults_cleared"] = True


def make_object(name, geom, col, mat, lz, heights=None, smooth=False):
    """Create one mesh object from (V, F) with a 'height' (0..1) colour attribute."""
    if geom is None or len(geom[1]) == 0:
        return None
    V, F = geom[0], geom[1]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(V.tolist(), [], F.tolist())
    mesh.update()
    h = V[:, 2] / max(lz, 1e-9) if heights is None else heights
    attr = mesh.attributes.new("height", "FLOAT", "POINT")
    attr.data.foreach_set("value", np.clip(h, 0.0, 1.0).astype(np.float32))
    try:
        mesh.shade_smooth() if smooth else mesh.shade_flat()
    except Exception:
        try:
            for p in mesh.polygons:
                p.use_smooth = smooth
        except Exception:
            pass
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    if mat:
        mesh.materials.append(mat)
    return obj


def add_label(text, loc, size, mat, col, rot=(math.pi / 2, 0, 0), ax="CENTER", ay="BOTTOM", name="Label"):
    cu = bpy.data.curves.new(name, "FONT")
    cu.body = str(text)
    cu.size = float(size)
    cu.align_x, cu.align_y = ax, ay
    cu.resolution_u = 4
    try:
        cu.offset = float(size) * 0.012          # slightly bolder strokes: thin text vanishes at figure size
    except Exception:
        pass
    obj = bpy.data.objects.new(name, cu)
    obj.location = loc
    obj.rotation_euler = rot
    col.objects.link(obj)
    cu.materials.append(mat)
    obj.visible_shadow = False
    return obj


def add_label_plates(label_objs, col, size):
    """Dark, semi-transparent backing plate behind each label so that white text stays readable on
    bright bars. Plates are children of the labels, so they follow the Track-To rotation."""
    if not label_objs:
        return
    try:
        bpy.context.view_layer.update()                       # text must be evaluated to know its extent
    except Exception:
        pass
    mat, nodes, links = _fresh_material("Nexus_LabelPlate")
    out, mix = nodes.new("ShaderNodeOutputMaterial"), nodes.new("ShaderNodeMixShader")
    clear, dark = nodes.new("ShaderNodeBsdfTransparent"), nodes.new("ShaderNodeEmission")
    dark.inputs["Color"].default_value = (0.012, 0.016, 0.03, 1.0)
    mix.inputs["Fac"].default_value = 0.72
    links.new(clear.outputs[0], mix.inputs[1])
    links.new(dark.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], out.inputs["Surface"])
    mesh = bpy.data.meshes.new("Nexus_PlateQuad")
    mesh.from_pydata([(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0), (-0.5, 0.5, 0)], [], [(0, 1, 2, 3)])
    mesh.update()
    mesh.materials.append(mat)
    pad = size * 0.22
    for lab in label_objs:
        try:
            xs = [v[0] for v in lab.bound_box]
            ys = [v[1] for v in lab.bound_box]
            w, h = max(xs) - min(xs), max(ys) - min(ys)
            if w <= 1e-6 or h <= 1e-6:
                continue
            plate = bpy.data.objects.new("Plate", mesh)
            col.objects.link(plate)
            plate.parent = lab
            plate.location = ((max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2, -size * 0.03)
            plate.scale = (w + 2 * pad, h + 2 * pad, 1.0)
            plate.visible_shadow = False
        except Exception:
            continue


# =============================================================================
# MATERIALS
# =============================================================================
def _srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _hex_linear(h: str) -> tuple:
    return tuple(_srgb_to_linear(int(h[i:i + 2], 16) / 255) for i in (0, 2, 4)) + (1.0,)


def _enable_nodes(idb):
    """Blender < 5.0 needs use_nodes = True; from 5.0 the property is deprecated (nodes are always used),
    so it is only set there if the node tree is missing, with the deprecation warning silenced."""
    if bpy.app.version < (5, 0, 0) or getattr(idb, "node_tree", None) is None:
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                idb.use_nodes = True
        except Exception:
            pass


def _fresh_material(name):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    _enable_nodes(mat)
    mat.node_tree.nodes.clear()
    return mat, mat.node_tree.nodes, mat.node_tree.links


def emission_material(name, color, strength=1.0):
    mat, nodes, links = _fresh_material(name)
    out, em = nodes.new("ShaderNodeOutputMaterial"), nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = color
    em.inputs["Strength"].default_value = strength
    links.new(em.outputs[0], out.inputs["Surface"])
    mat.diffuse_color = color
    return mat


def data_material(opacity=1.0):
    """One shared Turbo-ramp material driven by each mesh's 'height' attribute (opacity < 1: see-through layers)."""
    mat, nodes, links = _fresh_material("Nexus_Data")
    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    ramp = nodes.new("ShaderNodeValToRGB")
    attr = nodes.new("ShaderNodeAttribute")
    attr.attribute_type, attr.attribute_name = "GEOMETRY", "height"

    ramp.color_ramp.interpolation = "LINEAR"
    els = ramp.color_ramp.elements
    for i, hx in enumerate(TURBO):
        pos = i / (len(TURBO) - 1)
        el = els[i] if i < len(els) else els.new(pos)
        el.position, el.color = pos, _hex_linear(hx)

    bsdf.inputs["Roughness"].default_value = 0.38
    bsdf.inputs["Emission Strength"].default_value = 0.30
    links.new(attr.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Emission Color"])
    links.new(bsdf.outputs[0], out.inputs["Surface"])
    if opacity < 0.999:
        try:
            bsdf.inputs["Alpha"].default_value = float(opacity)
            if hasattr(mat, "surface_render_method"):
                mat.surface_render_method = "BLENDED"
            elif hasattr(mat, "blend_method"):
                mat.blend_method = "BLEND"
            if hasattr(mat, "use_backface_culling"):
                mat.use_backface_culling = False
        except Exception:
            traceback.print_exc()
    return mat


def floor_material(radius: float, gloss: float = 0.3):
    """Dark glossy floor that fades into the background with distance."""
    mat, nodes, links = _fresh_material("Nexus_Floor")
    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    clear = nodes.new("ShaderNodeBsdfTransparent")
    mix = nodes.new("ShaderNodeMixShader")
    coord = nodes.new("ShaderNodeTexCoord")
    length = nodes.new("ShaderNodeVectorMath")
    length.operation = "LENGTH"
    fade = nodes.new("ShaderNodeMapRange")
    fade.clamp = True
    fade.inputs["From Min"].default_value = radius * 0.35
    fade.inputs["From Max"].default_value = radius
    bsdf.inputs["Base Color"].default_value = (0.012, 0.015, 0.028, 1.0)
    bsdf.inputs["Roughness"].default_value = 1.0 - 0.7 * gloss          # 0 = matte ... 1 = mirror-like
    bsdf.inputs["Specular IOR Level"].default_value = 0.15 + 0.35 * gloss
    links.new(coord.outputs["Object"], length.inputs[0])
    links.new(length.outputs["Value"], fade.inputs["Value"])
    links.new(fade.outputs["Result"], mix.inputs["Fac"])
    links.new(bsdf.outputs[0], mix.inputs[1])
    links.new(clear.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], out.inputs["Surface"])
    return mat


# =============================================================================
# FRAME  (everything a layer builder needs)
# =============================================================================
class Frame:
    def __init__(self, pts, L, lz, is_grid, rx, ry, width, pad=0.0, zero=0.0):
        self.pts, self.L, self.lz, self.pad = pts, L, lz, pad
        self.zero = zero          # height of value 0 (0.0 = floor, unless the data crosses zero)
        self.is_grid, self.rx, self.ry, self.width = is_grid, rx, ry, width
        self.n = len(pts)
        self.h = np.clip(pts[:, 2] / max(lz, 1e-9), 0.0, 1.0)
        self.mat = None
        self._spacing = None
        self.occluders = []        # (lo, hi) arrays of opaque boxes; a label behind one would be hidden
        self.label_top = 0.0       # highest point reached by a label (the camera must frame it)

    def grid(self):
        return to_grid(self.pts, self.is_grid, self.width)

    def spacing(self) -> float:
        """Typical distance between neighbouring points in the X-Y plane (median nearest neighbour).
        Unlike pitch() this is right for points that lie along a line or in a few rows."""
        if self._spacing is None:
            xy = self.pts[:, :2]
            n = len(xy)
            q = xy if n <= 1500 else xy[np.random.default_rng(7).choice(n, 1500, replace=False)]
            best = np.empty(len(q))
            for i0 in range(0, len(q), 100):
                d = np.hypot(q[i0:i0 + 100, None, 0] - xy[None, :, 0], q[i0:i0 + 100, None, 1] - xy[None, :, 1])
                d[d < 1e-9] = np.inf                      # ignore the point itself and exact duplicates
                best[i0:i0 + 100] = d.min(axis=1)
            best = best[np.isfinite(best)]
            self._spacing = float(np.median(best)) if best.size else self.pitch()
        return self._spacing

    def pos(self, f):
        """Plot-box coordinate (X or Y) of a 0..1 axis fraction, inside the padding."""
        return self.pad + f * (self.L - 2 * self.pad)

    def pitch(self) -> float:
        span = self.L - 2 * self.pad
        if self.is_grid:
            return min(span / max(self.rx - 1, 1), span / max(self.ry - 1, 1))
        return span / math.sqrt(self.n)


# =============================================================================
# LAYER BUILDERS   (fr: Frame, col: Collection) -> list of objects
# =============================================================================
def build_surface(fr, col):
    g = fr.grid()
    if g is None:
        return []
    X, Y, Z = g
    ry, rx = Z.shape
    V = np.column_stack((X.ravel(), Y.ravel(), Z.ravel()))
    idx = np.arange(rx * ry).reshape(ry, rx)
    F = np.stack((idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]), -1).reshape(-1, 4)
    # occluder: the sheet as solid blocks (coarsened to about 6 400 blocks at most)
    k = max(1, int(math.ceil(math.sqrt((rx - 1) * (ry - 1) / 6400))))
    ii, jj = np.arange(0, ry - 1, k), np.arange(0, rx - 1, k)
    i2, j2 = np.minimum(ii + k, ry - 1), np.minimum(jj + k, rx - 1)
    top = np.array([[Z[a:b + 1, c:d + 1].max() for c, d in zip(jj, j2)] for a, b in zip(ii, i2)])
    fr.occluders.append((np.stack((X[np.ix_(ii, jj)], Y[np.ix_(ii, jj)], np.zeros_like(top)), -1).reshape(-1, 3),
                         np.stack((X[np.ix_(i2, j2)], Y[np.ix_(i2, j2)], top), -1).reshape(-1, 3)))
    return [make_object("Nexus_Surface", (V, F), col, fr.mat, fr.lz, smooth=True)]


def build_waterfall(fr, col):
    g = fr.grid()
    if g is None:
        return []
    X, Y, Z = g
    ry, rx = Z.shape
    top = np.stack((X, Y, Z), -1)
    base = top.copy()
    base[..., 2] = fr.zero
    eps = fr.L * 0.02                                            # occluder: each curtain segment as a thin wall
    zl = np.minimum(np.minimum(Z[:, :-1], Z[:, 1:]), fr.zero)
    zh = np.maximum(np.maximum(Z[:, :-1], Z[:, 1:]), fr.zero)
    fr.occluders.append((np.stack((X[:, :-1], Y[:, :-1] - eps, zl), -1).reshape(-1, 3),
                         np.stack((X[:, 1:], Y[:, 1:] + eps, zh), -1).reshape(-1, 3)))
    V = np.stack((top, base), axis=2).reshape(-1, 3)             # (row, col, top/base)
    a = ((np.arange(ry)[:, None] * rx + np.arange(rx - 1)[None, :]) * 2)
    F = np.stack((a, a + 1, a + 3, a + 2), -1).reshape(-1, 4)
    return [make_object("Nexus_Waterfall", (V, F), col, fr.mat, fr.lz)]


def build_scatter(fr, col):
    level = 2 if fr.n <= 600 else 1 if fr.n <= 6000 else 0
    radius = float(np.clip(fr.pitch() * 0.2, fr.L / 600, fr.L / 30))
    V, F, m = sphere_batch(fr.pts, radius, level)
    return [make_object("Nexus_Scatter", (V, F), col, fr.mat, fr.lz, np.repeat(fr.h, m), smooth=True)]


def build_bars(fr, col):
    hw = float(np.clip(fr.spacing() * 0.38, fr.L / 600, fr.L / 12))      # bars never touch their neighbours
    x, y, z = fr.pts.T
    zlo = np.minimum(z, fr.zero)
    zhi = np.maximum(np.maximum(z, fr.zero), zlo + fr.lz * 0.004)
    lo = np.column_stack((x - hw, y - hw, zlo))
    hi = np.column_stack((x + hw, y + hw, zhi))
    fr.occluders.append((lo, hi))
    return [make_object("Nexus_Bars", box_batch(lo, hi), col, fr.mat, fr.lz)]


def build_stems(fr, col):
    r = float(np.clip(fr.pitch() * 0.05, fr.L * 0.002, fr.L * 0.012))
    x, y, z = fr.pts.T
    base = np.column_stack((x, y, np.full_like(z, fr.zero)))
    stems = make_object("Nexus_Stems", segment_batch(base, fr.pts, r, 6), col, fr.mat, fr.lz, smooth=True)
    V, F, m = sphere_batch(fr.pts, r * 2.8, 1 if fr.n <= 6000 else 0)
    caps = make_object("Nexus_StemCaps", (V, F), col, fr.mat, fr.lz, np.repeat(fr.h, m), smooth=True)
    return [stems, caps]


def build_path(fr, col):
    r = fr.L * 0.0035
    return [make_object("Nexus_Path", polyline_tube(fr.pts, r, 8), col, fr.mat, fr.lz, smooth=True)]


def build_voxels(fr, col):
    pts = fr.pts
    res = int(np.clip(round(fr.n ** (1 / 3)) + 2, 4, 16))
    lo, span = pts.min(0), np.maximum(np.ptp(pts, axis=0), 1e-9)
    cell = np.clip((pts - lo) / span * res, 0, res - 1e-9).astype(int)
    keys, counts = np.unique(cell, axis=0, return_counts=True)
    size = span / res
    centers = lo + (keys + 0.5) * size
    half = size[None, :] * 0.5 * 0.88 * (0.55 + 0.45 * (counts / counts.max()))[:, None]
    V, F = box_batch(centers - half, centers + half)
    fr.occluders.append((centers - half, centers + half))
    heights = np.repeat(np.clip(centers[:, 2] / max(fr.lz, 1e-9), 0, 1), 8)
    return [make_object("Nexus_Voxels", (V, F), col, fr.mat, fr.lz, heights)]


BUILDERS = {"surface": build_surface, "waterfall": build_waterfall, "scatter": build_scatter,
            "bars": build_bars, "stems": build_stems, "path": build_path, "voxels": build_voxels}


# =============================================================================
# ANNOTATIONS - cage, axes, legend, value labels, stats
# =============================================================================
def build_cage(fr, col):
    L, lz = fr.L, fr.lz
    c = _CORNERS * np.array([L, L, lz])
    edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    geom = segment_batch([c[a] for a, _ in edges], [c[b] for _, b in edges], L * 0.0012, 4)
    mat = emission_material("Nexus_Cage", (0.75, 0.82, 1.0, 1.0), 0.55)
    return make_object("Nexus_Cage", geom, col, mat, lz)


def layout_rows(pos, widths, margin, rows):
    """Greedy label placement: assign each label (left to right) to the first row where
    it doesn't touch a neighbour. Returns a row index, or None if it cannot fit."""
    ends = [-math.inf] * rows
    out = [None] * len(pos)
    for i in sorted(range(len(pos)), key=lambda k: pos[k]):
        for r in range(rows):
            if pos[i] - widths[i] / 2 >= ends[r]:
                ends[r] = pos[i] + widths[i] / 2 + margin
                out[i] = r
                break
    return out


def build_axes(fr, axes, col):
    """Spines, tick marks, grid planes, tick labels and titles."""
    L, lz = fr.L, fr.lz
    size, gap, r = L * 0.040, L * 0.045, L * 0.0038
    z0 = L * 0.01
    cols = (("x", COLOR_X), ("y", COLOR_Y), ("z", COLOR_Z))
    mats = {k: emission_material(f"Nexus_Axis_{k}", c, 2.2) for k, c in cols}        # glowing spines
    txt = {k: emission_material(f"Nexus_Text_{k}", c, 1.0) for k, c in cols}         # label text
    mats["grid"] = emission_material("Nexus_Grid", COLOR_GRID, 0.35)
    mats["zero"] = emission_material("Nexus_Zero", (1.0, 1.0, 1.0, 1.0), 0.9)
    seg = {"x": [], "y": [], "z": [], "grid": []}

    seg["x"].append(((0, 0, 0), (L, 0, 0)))
    seg["y"].append(((0, 0, 0), (0, L, 0)))
    seg["z"].append(((0, L, 0), (0, L, lz)))
    seg["zero"] = []
    if fr.zero > 0:                                  # data crosses zero: mark the baseline
        c = [(0, 0, fr.zero), (L, 0, fr.zero), (L, L, fr.zero), (0, L, fr.zero)]
        seg["zero"] = [(c[i], c[(i + 1) % 4]) for i in range(4)]

    xt, yt, zt = axes[0].ticks(True), axes[1].ticks(True), axes[2].ticks()

    # X labels keep a constant, readable size; close neighbours move to extra rows
    xpos = [fr.pos(f) for f, _ in xt]
    rows = layout_rows(xpos, [len(t) * 0.62 * size for _, t in xt], size * 0.4, 3)
    row_h = size * 1.5
    for (f, text), cx, row in zip(xt, xpos, rows):
        depth = (row or 0) * row_h
        seg["x"].append(((cx, 0, 0), (cx, -gap * 0.6 - depth, 0)))
        seg["grid"].append(((cx, 0, 0), (cx, L, 0)))
        if row is not None:
            add_label(text, (cx, -gap - depth, z0), size, txt["x"], col, ay="BOTTOM", name="Tick_X")
    xrow = row_h * max((r for r in rows if r is not None), default=0)

    # Y labels: skip the ones that would overlap in depth (tick mark + grid line stay)
    ypos = [fr.pos(f) for f, _ in yt]
    ykeep = layout_rows(ypos, [size * 2.3] * len(yt), 0.0, 1)
    for (f, text), cy, keep in zip(yt, ypos, ykeep):
        seg["y"].append(((0, cy, 0), (-gap * 0.6, cy, 0)))
        seg["grid"].append(((0, cy, 0), (L, cy, 0)))
        if keep is not None:
            add_label(text, (-gap, cy, z0), size, txt["y"], col, ax="RIGHT", name="Tick_Y")
    for f, text in zt:
        cz = f * lz
        seg["z"].append(((0, L, cz), (-gap * 0.6, L, cz)))
        seg["grid"].append(((0, L, cz), (L, L, cz)))
        seg["grid"].append(((L, 0, cz), (L, L, cz)))
        if cz > size * 1.6:
            add_label(text, (-gap, L, cz), size, txt["z"], col, ax="RIGHT", ay="CENTER", name="Tick_Z")

    for key, items in seg.items():
        if items:
            p0, p1 = zip(*items)
            rad = r * {"grid": 0.3, "zero": 0.55}.get(key, 1.0)
            make_object(f"Nexus_Lines_{key}", segment_batch(p0, p1, rad, 4), col, mats[key], lz)

    ypad = max((len(t) for _, t in yt), default=3) * size * 0.62
    title = lambda a: a.name.upper()[:28]
    add_label(title(axes[0]), (L / 2, -gap * 3.4 - xrow - size * 1.8, z0), size * 1.4, txt["x"], col, name="Title_X")
    ytw = len(title(axes[1])) * 0.62 * size * 1.4
    add_label(title(axes[1]), (-(gap * 3.0 + ypad + ytw / 2), L / 2, z0), size * 1.4, txt["y"], col, name="Title_Y")
    add_label(title(axes[2]), (0, L, lz + gap), size * 1.4, txt["z"], col, name="Title_Z")


def build_legend(fr, axes, col, show_labels_caption=False):
    """Vertical colour bar (value -> colour) with tick labels and a stats block."""
    L, lz = fr.L, fr.lz
    size = L * 0.030
    x0, x1 = L * 1.10, L * 1.10 + L * 0.03
    steps = 48
    zs = np.linspace(0, lz, steps + 1)
    V = np.concatenate((np.column_stack((np.full(steps + 1, x0), np.zeros(steps + 1), zs)),
                        np.column_stack((np.full(steps + 1, x1), np.zeros(steps + 1), zs))))
    k = np.arange(steps)
    F = np.stack((k, k + steps + 1, k + steps + 2, k + 1), -1)
    make_object("Nexus_Colorbar", (V, F), col, fr.mat, lz)

    mat = emission_material("Nexus_Text", COLOR_TEXT, 1.0)
    az = axes[2]
    for f, text in az.ticks():
        add_label(text, (x1 + size * 0.6, 0, f * lz), size, mat, col, ax="LEFT", ay="CENTER", name="Legend_Tick")
    add_label(az.name.upper()[:28], (x0, 0, lz + size * 1.5), size * 1.2, mat, col, ax="LEFT", name="Legend_Title")

    stats = f"Point labels: {az.name[:20]}" if show_labels_caption else ""
    stats += ("\n" if stats else "") + f"n = {fr.n}"
    if az.kind == "number":
        stats += f"\n\u03bc = {fmt_value(az.true.mean())}\n\u03c3 = {fmt_value(az.true.std())}"
    if any(a.clipped.any() for a in axes):
        stats += "\n* clamped outlier (true value shown)"
    if az.mode == "SYMLOG":
        stats += "\nlog-like Z scale"
    add_label(stats, (x0, 0, lz + size * 4.0), size, mat, col, ax="LEFT", name="Legend_Stats")


def build_value_labels(fr, axes, col, mode="Z", max_labels=0, plates=True, aspect=16 / 9):
    """Labels + drop lines for the most important points, placed so that they can be read.
    Everything is tested from the REAL camera position, with perspective:
    - overlap: labels are compared as they appear on screen (nearer labels look bigger);
    - visibility: five sample points of the label plate (centre and corners) must have a clear line
      of sight to the camera, so no bar, voxel block, surface or waterfall ridge cuts the label;
    - if the natural spot (above / beside / below the point) fails the label is lifted into a free lane
      above the point and joined to it by a thin leader line.
    With 40 points or fewer (12 in X.Y.Z mode) every point is labelled even if that needs an overlap.
    mode "Z": Z value only (coloured like the Z axis, named in the legend); "XYZ": all coordinates."""
    pts, n = fr.pts, fr.n
    full = mode == "XYZ"
    size = fr.L * (0.022 if full else 0.028)
    always = n <= (12 if full else 40)
    rng = np.random.default_rng(42)
    centre = 1.0 - np.minimum(np.hypot(pts[:, 0] / fr.L - 0.5, pts[:, 1] / fr.L - 0.5) * 1.414, 1.0)
    importance = 0.6 * fr.h + 0.3 * centre + 0.1 * rng.random(n)
    limit = min(n, max_labels if max_labels > 0 else (100 if full else 300))
    order = np.argsort(-importance)[: n if always else max(limit * 20, 400)]

    pose = getattr(fr, "cam", None) or camera_pose(*base_bounds(fr), aspect=aspect)
    cam, fwd, right, up = pose["pos"], pose["fwd"], pose["right"], pose["up"]
    OLO = np.vstack([o[0] for o in fr.occluders]) if fr.occluders else None
    OHI = np.vstack([o[1] for o in fr.occluders]) if fr.occluders else None
    placed, leaders, top = [], [], 0.0             # placed: (u, v, half-width, half-height) in image-plane units

    def to_screen(c, w, h):
        d = c - cam
        depth = max(float(d @ fwd), 1e-6)
        return float(d @ right) / depth, float(d @ up) / depth, w / 2 / depth, h / 2 / depth

    def clash(c, w, h):
        u, v, hw, hh = to_screen(c, w, h)
        m = size * 0.2 / max(float((c - cam) @ fwd), 1e-6)
        return (u, v, hw, hh), any(abs(u - pu) < (hw + phw) * 0.9 + m and abs(v - pv) < (hh + phh) * 0.9 + m
                                   for pu, pv, phw, phh in placed)

    def blocked(c, w, h):
        """True if any of 5 sample points on the label plate has no clear line of sight to the camera."""
        if OLO is None:
            return False
        sp = np.array([c, c + right * w / 2 + up * h / 2, c - right * w / 2 + up * h / 2,
                       c + right * w / 2 - up * h / 2, c - right * w / 2 - up * h / 2])
        d = cam - sp                                                  # (5, 3): segment sample -> camera
        with np.errstate(divide="ignore", invalid="ignore"):
            t0 = (OLO[None] - sp[:, None]) / d[:, None]
            t1 = (OHI[None] - sp[:, None]) / d[:, None]
        tmin = np.minimum(t0, t1).max(axis=2)
        tmax = np.maximum(t0, t1).min(axis=2)
        hit = np.maximum(tmin, 0.0) <= np.minimum(tmax, 1.0)
        return bool(np.nan_to_num(hit).any())

    mat = emission_material("Nexus_Text" if full else "Nexus_Text_z", COLOR_TEXT if full else COLOR_Z, 1.0)
    drop = emission_material("Nexus_Drop", COLOR_GRID, 0.3)
    chosen, labels = [], []
    for i in order:
        if len(chosen) >= limit:
            break
        x, y, z = pts[i]
        text = ("\n".join(f"{a.name[:14]}: {a.label(i)}" for a in axes) if full else axes[2].label(i))
        lines = text.split("\n")
        w, h = max(len(t) for t in lines) * 0.66 * size, len(lines) * size * 1.25
        off, gap = size * 0.7, size * 0.5
        sgn = 1 if z >= fr.zero else -1
        ay_main = "BOTTOM" if sgn > 0 else "TOP"
        natural = {                                  # name -> (location, align_x, align_y, box centre)
            "above": ((x, y, z + off), "CENTER", "BOTTOM", np.array([x, y, z + off + h / 2])),
            "below": ((x, y, z - off), "CENTER", "TOP", np.array([x, y, z - off - h / 2])),
            "right": ((x + gap, y, z), "LEFT", "CENTER", np.array([x + gap + w / 2, y, z])),
            "left": ((x - gap, y, z), "RIGHT", "CENTER", np.array([x - gap - w / 2, y, z])),
        }
        pref = ("above", "right", "left", "below") if sgn > 0 else ("below", "right", "left", "above")
        cands = [natural[k] + (None,) for k in pref]
        for lane in (1, 2, 3):                       # lifted lanes, joined to the point by a leader line
            zc = z + sgn * (off + lane * h * 1.15)
            cands.append(((x, y, zc), "CENTER", ay_main, np.array([x, y, zc + sgn * h / 2]), (x, y, zc)))

        valid = [c for c in cands if c[3][2] - h / 2 >= -size * 0.3]       # never below the floor
        pick = None
        for loc, ax, ay, c, lead in valid:                                  # 1st choice: free AND visible
            sc, hit = clash(c, w, h)
            if not hit and not blocked(c, w, h):
                pick = (loc, ax, ay, sc, lead, c)
                break
        if pick is None and always:                                         # fallback: visible, even if overlapping
            for loc, ax, ay, c, lead in valid:
                if not blocked(c, w, h):
                    pick = (loc, ax, ay, clash(c, w, h)[0], lead, c)
                    break
            if pick is None and valid:
                loc, ax, ay, c, lead = valid[0]
                pick = (loc, ax, ay, clash(c, w, h)[0], lead, c)
        if pick is None:
            continue
        loc, ax, ay, sc, lead, c = pick
        placed.append(sc)
        chosen.append(int(i))
        labels.append((text, loc, ax, ay))
        top = max(top, c[2] + h / 2)
        if lead:
            leaders.append(((x, y, z), lead))

    fr.label_top = top
    sel = pts[chosen]
    base = sel.copy()
    base[:, 2] = fr.zero
    make_object("Nexus_DropLines", segment_batch(base, sel, fr.L * 0.0007, 4), col, drop, fr.lz)
    if leaders:
        p0, p1 = zip(*leaders)
        make_object("Nexus_LabelLeaders", segment_batch(p0, p1, fr.L * 0.0007, 4), col, drop, fr.lz)
    objs = [add_label(text, loc, size, mat, col, ax=ax, ay=ay, name="Value") for text, loc, ax, ay in labels]
    if plates:
        add_label_plates([o for o in objs if o is not None], col, size)
    return len(labels)


# =============================================================================
# STUDIO - world, floor, lights, camera, render settings
# =============================================================================
def build_world(scene):
    w = bpy.data.worlds.get("Nexus_World") or bpy.data.worlds.new("Nexus_World")
    _enable_nodes(w)
    nodes, links = w.node_tree.nodes, w.node_tree.links
    nodes.clear()
    out = nodes.new("ShaderNodeOutputWorld")
    mix = nodes.new("ShaderNodeMixShader")
    cam_bg, amb_bg = nodes.new("ShaderNodeBackground"), nodes.new("ShaderNodeBackground")
    path = nodes.new("ShaderNodeLightPath")
    coord = nodes.new("ShaderNodeTexCoord")
    sep = nodes.new("ShaderNodeSeparateXYZ")
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.040, 0.050, 0.085, 1.0)     # horizon (bottom)
    ramp.color_ramp.elements[1].color = (0.003, 0.004, 0.010, 1.0)     # zenith (top)
    amb_bg.inputs["Color"].default_value = (0.45, 0.55, 0.85, 1.0)
    amb_bg.inputs["Strength"].default_value = 0.05
    links.new(coord.outputs["Window"], sep.inputs[0])
    links.new(sep.outputs["Y"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], cam_bg.inputs["Color"])
    links.new(path.outputs["Is Camera Ray"], mix.inputs["Fac"])
    links.new(amb_bg.outputs[0], mix.inputs[1])
    links.new(cam_bg.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], out.inputs["Surface"])
    scene.world = w


def build_floor(center, L, col, gloss=0.3):
    s = L * 8
    V = np.array([(-s, -s, 0), (s, -s, 0), (s, s, 0), (-s, s, 0)], float)
    F = np.array([(0, 1, 2, 3)])
    obj = make_object("Nexus_Floor", (V, F), col, floor_material(L * 3.2, gloss), 1.0)
    obj.location = (center[0], center[1], -L * 0.004)
    return obj


def build_lights(center, size, col):
    c = mathutils.Vector(center)
    rigs = (("Key", (1.1, -1.0, 1.3), 110, 0.55, (1.00, 0.96, 0.90)),
            ("Fill", (-0.9, 0.9, 1.1), 35, 0.80, (0.70, 0.80, 1.00)),
            ("Rim", (0.1, 1.5, 0.9), 60, 0.40, (0.80, 0.90, 1.00)))
    for name, off, power, scale, color in rigs:
        data = bpy.data.lights.new(f"Nexus_{name}", "AREA")
        data.shape, data.size = "DISK", size * scale
        data.energy, data.color = power * size ** 2, color
        obj = bpy.data.objects.new(f"Nexus_{name}", data)
        try:
            obj.visible_camera = False          # the light panels themselves never show in the picture
            if name != "Key":
                obj.visible_glossy = False      # and fill / rim do not mirror in the floor (no white hot spot)
        except Exception:
            pass
        obj.location = c + mathutils.Vector(off) * size
        obj.rotation_euler = (c - obj.location).to_track_quat("-Z", "Y").to_euler()
        col.objects.link(obj)


def camera_pose(lo, hi, aspect=16 / 9, lens=50.0, margin=1.06, azimuth=None, elevation=None) -> dict:
    """Where the camera must stand so that the box lo..hi fills the frame (pure geometry)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    centre = (lo + hi) / 2
    to_cam, fwd, right, up = view_basis(azimuth, elevation)
    th = 18.0 / lens if aspect >= 1 else 18.0 * aspect / lens
    tv = th / aspect
    corners = lo + _CORNERS * (hi - lo) - centre
    u, v, f = corners @ right, corners @ up, corners @ fwd
    dist = float(max(np.max(np.abs(u) * margin / th - f), np.max(np.abs(v) * margin / tv - f)))
    return {"pos": centre + to_cam * dist, "dist": dist, "to_cam": to_cam, "fwd": fwd, "right": right,
            "up": up, "centre": centre}


def frame_camera(scene, lo, hi, col, azimuth=None, elevation=None, lens=50.0, margin=1.06):
    """Place a perspective camera so the whole bounding box fits the frame."""
    aspect = scene.render.resolution_x / max(scene.render.resolution_y, 1)
    pose = camera_pose(lo, hi, aspect, lens, margin, azimuth, elevation)
    centre, to_cam, fwd, dist = pose["centre"], pose["to_cam"], pose["fwd"], pose["dist"]

    data = bpy.data.cameras.new("Nexus_Cam")
    data.lens, data.sensor_fit = lens, "AUTO"
    data.clip_start, data.clip_end = dist * 0.02, dist * 8
    cam = bpy.data.objects.new("Nexus_Cam", data)
    cam.location = centre + to_cam * dist
    cam.rotation_euler = mathutils.Vector(fwd * dist).to_track_quat("-Z", "Y").to_euler()
    col.objects.link(cam)
    scene.camera = cam


def configure_render(scene, samples=128):
    for engine in ("CYCLES", "BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        try:
            scene.render.engine = engine
            break
        except TypeError:
            continue
    r = scene.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = 1920, 1080, 100
    r.film_transparent = False
    r.image_settings.file_format, r.image_settings.color_mode = "PNG", "RGB"
    try:
        r.image_settings.color_depth = "8"
        scene.display_settings.display_device = "sRGB"
    except Exception:
        pass
    try:
        scene.view_settings.view_transform = "Standard"      # faithful colour-map colours
        scene.view_settings.look = "None"
    except Exception:
        pass
    cyc = getattr(scene, "cycles", None)
    if cyc and scene.render.engine == "CYCLES":
        cyc.samples, cyc.use_adaptive_sampling, cyc.use_denoising = samples, True, True


def focus_viewport() -> None:
    """Material-preview shading with scene world/lights, looking through the camera."""
    try:
        for area in bpy.context.screen.areas:
            if area.type == "VIEW_3D":
                sp = area.spaces.active
                sp.shading.type = "MATERIAL"
                sp.shading.use_scene_lights = True
                sp.shading.use_scene_world = True
                sp.region_3d.view_perspective = "CAMERA"
    except Exception:
        pass


def make_labels_face_camera(scene) -> int:
    """Billboard every text label: a Track-To constraint keeps it facing the render camera."""
    cam, count = scene.camera, 0
    if cam is None:
        return 0
    for name in (COL_GRAPH, COL_AXES):
        col = bpy.data.collections.get(name)
        for obj in (col.objects if col else ()):
            if obj.type == "FONT":
                c = obj.constraints.new("TRACK_TO")
                c.target, c.track_axis, c.up_axis = cam, "TRACK_Z", "UP_Y"
                count += 1
    return count


def base_bounds(fr):
    """Annotated bounding box that the camera has to frame (labels may enlarge it)."""
    L, lz = fr.L, fr.lz
    return (-0.48 * L, -0.26 * L, -0.02 * L), (1.38 * L, L, max(lz + 0.22 * L, fr.label_top + 0.04 * L))


def build_studio(scene, fr, gloss=0.3, azimuth=None, elevation=None):
    col = get_col(COL_STUDIO)
    L, lz = fr.L, fr.lz
    centre = (L / 2, L / 2, lz / 2)
    build_world(scene)
    build_floor(centre, L, col, gloss)
    build_lights(centre, math.sqrt(2 * L * L + lz * lz), col)
    configure_render(scene)
    frame_camera(scene, *base_bounds(fr), col, azimuth=azimuth, elevation=elevation)
    focus_viewport()


# =============================================================================
# PIPELINE
# =============================================================================
def layout_size(n: int) -> float:
    """Edge length of the plot box; grows gently with point count."""
    return float(np.clip(12.0 + math.sqrt(n) * 0.45 + (n // 100) * 1.2, 10.0, 140.0))


def environment_info() -> dict:
    return {"blender": bpy.app.version_string, "python": platform.python_version(),
            "numpy": np.__version__, "platform": platform.platform(),
            "processor": platform.processor() or platform.machine()}


GRID_LAYERS = {"surface", "waterfall"}


def check_consistency(auto: bool, layers: list, profile, is_grid: bool, fell_back: bool) -> dict:
    """Internal self-consistency check (NOT an external correctness / accuracy test).
    PASS = rendered layer is the highest-scoring one and every layer's preconditions hold."""
    msgs, status = [], "PASS"

    def raise_to(level):
        nonlocal status
        if {"PASS": 0, "N/A": 0, "WARN": 1, "FAIL": 2}[level] > {"PASS": 0, "N/A": 0, "WARN": 1, "FAIL": 2}[status]:
            status = level

    if not auto:
        status = "N/A"
        msgs.append("Manual mode: layers were chosen by the user, no profiler decision to verify.")
    if profile:
        top = max(profile["scores"], key=profile["scores"].get)
        if fell_back:
            raise_to("WARN")
            msgs.append(f"Selected '{profile['winner']}' produced no geometry; fell back to 'scatter'.")
        elif layers != [top]:
            raise_to("FAIL")
            msgs.append(f"Rendered {layers} but the highest-scoring type is '{top}'.")
        else:
            msgs.append(f"Rendered type '{top}' matches the highest-scoring type.")
        if profile["winner"] in GRID_LAYERS and not is_grid:
            raise_to("FAIL")
            msgs.append(f"'{profile['winner']}' was selected but the data fails the grid-regularity test.")
    for g in GRID_LAYERS & set(layers):
        if not is_grid:
            raise_to("WARN")
            msgs.append(f"'{g}' is shown although the data does not form a regular grid (values are resampled).")
    if status == "N/A" and any(m.startswith("'") for m in msgs):
        status = "WARN"
    return {"status": status, "messages": msgs}


def run_pipeline(scene, s, force_auto=None, force_layers=None, record=True) -> dict:
    """load -> normalise -> (profile) -> build scene -> report. One pass, nothing computed twice.
    force_auto / force_layers let the benchmark re-run the same decision in manual mode."""
    clock = time.perf_counter
    T = {}
    t_start = t = clock()

    def lap(name):
        nonlocal t
        now = clock()
        T[name] = now - t
        t = now

    steps = []                                   # chronological execution log: (seconds since start, text)

    def step(msg):
        steps.append((clock() - t_start, msg))

    np.random.seed(42)
    auto = s.auto_mode if force_auto is None else force_auto
    path = bpy.path.abspath(s.csv_path) if s.csv_path else ""
    if not path or not os.path.isfile(path):
        raise NexusError("CSV file not found - pick a valid file first.")
    header, rows_all = read_csv(path)
    with open(path, "rb") as fh_:
        sha = hashlib.sha256(fh_.read()).hexdigest()
    rows = rows_all[:s.row_limit] if s.row_limit > 0 else rows_all
    if len(rows) < 2 or len(header) < 2:
        raise NexusError("The CSV needs at least 2 columns and 2 data rows.")
    lap("load")
    step(f"Read '{os.path.basename(path)}' (encoding {CSV_META.get('encoding', '?')}, delimiter "
         f"'{CSV_META.get('delimiter', '?')}'): {len(rows_all)} records, {len(header)} columns.")
    if len(rows) < len(rows_all):
        step(f"Row Limit {s.row_limit}: only the first {len(rows)} records are processed.")

    idx = resolve_columns(header, rows, (s.target_x, s.target_y, s.target_z))
    axes = [Axis(header[i], [r[i] if i < len(r) else None for r in rows], s.outliers) for i in idx]
    n = len(rows)
    L = layout_size(n)
    lz = L * s.z_scale
    if s.grid_width >= 2:
        is_grid, rx, ry = True, int(s.grid_width), max(n // int(s.grid_width), 1)
    else:
        is_grid, rx, ry = detect_grid(axes[0].norm, axes[1].norm)
    lap("prepare")
    step(f"Columns: X = '{axes[0].name}', Y = '{axes[1].name}', Z = '{axes[2].name}'.")
    for a, nm in zip(axes, "XYZ"):
        step(f"{nm} '{a.name}': type {a.kind}, {a.missing} missing, {a.invalid} invalid, "
             f"{a.unique} distinct values, outlier policy {a.mode}{' (automatic)' if a.requested == 'AUTO' else ''}, {int(a.clipped.sum())} clamped; "
             f"range {a.fmt(a.lo)} .. {a.fmt(a.hi)}.")
    step(f"Grid test: {'regular lattice ' + str(rx) + ' x ' + str(ry) if is_grid else 'not a regular lattice'}"
         f"{' (forced by Grid Width Override)' if s.grid_width >= 2 else ''}.")

    # ---- choose layers (profiling is skipped entirely in manual mode) --------
    profile = None
    if auto:
        profile = profile_dataset(*axes)
    lap("profile")
    if profile:
        step(f"Profiler: {len(profile['rules'])} rule evaluations; winner '{profile['winner']}' "
             f"({profile['compat'][profile['winner']] * 100:.1f} % normalised), runner-up '{profile['runner_up']}' "
             f"({profile['compat'][profile['runner_up']] * 100:.1f} %).")
    else:
        step("Profiler skipped (Manual mode): layers chosen by the user.")
    if force_layers:
        layers = list(force_layers)
    elif auto:
        layers = [profile["winner"]]
        for layer, prop in LAYER_PROP.items():
            setattr(s, prop, layer == profile["winner"])
    else:
        layers = [g for g in LAYERS if getattr(s, LAYER_PROP[g])] or ["scatter"]

    # ---- series order: the nearest series must not hide the others (waterfall), so the categories of the Y axis are
    #      sorted by value; the front of the picture is the low-Y side for the camera angles the panel allows.
    order_mode = s.category_order
    if order_mode == "AUTO":
        order_mode = "ASC" if "waterfall" in layers else "FILE"
    if order_mode in ("ASC", "DESC") and axes[1].kind == "category" and axes[1].cats and len(axes[1].cats) > 1:
        front_low_y = math.cos(math.radians(s.camera_azimuth)) > 0
        reorder_categories(axes[1], series_order(axes[1], axes[2], order_mode == "ASC", front_low_y))
        step(f"Series order: categories of '{axes[1].name}' sorted by mean {axes[2].name}, "
             f"{'smallest' if order_mode == 'ASC' else 'largest'} in front of the camera.")

    # Bars, stems, markers and voxels are inset from the axes so they never sit on
    # top of them; continuous surfaces stay flush with the plot box.
    pad = 0.0 if set(layers) <= GRID_LAYERS else L * 0.08
    pts = np.column_stack((pad + axes[0].norm * (L - 2 * pad),
                           pad + axes[1].norm * (L - 2 * pad),
                           axes[2].norm * lz))

    # ---- geometry --------------------------------------------------------------
    remove_default_startup_objects(scene)
    reset_scene()
    graph_col, axes_col = get_col(COL_GRAPH), get_col(COL_AXES)
    az = axes[2]
    zero = float(az.frac(0.0)) * lz if az.kind == "number" and az.lo < 0 < az.hi else 0.0
    fr = Frame(pts, L, lz, is_grid, rx, ry, int(s.grid_width) if s.grid_width >= 2 else 0, pad, zero)
    fr.mat = data_material(s.layer_opacity)
    built, fell_back = [], False
    for layer in layers:
        t_layer = clock()
        try:
            objs = [o for o in BUILDERS[layer](fr, graph_col) if o]
            built += objs
            verts = sum(len(getattr(getattr(o, "data", None), "vertices", ())) for o in objs)
            step(f"Layer '{layer}': {len(objs)} object(s), {verts} vertices ({clock() - t_layer:.3f} s)"
                 f"{'; zero baseline at height ' + format(zero, '.2f') if zero > 0 else ''}.")
        except Exception:
            traceback.print_exc()
            step(f"Layer '{layer}' FAILED (see console traceback).")
    if not built:
        log("Selected layer produced no geometry - falling back to Scatter.")
        built = [o for o in build_scatter(fr, graph_col) if o]
        layers, fell_back = ["scatter"], True
        step("No geometry from the selected layer: fell back to 'scatter'.")
    lap("geometry")

    # ---- annotations -------------------------------------------------------------
    if s.show_crosshairs:
        fr.cam = camera_pose(*base_bounds(fr), aspect=scene.render.resolution_x / max(scene.render.resolution_y, 1),
                             azimuth=s.camera_azimuth, elevation=s.camera_elevation)
        placed = build_value_labels(fr, axes, graph_col, s.label_mode, s.label_limit, s.label_plates)
        skipped = "" if placed >= n else f"; {n - placed} skipped (would overlap another label, or limit reached)"
        step(f"Value labels ({s.label_mode}): {placed} placed for {n} points{skipped}.")
    if s.show_cage:
        build_cage(fr, graph_col)
        step("Bounding cage built.")
    if s.show_metadata:
        build_axes(fr, axes, axes_col)
        build_legend(fr, axes, axes_col, s.show_crosshairs and s.label_mode == "Z")
        step("Axes, tick marks, grid planes, titles and colour-bar legend built "
             f"(X ticks {len(axes[0].ticks(True))}, Y ticks {len(axes[1].ticks(True))}, Z ticks {len(axes[2].ticks())}).")
    lap("annotations")
    build_studio(scene, fr, s.floor_gloss, s.camera_azimuth, s.camera_elevation)
    step("Studio built: world, floor, 3-point area lights, camera framed on the annotated bounding box.")
    if s.labels_face_camera:
        step(f"{make_labels_face_camera(scene)} text labels set to face the camera (Track To constraint).")
    lap("studio")
    T["total"] = clock() - t_start          # scene ready; report writing below is not counted

    # ---- report ---------------------------------------------------------------------
    m = profile["metrics"] if profile else {}
    cons = check_consistency(auto, layers, profile, is_grid, fell_back)
    step(f"Consistency check: {cons['status']}.")
    warnings_ = []
    if len(rows) < len(rows_all):
        warnings_.append(f"Row limit: processed {len(rows)} of {len(rows_all)} rows.")
    for a, nm in zip(axes, "XYZ"):
        if a.missing + a.invalid:
            warnings_.append(f"{nm} '{a.name}': {a.missing} missing, {a.invalid} invalid values (filled from neighbours).")
        if a.clipped.any():
            warnings_.append(f"{nm} '{a.name}': {int(a.clipped.sum())} outliers clamped (labels show true values).")
    if cons["status"] in ("WARN", "FAIL"):
        warnings_ += [m for m in cons["messages"] if not m.startswith("Manual mode")][-2:]
    if profile and profile.get("confidence") == "ambiguous":
        mg = (profile["compat"][profile["winner"]] - profile["compat"][profile["runner_up"]]) * 100
        warnings_.append(f"Ambiguous decision (margin {mg:.1f} pp): {profile['winner']} and "
                         f"{', '.join(profile['alternatives'] or [profile['runner_up']])} are both defensible; try them in Manual mode.")

    report = {
        "csv": os.path.basename(path), "path": path, "rows_total": len(rows_all), "rows": n,
        "mode": "AUTOMATIC" if auto else "MANUAL", "layers": layers,
        "columns": [a.name for a in axes],
        "axes": [{"name": a.name, "kind": a.kind, "missing": a.missing, "invalid": a.invalid,
                  "valid_pct": round(a.valid_pct, 2), "unique": a.unique, "clamped": int(a.clipped.sum()),
                  "mode": a.mode} for a in axes],
        "timing": {k: round(v, 5) for k, v in T.items()}, "seconds": round(T["total"], 4),
        "steps": [(round(a, 4), m) for a, m in steps],
        "rule_trace": [{"id": r["id"], "cond": r["cond"], "fired": r["fired"],
                        "changes": [(g, round(o, 4), round(v, 4)) for g, o, v in r["changes"]]}
                       for r in (profile["rules"] if profile else [])],
        "shaped": profile["shaped"] if profile else {},
        "is_grid": bool(is_grid), "grid": [int(rx), int(ry)],
        "scores": {k: round(v, 4) for k, v in profile["scores"].items()} if profile else {},
        "compat": {k: round(v, 4) for k, v in profile["compat"].items()} if profile else {},
        "reason": profile["reason"] if profile else "", "trace": profile["trace"] if profile else [],
        "winner": profile["winner"] if profile else "", "runner_up": profile["runner_up"] if profile else "",
        "entropy": round(m.get("entropy", 0.0), 4), "correlation": round(m.get("correlation", 0.0), 4),
        "r2": round(m.get("r2", 0.0), 4), "density": round(m.get("density", 0.0), 4),
        "consistency": cons, "warnings": warnings_, "env": environment_info(),
        "ruleset": (profile or {}).get("ruleset", RULESET), "ruleset_version": RULESET_VERSIONS.get(RULESET, "?"),
        "confidence": (profile or {}).get("confidence", ""), "alternatives": (profile or {}).get("alternatives", []),
        "descriptors": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in ((profile or {}).get("descriptors") or {}).items()
                        if k != "kinds"},
        "sha256": sha,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    if record:
        IO_NOTES.clear()
        report["log"] = append_run_log(path, report)
        report["warnings"] += list(IO_NOTES)
        report["files"] = [f"run log: {report['log']}"] if report["log"] else []
        text = format_report(report)
        report["text_path"] = save_report_text(path, text)
        scene["nexus_report"] = json.dumps(report)
        scene["nexus_report_text"] = text
        write_text_block(text)
        print(text)
    return report


# -----------------------------------------------------------------------------
# REPORTING: decision report, run log, benchmark
# -----------------------------------------------------------------------------
def format_report(r: dict) -> str:
    """Plain-text decision report (also what 'Copy Report' puts on the clipboard)."""
    bar = "=" * 66
    out = [bar, " NEXUS ENGINE - DECISION REPORT", bar,
           f" Generated : {r['timestamp']}",
           f" Dataset   : {r['csv']}   (SHA-256 {r['sha256'][:16]}...)",
           f" Rule set  : {r['ruleset']} {r['ruleset_version']}",
           f" Records   : {r['rows']} processed of {r['rows_total']} in file",
           f" Columns   : X = {r['columns'][0]}   Y = {r['columns'][1]}   Z = {r['columns'][2]}",
           f" Mode      : {r['mode']}   ->   layer(s): {', '.join(r['layers'])}", "",
           " DATA QUALITY", f" {'axis':<5}{'column':<20}{'type':<10}{'missing':>8}{'invalid':>9}{'valid %':>9}{'unique':>8}{'clamped':>9}"]
    for nm, a in zip("XYZ", r["axes"]):
        out.append(f" {nm:<5}{a['name'][:19]:<20}{a['kind']:<10}{a['missing']:>8}{a['invalid']:>9}"
                   f"{a['valid_pct']:>9.1f}{a['unique']:>8}{a['clamped']:>9}")
    out += ["", " EXECUTION LOG (chronological; seconds since Execute Engine)"]
    out += [f"   +{t:7.3f}s  {m}" for t, m in r["steps"]]
    if r["scores"]:
        gx, gy = r["grid"]
        out += ["", " STATISTICAL DESCRIPTORS",
                f"   Shannon entropy (mean of X,Y,Z, normalised) : {r['entropy']:.4f}",
                f"   |Pearson r| between X and Y                  : {r['correlation']:.4f}",
                f"   Spatial proximity factor (heuristic)         : {r['density']:.4f}",
                f"   R-squared of linear fit Z ~ X                : {r['r2']:.4f}",
                f"   Regular grid                                 : {'yes (%d x %d)' % (gx, gy) if r['is_grid'] else 'no'}"]
        d = r.get("descriptors") or {}
        if d:
            rough = d.get("roughness")
            out += [f"   Lattice smoothness / roughness               : {d['smooth']:.3f} / {'-' if rough is None else format(rough, '.3f')}",
                    f"   Series strength (ordered axis, few series)   : {d['series']:.3f} {('(axis ' + d['series_axis'] + ')') if d['series_axis'] else ''}",
                    f"   Record-order continuity (trajectory)         : {d['continuity']:.3f}",
                    f"   Z predictable from X-Y neighbours (R2)       : {d['zpred']:.3f}",
                    f"   Points per occupied 8x8x8 cell               : {d['ppc']:.2f}",
                    f"   Axis types (X, Y, Z)                         : {', '.join(r['axes'][i]['kind'] for i in range(3))}"]
        out += [
                "", f" COMPATIBILITY SCORES (rule-based; softmax T = {SOFTMAX_T}; NOT calibrated probabilities)",
                f"   {'rank':<6}{'type':<12}{'raw score':>10}{'normalised':>13}"]
        for i, (g, v) in enumerate(sorted(r["scores"].items(), key=lambda kv: kv[1], reverse=True), 1):
            mark = "  <== selected" if g == r["winner"] else ""
            out.append(f"   {i:<6}{g:<12}{v:>10.4f}{r['compat'][g] * 100:>12.1f}%{mark}")
        margin = (r["compat"][r["winner"]] - r["compat"][r["runner_up"]]) * 100
        out += ["", " DECISION", f"   {r['reason']}", f"   Margin to runner-up (normalised): {margin:.1f} percentage points"]
        if r.get("confidence"):
            out.append(f"   Confidence: {r['confidence']}" + (f"; also defensible: {', '.join(r['alternatives'])}" if r.get("alternatives") else ""))
        w, ru = r["winner"], r["runner_up"]
        out.append(f"   Rules that set or changed the score of '{w}': {', '.join(r['shaped'].get(w, [])) or 'none'}")
        out.append(f"   Rules that set or changed the score of '{ru}': {', '.join(r['shaped'].get(ru, [])) or 'none'}")
        out += ["", " RULE EVALUATION (every rule: condition with its actual values, whether it applied, score changes)"]
        for rt in r["rule_trace"]:
            out.append(f"   [{rt['id']:<4}] {'APPLIED' if rt['fired'] else 'no     '} {rt['cond']}")
            for g, o, v in rt["changes"]:
                out.append(f"                  {g:<10}{o:.4f} -> {v:.4f}")
    else:
        out += ["", " Manual mode: the profiler is skipped, no compatibility scores were computed."]
    c = r["consistency"]
    out += ["", " CONSISTENCY CHECK (internal self-consistency only; not an external accuracy test)",
            f"   Status: {c['status']}"] + [f"     - {m}" for m in c["messages"]]
    if r["warnings"]:
        out += ["", " NOTICES"] + [f"   ! {w}" for w in r["warnings"]]
    if r.get("files"):
        out += ["", " FILES"] + [f"   {f}" for f in r["files"]]
    t = r["timing"]
    out += ["", " TIMING (s, from Execute Engine to finished scene; final F12 render NOT included)",
            f"   load {t['load']:.4f} | prepare {t['prepare']:.4f} | profile {t['profile']:.4f} | geometry {t['geometry']:.4f}"
            f" | annotations {t['annotations']:.4f} | studio {t['studio']:.4f}",
            f"   TOTAL {t['total']:.4f}", "",
            f" Environment: Blender {r['env']['blender']}, Python {r['env']['python']}, NumPy {r['env']['numpy']}",
            f"              {r['env']['platform']} / {r['env']['processor']}", bar]
    return "\n".join(out)


def _log_dir(csv_path: str) -> str:
    folder = os.path.dirname(csv_path) or bpy.app.tempdir
    return folder if os.access(folder, os.W_OK) else bpy.app.tempdir


def save_report_text(csv_path: str, text: str) -> str:
    name = "nexus_report_" + os.path.splitext(os.path.basename(csv_path))[0] + ".txt"
    for p in (os.path.join(_log_dir(csv_path), name), os.path.join(bpy.app.tempdir, name)):
        try:
            with open(p, "w", encoding="utf-8") as f:
                f.write(text)
            return p
        except OSError as e:
            log(f"Report file skipped ({p}): {e}")
    return ""


def plain_text_view(space) -> None:
    """The report is prose, not Python: switch off syntax colouring in the Text Editor."""
    space.show_syntax_highlight = False
    space.show_line_numbers = False
    space.show_word_wrap = False


def write_text_block(text: str) -> None:
    """Keep the latest report in a Text datablock (open it in the Text Editor)."""
    blk = bpy.data.texts.get("Nexus_Report") or bpy.data.texts.new("Nexus_Report")
    blk.clear()
    blk.write(text)
    try:
        for win in bpy.context.window_manager.windows:
            for area in win.screen.areas:
                if area.type == "TEXT_EDITOR" and area.spaces.active.text == blk:
                    plain_text_view(area.spaces.active)
    except Exception:
        pass


RUN_COLUMNS = ["timestamp", "csv", "mode", "rows_total", "rows_processed", "outliers", "x", "y", "z", "layers", "entropy",
               "correlation", "proximity", "r2", "is_grid", "scores_json", "compat_json", "consistency",
               "t_load", "t_prepare", "t_profile", "t_geometry", "t_annotations", "t_studio", "t_total",
               "blender", "python", "platform", "ruleset", "confidence", "margin_pp", "sha256"]


def _run_row(r: dict) -> list:
    t = r["timing"]
    return [r["timestamp"], r["csv"], r["mode"], r["rows_total"], r["rows"], "/".join(a["mode"] for a in r["axes"]),
            *r["columns"], "+".join(r["layers"]),
            r["entropy"], r["correlation"], r["density"], r["r2"], int(r["is_grid"]),
            json.dumps(r["scores"]), json.dumps(r["compat"]), r["consistency"]["status"],
            t["load"], t["prepare"], t["profile"], t["geometry"], t["annotations"], t["studio"], t["total"],
            r["env"]["blender"], r["env"]["python"], r["env"]["platform"],
            r.get("ruleset", ""), r.get("confidence", ""),
            round((r["compat"][r["winner"]] - r["compat"][r["runner_up"]]) * 100, 2) if r.get("compat") else "",
            r.get("sha256", "")]


def _append_csv(path: str, header: list, rows: list) -> str:
    """Append rows to a CSV. If the target cannot be written (locked by Excel, read-only folder) the rows
    go to Blender's temp folder instead and the report says so."""
    for target, fallback in ((path, False), (os.path.join(bpy.app.tempdir, os.path.basename(path)), True)):
        try:
            stem, ext = os.path.splitext(target)
            while os.path.exists(target):                  # an older file with a different column layout stays untouched
                with open(target, newline="", encoding="utf-8") as fh:
                    if next(csv.reader(fh), None) == [str(h) for h in header]:
                        break
                stem += "_v2" if not stem.endswith("_v2") else "x"
                target = stem + ext
            new = not os.path.exists(target)
            with open(target, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(header)
                w.writerows(rows)
            if fallback:
                IO_NOTES.append(f"{os.path.basename(path)} could not be written to its folder (open in Excel? "
                                f"read-only?); written to {target} instead.")
            return target
        except OSError as e:
            log(f"Log skipped ({target}): {e}")
    IO_NOTES.append(f"{os.path.basename(path)} was NOT written anywhere (see the system console).")
    return ""


def append_run_log(csv_path: str, r: dict) -> str:
    """One row per normal run -> nexus_run_log.csv (the source for the dataset / results tables)."""
    return _append_csv(os.path.join(_log_dir(csv_path), "nexus_run_log_v3.csv"), RUN_COLUMNS, [_run_row(r)])


PHASES = ("load", "prepare", "profile", "geometry", "annotations", "studio", "total")


def _mean_sd(values) -> tuple:
    a = np.asarray(values, float)
    return float(a.mean()), float(a.std(ddof=1)) if a.size > 1 else 0.0


def run_benchmark(scene, s, repeats: int) -> dict:
    """Automatic vs Manual timing on the SAME data and the SAME visualization type.
    Protocol: one discarded warm-up per mode, then `repeats` interleaved timed runs per mode,
    reported as mean +/- sample standard deviation. The decision is made once (auto) and the manual
    runs re-use that layer, so only the profiling cost differs."""
    saved = {p: getattr(s, p) for p in ("auto_mode", *LAYER_PROP.values())}
    try:
        ref = run_pipeline(scene, s, force_auto=True, record=False)             # decision + auto warm-up
        layers = ref["layers"]
        run_pipeline(scene, s, force_auto=False, force_layers=layers, record=False)   # manual warm-up
        runs = {"AUTOMATIC": [], "MANUAL": []}
        for _ in range(repeats):
            runs["AUTOMATIC"].append(run_pipeline(scene, s, force_auto=True, record=False))
            runs["MANUAL"].append(run_pipeline(scene, s, force_auto=False, force_layers=layers, record=False))
    finally:
        for k, v in saved.items():
            setattr(s, k, v)
    run_pipeline(scene, s, record=True)                                          # leave the scene in the user's state

    summary = {"csv": ref["csv"], "rows": ref["rows"], "rows_total": ref["rows_total"], "layers": layers,
               "repeats": repeats, "env": ref["env"], "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
               "modes": {}}
    for mode, rs in runs.items():
        summary["modes"][mode] = {ph: _mean_sd([r["timing"][ph] for r in rs]) for ph in PHASES}
    a, m = summary["modes"]["AUTOMATIC"]["total"][0], summary["modes"]["MANUAL"]["total"][0]
    summary["overhead_s"] = a - m
    summary["overhead_pct"] = 100.0 * (a - m) / m if m > 0 else 0.0

    folder = _log_dir(ref["path"])
    IO_NOTES.clear()
    f_runs = _append_csv(os.path.join(folder, "nexus_benchmark_runs.csv"),
                ["timestamp", "csv", "mode", "run", "rows_processed", "layers"] + [f"t_{p}" for p in PHASES],
                [[r["timestamp"], r["csv"], mode, i + 1, r["rows"], "+".join(layers)] + [r["timing"][p] for p in PHASES]
                 for mode, rs in runs.items() for i, r in enumerate(rs)])
    f_sum = _append_csv(os.path.join(folder, "nexus_benchmark_summary.csv"),
                ["timestamp", "csv", "mode", "repeats", "rows_processed", "layers"] +
                [f"{p}_{k}" for p in PHASES for k in ("mean", "sd")] + ["blender", "python", "platform"],
                [[summary["timestamp"], summary["csv"], mode, repeats, summary["rows"], "+".join(layers)] +
                 [round(v, 5) for p in PHASES for v in vals[p]] +
                 [summary["env"]["blender"], summary["env"]["python"], summary["env"]["platform"]]
                 for mode, vals in summary["modes"].items()])
    summary["files"] = [f for f in (f_runs, f_sum) if f]
    summary["notes"] = list(IO_NOTES)
    if ref["rows"] != ref["rows_total"]:
        summary["notes"].append(f"Row Limit is active: only {ref['rows']} of {ref['rows_total']} records were timed. Set Row Limit to 0 for a valid benchmark.")
    if repeats < 10:
        summary["notes"].append(f"Only {repeats} timed runs per mode; use at least 10 for a meaningful standard deviation.")
    if str(getattr(s, "outliers", "")) == "SYMLOG":
        summary["notes"].append("Outliers is Log-like; the manuscript protocol uses Linear or Automatic.")
    summary["text"] = format_benchmark(summary)
    scene["nexus_bench"] = json.dumps(summary)
    scene["nexus_report_text"] = scene.get("nexus_report_text", "") + "\n\n" + summary["text"]
    write_text_block(scene["nexus_report_text"])
    print(summary["text"])
    return summary


def format_benchmark(b: dict) -> str:
    bar = "=" * 66
    out = [bar, " NEXUS ENGINE - AUTOMATIC vs MANUAL TIMING", bar,
           f" Dataset : {b['csv']}  ({b['rows']} of {b['rows_total']} records processed)",
           f" Layer   : {', '.join(b['layers'])}  (identical in both modes)",
           f" Protocol: 1 discarded warm-up per mode, {b['repeats']} interleaved timed runs per mode,",
           "           mean +/- sample standard deviation, seconds, final F12 render not included", "",
           f" {'phase':<13}{'AUTOMATIC':>22}{'MANUAL':>22}"]
    for ph in PHASES:
        am, asd = b["modes"]["AUTOMATIC"][ph]
        mm, msd = b["modes"]["MANUAL"][ph]
        out.append(f" {ph:<13}{am:>13.4f} +/- {asd:.4f}{mm:>13.4f} +/- {msd:.4f}")
    out += ["", f" Cost of automatic profiling/decision: {b['overhead_s'] * 1000:+.1f} ms ({b['overhead_pct']:+.1f} % of manual total)",
            " Files: " + (", ".join(b.get("files", [])) or "none written")] + [f" ! {n}" for n in b.get("notes", [])] + [
            f" Environment: Blender {b['env']['blender']}, Python {b['env']['python']}, {b['env']['platform']}", bar]
    return "\n".join(out)


# =============================================================================
# SETTINGS
# =============================================================================
def _on_csv_changed(self, context):
    scene = context.scene
    if "nexus_report" in scene:
        del scene["nexus_report"]
    apply_csv_defaults(self)


def apply_csv_defaults(s) -> None:
    """Pre-select sensible X / Y / Z columns for the current CSV."""
    path = bpy.path.abspath(s.csv_path) if s.csv_path else ""
    if not path or not os.path.isfile(path):
        return
    try:
        header, rows = read_csv(path)
        s.target_x, s.target_y, s.target_z = suggest_columns(header, rows)
    except Exception as e:
        log(f"Column suggestion skipped: {e}")


class NexusSettings(bpy.types.PropertyGroup):
    csv_path: bpy.props.StringProperty(name="CSV Path", subtype="FILE_PATH",
                                       default=CSV_PATH, update=_on_csv_changed)
    target_x: bpy.props.EnumProperty(name="X Axis", items=csv_header_items)
    target_y: bpy.props.EnumProperty(name="Y Axis", items=csv_header_items)
    target_z: bpy.props.EnumProperty(name="Z (Value)", items=csv_header_items)

    z_scale: bpy.props.FloatProperty(name="Z Scale", default=1.0, min=0.05, max=10.0)
    outliers: bpy.props.EnumProperty(
        name="Outliers", default="AUTO",
        items=[("AUTO", "Automatic", "Clamp only isolated, extreme values; keep every value when beyond-fence points are numerous (structure)"),
               ("CLAMP", "Clamp extremes", "Clip extreme values to the IQR fence; labels keep the true value, marked *"),
               ("LINEAR", "Linear (all data)", "Plot every value exactly as it is"),
               ("SYMLOG", "Log-like (+/-)", "Compress huge values on both sides of zero; ticks at 0 and +/-10^k")])
    row_limit: bpy.props.IntProperty(name="Row Limit", default=0, min=0)
    grid_width: bpy.props.IntProperty(name="Grid Width Override", default=0, min=0,
                                      description="Force a row-major grid of this width (0 or 1 = off)")

    auto_mode: bpy.props.BoolProperty(
        name="Auto Mode", default=True,
        description="Let the heuristic profiler choose the chart type")

    show_surface: bpy.props.BoolProperty(name="Surface", default=True)
    show_waterfall: bpy.props.BoolProperty(name="Waterfall", default=False)
    show_points: bpy.props.BoolProperty(name="Scatter", default=False)
    show_bars: bpy.props.BoolProperty(name="Bars", default=False)
    show_stems: bpy.props.BoolProperty(name="Stems", default=False)
    show_path: bpy.props.BoolProperty(name="Path", default=False)
    show_voxels: bpy.props.BoolProperty(name="Voxels", default=False)

    show_metadata: bpy.props.BoolProperty(name="Axes, Grid & Legend", default=True)
    show_cage: bpy.props.BoolProperty(name="Bounding Cage", default=True)
    show_crosshairs: bpy.props.BoolProperty(name="Value Labels", default=True)
    bench_repeats: bpy.props.IntProperty(
        name="Repeats", default=5, min=1, max=50,
        description="Timed runs per mode in the Auto-vs-Manual benchmark (after one warm-up each)")
    label_plates: bpy.props.BoolProperty(
        name="Dark Label Backing", default=True,
        description="Semi-transparent dark plate behind value labels so they stay readable on bright bars")
    floor_gloss: bpy.props.FloatProperty(
        name="Floor Gloss", default=0.3, min=0.0, max=1.0,
        description="0 = matte floor (no reflections); 1 = mirror-like. Lower values avoid light hot spots")
    category_order: bpy.props.EnumProperty(
        name="Series Order", default="AUTO",
        items=[("AUTO", "Automatic", "Waterfall: sort the categories of the Y axis by value so the smallest series is in front and nothing is hidden; other layers keep the file order"),
               ("FILE", "File order", "Categories in the order they first appear in the file"),
               ("ASC", "Smallest in front", "Sort the categories of the Y axis by mean Z, smallest nearest to the camera"),
               ("DESC", "Largest in front", "Sort the categories of the Y axis by mean Z, largest nearest to the camera")])
    camera_azimuth: bpy.props.FloatProperty(
        name="Camera Azimuth", default=-28.0, min=-80.0, max=-5.0,
        description="Horizontal angle of the render camera in degrees (the axes stay on the near edges between -80 and -5)")
    camera_elevation: bpy.props.FloatProperty(
        name="Camera Elevation", default=28.0, min=8.0, max=80.0,
        description="Vertical angle of the render camera in degrees: higher shows the tops of tall series that hide the ones behind")
    layer_opacity: bpy.props.FloatProperty(
        name="Layer Opacity", default=1.0, min=0.15, max=1.0,
        description="1 = opaque. Lower values make the data layers see-through so series behind a tall one stay visible")
    labels_face_camera: bpy.props.BoolProperty(
        name="Labels Face Camera", default=True,
        description="Text labels follow the render camera, so they stay readable from any camera angle")
    label_limit: bpy.props.IntProperty(
        name="Max Labels", default=0, min=0,
        description="Upper limit of value labels (0 = automatic: every point that fits)")
    label_mode: bpy.props.EnumProperty(
        name="Label Content", default="Z",
        items=[("Z", "Value only", "Z value, coloured like the Z axis (named in the legend)"),
               ("XYZ", "X \u00b7 Y \u00b7 Z", "All three coordinates, each with its axis name")])


# =============================================================================
# OPERATORS
# =============================================================================
class DATA_OT_RenderGraph(bpy.types.Operator):
    bl_idname = "data.render_graph"
    bl_label = "Execute Engine Pipeline"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        try:
            report = run_pipeline(context.scene, context.scene.nexus_data)
        except NexusError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        except Exception as e:
            traceback.print_exc()
            self.report({"ERROR"}, f"Pipeline failed: {e}")
            return {"CANCELLED"}
        msg = (f"Nexus [{report['mode']}] finished in {report['seconds']:.2f}s "
               f"({', '.join(report['layers'])}). Consistency: {report['consistency']['status']}.")
        self.report({"WARNING"} if report["consistency"]["status"] in ("WARN", "FAIL") else {"INFO"}, msg)
        return {"FINISHED"}


class DATA_OT_Benchmark(bpy.types.Operator):
    bl_idname = "data.nexus_benchmark"
    bl_label = "Run Benchmark"
    bl_description = "Time Automatic vs Manual mode on the same data (1 warm-up, N interleaved runs each)"

    def execute(self, context):
        s = context.scene.nexus_data
        try:
            b = run_benchmark(context.scene, s, s.bench_repeats)
        except NexusError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        except Exception as e:
            traceback.print_exc()
            self.report({"ERROR"}, f"Benchmark failed: {e}")
            return {"CANCELLED"}
        self.report({"INFO"}, f"Benchmark done: profiling overhead {b['overhead_s'] * 1000:+.1f} ms "
                              f"({b['overhead_pct']:+.1f} %). Details in the console and Text 'Nexus_Report'.")
        return {"FINISHED"}


class DATA_OT_RenderPNG(bpy.types.Operator):
    bl_idname = "data.nexus_render_png"
    bl_label = "Render PNG"
    bl_description = ("Render the scene and save an 8-bit sRGB PNG (no alpha) next to the CSV - "
                      "safe for Word, Google Docs and journal systems")

    def execute(self, context):
        scene = context.scene
        s = scene.nexus_data
        if scene.camera is None:
            self.report({"ERROR"}, "Run the engine first (no Nexus camera in the scene).")
            return {"CANCELLED"}
        csv_path = bpy.path.abspath(s.csv_path) if s.csv_path else ""
        out = os.path.join(_log_dir(csv_path), "nexus_figure_" +
                           (os.path.splitext(os.path.basename(csv_path))[0] or "scene") + ".png")
        r, ims = scene.render, scene.render.image_settings
        try:
            scene.display_settings.display_device = "sRGB"
            scene.view_settings.view_transform = "Standard"
        except Exception:
            pass
        ims.file_format, ims.color_mode, ims.color_depth = "PNG", "RGB", "8"
        r.filepath = out
        bpy.ops.render.render(write_still=True)
        self.report({"INFO"}, f"Saved {out}")
        return {"FINISHED"}


class DATA_OT_CopyReport(bpy.types.Operator):
    bl_idname = "data.nexus_copy_report"
    bl_label = "Copy Report"
    bl_description = "Copy the latest decision report (and benchmark, if any) to the clipboard"

    def execute(self, context):
        text = context.scene.get("nexus_report_text", "")
        if not text:
            self.report({"WARNING"}, "Nothing to copy yet - run the engine first.")
            return {"CANCELLED"}
        context.window_manager.clipboard = text
        self.report({"INFO"}, "Report copied to clipboard.")
        return {"FINISHED"}


class DATA_OT_ShowReport(bpy.types.Operator):
    bl_idname = "data.nexus_show_report"
    bl_label = "Show Report"
    bl_description = "Open the full decision report (execution log, rule trace) in a Text Editor window"

    def execute(self, context):
        blk = bpy.data.texts.get("Nexus_Report")
        if blk is None:
            self.report({"WARNING"}, "No report yet - run the engine first.")
            return {"CANCELLED"}
        try:
            before = set(context.window_manager.windows)
            bpy.ops.wm.window_new()
            win = next(w for w in context.window_manager.windows if w not in before)
            area = win.screen.areas[0]
            area.type = "TEXT_EDITOR"
            area.spaces.active.text = blk
            plain_text_view(area.spaces.active)
        except Exception:
            self.report({"INFO"}, "Open any Text Editor and choose the text block 'Nexus_Report'.")
        return {"FINISHED"}


class DATA_OT_CleanScene(bpy.types.Operator):
    bl_idname = "data.clean_nexus"
    bl_label = "Reset Scene"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        reset_scene()
        for key in ("nexus_report", "nexus_report_text", "nexus_bench"):
            if key in context.scene:
                del context.scene[key]
        self.report({"INFO"}, "Nexus scene reset.")
        return {"FINISHED"}


# =============================================================================
# PANEL
# =============================================================================
def _wrap(text: str, width: int = 44) -> list:
    lines, cur = [], ""
    for w in text.split():
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return lines + ([cur] if cur else [])


class DATA_PT_GraphController(bpy.types.Panel):
    bl_label = "Nexus Data Controller"
    bl_idname = "DATA_PT_graph_controller"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Nexus Engine"

    def draw(self, context):
        layout, scene = self.layout, context.scene
        s = scene.nexus_data

        box = layout.box()
        box.label(text="Input", icon="FILE")
        col = box.column(align=True)
        col.prop(s, "csv_path", text="")
        col.prop(s, "target_x")
        col.prop(s, "target_y")
        col.prop(s, "target_z")
        col.prop(s, "outliers")
        col.separator()
        col.prop(s, "row_limit")
        col.prop(s, "grid_width")
        col.prop(s, "z_scale", text="Vertical Scale")

        box = layout.box()
        box.label(text="Chart Type", icon="FORCE_HARMONIC")
        box.prop(s, "auto_mode", toggle=True, icon="SHADERFX")
        layers = box.column(align=True)
        layers.active = not s.auto_mode
        for a, b in (("show_points", "show_voxels"), ("show_surface", "show_path"),
                     ("show_waterfall", "show_bars"), ("show_stems", None)):
            row = layers.row(align=True)
            row.prop(s, a)
            if b:
                row.prop(s, b)

        box = layout.box()
        box.label(text="Scene", icon="SCENE_DATA")
        col = box.column(align=True)
        col.prop(s, "show_metadata")
        col.prop(s, "show_cage")
        col.prop(s, "show_crosshairs")
        sub = col.row()
        sub.active = s.show_crosshairs
        sub.prop(s, "label_mode", text="")
        sub.prop(s, "label_limit")
        col.prop(s, "labels_face_camera")
        sub2 = col.row()
        sub2.active = s.show_crosshairs
        sub2.prop(s, "label_plates")
        col.prop(s, "floor_gloss")
        col.separator()
        col.prop(s, "category_order")
        col.prop(s, "camera_azimuth")
        col.prop(s, "camera_elevation")
        col.prop(s, "layer_opacity")

        col = layout.column(align=True)
        col.scale_y = 1.5
        col.operator("data.render_graph", icon="PLAY", text="EXECUTE ENGINE")
        col.operator("data.clean_nexus", icon="TRASH", text="RESET SCENE")
        layout.operator("data.nexus_render_png", icon="RENDER_STILL", text="RENDER PNG (figure for the paper)")
        layout.operator("data.nexus_show_report", icon="TEXT", text="SHOW FULL REPORT (log + rule trace)")
        row = layout.row(align=True)
        row.operator("data.nexus_copy_report", icon="COPYDOWN")
        row.operator("data.nexus_benchmark", icon="TIME")
        row.prop(s, "bench_repeats", text="x")

        raw = scene.get("nexus_report")
        if not raw:
            return
        r = json.loads(raw)
        if r["csv"] != os.path.basename(bpy.path.abspath(s.csv_path) if s.csv_path else ""):
            layout.box().label(text="Results outdated - run the engine again", icon="ERROR")
            return

        box = layout.box()
        box.label(text="Results", icon="EXPERIMENTAL")
        col = box.column(align=True)
        col.label(text=f"{r['csv']}  |  {r['rows']} of {r['rows_total']} rows", icon="FILE")
        col.label(text=f"Layers: {', '.join(r['layers'])}  [{r['mode']}]", icon="CHECKMARK")
        t = r["timing"]
        col.label(text=f"Total {t['total']:.3f}s  (profile {t['profile']:.3f}s, geometry {t['geometry']:.3f}s)", icon="TIME")
        status = r["consistency"]["status"]
        col.label(text=f"Consistency: {status}", icon={"PASS": "CHECKMARK", "N/A": "DOT"}.get(status, "ERROR"))
        if r["scores"]:
            col.separator()
            col.label(text=f"Entropy {r['entropy']:.3f}   |r| {r['correlation']:.3f}", icon="SORTSIZE")
            col.label(text=f"R\u00b2 {r['r2']:.3f}   Proximity {r['density']:.3f}")
            col.separator()
            col.label(text=f"Compatibility (softmax T={SOFTMAX_T}):")
            for k, v in sorted(r["compat"].items(), key=lambda kv: kv[1], reverse=True)[:4]:
                col.label(text=f"   {k.capitalize():<10} {v * 100:5.1f}%")
            col.separator()
            for line in _wrap(r["reason"]):
                col.label(text=line)
            sh = r.get("shaped", {})
            if sh.get(r["winner"]):
                col.label(text=f"Rules shaping '{r['winner']}': {', '.join(sh[r['winner']])}")
        for w in r["warnings"][:3]:
            col.label(text=w[:48], icon="INFO")
        bench = scene.get("nexus_bench")
        if bench:
            b = json.loads(bench)
            col.separator()
            col.label(text=f"Benchmark ({b['repeats']} runs/mode):", icon="TIME")
            for mode in ("AUTOMATIC", "MANUAL"):
                m, sd = b["modes"][mode]["total"]
                col.label(text=f"   {mode.capitalize():<10} {m:.4f} \u00b1 {sd:.4f} s")
            col.label(text=f"   Profiling cost {b['overhead_s'] * 1000:+.1f} ms ({b['overhead_pct']:+.1f}%)")
        col.separator()
        col.label(text="Report: Text 'Nexus_Report', Copy Report", icon="TEXT")


# =============================================================================
# REGISTRATION
# =============================================================================
CLASSES = (NexusSettings, DATA_OT_RenderGraph, DATA_OT_Benchmark, DATA_OT_RenderPNG, DATA_OT_CopyReport,
           DATA_OT_ShowReport,
           DATA_OT_CleanScene, DATA_PT_GraphController)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.nexus_data = bpy.props.PointerProperty(type=NexusSettings)


def unregister():
    if hasattr(bpy.types.Scene, "nexus_data"):
        del bpy.types.Scene.nexus_data
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    try:
        unregister()
    except Exception:
        pass
    register()
    apply_csv_defaults(bpy.context.scene.nexus_data)
    log("Ready - open the 3D Viewport sidebar (N) > 'Nexus Engine'.")
