# %% 
import sys
import os

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from bidi.algorithm import get_display as _bidi
from math import ceil, sqrt

import folium
from geopy.geocoders import Nominatim
from geopy.extra.rate_limiter import RateLimiter
from pathlib import Path

import postgres_func
from sqlalchemy import create_engine, text

# %% 
#  -- Configurations --
def load_properties(filepath):
    props = {}
    with open(filepath, 'r') as f:
        for line in f:
            if '=' in line and not line.strip().startswith('#'):
                key, value = line.strip().split('=', 1)
                props[key.strip()] = value.strip()
    return props


def get_data_dir(props) -> Path:
    """Resolve a writable project data directory.
    Priority: ENV PAZGAZ_DATA_PATH > props['data.path'] > ./data next to this file.
    Ensures the dir exists and returns a pathlib.Path.
    """
    # project root as the directory containing this script
    root = Path(__file__).resolve().parent
    configured = os.getenv("PAZGAZ_DATA_PATH") or props.get("data.path")
    data_dir = Path(configured) if configured else (root / "data")
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def emergency_call(df: pd.DataFrame, columns: str | list[str]):
    if isinstance(columns, str):
        columns = [columns]

    missing = [c for c in columns if c not in df.columns]
    if missing:
        print(f"[WARN] Skipping missing columns: {', '.join(missing)}")
    search_cols = [c for c in columns if c in df.columns]
    if not search_cols:
        row_count, unique_values = 0, []
        _render_emergency_summary(row_count, unique_values)
        return 0, []

    mask = pd.Series(False, index=df.index)
    for c in search_cols:
        has_term = df[c].astype(str).str.contains("חירום", case=False, na=False)
        mask |= has_term

    matched = df.loc[mask]
    row_count = int(matched.index.nunique())

    values_col = "תאור סיווג קוד קריאה"
    if values_col in df.columns:
        unique_values = (
            matched[values_col]
            .dropna()
            .astype(str)
            .map(str.strip)
            .replace({'': None})
            .dropna()
            .drop_duplicates()
            .tolist()
        )
    else:
        print(f"[WARN] Column not found: {values_col}")
        unique_values = []

    _render_emergency_summary(row_count, unique_values)
    return row_count, unique_values

def _render_emergency_summary(row_count: int, unique_values: list[str]):

    try:
        def _rtl(s: str) -> str:
            return _bidi(str(s))
    except Exception:
        def _rtl(s: str) -> str:
            return str(s)

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    header = _rtl("סיכום חירום")
    count_line = _rtl(f"{row_count} :מספר קריאות חרום")
    subtitle = _rtl(f"{unique_values}:קודי קריאה")

    text = f"{header}{count_line}{subtitle}"

    fig, ax = plt.subplots(figsize=(10, max(2.5, 1.2 + 0.35 * max(1, len(unique_values)))))
    ax.axis('off')
    ax.text(0.02, 0.98, text, va='top', ha='left', fontsize=12, wrap=True)
    fig.tight_layout()
    plt.show()


def plot_categorical_distributions(df: pd.DataFrame, columns: list[str], *, top_n: int = 20, normalize: bool = False, include_na: bool = True):

    try:
        def _rtl(s: str) -> str:
            return _bidi(str(s))
    except Exception:
        def _rtl(s: str) -> str:
            return str(s)

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    valid_cols = [c for c in columns if c in df.columns]
    missing_cols = [c for c in columns if c not in df.columns]

    if not valid_cols:
        raise ValueError("None of the requested columns exist in the DataFrame.")

    if missing_cols:
        print(f"[WARN] Missing columns (skipped): {', '.join(missing_cols)}")

    n = len(valid_cols)
    cols = int(ceil(sqrt(n)))
    rows = int(ceil(n / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4.8 * rows), squeeze=False)
    axes_flat = axes.ravel()

    for ax in axes_flat[n:]:
        ax.axis('off')

    for i, col in enumerate(valid_cols):
        s = df[col]
        if include_na:
            s = s.fillna('NA')
        counts = s.value_counts(dropna=not include_na)
        if normalize:
            counts = counts / counts.sum()
        top = counts.iloc[:top_n]
        top = top.sort_values(ascending=True)

        ax = axes_flat[i]
        y_pos = range(len(top))
        ax.barh(list(y_pos), top.values)

        ax.set_yticks(list(y_pos))
        ax.set_yticklabels([_rtl(idx) for idx in top.index])
        ax.set_title(_rtl(col))

        if normalize:
            ax.set_xlabel(_rtl('אחוזים'))
            for y, v in enumerate(top.values):
                ax.text(v, y, f" {v:.1%}", va='center')
        else:
            ax.set_xlabel(_rtl('כמות'))
            for y, v in enumerate(top.values):
                ax.text(v, y, f" {int(v)}", va='center')

        ax.grid(axis='x', linestyle=':', alpha=0.35)

    plt.tight_layout()
    plt.show()


def call_response_dist(df: pd.DataFrame, *, group_col: str = "סיווג קוד פעולה", desc_col: str = "תאור סיווג קוד פעולה", open_col: str = "תאריך פתיחה", assign_col: str = "תאריך שיבוץ", close_col: str = "תאריך סגירה", unit: str = "days", agg: str = "median") -> pd.DataFrame:

    try:
        def _rtl(s: str) -> str:
            return _bidi(str(s))
    except Exception:
        def _rtl(s: str) -> str:
            return str(s)

    needed = [group_col, desc_col, open_col, assign_col, close_col]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {', '.join(missing)}")

    _dt = lambda s: pd.to_datetime(s, errors='coerce', dayfirst=True)
    d = df.copy()
    d[open_col] = _dt(d[open_col])
    d[assign_col] = _dt(d[assign_col])
    d[close_col] = _dt(d[close_col])

    assign_delta = (d[assign_col] - d[open_col])
    close_delta = (d[close_col] - d[assign_col])

    assign_delta = assign_delta.where(assign_delta >= pd.Timedelta(0))
    close_delta = close_delta.where(close_delta >= pd.Timedelta(0))

    if unit == "hours":
        assign_time = assign_delta.dt.total_seconds() / 3600
        close_time  = close_delta.dt.total_seconds() / 3600
        unit_label = _rtl("שעות")
    elif unit == "days":
        assign_time = assign_delta.dt.total_seconds() / 86400
        close_time  = close_delta.dt.total_seconds() / 86400
        unit_label = _rtl("ימים")
    else:
        raise ValueError("unit must be 'hours' or 'days'")

    d = d.assign(__AssignTime=assign_time, __CloseTime=close_time)

    aggfunc = np.nanmean if agg == "mean" else np.nanmedian
    g = d.groupby([group_col, desc_col], dropna=False).agg({"__AssignTime": aggfunc, "__CloseTime": aggfunc})
    g = g.rename(columns={"__AssignTime": "AssignTime", "__CloseTime": "CloseTime"}).reset_index()

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    x = np.arange(len(g))
    width = 0.4
    fig, ax = plt.subplots(figsize=(max(10, len(g)*0.8), 6))
    bars1 = ax.bar(x - width/2, g["AssignTime"].values, width, label=_rtl("זמן שיבוץ"))
    bars2 = ax.bar(x + width/2, g["CloseTime"].values, width, label=_rtl("זמן סגירה"))

    ax.set_xticks(x)
    ax.set_xticklabels([_rtl(str(v)) for v in g[desc_col].astype(str).tolist()], rotation=45, ha='right')

    ax.set_ylabel(unit_label)
    ax.set_title(_rtl("זמני תגובה לפי תאור סיווג קוד פעולה"))
    ax.legend()
    ax.grid(axis='y', linestyle=':', alpha=0.35)

    for b in list(bars1) + list(bars2):
        h = b.get_height()
        if np.isfinite(h):
            ax.text(b.get_x() + b.get_width()/2, h, f"{h:.1f}", ha='center', va='bottom', fontsize=9)

    fig.tight_layout()
    plt.show()

    return g


def make_address(
    df: pd.DataFrame,
    street_col: str = "רחוב",
    number_col: str = "מספר",
    city_col: str = "ישוב",
    new_col: str = "address",
) -> pd.DataFrame:
    """
    Create an 'address' column formatted as: '<street> <number>, <city>'
    Handles missing values and trims whitespace. Works with numeric or string house numbers.
    """
    def _num_to_str(v):
        if pd.isna(v):
            return ""
        if isinstance(v, (int, np.integer)):
            return str(v)
        if isinstance(v, (float, np.floating)):
            return str(int(v)) if float(v).is_integer() else str(v)
        return str(v)

    # Safe get with empty series if column missing
    s_street = df.get(street_col, pd.Series("", index=df.index)).astype(str).str.strip()
    s_number = df.get(number_col, pd.Series("", index=df.index)).apply(_num_to_str).str.strip()
    s_city   = df.get(city_col,   pd.Series("", index=df.index)).astype(str).str.strip()

    # Normalize empty-like values to empty strings
    def _clean(series: pd.Series) -> pd.Series:
        return series.replace({"nan": "", "NaN": "", "None": ""}).fillna("").str.strip()

    s_street = _clean(s_street)
    s_number = _clean(s_number)
    s_city   = _clean(s_city)

    # Build "<street> <number>"
    street_num = np.where(
        (s_street != "") & (s_number != ""),
        s_street + " " + s_number,
        np.where(s_street != "", s_street, s_number),
    )

    # Build "<street num>, <city>"
    address = np.where(
        (street_num != "") & (s_city != ""),
        street_num + ", " + s_city,
        np.where(street_num != "", street_num, s_city),
    )

    out = df.copy()
    out[new_col] = address
    return out

def tech_location(
    df: pd.DataFrame,
    tech_name: str,
    *,
    tech_col: str = "טכנאי",
    address_col: str = "כתובת מלאה",
    country_suffix: str = ", ישראל",
    user_agent: str = "pazgaz_proj_ver1 (maayang@erogrp.com)",
    zoom_start: int = 8,
    center_lat: float = 31.5,
    center_lon: float = 34.8,
    output_html: str = "map.html",
    start_date: str | None = None,   # dd/mm/yyyy
    end_date: str | None = None,     # dd/mm/yyyy
):
    """
    Geocode and plot locations for a given technician on a Folium map.

    Filters `df` where `tech_col == tech_name`, geocodes addresses from
    `address_col` (appending country for disambiguation), places markers, and
    saves to `output_html`. Returns the Folium map object.
    """

    # Filter rows for the selected technician
    d = df.copy()
    if tech_col not in d.columns:
        raise KeyError(f"Missing technician column: {tech_col}")
    if address_col not in d.columns:
        raise KeyError(f"Missing address column: {address_col}")

    # Match technician
    mask = d[tech_col].astype(str).str.strip() == str(tech_name).strip()
    d_tech = d.loc[mask]

    # Parse user-provided bounds (dd/mm/yyyy)
    start_dt = pd.to_datetime(str(start_date), errors="coerce", dayfirst=True) if start_date else None
    end_dt   = pd.to_datetime(str(end_date),   errors="coerce", dayfirst=True) if end_date   else None

    if start_date and pd.isna(start_dt):
        raise ValueError(f"Invalid start_date format (expected dd/mm/yyyy): {start_date}")
    if end_date and pd.isna(end_dt):
        raise ValueError(f"Invalid end_date format (expected dd/mm/yyyy): {end_date}")

    date_col = "תאריך סגירה"
    if (start_dt is not None or end_dt is not None):
        if date_col in d_tech.columns:
            d_tech = d_tech.assign(__CloseDT=pd.to_datetime(d_tech[date_col], errors="coerce", dayfirst=True))
            mask_date = d_tech["__CloseDT"].notna()
            if start_dt is not None and end_dt is not None:
                mask_date &= d_tech["__CloseDT"].between(start_dt, end_dt, inclusive="both")
            elif start_dt is not None:
                mask_date &= d_tech["__CloseDT"] >= start_dt
            elif end_dt is not None:
                mask_date &= d_tech["__CloseDT"] <= end_dt
            d_tech = d_tech.loc[mask_date].drop(columns=["__CloseDT"])
        else:
            print(f"[WARN] Column '{date_col}' not found; skipping date filter")

    print('# of locations: ' + str(len(d_tech)))
    m = folium.Map(location=[31.5, 34.8], zoom_start=8)

    # Initialize a polite geocoder to avoid 403s
    geolocator = Nominatim(user_agent=user_agent)
    geocode = RateLimiter(geolocator.geocode, min_delay_seconds=1.1, swallow_exceptions=True)

    # Reduce to unique rows by call id before mapping
    if "קריאה" in d_tech.columns:
        d_tech = d_tech.drop_duplicates(subset=["קריאה"], keep="first")
    else:
        print("[WARN] Column 'קריאה' not found; skipping dedup before mapping")

    print(f"# of locations: {len(d_tech)}")

    # Add markers
    found_points = []
    for addr in d_tech[address_col].astype(str):
        a = addr.strip()
        if not a:
            continue
        loc = geocode(a + country_suffix)
        if loc:
            folium.Marker([loc.latitude, loc.longitude], popup=a).add_to(m)
            found_points.append((loc.latitude, loc.longitude))
    if found_points:
        lat_avg = sum(p[0] for p in found_points) / len(found_points)
        lon_avg = sum(p[1] for p in found_points) / len(found_points)
        m.location = [lat_avg, lon_avg]

    m.save(output_html)
    return m


import re, pandas as pd

def strip_bidi(s):
    BIDI_RE = re.compile(r'[‎‏‪-‮⁦-⁩]')
    if pd.isna(s): return s
    return BIDI_RE.sub('', str(s)).strip()

def read_excel_clean_bidi(path, sheet_name=0, **kwargs):

    cols = pd.read_excel(path, sheet_name=sheet_name, nrows=0).columns
    conv = {col: strip_bidi for col in cols}
    return pd.read_excel(path, sheet_name=sheet_name, dtype=str, converters=conv, **kwargs)


def robust_excel_datetime(series, dayfirst: bool = True, *, excel_origin: str = "1899-12-31", offset_days: int = 0):
    """Parse a Series that may contain dd/mm/yyyy strings or Excel serial numbers.
    - `excel_origin` controls the epoch used for Excel serials (default '1899-12-30').
      If you consistently see a *-1 day* shift (e.g., 2025-08-20 becoming Tuesday),
      try "1899-12-31" **or** set `offset_days=1`.
    - Returns a pandas Series of datetime64[ns] (timezone-naive).
    """
    s = series.copy()

    dates = pd.to_datetime(s, errors="coerce",dayfirst=False)    
    dates_corr = dates + pd.to_timedelta(offset_days, unit="D")    
    
    out = dates_corr.dt.tz_localize(None)
    return out


def il_to_us_date_strings(series: pd.Series) -> pd.Series:
    """
    Convert an Israeli-formatted date Series (dd/mm/yyyy or Excel serials)
    into US-formatted **strings** "MM/DD/YYYY". Invalid/blank inputs become NaN -> empty strings.
    """
    dt = robust_excel_datetime(series, dayfirst=True, excel_origin="1899-12-31", offset_days= 0)
    # keep blanks where parsing failed
    return dt.where(dt.notna(), "")


def convert_date_column_il_to_us(
    df: pd.DataFrame,
    col: str,
    *,
    new_col: str | None = None,
    inplace: bool = False,
) -> pd.DataFrame:
    """
    Convenience wrapper to convert `df[col]` from dd/mm/yyyy (or Excel serials)
    to **MM/DD/YYYY strings**. If `inplace=True`, overwrites the column; otherwise
    writes to `new_col` (default: f"{col}_US"). Returns the DataFrame.
    """

    dt = robust_excel_datetime(df[col], dayfirst=True, excel_origin="1899-12-31", offset_days= 0)
    dt = dt.where(dt.notna(), "")

    if inplace:
        df[col] = dt
        return df
    if new_col is None:
        new_col = f"placement_date"
    df[new_col] = dt

    return df


def drop_duplicate_columns(df: pd.DataFrame):
 
    cols = pd.Index(df.columns)
    keep_mask = ~cols.duplicated(keep="first")
    dropped = cols[~keep_mask].tolist()
    clean_df = df.loc[:, keep_mask].copy()
    return clean_df, dropped



def day_dist(
    df: pd.DataFrame,
    *,
    id_col: str = "קריאה",
    date_col: str = "תאריך שיבוץ",
    category_col: str = "קטגוריה",
    categories: list[str] | None = None,  # optional filter list; None = all
    title: str | None = None,
) -> pd.DataFrame:
    """
    Deduplicate by `id_col` (keep first), convert `date_col` to datetime (dd/mm/yyyy),
    then show the distribution of calls by *day of week*.

    If `category_col` exists, the plot shows **one subplot per category**.
    Optionally pass `categories=[...]` to include only specific categories.

    Returns a DataFrame with columns [category_col(optional), "Day", "Count"].
    """
    # RTL helper
    try:
        def _rtl(s: str) -> str:
            return _bidi(str(s))
    except Exception:
        def _rtl(s: str) -> str:
            return str(s)

    if id_col not in df.columns:
        raise KeyError(f"Missing id column: {id_col}")
    if date_col not in df.columns:
        raise KeyError(f"Missing date column: {date_col}")

    # 1) Unique first row per id and parse date
    d = df.drop_duplicates(subset=[id_col], keep="first").copy()
    # d["__dt"] = robust_excel_datetime(d[date_col])
    # d["__dt"] = robust_excel_datetime(df["תאריך שיבוץ"], to_mmddyyyy=True)
    d = convert_date_column_il_to_us(d, "תאריך שיבוץ", new_col="__dt")
    
    d = d.loc[d["__dt"].notna()].copy()


    # 2) Day-of-week (Monday=0..Sunday=6); use Sunday-first order
    d["__dow"] = d["__dt"].dt.dayofweek
    order = [6, 0, 1, 2, 3, 4, 5]  # Sun..Sat
    heb_names = {6: "יום ראשון", 0: "יום שני", 1: "יום שלישי", 2: "יום רביעי", 3: "יום חמישי", 4: "יום שישי", 5: "שבת"}

    # 3) Build aggregated table
    has_cat = category_col in d.columns
    if has_cat:
        if categories is not None:
            d = d[d[category_col].astype(str).isin([str(c) for c in categories])]
        # ensure category as string for clean grouping/labels
        d[category_col] = d[category_col].astype(str).fillna("")
        grp = d.groupby([category_col, "__dow"]).size().rename("Count").reset_index()
        # reindex to include all days for each category
        cats = sorted(grp[category_col].unique(), key=lambda x: (x is None, x))
        frames = []
        for c in cats:
            sub = grp[grp[category_col] == c].set_index("__dow").reindex(order, fill_value=0)
            sub = sub.reset_index()
            sub[category_col] = c
            frames.append(sub)
        agg = pd.concat(frames, ignore_index=True)
        agg["Day"] = agg["__dow"].map(heb_names)
        out = agg[[category_col, "Day", "Count"]]
    else:
        counts = d["__dow"].value_counts().reindex(order, fill_value=0)
        out = pd.DataFrame({"Day": [heb_names[i] for i in order], "Count": counts.values})

    # 4) Plot
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    if has_cat:
        cats = out[category_col].unique().tolist()
        n = len(cats)
        if n == 0:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.text(0.5, 0.5, _rtl("אין נתונים"), ha="center", va="center")
            ax.axis("off")
            plt.show()
            return out
        # grid size
        from math import ceil, sqrt
        cols = int(ceil(sqrt(n)))
        rows = int(ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4.2 * rows), squeeze=False)
        axes_flat = axes.ravel()
        for i, c in enumerate(cats):
            ax = axes_flat[i]
            sub = out[out[category_col] == c]
            x = [_rtl(x) for x in sub["Day"].tolist()]
            ax.bar(x, sub["Count"].values)
            ax.set_title(_rtl(f"{category_col}: {c}"))
            ax.set_xlabel(_rtl("יום בשבוע"))
            ax.set_ylabel(_rtl("מספר קריאות"))
            ax.grid(axis='y', linestyle=':', alpha=0.35)
            for j, v in enumerate(sub["Count"].values):
                ax.text(j, v, f"{int(v)}", ha='center', va='bottom', fontsize=9)
        for ax in axes_flat[n:]:
            ax.axis('off')
        if title:
            fig.suptitle(_rtl(title), y=1.02)
        fig.tight_layout()
        plt.show()
    else:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        x = [_rtl(x) for x in out["Day"].tolist()]
        ax.bar(x, out["Count"].values)
        ax.set_xlabel(_rtl("יום בשבוע"))
        ax.set_ylabel(_rtl("מספר קריאות"))
        ax.set_title(_rtl(title or "התפלגות קריאות לפי יום בשבוע"))
        ax.grid(axis='y', linestyle=':', alpha=0.35)
        for i, v in enumerate(out["Count"].values):
            ax.text(i, v, f"{int(v)}", ha='center', va='bottom', fontsize=9)
        fig.tight_layout()
        plt.show()

    return out

def month_dist(
    df: pd.DataFrame,
    *,
    id_col: str = "קריאה",
    date_col: str = "תאריך שיבוץ",
    title: str | None = None,
) -> pd.DataFrame:
    """
    Deduplicate by `id_col` (keep first), convert `date_col` from dd/mm/yyyy to datetime,
    and plot a histogram (bar chart) of counts per month. Returns a DataFrame with
    columns ["Month", "Count"].
    """
    # Helper for RTL labels
    try:
        def _rtl(s: str) -> str:
            return _bidi(str(s))
    except Exception:
        def _rtl(s: str) -> str:
            return str(s)

    if id_col not in df.columns:
        raise KeyError(f"Missing id column: {id_col}")
    if date_col not in df.columns:
        raise KeyError(f"Missing date column: {date_col}")

    # 1) Unique first row per id
    d = df.drop_duplicates(subset=[id_col], keep="first").copy()

    # 2) Parse date (handles dd/mm/yyyy and common variants)
    d["__dt"] = robust_excel_datetime(d[date_col])
    d = d.loc[d["__dt"].notna()].copy()

    # 3) Group by month
    d["__month"] = d["__dt"].dt.to_period("M").dt.to_timestamp()
    counts = d.groupby("__month").size().rename("Count").reset_index()
    counts = counts.sort_values("__month")
    counts = counts.rename(columns={"__month": "Month"})

    # 4) Plot
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(max(8, len(counts)*0.6), 4.5))
    ax.bar(counts["Month"].dt.strftime("%Y-%m"), counts["Count"].values)

    ax.set_xlabel(_rtl("חודש"))
    ax.set_ylabel(_rtl("כמות קריאות"))
    ax.set_title(_rtl(title or "התפלגות קריאות לפי חודש (תאריך שיבוץ)"))
    ax.set_xticklabels(counts["Month"].dt.strftime("%Y-%m"), rotation=45, ha='right')
    ax.grid(axis='y', linestyle=':', alpha=0.35)

    fig.tight_layout()
    plt.show()

    return counts


def cast_df_by_schema(df: pd.DataFrame, schema: dict[str, str], *, dayfirst=True) -> pd.DataFrame:
    """Return a copy of df cast to the logical types defined in schema (col -> type)."""
    out = df.copy()
    for col, typ in schema.items():
        if col not in out.columns:
            continue
        s = out[col]
        if typ == "text":
            out[col] = s.astype(str).where(~s.isna(), None)
        elif typ == "int":
            out[col] = pd.to_numeric(s, errors="coerce").astype("Int64")
        elif typ == "float":
            out[col] = pd.to_numeric(s, errors="coerce")
        elif typ == "bool":
            out[col] = (
                s.astype(str).str.strip().str.lower()
                .map({"true": True, "false": False, "1": True, "0": False, "yes": True, "no": False})
                .astype("boolean")
            )
        elif typ == "date":
            out[col] = pd.to_datetime(s, errors="coerce", dayfirst=dayfirst).dt.date
        elif typ == "datetime":
            out[col] = pd.to_datetime(s, errors="coerce", dayfirst=dayfirst)
        else:
            raise ValueError(f"Unknown type in schema for column {col!r}: {typ}")
    # keep only columns defined in schema (in schema order)
    ordered_cols = [c for c in schema.keys() if c in out.columns]
    return out[ordered_cols]


from typing import Dict, Iterable, List, Union
from typing import Dict, Iterable, Union

def get_columns_by_type(
    schema_cols: Dict[str, str],
    value_type: str = "date",
) -> Dict[str, str]:

    out_dict = {}
    for key,value in schema_cols.items():
        print(key + ': ' + value)
        if value == value_type:
            out_dict[key] = value 
    return out_dict
        
    
import pandas as pd
from sqlalchemy import inspect

def load_df_into_pg(
    df: pd.DataFrame,
    engine,
    *,
    table: str = "calls",
    schema: str = "public",
    chunksize: int = 2000,
) -> int:
    """
    Insert ALL rows from `df` into an existing PostgreSQL table.
    """
    insp = inspect(engine)
    cols_info = insp.get_columns(table, schema=schema)
    if not cols_info:
        raise RuntimeError(f"Table {schema}.{table} not found")

    # Column order as defined in the DB
    db_cols = [c["name"] for c in cols_info]

    # If the table has an internal identity column (e.g. 'id'),
    # we do NOT want to supply values for it from df.
    candidate_identity_cols = {"id"}  # extend if you use other names
    identity_cols_in_table = candidate_identity_cols.intersection(db_cols)

    # Intersection between df columns and table columns,
    # excluding identity columns so Postgres can generate them.
    insert_cols = [
        c for c in db_cols
        if c in df.columns and c not in identity_cols_in_table
    ]
    if not insert_cols:
        raise ValueError(
            "No overlapping columns between DataFrame and DB table "
            f"(table={schema}.{table})"
        )

    df_aligned = df[insert_cols].copy()

    # Insert all rows as-is, no dedup, no uniqueness logic here.
    print('insert - start')
    df_aligned.to_sql(
        name=table,
        con=engine,
        schema=schema,
        if_exists="append",
        index=False,
        method="multi",
        chunksize=chunksize,
    )
    print('insert - end')
    return len(df_aligned)



def get_pg_table(
    engine,
    columns: list[str] | None = None,
    *,
    table: str = "calls",
    schema: str = "public",
    where: str | None = None,     # optional raw WHERE clause
    limit: int | None = None,     # optional LIMIT
) -> pd.DataFrame:
    """
    Fetch selected columns from a Postgres table into a pandas DataFrame.

    Parameters
    ----------
    engine : SQLAlchemy Engine
        The database engine (e.g. create_engine(...)).
    columns : list[str] | None
        List of column names to select. If None or empty -> SELECT *.
        Column names can contain spaces / Hebrew etc.
    table : str
        Table name in Postgres (default: "calls").
    schema : str
        Schema name (default: "public").
    where : str | None
        Optional WHERE clause (without the 'WHERE' keyword), e.g.:
        '\"תאריך שיבוץ\" >= DATE \'2024-01-01\''
    limit : int | None
        Optional LIMIT on number of rows.

    Returns
    -------
    pd.DataFrame
    """
    def q(ident: str) -> str:
        # double-quote and escape internal quotes
        ident = str(ident).replace('"', '""')
        return f'"{ident}"'

    # SELECT list
    if not columns:
        select_list = "*"
    else:
        select_list = ", ".join(q(c) for c in columns)

    full_table = f"{q(schema)}.{q(table)}"

    sql_parts = [f"SELECT {select_list} FROM {full_table}"]
    if where:
        sql_parts.append(f"WHERE {where}")
    if limit is not None:
        sql_parts.append(f"LIMIT {int(limit)}")

    sql = " ".join(sql_parts)

    # Use pandas to execute
    return pd.read_sql_query(text(sql), engine)




# %% 
if __name__ == "__main__":
    os.system('cls') 
    try:
        props = load_properties('config.properties')
        upload_data_flag = props.get("data.uploat")
        engine = create_engine("postgresql+psycopg2://postgres:pmdAdmin@localhost:5433/pazgaz_db")
        DATA_DIR = get_data_dir(props)

        if upload_data_flag == 1:
            
            path = props.get("data.path")
            file_name = props.get("data.file_name")
            sheet_name = props.get("data.sheet_name")
            schema_path = props.get("schema.path")
            
            # %% -- postgres
            schema_colms = postgres_func.load_schema(schema_path + "\\columns.schema.yml")
            conv_schema = get_columns_by_type(schema_colms,'date')
            
            # Create the table in Postgres
            postgres_func.create_table_from_schema(
                engine,
                schema_colms,                      # your dict
                table_name="calls",
                schema_name="public",
                id_col=None,
                natural_pk=None,          # optional but recommended for upserts
            )

            # read the columns header
            print("Uploading csv to pandas...")
            df_format = read_excel_clean_bidi(os.path.join(path, file_name), sheet_name=sheet_name)
            print('data upload - done.')

            df_format = df_format.T.drop_duplicates().T


            for key in conv_schema.keys():
                df_format = convert_date_column_il_to_us(df_format, key, inplace=True) 

            # check for columns with the same title and keep only the first
            df_clean, dropped = drop_duplicate_columns(df_format)

        
            print('upload data to postgres...')        
            rows = load_df_into_pg(df_clean, engine, table="calls", schema="public")
            print('data upload to postgres - Done.')        
            print(f"Inserted {rows} rows")
            
        else:

            print('start app')

            # upload data from postgres:
            cols = ["קריאה", "תאריך שיבוץ","קטגוריה"]

            df_data = get_pg_table(
                engine,
                columns=cols,
                table="calls",
                schema="public",
            )

            day_counts = day_dist(df_data)
            print(day_counts)




            # cols_address = ["רחוב", "מספר בית", "ישוב","טכנאי"]

            # df_data_address = get_pg_table(
            #                 engine,
            #                 columns=cols_address,
            #                 table="calls",
            #                 schema="public",
            #             )

            # df_data_address = make_address(df_data_address, street_col="רחוב", number_col=" מספר בית", city_col="ישוב", new_col="כתובת מלאה")
            # print('marking map...')
            # # tech_location(df,'דוד דוד')
            # tech_location(df_data_address,'אוהד שלומי', output_html=str(DATA_DIR / 'map.html'))

            cols_categ_dist =  [
                "לקוח / מרכזיה",
                "פרטי /מסחרי",
                "סוג לקוח",
                "סיווג קוד קריאה",
                "סיווג קוד פעולה",
                "קוד פעולה",
            ]

            df_data_categ = get_pg_table(
                engine,
                columns=cols_categ_dist,
                table="calls",
                schema="public",
            )

            plot_categorical_distributions(
                df_data_categ,
                cols_categ_dist,
                top_n=20,
                normalize=False,
                include_na=True,
            )


            col_emergency_calls =  [
                "סיווג קוד קריאה", "תאור סיווג קוד קריאה", "קוד פעולה"]
            

            df_emergency_calls = get_pg_table(
                engine,
                columns=col_emergency_calls,
                table="calls",
                schema="public",
            )
            count, values = emergency_call(
                df_emergency_calls,
                col_emergency_calls
                )           
            
            col_call_response =  [
               "סיווג קוד פעולה",
                "תאור סיווג קוד פעולה",
                "תאריך פתיחה",
                "תאריך שיבוץ",
                "תאריך סגירה",
                ]
            

            df_call_response = get_pg_table(
                engine,
                columns=col_call_response,
                table="calls",
                schema="public",
            )

            tbl = call_response_dist(
                df_call_response,
                group_col="סיווג קוד פעולה",
                desc_col="תאור סיווג קוד פעולה",
                open_col="תאריך פתיחה",
                assign_col="תאריך שיבוץ",
                close_col="תאריך סגירה",
                unit="days",
                agg="median"
            )
            
            print('end app')

    except Exception as e:
        print(f"[FATAL] {e}", file=sys.stderr)
        sys.exit(1)