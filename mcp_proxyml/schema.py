import logging

import numpy as np
import pandas as pd
from pandas.api.types import is_float_dtype, is_integer_dtype
from proxyml_core.schema import integer_kind

logger = logging.getLogger(__name__)


def _check_usable(df: pd.DataFrame) -> None:
    """Refuse columns with nothing to summarize, or whose mean would not be a number."""
    if len(df) == 0:
        raise ValueError("The data has no rows.")
    empty, infinite = [], []
    for col in df.columns:
        s = df[col]
        if s.isna().all():
            empty.append(str(col))
        elif is_float_dtype(s) and np.isinf(s.to_numpy(dtype=float, na_value=np.nan)).any():
            infinite.append(str(col))
    problems = []
    if empty:
        problems.append(f"Drop columns without any values: {', '.join(empty)}.")
    if infinite:
        problems.append(f"Replace the infinite values, or drop the rows, in: {', '.join(infinite)}.")
    if problems:
        raise ValueError(" ".join(problems))


def infer_schema(
    df: pd.DataFrame,
    immutable_cols: list[str] | None = None,
    allow_high_cardinality: list[str] | None = None,
) -> dict:
    """Infer a ProxyML feature schema from a DataFrame.

    Integers that look like counts become 'count', short runs of small numbers
    (ratings, 0/1 flags) 'categorical_ordinal', and the rest (years, scores,
    amounts) 'continuous'.
    """
    if immutable_cols:
        unknown = set(immutable_cols) - set(df.columns)
        if unknown:
            logger.warning("immutable_cols not found in DataFrame and will be ignored: %s", sorted(unknown))

    _check_usable(df)
    features = []
    for col in df.columns:
        immutable = immutable_cols is not None and col in immutable_cols
        nums = df[col].dropna()
        kind = integer_kind(nums.to_numpy(dtype=float)) if is_integer_dtype(df[col]) else None
        if is_float_dtype(df[col]) or kind == "continuous":
            feature = {
                "type": "continuous",
                "name": col,
                "mean": float(np.nanmean(df[col])),
                "std": float(np.nanstd(df[col])),
                "min": float(np.nanmin(df[col])),
                "max": float(np.nanmax(df[col])),
            }
        elif df[col].dtype == bool:
            feature = _categorical(col, df[col])
        elif kind == "categorical_ordinal":
            freq = nums.astype(int).value_counts(normalize=True).sort_index()
            feature = {
                "type": "categorical_ordinal",
                "name": col,
                "categories": [int(v) for v in freq.index],
                "probabilities": [_share(p) for p in freq],
            }
        elif kind == "count":
            feature = {
                "type": "count",
                "name": col,
                "lambda": float(np.nanmean(df[col])),
                "max": float(np.nanmax(df[col])),
            }
        else:
            feature = _categorical(col, df[col])
            if col not in (allow_high_cardinality or []):
                _check_categories(list(feature["valid_categories"]), int(df[col].count()), col)
        feature["immutable"] = immutable
        features.append(feature)
    return {
        "features": features,
        # Row count the statistics came from. Passed through to proxyml_put_schema,
        # it lets data-drift checks allow for noisy statistics from small data.
        "n_samples": int(len(df)),
        "_note": (
            "Auto-generated schema. Review and adjust types as needed. "
            "Integer columns become count, categorical_ordinal (ratings, flags) or continuous depending on "
            "their range and spread."
        ),
    }


def _category_key(v) -> str:
    """Booleans are written as the server writes them ("true"/"false")."""
    if isinstance(v, (bool, np.bool_)):
        return "true" if v else "false"
    return str(v)


def _share(p) -> float:
    """A category's frequency. Fewer decimals can push the total too far from 1 to be accepted."""
    return round(float(p), 12)


# Every distinct category is uploaded, so a column of names, emails or ids would send raw data.
MAX_CATEGORIES = 100


def _check_categories(values: list, n_rows: int, name: str) -> None:
    if len(values) > MAX_CATEGORIES or (n_rows >= 20 and len(values) > n_rows / 2):
        raise ValueError(
            f"Column '{name}' has {len(values)} distinct values in {n_rows} rows. Category names are "
            "uploaded with the schema, so this looks like raw data (names, emails, ids, free text). "
            f"Remove the column, or list it in allow_high_cardinality to upload its values."
        )


def _categorical(col: str, series: pd.Series) -> dict:
    counts = series.value_counts(normalize=True)
    return {
        "type": "categorical",
        "name": col,
        "valid_categories": {_category_key(k): _share(v) for k, v in counts.items()},
    }


# ---------------------------------------------------------------------------
# Summarizing data against an existing schema's types
# ---------------------------------------------------------------------------
#
# infer_schema() infers types from dtypes, so a column the model's schema treats
# as ordinal (or count, or categorical) can come out as something else, which a
# drift check would report as a false "type_changed". infer_schema_like()
# summarizes each column as the *baseline's* type instead, but only when the
# values really fit it; a value that does not fit is summarized as what it looks
# like, so a genuine type change still shows up. Same rules as the dashboard's
# CSV check and the proxyml SDK's get_schema_like().


def _as_numbers(s: pd.Series) -> pd.Series | None:
    """The column as numbers, or None if any value is not numeric (booleans are not)."""
    if s.dtype == bool:
        return None
    nums = pd.to_numeric(s, errors="coerce")
    return None if nums.isna().any() else nums


def _label(v):
    """A category label as infer_schema() would store it: 1.0 -> 1, numpy scalars -> Python."""
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def _frequencies(s: pd.Series) -> dict:
    freq: dict = {}
    for v, share in s.value_counts(normalize=True).items():
        freq[_label(v)] = freq.get(_label(v), 0.0) + float(share)
    return freq


def _continuous(name: str, nums: pd.Series) -> dict:
    nums = nums.astype(float)
    return {
        "type": "continuous", "name": name,
        "mean": float(np.nanmean(nums)), "std": float(np.nanstd(nums)),
        "min": float(np.nanmin(nums)), "max": float(np.nanmax(nums)),
    }


def _observed(name: str, s: pd.Series, nums: pd.Series | None) -> dict:
    if nums is not None:
        return _continuous(name, nums)
    return {"type": "categorical", "name": name,
            "valid_categories": {str(k): _share(v) for k, v in _frequencies(s).items()}}


def _new_values(base: dict, feature: dict) -> list:
    """Category names in a drift summary that the model's schema does not already hold."""
    observed = feature.get("valid_categories") or feature.get("categories") or []
    if feature.get("type") == "numeric_ordinal":
        return []
    known = {str(k).lower() for k in (base.get("valid_categories") or base.get("categories") or [])}
    return [k for k in observed if str(k).lower() not in known]


def _summarize_like(base: dict, s: pd.Series, allowed: bool = False) -> dict:
    name = base["name"]
    nums = _as_numbers(s)
    kind = base.get("type")
    if kind == "continuous":
        feature = _continuous(name, nums) if nums is not None else _observed(name, s, nums)
    elif kind == "count":
        if nums is None or not (nums % 1 == 0).all() or (nums < 0).any():
            feature = _observed(name, s, nums)
        else:
            feature = {"type": "count", "name": name, "lambda": float(nums.mean()), "max": float(nums.max())}
    elif kind == "numeric_ordinal":
        if nums is None or not (nums % 1 == 0).all():
            feature = _observed(name, s, nums)
        else:
            feature = {
                "type": "numeric_ordinal", "name": name,
                "categories": sorted({int(v) for v in nums}),
                "mean": float(nums.mean()), "std": float(nums.std(ddof=0)),
            }
    elif kind == "categorical_ordinal":
        freq = _frequencies(s)
        by_text = {str(k): v for k, v in freq.items()}
        known = {str(c) for c in base["categories"]}
        # Keep the baseline's category order and append values it has never seen,
        # so a new category is visible to the comparison.
        extra = [k for k in freq if str(k) not in known]
        feature = {
            "type": "categorical_ordinal", "name": name,
            "categories": [*base["categories"], *extra],
            "probabilities": [_share(by_text.get(str(c), 0.0)) for c in base["categories"]]
                             + [_share(freq[k]) for k in extra],
        }
    else:
        feature = _observed(name, s, None)  # categorical, or a type this version does not know
        if s.dtype == bool and kind == "categorical":
            # match the baseline's spelling ("True" from a CSV, "true" from the SDK)
            spelled = {str(k).lower(): k for k in base.get("valid_categories", {})}
            feature["valid_categories"] = {spelled.get(k, k): v for k, v in feature["valid_categories"].items()}
    if not allowed:
        _check_categories(_new_values(base, feature), len(s), name)
    feature["immutable"] = bool(base.get("immutable", False))
    return feature


def infer_schema_like(df: pd.DataFrame, baseline_features: list[dict], allow_high_cardinality: list[str] | None = None) -> dict:
    """Summarize a DataFrame using the column types of an existing schema.

    baseline_features is the "features" list of the model's schema. Columns the
    baseline has follow its type when their values fit; columns it lacks are
    inferred as infer_schema() would; entirely empty columns are left out so the
    server reports them as removed.
    """
    known = {f["name"]: f for f in baseline_features}
    features: list[dict] = []
    for col in df.columns:
        s = df[col].dropna()
        if len(s) == 0:
            continue
        _check_usable(s.to_frame())
        if col in known:
            features.append(_summarize_like(known[col], s, col in (allow_high_cardinality or [])))
        else:
            features.extend(infer_schema(df[[col]], allow_high_cardinality=allow_high_cardinality)["features"])
    return {"features": features, "n_samples": int(len(df))}
