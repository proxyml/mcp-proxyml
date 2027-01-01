"""Predict, explain, find counterfactuals and perturb rows on this machine.

Only the model export or the feature schema is downloaded; the rows the user
asks about are never sent. There is deliberately no fallback to the server.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable

import httpx
import pandas as pd
from proxyml_core.export import ExportError, SurrogateExport
from proxyml_core.fidelity import compare_predictions, scorable_rows
from proxyml_core.inference import CONTRIBUTION_NOTE, LocalSurrogate
from proxyml_core.inputs import InputError, normalize_values
from proxyml_core.neighbors import row_neighbors
from proxyml_core.schema import FeatureSchema

_cache: dict[tuple, tuple[LocalSurrogate, str | None]] = {}


class ApiError(Exception):
    def __init__(self, response: httpx.Response):
        super().__init__(response.text)
        self.response = response


async def _get(client: httpx.AsyncClient, path: str, **kwargs) -> dict:
    r = await client.get(path, **kwargs)
    if not r.is_success:
        raise ApiError(r)
    return r.json()


async def _load(client: httpx.AsyncClient, version: str | None) -> tuple[LocalSurrogate, str | None]:
    if version is None:
        models = (await _get(client, "/surrogate/models", params={"limit": 1}))["models"]
        if not models:
            raise ExportError("No surrogate model found. Train one first.")
        version = models[0]["version"]
    key = (str(client.base_url), os.environ.get("PROXYML_API_KEY", ""), version)
    if key not in _cache:
        export = SurrogateExport.from_dict(await _get(client, f"/surrogate/models/{version}/export"))
        _cache[key] = (LocalSurrogate(export), export.schema_warning)
    return _cache[key]


async def _guard(error_result: Callable, work) -> dict:
    """Run ``work``, turning expected failures into the tools' error dict."""
    try:
        return await work
    except ApiError as e:
        return error_result(e.response)
    except (InputError, ExportError, ValueError, TypeError) as e:
        return {"error": True, "detail": str(e)}


async def run(client: httpx.AsyncClient, error_result: Callable, version: str | None, call) -> dict:
    """call(model) on the local copy of a surrogate, with the common response fields."""
    async def work():
        model, schema_warning = await _load(client, version)
        body = await asyncio.to_thread(call, model)
        return {**body, "model_version": model.model_version, "schema_warning": schema_warning}

    return await _guard(error_result, work())


def predict(model: LocalSurrogate, instance: list) -> dict:
    predictions, probabilities = model.predict_rows([instance])
    return {"prediction": predictions[0], "probabilities": None if probabilities is None else probabilities[0]}


def predict_batch(model: LocalSurrogate, instances: list) -> dict:
    predictions, probabilities = model.predict_rows(instances)
    return {"predictions": predictions, "probabilities": probabilities}


def explain(model: LocalSurrogate, instance: list) -> dict:
    return {**model.explain_rows([instance])[0], "task": model.task, "direction": model.contribution_direction,
            "note": CONTRIBUTION_NOTE}


def explain_batch(model: LocalSurrogate, instances: list) -> dict:
    return {"results": model.explain_rows(instances), "task": model.task, "direction": model.contribution_direction,
            "note": CONTRIBUTION_NOTE}


def _described(model: LocalSurrogate, target_label) -> dict:
    return {
        "feature_names": model.feature_names,
        "feature_types": [f.type for f in model.features],
        "task": model.task,
        "target_label": target_label,
    }


def counterfactual(model: LocalSurrogate, instance: list, target_label) -> dict:
    found = model.counterfactuals([instance], target_label)[0]
    return {**found, **_described(model, target_label)}


def counterfactuals(model: LocalSurrogate, instances: list, target_label) -> dict:
    found = model.counterfactuals(instances, target_label)
    return {"results": found, **_described(model, target_label)}


def fidelity(model: LocalSurrogate, csv_path: str, predictions_col: str) -> dict:
    """Compare the surrogate with the predictions in a CSV.

    Whatever this returns or raises goes to the AI provider, so it must never repeat a value from the file. That
    includes its column names: in a file without a header row they are somebody's data.
    """
    if predictions_col in model.feature_names:
        raise ValueError(
            f"'{predictions_col}' is a feature of this surrogate. Pass the column that holds the model's predictions."
        )
    df = pd.read_csv(csv_path)
    # Array values are never scored, so a CSV need not have them.
    needed = [f.name for f in model.features if f.type != "array"] + [predictions_col]
    missing = [name for name in needed if name not in df.columns]
    if missing:
        raise ValueError(f"The CSV lacks these columns: {missing}. Its first line must be a header row.")
    n_blank = int(df[predictions_col].isna().sum())
    if n_blank:
        raise ValueError(
            f"{n_blank} of {len(df)} rows have no prediction in '{predictions_col}' (empty, or a word such as None or "
            "NA that reads as empty). Every row needs one."
        )
    columns = [[None] * len(df) if f.type == "array" else df[f.name].tolist() for f in model.features]
    rows = [list(row) for row in zip(*columns)]
    kept, skipped = scorable_rows(rows, model.features)
    if not kept:
        why = f"Data row {skipped.index + 1}: {skipped.error.without_value}" if skipped else "The file has no rows."
        raise ValueError(f"No row can be scored by the surrogate. {why}")
    predictions = df[predictions_col].tolist()
    result = compare_predictions(
        model, [rows[i] for i in kept], [predictions[i] for i in kept],
        n_skipped=len(rows) - len(kept), first_skipped=skipped, quote_values=False,
    )
    return {**result, "note": (
        f"Agreement between the surrogate and the values in '{predictions_col}', which should be your model's own "
        "predictions. If they are real outcomes instead, this measures something else. 'reported_metrics' comes from "
        "the samples the surrogate was trained with."
    )}


async def blend(
    client: httpx.AsyncClient, error_result: Callable, schema_name: str, instance: list, n: int,
    perturbation_scale: float | None,
) -> dict:
    """Synthetic rows from the schema and around a real instance."""
    scale = 0.1 if perturbation_scale is None else perturbation_scale

    async def work():
        if not 0 < scale <= 1:
            raise InputError("perturbation_scale must be greater than 0 and at most 1")
        schema = FeatureSchema.from_dict(await _get(client, f"/schema/{schema_name}"))
        features = schema.features
        row = normalize_values(instance, features)
        rows = await asyncio.to_thread(row_neighbors, row, features, n, scale)
        return {
            "n_samples": len(rows),
            "feature_names": [f.name for f in features],
            "feature_types": [f.type for f in features],
            "samples": [[v.item() if hasattr(v, "item") else v for v in r] for r in rows],
        }

    return await _guard(error_result, work())
