"""Predict, explain, find counterfactuals and perturb rows on this machine.

Only the model export or the feature schema is downloaded; the rows the user
asks about are never sent. There is deliberately no fallback to the server.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable

import httpx
from proxyml_core.export import ExportError, SurrogateExport
from proxyml_core.inference import CONTRIBUTION_NOTE, LocalSurrogate
from proxyml_core.inputs import InputError, normalize_values
from proxyml_core.sampling import compute_outlier_score, synthesize_blended_neighbors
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
    return {**model.explain_rows([instance])[0], "task": model.task, "note": CONTRIBUTION_NOTE}


def explain_batch(model: LocalSurrogate, instances: list) -> dict:
    return {"results": model.explain_rows(instances), "task": model.task, "note": CONTRIBUTION_NOTE}


def _described(model: LocalSurrogate, target_label) -> dict:
    return {
        "feature_names": model.feature_names,
        "feature_types": [f.type for f in model.features],
        "task": model.task,
        "target_label": target_label,
    }


def counterfactual(model: LocalSurrogate, instance: list, target_label, n_neighbors: int, scale: float) -> dict:
    found = model.counterfactuals([instance], target_label, n_neighbors, scale)[0]
    return {**found, **_described(model, target_label)}


def counterfactuals(model: LocalSurrogate, instances: list, target_label, n_neighbors: int, scale: float) -> dict:
    found = model.counterfactuals(instances, target_label, n_neighbors, scale)
    return {"results": found, **_described(model, target_label)}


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
        rows = await asyncio.to_thread(
            synthesize_blended_neighbors,
            instance=row, features=features, outlier_score=compute_outlier_score(row, features),
            n=n, perturbation_scale=scale,
        )
        return {
            "n_samples": len(rows),
            "feature_names": [f.name for f in features],
            "feature_types": [f.type for f in features],
            "samples": [[v.item() if hasattr(v, "item") else v for v in r] for r in rows],
        }

    return await _guard(error_result, work())
