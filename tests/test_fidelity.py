"""proxyml_check_fidelity: same numbers as the SDK, and nothing from the file in any request or answer."""
import asyncio
import copy
import json

import httpx
import numpy as np
import pandas as pd
import pytest

from mcp_proxyml import local, server
from tests.test_server import LOCAL_EXPORT

SECRETS = ("SECRET", "41234.5")


def _export(kind):
    export = copy.deepcopy(LOCAL_EXPORT)
    if kind == "regression":
        export.update(task="regression", classes=None, metrics={"r2": 0.9})
    elif kind == "multiclass":
        classes = ["high", "low", "mid"]
        export.update(classes=classes, metrics={"f1": 0.9, "accuracy": 0.9}, per_class_intercepts=[
            {"class_label": c, "intercept": b} for c, b in zip(classes, [0.0, 0.1, 0.2])])
        export.pop("intercept")
        income, city = export["features"]
        income.pop("coefficient"), city.pop("category_coefficients")
        income["per_class_coefficients"] = [
            {"class_label": c, "coefficient": b} for c, b in zip(classes, [2.0, -2.0, 0.0])]
        city["per_class_coefficients"] = [
            {"class_label": c, "category_coefficients": b}
            for c, b in zip(classes, [[0.5, -0.5], [0.0, 0.0], [-0.5, 0.5]])]
    else:
        export.update(metrics={"f1": 0.9, "accuracy": 0.9})
    return export


@pytest.fixture
def check(monkeypatch, tmp_path):
    """Run the tool on a frame (or raw text); every request and every answer is searched for the secrets."""
    real = httpx.AsyncClient

    def run(data, col="model_says", kind="binary", export=None):
        def handler(request):
            assert request.method == "GET" and not request.content
            assert not any(s in str(request.url) + str(request.headers) for s in SECRETS)
            if request.url.path.endswith("/surrogate/models"):
                return httpx.Response(200, json={"models": [{"version": "v1"}], "total": 1})
            return httpx.Response(200, json=export or _export(kind))

        monkeypatch.setenv("PROXYML_API_KEY", "fidelity-key")
        monkeypatch.setattr(server.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
        local._cache.clear()
        path = tmp_path / "scored.csv"
        path.write_text(data) if isinstance(data, str) else data.to_csv(path, index=False)
        result = asyncio.run(server.proxyml_check_fidelity(str(path), col))
        said = json.dumps(result, allow_nan=False)
        assert not any(s in said for s in SECRETS), said
        return result
    return run


def frame(kind="binary", n=200):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"note": "SECRET", "income": rng.normal(50000, 10000, n), "city": rng.choice(["a", "b"], n)})
    df["model_says"] = {
        "binary": np.where(df["income"] > 52000, "yes", "no"),
        "multiclass": np.select([df["income"] > 54000, df["income"] < 47000], ["high", "low"], "mid"),
        "regression": df["income"] / 5000 - 10,
    }[kind]
    return df


@pytest.mark.parametrize("kind", ["binary", "multiclass", "regression"])
def test_gives_the_same_answer_as_the_sdk(check, monkeypatch, kind):
    proxyml = pytest.importorskip("proxyml")
    from proxyml_core.export import SurrogateExport
    from proxyml_core.inference import LocalSurrogate

    df = frame(kind)
    df.loc[4, "income"] = np.nan
    df.loc[7:9, "city"] = "elsewhere"
    ours = check(df, kind=kind)
    export = SurrogateExport.from_dict(_export(kind))
    monkeypatch.setattr(proxyml.client, "_load_surrogate", lambda version: (LocalSurrogate(export), None))
    sdk = proxyml.check_fidelity(df.drop(columns="model_says"), lambda f: df.loc[f.index, "model_says"])
    for key in ("metrics", "reported_metrics", "difference", "n_rows", "n_skipped", "unseen_categories", "task", "model_version"):
        assert ours[key] == (pytest.approx(sdk[key]) if key in ("metrics", "difference") else sdk[key])
    assert ours.get("majority_share") == sdk.get("majority_share")
    assert ours["n_rows"] == 199 and "data row 5: Feature 'income'" in ours["warnings"][0]
    assert "model's own predictions" in ours["note"]


def test_bad_values_are_located_but_never_repeated(check):
    df = frame().astype({"income": object})
    df.loc[2, "income"] = "SECRET"
    assert "data row 3: Feature 'income' must be a number" in check(df)["warnings"][0]
    assert "Data row 1" in check(df.assign(income="SECRET"))["detail"]
    assert "income" in check(df.assign(income="inf"))["detail"]


def test_the_wrong_column_is_not_repeated_either(check):
    df = frame()
    assert "200 different" not in check(df, "note")["detail"] and "is a class" in check(df, "note")["detail"]
    some = df.copy()
    some.loc[:149, "model_says"] = "SECRET"
    result = check(some)
    assert any("on 150 rows" in w for w in result["warnings"]) and result["metrics"]["accuracy"] <= 0.25
    assert "are not" in check(df, "note", kind="regression")["detail"]


def test_refusals(check):
    df = frame()
    assert "is a feature" in check(df, "city")["detail"]
    assert "['city']" in check(df.drop(columns="city"))["detail"]
    assert "['nope']" in check(df, "nope")["detail"]
    blank = df.copy()
    blank.loc[:2, "model_says"] = None
    assert check(blank)["detail"].startswith("3 of 200 rows have no prediction")
    assert "no rows" in check(df.head(0))["detail"]
    assert check("")["error"] is True
    assert "header row" in check("SECRET,41234.5,a,no\nSECRET,41234.5,b,no\n")["detail"]
    assert check("income,city,model_says\n41234.5,a,no\n41234.5,a,no,SECRET,SECRET\n")["error"] is True
    missing = asyncio.run(server.proxyml_check_fidelity("/nope.csv", "x"))
    assert missing["error"] is True


@pytest.mark.parametrize("labels", [(0, 1), (0.0, 1.0), (False, True)])
def test_labels_match_whatever_the_csv_makes_of_them(check, labels):
    export = _export("binary")
    export["classes"] = ["False", "True"] if labels[0] is False else ["0", "1"]
    df = frame()
    score = 2 * (df["income"] - 50000) / 10000 + np.where(df["city"] == "a", 0.5, -0.5)
    df["model_says"] = [labels[int(s > 0)] for s in score]
    assert check(df, export=export)["metrics"] == {"f1": 1.0, "accuracy": 1.0}


def test_array_columns_need_not_be_in_the_csv(check):
    export = _export("binary")
    export["schema_definition"] = export["schema_definition"] + [
        {"name": "emb", "type": "array", "width": 2, "mean": [0.0, 0.0], "std": [1.0, 1.0], "rms_radius": 1.4}]
    assert check(frame(), export=export)["n_rows"] == 200


def _with_visits_and_grade():
    export = _export("binary")
    export["features"] += [
        {"name": "visits", "type": "count", "scaler_mean": 1.0, "scaler_scale": 1.0, "coefficient": 0.1},
        {"name": "grade", "type": "categorical_ordinal", "ordinal_categories": ["1", "2", "3"], "coefficient": 0.1},
    ]
    export["schema_definition"] = export["schema_definition"] + [
        {"name": "visits", "type": "count", "lambda": 1.0, "min": 0, "max": 9},
        {"name": "grade", "type": "categorical_ordinal", "categories": [1, 2, 3], "probabilities": [0.3, 0.3, 0.4]},
    ]
    return export


@pytest.mark.parametrize("col", ["city", "grade", "visits"])
@pytest.mark.parametrize("value", ["SECRET", 41234.5, -41234.5])
@pytest.mark.parametrize("every_row", [False, True])
def test_values_the_surrogate_has_not_seen_are_not_repeated(check, col, value, every_row):
    df = frame().assign(visits=1, grade=2).astype({"city": object, "grade": object, "visits": object})
    df.loc[slice(None) if every_row else 3, col] = value
    result = check(df, export=_with_visits_and_grade())  # searches the answer for the value
    if col != "visits":  # an unseen category is scored as unknown, not skipped, and counted
        n = 200 if every_row else 1
        assert result["n_rows"] == 200 and result["unseen_categories"] == {col: n}
        assert any(f"{n} of 200 scored rows have a value of '{col}'" in w for w in result["warnings"])
