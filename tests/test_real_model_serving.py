"""Serving endpoints with models that were really trained, saved and registered.

The other endpoint tests run without a model or with mocks, which is how two breaks stayed hidden: SHAP explanations
could not open a stored model, and volatility predictions passed columns the model had never seen.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.api import agents
from app.db.model_registry import LocalModelRegistry, ModelRecord
from app.main import app
from app.ml.features.technical import add_technical_features
from app.ml.models import ModelFactory
from app.ml.models.base import ModelMetadata
from app.services import model_cache

for _lib in ("shap", "xgboost", "lightgbm"):
    pytest.importorskip(_lib)

FEATURES = ["rsi_14", "returns_5d", "macd", "bb_position", "volume_ratio"]
client = TestClient(app)


def _prices(n: int = 320) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, n)))
    return pd.DataFrame({
        "ticker": "AAPL", "date": pd.bdate_range("2025-01-01", periods=n), "open": close, "high": close * 1.01,
        "low": close * 0.99, "close": close, "volume": rng.integers(1_000_000, 5_000_000, n).astype(float),
    })


@pytest.fixture
def register(tmp_path, monkeypatch):
    """Train, save and register a small model; the price table answers newest first, like the real one."""
    prices = _prices()
    registry = LocalModelRegistry()
    registry.models_file, registry.runs_file = tmp_path / "models.json", tmp_path / "runs.json"
    monkeypatch.setattr("app.db.model_registry._registry_instance", registry)
    cache = model_cache.get_model_cache()
    cache.clear()
    monkeypatch.setattr(cache, "_promoted_id", None)

    def rows(ticker, limit=30):
        return prices.iloc[::-1].head(limit).to_dict("records")

    monkeypatch.setattr("app.services.predict_service.get_prices", rows)
    monkeypatch.setattr("app.explain.shap_explainer.get_prices", rows)

    def make(model_type: str, label_type: str = "direction") -> str:
        frame = add_technical_features(prices).dropna(subset=FEATURES)
        ahead = frame["close"].shift(-5) / frame["close"] - 1.0
        frame, ahead = frame[ahead.notna()], ahead.dropna()
        task = "regression" if label_type == "volatility" else "classification"
        y = ahead.abs() if task == "regression" else (ahead > 0).astype(int)
        params = {} if model_type == "logistic" else {"task": task}
        model = ModelFactory.create(model_type, **params).fit(frame[FEATURES], y)
        model.metadata = ModelMetadata(model_type=model_type, model_name="tiny", feature_names=FEATURES)
        path = tmp_path / f"{model_type}_{label_type}"
        model.save(path)
        record = ModelRecord(name="tiny", model_type=model_type, tickers=["AAPL"], feature_groups=["ta_basic"],
                             feature_names=FEATURES, label_type=label_type, artifact_path=str(path))
        registry.insert_model(record)
        return record.id

    yield make
    cache.clear()


@pytest.mark.parametrize("model_type", ["logistic", "random_forest", "xgboost", "lightgbm"])
def test_technical_analysis_explains_the_model_that_predicts(register, model_type):
    model_id = register(model_type)
    body = client.post("/agents/technical", json={"ticker": "AAPL", "model_id": model_id}).json()
    assert body["success"], body["error"]
    assert set(body["shap_values"]) == set(FEATURES)
    assert len(body["top_features"]) == 5
    # the explained day is the predicted day: the newest one
    newest = add_technical_features(_prices()).iloc[-1]
    assert body["raw_features"]["rsi_14"] == pytest.approx(newest["rsi_14"])


def test_explain_uses_the_promoted_model(register):
    model_cache.get_model_cache()._promoted_id = register("xgboost")
    data = client.get("/explain?ticker=AAPL").json()["data"]
    assert data["success"], data["error"]
    assert {f["feature"] for f in data["top_features"]} == set(FEATURES)
    assert set(data["feature_importance"]) == set(FEATURES)


def test_explain_survives_a_gap_in_the_newest_values(register, monkeypatch):
    """A feature without a value today is left out; the answer stays valid JSON."""
    model_cache.get_model_cache()._promoted_id = register("xgboost")
    monkeypatch.setattr("app.explain.shap_explainer.add_technical_features",
                        lambda df: add_technical_features(df).assign(volume_ratio=np.nan))
    response = client.get("/explain?ticker=AAPL")
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["success"], data["error"]
    assert "volume_ratio" not in data["feature_values"]


def test_a_forecast_goes_on_record_with_the_model_that_made_it(register, monkeypatch):
    noted = []
    for service in ("predict_service", "volatility_predict_service"):
        monkeypatch.setattr(f"app.services.{service}.write_down", lambda *note: noted.append(note))
    direction, volatility = register("xgboost"), register("xgboost", "volatility")
    model_cache.get_model_cache()._promoted_id = direction
    up = client.post("/predict", json={"ticker": "AAPL"}).json()["probability"]["up"]
    vol = client.post("/predict/volatility", json={"ticker": "AAPL"}).json()["predicted_volatility"]
    assert noted == [("direction", direction, "AAPL", up, 1 if up > 0.5 else -1), ("volatility", volatility, "AAPL", vol)]


def test_volatility_prediction_with_a_stored_model(register):
    model_id = register("xgboost", "volatility")
    body = client.post("/predict/volatility", json={"ticker": "AAPL", "model_id": model_id}).json()
    assert body["success"], body["error"]
    assert 0 < body["predicted_volatility"] < 1


# ---- a direction model must not answer for a volatility model ------------------------------------------------------


def test_volatility_without_a_model_id_uses_the_volatility_model(register):
    direction, volatility = register("xgboost"), register("xgboost", "volatility")
    model_cache.get_model_cache()._promoted_id = direction
    body = client.post("/predict/volatility", json={"ticker": "AAPL"}).json()
    assert body["success"], body["error"]
    assert body["model_id"] == volatility
    assert 0 < body["predicted_volatility"] < 1


def test_volatility_is_refused_when_there_are_only_direction_models(register):
    direction = register("xgboost")
    model_cache.get_model_cache()._promoted_id = direction
    for asked in (None, direction):
        assert client.post("/predict/volatility", json={"ticker": "AAPL", "model_id": asked}).json()["success"] is False


def test_model_backtest_with_a_stored_model(register, monkeypatch):
    prices = _prices()
    monkeypatch.setattr("app.backtest.engine.get_prices", lambda ticker, limit=30: prices.head(limit).to_dict("records"))
    response = client.post("/backtest", json={"model_id": register("lightgbm"), "tickers": ["AAPL"]})
    assert response.status_code == 200, response.text


# ---- meta-labeling: train, store, score ------------------------------------------------------------------------------


@pytest.fixture
def train_meta(register, monkeypatch, tmp_path):
    """Train and register a meta-model with the real pipeline on the same prices; returns (answer, what training saw)."""
    from app.services import meta_label_service as service
    from app.services.primary_signal_service import PrimarySignalSpec

    seen: dict = {}
    real_events, real_features = service.triple_barrier_events, service.build_event_features
    monkeypatch.setattr(service, "_fetch_ohlc", lambda ticker, days: _prices().drop(columns="ticker"))
    monkeypatch.setattr(service, "triple_barrier_events", lambda *a, **k: seen.setdefault("events", real_events(*a, **k)))
    monkeypatch.setattr(service, "build_event_features", lambda **k: seen.setdefault("X", real_features(**k)))
    monkeypatch.setattr("app.core.settings.settings.STORAGE_LOCAL_PATH", str(tmp_path / "meta"))

    def train(strategy: str = "rsi_strategy", **kwargs):
        seen.clear()
        spec = PrimarySignalSpec(source="strategy", strategy_name=strategy)
        request = service.MetaLabelTrainRequest(ticker="AAPL", primary=spec, tp_k=2.0, sl_k=1.0, timeout_days=5, cv_n_splits=3, **kwargs)
        return service.train_meta_label_model(request), dict(seen)

    return train


@pytest.mark.parametrize("strategy", ["rsi_strategy", "ma_crossover", "ma_cross", "bollinger_breakout"])
def test_every_price_strategy_can_be_scored(train_meta, strategy):
    trained, _ = train_meta(strategy)
    response = client.post("/api/signal-score", json={"ticker": "AAPL", "meta_model_id": trained["model_id"]})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["signal_date"] == str(_prices()["date"].iloc[-1].date())
    if body["triggered"]:
        assert 0 < body["reliability_score"] < 1
        assert body["meta_model"]["cv_auc"] == trained["cv_metrics"]["auc_mean"]
    covered = client.get("/api/meta-label/coverage", params={"strategy": "ma_crossover" if strategy == "ma_cross" else strategy}).json()
    assert covered["count"] == 1


def test_scoring_sees_the_features_of_training(train_meta):
    from app.services.model_cache import get_model_cache

    trained, seen = train_meta()
    model = get_model_cache().get(trained["model_id"])
    for i in (-1, -40, -80):
        event = seen["events"].iloc[i]
        body = client.post("/api/signal-score", json={
            "ticker": "AAPL", "meta_model_id": trained["model_id"], "signal": int(event["primary_signal"]),
            "timestamp": str(event["event_time"])[:10],
        }).json()
        assert body["reliability_score"] == pytest.approx(float(model.predict_proba(seen["X"].iloc[[i]].to_numpy())[0, 1]))


def test_a_day_without_prices_is_refused(train_meta):
    trained, _ = train_meta()
    ask = {"ticker": "AAPL", "meta_model_id": trained["model_id"], "signal": 1, "timestamp": "2025-01-05"}  # a Sunday
    response = client.post("/api/signal-score", json=ask)
    assert (response.status_code, response.json()["detail"]) == (400, "timestamp_out_of_range:2025-01-05")


def test_unknown_or_other_models_cannot_score(register):
    for model_id in ("nope", register("xgboost")):
        assert client.post("/api/signal-score", json={"ticker": "AAPL", "meta_model_id": model_id}).status_code == 404


def test_barriers_are_multiples_of_a_days_move(train_meta):
    """With an annual volatility the barriers were 16 times too wide and nearly every event ended by timeout."""
    _, seen = train_meta()
    ended = seen["events"]["t1_barrier"].value_counts(normalize=True)
    assert ended.get("timeout", 0) < 0.5


def test_meta_model_keeps_its_type_and_metrics(train_meta):
    trained, _ = train_meta(model_type="lightgbm")
    record = client.get(f"/models/{trained['model_id']}").json()
    assert record["model_type"] == "lightgbm"
    assert record["extras"]["meta_label"]["cv"]["metrics"] == trained["cv_metrics"]


def test_ablation_groups_change_the_columns():
    from app.services.meta_label_service import _apply_ta_features

    prices = _prices().drop(columns="ticker")
    basic, more = (set(_apply_ta_features(prices, g).columns) - set(prices.columns) for g in (["ta_basic"], ["ta_basic", "momentum"]))
    assert basic == {"ma_5", "ma_10", "ma_20", "ema_12", "ema_26"}
    assert more - basic == {"rsi_14", "returns_1d", "returns_5d", "returns_20d"}
    ask = {"ticker": "AAPL", "targets": ["direction"], "feature_sets": [{"name": "a", "groups": ["ta_basic"]}, {"name": "b", "groups": ["sentiment"]}]}
    response = client.post("/api/ablation/run", json=ask)
    assert (response.status_code, response.json()["detail"]) == (400, "unknown_feature_set:sentiment")


@pytest.fixture
def can_train(register, monkeypatch, tmp_path):
    """Trainings learn from made-up prices, and whatever they keep goes to a folder of its own."""
    from app.core.settings import settings

    prices = _prices(700)
    provider = type("P", (), {"fetch": lambda self, *a, **k: prices.copy()})()
    monkeypatch.setattr("app.ml.dataset.builder.get_market_provider", lambda *a, **k: provider)
    monkeypatch.setattr("app.services.meta_label_service._fetch_ohlc", lambda *a: prices.drop(columns="ticker"))
    monkeypatch.setattr(settings, "STORAGE_LOCAL_PATH", str(tmp_path / "kept"))
    monkeypatch.setattr("app.api.train._check_queue_backend", lambda: False)  # answer with the finished model


def test_a_training_run_says_what_it_did_and_when(can_train):
    made = client.post("/train", json={"tickers": ["AAPL"], "label_type": "volatility", "model_type": "logistic", "feature_groups": ["realized_vol"]})
    assert made.status_code == 200, made.text
    [run] = client.get("/runs").json()["runs"]
    assert run == client.get(f"/runs/{made.json()['training_run_id']}").json()
    assert (run["status"], run["label_type"], run["model_id"]) == ("completed", "volatility", made.json()["id"])
    assert run["started_at"].endswith("+00:00") and run["started_at"] < run["ended_at"]
    assert run["data_info"]["train_samples"] > 300
    assert [len(client.get(f"/runs?status={s}").json()["runs"]) for s in ("completed", "failed")] == [1, 0]


def test_an_ablation_leaves_no_models_behind(can_train, tmp_path):
    """They are only measured; kept, they would show up in the leaderboard and the signal console."""
    ask = {"ticker": "AAPL", "targets": ["direction", "volatility", "meta_label"],
           "feature_sets": [{"name": "a", "groups": ["ta_basic"]}, {"name": "b", "groups": ["ta_basic", "momentum"]}]}
    matrix = client.post("/api/ablation/run", json=ask).json()["matrix"]
    measured = {target: [cell.get(name) for cell in matrix[target].values()] for target, name in
                (("direction", "auc"), ("volatility", "qlike"), ("meta_label", "auc_mean"))}
    assert all(isinstance(v, float) for values in measured.values() for v in values), matrix
    assert client.get("/models?status=active&limit=50").json()["models"] == []
    assert [p for p in (tmp_path / "kept").rglob("*") if p.is_file()] == []


def test_technical_signals_come_from_the_models_features(register):
    body = client.post("/agents/technical", json={"ticker": "AAPL", "model_id": register("xgboost")}).json()
    assert [s["indicator"] for s in body["signals"]] == ["RSI", "MACD"]  # FEATURES has rsi_14 and macd, no moving averages


def test_relative_features_are_said_in_words():
    signals = agents._build_technical_signals({"price_vs_ma20": 0.021, "price_vs_ma50": -0.013})
    assert [(s.indicator, s.signal, s.description) for s in signals] == [
        ("MA_20", "bullish", "Price 2.1% above its 20-day average"),
        ("MA_50", "bearish", "Price 1.3% below its 50-day average"),
    ]
    said = {name: agents._get_feature_description(name, value, "bullish") for name, value in {
        "returns_5d": 0.052, "price_vs_ma50": -0.01, "rv_60": 0.223, "range_vol_20": 0.18, "mom_12_1": 0.31}.items()}
    assert said == {
        "returns_5d": "+5.2% over the last 5 trading days", "price_vs_ma50": "1.0% below the 50-day average",
        "rv_60": "Volatility of 22% a year, from the daily returns of the last 60 days",
        "range_vol_20": "Volatility of 18% a year, from the daily ranges of the last 20 days", "mom_12_1": "mom_12_1 at 0.31",
    }


def test_visitors_cannot_change_the_models_of_the_public_demo(register, monkeypatch):
    from app.core.settings import settings

    model_id = register("xgboost")
    changes = [("PATCH", f"/models/{model_id}", {"name": "mine"}), ("DELETE", "/models/promoted", None),
               ("DELETE", "/models/cache", None), ("DELETE", f"/models/{model_id}", None)]
    monkeypatch.setattr(settings, "ENV", "prod")
    assert {client.request(method, path, json=body).status_code for method, path, body in changes} == {403}
    assert client.get(f"/models/{model_id}").json()["status"] == "active"
    monkeypatch.setattr(settings, "ENV", "dev")
    assert [client.request(method, path, json=body).status_code for method, path, body in changes] == [200] * 4
    assert client.get(f"/models/{model_id}").json()["status"] == "deleted"


def test_only_a_direction_model_can_be_promoted(register):
    direction, volatility = register("xgboost"), register("xgboost", "volatility")
    assert client.post(f"/models/{volatility}/promote").status_code == 400
    assert client.post(f"/models/{direction}/promote").json()["promoted_id"] == direction
