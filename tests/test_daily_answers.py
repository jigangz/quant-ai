"""The ranking and its back-test are made by the refresh script and only handed out by the API: app/services/daily_answers.py."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from app.main import app
from app.services import daily_answers
from scripts import backfill_prices
from tests.test_v5_phase_d_ranking import _prices_dict, _train_tiny_xs

client = TestClient(app)
RANKING, BACKTEST = "/predict/ranking", "/backtest/ranking"


@pytest.fixture
def db(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'live.db'}")
    monkeypatch.setattr("app.db.engine._engine", engine)
    with engine.begin() as con:
        con.execute(text("create table prices (ticker text, date text)"))
        con.execute(text("insert into prices values ('AAPL', '2026-12-24')"))
        con.execute(text("create table daily_answers (name text primary key, body text not null, made_at text)"))
    return engine


@pytest.fixture
def made(monkeypatch):
    """What the API makes itself; `made.answer` is what comes out."""
    class Made(list):
        answer = {"success": True, "rankings": [{"ticker": "A"}, {"ticker": "B"}]}

    calls = Made()

    def make(name):
        return lambda self=None, **asked: calls.append(name) or calls.answer

    monkeypatch.setattr("app.api.predict.RankingService", type("S", (), {"rank": make("ranking")}))
    monkeypatch.setattr("app.api.backtest.backtest_ranking", make("backtest"))
    return calls


def test_the_api_hands_out_what_is_stored(db, made):
    daily_answers.store("ranking", {"success": True, "rankings": [{"ticker": "NVDA"}, {"ticker": "MU"}]})
    daily_answers.store("ranking_backtest", {"success": True, "n_rebalances": 44})
    assert client.get(f"{RANKING}?top_n=1").json() == {"success": True, "rankings": [{"ticker": "NVDA"}], "top_n": 1}
    assert client.get(f"{BACKTEST}?top_pct=0.1&cost_bps=10&long_short=false").json()["n_rebalances"] == 44
    assert made == []


def test_an_unusual_question_is_answered_on_the_spot(db, made):
    daily_answers.store("ranking", {"success": True, "rankings": []})
    daily_answers.store("ranking_backtest", {"success": True})
    client.get(f"{RANKING}?model_id=another")
    client.get(f"{BACKTEST}?long_short=true")
    assert made == ["ranking", "backtest"]


def test_without_a_stored_answer_it_is_made_once_per_day_of_prices(db, made):
    with db.begin() as con:
        con.execute(text("drop table daily_answers"))
    client.get(RANKING), client.get(f"{RANKING}?top_n=1"), client.get(BACKTEST)
    assert made == ["ranking", "backtest"]
    with db.begin() as con:
        con.execute(text("insert into prices values ('AAPL', '2026-12-28')"))
    client.get(RANKING)
    assert made == ["ranking", "backtest", "ranking"]


def test_a_failure_is_not_kept(db, made):
    made.answer = {"success": False, "error": "Empty universe.", "rankings": []}
    assert client.get(RANKING).json()["error"] == client.get(RANKING).json()["error"] == "Empty universe."
    assert made == ["ranking", "ranking"]


def test_the_refresh_stores_what_the_api_would_answer(db, tmp_path, monkeypatch):
    from app.ml.models.base import zip_model_dir

    model, prices = _train_tiny_xs(tmp_path, monkeypatch), _prices_dict()
    model.save(tmp_path / "saved")
    with db.begin() as con:
        con.execute(text("create table model_registry (id text, model_type text, label_type text, status text, created_at text, extras text)"))
        con.execute(text("create table model_artifacts (model_id text, blob blob)"))
        for name, status, extras in (("current", "active", {"seeded": True}), ("newer but archived", "archived", {"seeded": True}),
                                     ("newest but a visitor's", "active", {})):
            con.execute(text("insert into model_registry values (:id, 'xgboost', 'xs_strong', :status, :id, :extras)"),
                        {"id": name, "status": status, "extras": json.dumps(extras)})
            con.execute(text("insert into model_artifacts values (:id, :blob)"),
                        {"id": name, "blob": zip_model_dir(tmp_path / "saved")})
    monkeypatch.setattr("app.db.prices_repo.get_prices_batch", lambda tickers: prices)
    backfill_prices.store_daily_answers()
    ranking, backtest = client.get(RANKING).json(), client.get(BACKTEST).json()
    assert (ranking["model_id"], len(ranking["rankings"])) == ("current", ranking["scored"])
    assert backtest["n_rebalances"] == len(backtest["dates"]) == len(backtest["strategy"]["equity"]) > 1
