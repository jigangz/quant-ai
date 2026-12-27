"""Swapping the models of the live site: scripts/seed_demo_models.py."""

from __future__ import annotations

import json
import sqlite3

import pytest
from sqlalchemy import create_engine, text

from app.db.model_registry import ModelRecord, TrainingRunRecord
from scripts.seed_demo_models import publish, tidy_up

for kind in (list, tuple):
    sqlite3.register_adapter(kind, json.dumps)  # Postgres has arrays


@pytest.fixture
def live(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'live.db'}")
    with engine.begin() as con:
        con.execute(text(f"create table model_registry ({', '.join(ModelRecord.model_fields)}, is_promoted boolean default false)"))
        con.execute(text(f"create table training_runs ({', '.join(TrainingRunRecord.model_fields)})"))
        con.execute(text("create table model_artifacts (model_id text primary key, blob blob not null)"))
        for name, label_type, promoted in (("old", "direction", True), ("ranking", "xs_strong", False)):
            con.execute(text("insert into model_registry (id, label_type, status, is_promoted) values (:i, :l, 'active', :p)"),
                        {"i": name, "l": label_type, "p": promoted})
    return engine


def _model(name: str, label_type: str) -> dict:
    return ModelRecord(id=name, name=name, model_type="xgboost", tickers=["AAPL"], feature_groups=["momentum"],
                       label_type=label_type, metrics={"test_auc": 0.5}, artifact_path=f"C:/Users/someone/{name}").model_dump(mode="json")


def _rows(engine) -> dict[str, tuple]:
    with engine.connect() as con:
        return {r[0]: (r[1], bool(r[2])) for r in con.execute(text("select id, status, is_promoted from model_registry"))}


def test_new_models_take_the_place_of_the_old_ones_of_their_kind(live):
    models = [_model("up", "direction"), _model("vol", "volatility")]
    run = TrainingRunRecord(model_id="up", tickers=["AAPL"], model_type="xgboost", feature_groups=["momentum"], metrics={"test_auc": 0.5})
    assert publish(live, models, {"up": b"1", "vol": b"2"}, promoted="up", runs=[run.model_dump(mode="json")]) == 1
    assert _rows(live) == {"old": ("archived", False), "ranking": ("active", False), "up": ("active", True), "vol": ("active", False)}
    with live.connect() as con:
        assert dict(con.execute(text("select model_id, blob from model_artifacts")).all()) == {"up": b"1", "vol": b"2"}
        assert "someone" not in str(con.execute(text("select * from model_registry")).all())
        assert con.execute(text("select model_id, metrics from training_runs")).all() == [("up", '{"test_auc": 0.5}')]


def test_the_weekly_run_archives_only_what_visitors_trained(live):
    publish(live, [_model("up", "direction"), _model("vol", "volatility")], {"up": b"1", "vol": b"2"}, promoted="up")
    with live.begin() as con:
        con.execute(text("update model_registry set extras = '{\"seeded\": true}' where id = 'ranking'"))
        con.execute(text("insert into model_registry (id, label_type, status, created_at, is_promoted) "
                         "values ('visitor', 'direction', 'active', '2099-01-01', true)"))
    assert tidy_up(live) == ("up", 1)
    assert {name for name, (status, _) in _rows(live).items() if status == "active"} == {"ranking", "up", "vol"}
    assert not _rows(live)["visitor"][1]


def test_old_models_ask_for_a_new_training(live):
    before = _rows(live)
    assert tidy_up(live) is None  # none of ours there
    publish(live, [_model("up", "direction")], {"up": b"1"}, promoted="up")
    with live.begin() as con:
        con.execute(text("update model_registry set created_at = '2026-01-01' where id = 'up'"))
    assert tidy_up(live) is None
    assert before.keys() < _rows(live).keys()


def test_nothing_changes_when_a_model_cannot_be_stored(live):
    before = _rows(live)
    with pytest.raises(Exception, match="NOT NULL"):
        publish(live, [_model("up", "direction")], {"up": None}, promoted="up")
    assert _rows(live) == before
