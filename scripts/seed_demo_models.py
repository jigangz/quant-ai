"""Keep the models of the live site in order: clear away what visitors trained, and train ours anew when they are old.

    python -m scripts.seed_demo_models            # the weekly run: tidy up, or train and publish after 90 days
    python -m scripts.seed_demo_models --train    # train and publish now
    python -m scripts.seed_demo_models --dry-run  # train and list, publish nothing

A new model starts with an empty track record (app/services/accuracy_service.py), that is why they stay for a while.

They are trained on this computer by the same calls the recording is made with (build_demo_snapshot.train), in a
throw-away registry, and then copied into the database DATABASE_URL names: rows into model_registry and training_runs, and
artifacts into model_artifacts, because the free server loses its disk with every restart. It is also too small to train them.

Models are archived, not deleted. Ours carry {"seeded": true} in their extras. The ranking model has its own script
(train_and_publish_xs.py) and stays as it is.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import urllib.request
from pathlib import Path

import pandas as pd
from dotenv import dotenv_values
from sqlalchemy import create_engine, text

from scripts.build_demo_snapshot import API, ROOT, quiet_environment, train

KEEP_DAYS = 90


def _insert(con, table: str, row: dict) -> None:
    postgres = con.engine.dialect.name == "postgresql"
    values = ", ".join(f"cast(:{c} as jsonb)" if postgres and isinstance(v, dict) else f":{c}" for c, v in row.items())
    con.execute(text(f"insert into {table} ({', '.join(row)}) values ({values})"),
                {c: json.dumps(v) if isinstance(v, dict) else v for c, v in row.items()})


def publish(engine, models: list[dict], blobs: dict[str, bytes], promoted: str, runs: list[dict] = ()) -> int:
    """Swap the models in one transaction, so the site never sees none or both. Returns how many were archived."""
    kinds = sorted({m["label_type"] for m in models})
    named = {f"kind{i}": kind for i, kind in enumerate(kinds)}
    with engine.begin() as con:
        archived = con.execute(text(
            "update model_registry set status = 'archived', is_promoted = false "
            f"where status = 'active' and label_type in ({', '.join(f':{k}' for k in named)})"), named).rowcount
        for m in models:
            # the public API shows the path: none of this computer
            _insert(con, "model_registry", m | {"artifact_path": f"artifacts/{m['id']}", "extras": m["extras"] | {"seeded": True}})
            _insert(con, "model_artifacts", {"model_id": m["id"], "blob": blobs[m["id"]]})
        for run in runs:
            _insert(con, "training_runs", run)
        con.execute(text("update model_registry set is_promoted = true where id = :id"), {"id": promoted})
    return archived


def tidy_up(engine) -> tuple[str, int] | None:
    """Archive what visitors trained. Returns the model to forecast with and how many were archived; None when ours are old."""
    with engine.begin() as con:
        active = pd.read_sql(text("select id, label_type, created_at, extras from model_registry where status = 'active'"), con)
        extras = active["extras"].map(lambda e: json.loads(e) if isinstance(e, str) else e or {})
        seeded = extras.map(lambda e: e.get("seeded") is True).astype(bool)
        ours = active[seeded & (active["label_type"] == "direction")].sort_values("created_at")
        if ours.empty or pd.Timestamp.now("UTC") - pd.to_datetime(ours["created_at"].iloc[-1], utc=True) > pd.Timedelta(days=KEEP_DAYS):
            return None
        for name in active["id"][~seeded]:
            con.execute(text("update model_registry set status = 'archived', is_promoted = false where id = :id"), {"id": name})
    return ours["id"].iloc[-1], int((~seeded).sum())


def switch_over(promoted: str) -> str:
    """The running server keeps the promoted model in memory, so it has to be told about the new one."""
    request = urllib.request.Request(f"{API}/models/{promoted}/promote", method="POST")
    with urllib.request.urlopen(request, timeout=90) as answer:  # it may have to wake up first
        return json.load(answer)["promoted_id"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", action="store_true", help="now, however new the models are")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    live = os.environ.get("DATABASE_URL") or dotenv_values(ROOT / ".env").get("DATABASE_URL")
    if not args.dry_run and not live:
        print("DATABASE_URL is not set")
        return 1
    if not (args.train or args.dry_run) and (kept := tidy_up(create_engine(live, connect_args={"prepare_threshold": None}))):
        print(f"The models are younger than {KEEP_DAYS} days and stay. {kept[1]} models of visitors archived")
        print(f"The server forecasts with {switch_over(kept[0])}")
        return 0

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        quiet_environment(work)
        from fastapi.testclient import TestClient

        from app.main import app
        from app.ml.models.base import zip_model_dir

        with TestClient(app, raise_server_exceptions=False) as client:
            train(client)
            promoted = client.get("/models/promoted").json()["promoted_id"]
        models, runs = (list(json.loads((work / "artifacts" / "registry" / f"{name}.json").read_text(encoding="utf-8")).values())
                        for name in ("models", "training_runs"))
        blobs = {m["id"]: zip_model_dir(m["artifact_path"]) for m in models}

    for m in models:
        shown = {k: round(v, 3) for k, v in m["metrics"].items() if k in ("test_auc", "test_logloss", "test_qlike", "test_r2", "cv_auc_mean")}
        print(f"  {m['label_type']:<11} {m['model_type']:<9} {m['id']}  {len(blobs[m['id']]) // 1024} KB  {shown}"
              f"{'  <- promoted' if m['id'] == promoted else ''}")
    if args.dry_run:
        return 0
    archived = publish(create_engine(live, connect_args={"prepare_threshold": None}), models, blobs, promoted, runs)
    print(f"{len(models)} models and {len(runs)} training runs are live, {archived} older models archived")
    print(f"The server forecasts with {switch_over(promoted)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
