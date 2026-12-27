"""Train the models of the site and put them into the live registry, in place of the ones that are there.

    python -m scripts.seed_demo_models            # train, then publish
    python -m scripts.seed_demo_models --dry-run  # train and list, publish nothing

They are trained on this computer by the same calls the recording is made with (build_demo_snapshot.train), in a
throw-away registry, and then copied into the database DATABASE_URL names: rows into model_registry and training_runs, and
artifacts into model_artifacts, because the free server loses its disk with every restart. It is also too small to train them.

Models of the same kinds that were active before are archived, not deleted; that also clears away what visitors trained.
The ranking model stays as it is, it has its own script (train_and_publish_xs.py).
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import urllib.request
from pathlib import Path

from dotenv import dotenv_values
from sqlalchemy import create_engine, text

from scripts.build_demo_snapshot import ROOT, quiet_environment, train

API = "https://quant-ai-qzrg.onrender.com"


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
            _insert(con, "model_registry", m | {"artifact_path": f"artifacts/{m['id']}"})
            _insert(con, "model_artifacts", {"model_id": m["id"], "blob": blobs[m["id"]]})
        for run in runs:
            _insert(con, "training_runs", run)
        con.execute(text("update model_registry set is_promoted = true where id = :id"), {"id": promoted})
    return archived


def switch_over(promoted: str) -> str:
    """The running server keeps the promoted model in memory, so it has to be told about the new one."""
    request = urllib.request.Request(f"{API}/models/{promoted}/promote", method="POST")
    with urllib.request.urlopen(request, timeout=90) as answer:  # it may have to wake up first
        return json.load(answer)["promoted_id"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    live = os.environ.get("DATABASE_URL") or dotenv_values(ROOT / ".env").get("DATABASE_URL")
    if not args.dry_run and not live:
        print("DATABASE_URL is not set")
        return 1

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
