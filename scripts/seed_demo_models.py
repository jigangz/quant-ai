"""Train the models of the site and put them into the live registry, in place of the ones that are there.

    python -m scripts.seed_demo_models            # train, then publish
    python -m scripts.seed_demo_models --dry-run  # train and list, publish nothing

They are trained on this computer by the same calls the recording is made with (build_demo_snapshot.train), in a
throw-away registry, and then copied into the database DATABASE_URL names: rows into model_registry and artifacts into
model_artifacts, because the free server loses its disk with every restart. A free server is also too small to train them.

Models of the same kinds that were active before are archived, not deleted. The ranking model stays as it is, it has its
own script (train_and_publish_xs.py). A running server remembers the promoted model: restart it, or promote it once more
over the API.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

from dotenv import dotenv_values
from sqlalchemy import create_engine, text

from scripts.build_demo_snapshot import ROOT, quiet_environment, train

COLUMNS = ["id", "name", "model_type", "version", "status", "label_type", "horizon_days", "tickers", "feature_groups",
           "feature_names", "n_features", "train_samples", "val_samples", "test_samples", "train_date_range", "metrics",
           "extras", "artifact_path", "storage_backend", "created_at", "updated_at"]
JSON = {"metrics", "extras"}


def publish(engine, models: list[dict], blobs: dict[str, bytes], promoted: str) -> int:
    """Swap the models in one transaction, so the site never sees none or both. Returns how many were archived."""
    values = ", ".join(f"cast(:{c} as jsonb)" if c in JSON and engine.dialect.name == "postgresql" else f":{c}" for c in COLUMNS)
    kinds = sorted({m["label_type"] for m in models})
    named = {f"kind{i}": kind for i, kind in enumerate(kinds)}
    with engine.begin() as con:
        archived = con.execute(text(
            "update model_registry set status = 'archived', is_promoted = false "
            f"where status = 'active' and label_type in ({', '.join(f':{k}' for k in named)})"), named).rowcount
        for m in models:
            row = {c: json.dumps(m[c]) if c in JSON else m[c] for c in COLUMNS}
            row["artifact_path"] = f"artifacts/{m['id']}"  # the public API shows it: no path of this computer
            con.execute(text(f"insert into model_registry ({', '.join(COLUMNS)}) values ({values})"), row)
            con.execute(text("insert into model_artifacts (model_id, blob) values (:id, :blob)"),
                        {"id": m["id"], "blob": blobs[m["id"]]})
        con.execute(text("update model_registry set is_promoted = true where id = :id"), {"id": promoted})
    return archived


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
        models = list(json.loads((work / "artifacts" / "registry" / "models.json").read_text(encoding="utf-8")).values())
        blobs = {m["id"]: zip_model_dir(m["artifact_path"]) for m in models}

    for m in models:
        shown = {k: round(v, 3) for k, v in m["metrics"].items() if k in ("test_auc", "test_logloss", "test_qlike", "test_r2", "cv_auc_mean")}
        print(f"  {m['label_type']:<11} {m['model_type']:<9} {m['id']}  {len(blobs[m['id']]) // 1024} KB  {shown}"
              f"{'  <- promoted' if m['id'] == promoted else ''}")
    if args.dry_run:
        return 0
    archived = publish(create_engine(live, connect_args={"prepare_threshold": None}), models, blobs, promoted)
    print(f"{len(models)} models are live, {archived} older ones archived")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
