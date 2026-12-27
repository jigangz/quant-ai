"""Record real API responses for the public demo site (quant-ai-ui/public/snapshot.json).

The live API runs on free tiers that sleep, and its database can be paused. When the API does not answer, the site shows
these recorded responses and says which day they are from (quant-ai-ui/src/api/snapshot.js).

Nothing in the file is made up: prices come from the market provider, and every response is what the app itself returns
for the request the site makes, from the stored ranking model and from the small ones it trains here.
No database is needed: prices go into a throw-away SQLite file, models into a throw-away registry.

    python -m scripts.build_demo_snapshot
    python -m scripts.build_demo_snapshot --prices prices.pkl     # keep the downloaded prices for the next run
    python -m scripts.build_demo_snapshot --serve                 # the same set-up as a live API on port 8000
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
API = "https://quant-ai-qzrg.onrender.com"  # the live server
OUT = ROOT / "quant-ai-ui" / "public" / "snapshot.json"
OUT_DATE = ROOT / "quant-ai-ui" / "src" / "api" / "snapshot-date.json"  # known before the recording is loaded

RANKING = "xgboost_A_AAL_AAPL_plus524_20260613_203922"  # trained by scripts/train_and_publish_xs.py, too big to train here

# What the site asks for: src/api/queries.js (screener), src/api/client.js (sector peers)
MAIN = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA", "META", "JPM", "V", "WMT"]
PEERS = {
    "AAPL": ["MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA"],
    "MSFT": ["AAPL", "GOOGL", "AMZN", "NVDA", "META", "CRM"],
    "GOOGL": ["AAPL", "MSFT", "AMZN", "META", "NVDA", "NFLX"],
    "AMZN": ["AAPL", "MSFT", "GOOGL", "META", "NVDA", "WMT"],
    "NVDA": ["AAPL", "MSFT", "AMD", "GOOGL", "META", "TSM"],
    "TSLA": ["F", "GM", "RIVN", "NIO", "LCID", "XPEV"],
    "META": ["GOOGL", "AAPL", "AMZN", "SNAP", "PINS", "NFLX"],
    "JPM": ["BAC", "WFC", "C", "GS", "MS", "USB"],
    "V": ["MA", "AXP", "PYPL", "XYZ", "COF", "FIS"],
    "WMT": ["TGT", "COST", "AMZN", "KR", "HD", "LOW"],
}
SITE = sorted({*MAIN, *(t for p in PEERS.values() for t in p)})
STRATEGIES = ["ma_crossover", "rsi_strategy", "bollinger_breakout"]  # the ones that need nothing but prices
META_TICKERS = ["AAPL", "MSFT", "GOOGL"]  # what the signal console starts with

ABLATION = {  # src/pages/AblationPage.jsx
    "ticker": "AAPL", "targets": ["direction", "volatility", "meta_label"], "horizon_days": 5, "model_type": "xgboost",
    "feature_sets": [
        {"name": "ta_basic", "groups": ["ta_basic"]},
        {"name": "ta_basic + momentum + realized_vol", "groups": ["ta_basic", "momentum", "realized_vol"]},
    ],
}


def quiet_environment(work: Path) -> None:
    """Point the app at throw-away storage. Must run before anything from `app` is imported."""
    os.environ.update({
        "DATABASE_URL": f"sqlite:///{(work / 'demo.db').as_posix()}",
        "SUPABASE_URL": "", "SUPABASE_KEY": "", "SUPABASE_SERVICE_KEY": "",
        "STORAGE_BACKEND": "local", "STORAGE_LOCAL_PATH": str(work / "artifacts"),
        "BROKER_BACKEND": "memory", "NOTIFY_BACKEND": "memory", "FUNCTIONS_BACKEND": "local",
        "LLM_PROVIDER": "mock", "LOG_LEVEL": "WARNING", "RATE_LIMIT_PER_MINUTE": "100000", "REDIS_URL": "",
    })


def lay_out_ranking_model(work: Path) -> list[str]:
    """Copy the stored ranking model and register it; returns the stocks it ranks."""
    source, target = ROOT / "artifacts" / RANKING, work / "artifacts" / RANKING
    shutil.copytree(source, target)
    meta = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    names = meta["feature_names"]
    row = {
        "id": RANKING, "name": f"{meta['model_type']}_xs_strong", "label_type": "xs_strong", "status": "active", "version": 1,
        "horizon_days": 5, "storage_backend": "local", "artifact_path": str(target), "feature_names": names, "n_features": len(names),
        "metrics": {k: v for k, v in meta["metrics"].items() if isinstance(v, (int, float))},
        **{k: meta[k] for k in ("model_type", "tickers", "feature_groups", "train_samples", "val_samples", "created_at")},
    }
    registry = work / "artifacts" / "registry" / "models.json"
    registry.parent.mkdir(parents=True)
    registry.write_text(json.dumps({RANKING: row}, default=str), encoding="utf-8")
    return meta["tickers"]


def fetch_prices(tickers: list[str], days: int = 560) -> dict[str, pd.DataFrame]:
    """Daily prices for the whole universe, straight from the provider, a hundred names per call."""
    from scripts.backfill_prices import _fetch_batch, _rows_for

    end, out = date.today() + timedelta(days=1), {}
    for i in range(0, len(tickers), 100):
        part = tickers[i:i + 100]
        df = _fetch_batch(part, end - timedelta(days=days), end)
        for t in part if df is not None else []:
            rows = _rows_for(df, t, multi=len(part) > 1)
            if rows:
                out[t] = pd.DataFrame(rows)
        print(f"  prices {min(i + 100, len(tickers))}/{len(tickers)}: {len(out)} names", flush=True)
    return out


def fill_database(work: Path, prices: dict[str, pd.DataFrame]) -> None:
    con = sqlite3.connect(work / "demo.db")
    con.execute("create table prices (ticker text, date text, open real, high real, low real, close real, volume integer, unique (ticker, date))")
    for t, df in prices.items():
        con.executemany("insert or ignore into prices values (?,?,?,?,?,?,?)",
                        df[["ticker", "date", "open", "high", "low", "close", "volume"]].itertuples(index=False, name=None))
    con.commit()
    con.close()


def train(client) -> None:
    """The models that are quick to train: direction and volatility, and one per stock and strategy for its signals."""
    from scripts.demo_models import JOBS

    for job in JOBS:
        model = ask(client, "POST", "/train", job)
        if job["label_type"] == "direction":
            ask(client, "POST", f"/models/{model['id']}/promote")
    for ticker in META_TICKERS:
        for strategy in STRATEGIES:  # src/pages/SignalConsolePage.jsx
            ask(client, "POST", "/api/meta-label/train", {
                "ticker": ticker, "primary": {"source": "strategy", "strategy_name": strategy},
                "barrier": {"tp_k": 2.0, "sl_k": 1.0, "timeout_days": 5, "vol_source": "realized_sigma"},
                "cv": {"n_splits": 5, "embargo_pct": 0.01}, "model": {"type": "xgboost"},
                "window": {"lookback_days": 730, "feature_group": "ta_basic"},
            })


def ask(client, method: str, path: str, body: dict | None = None):
    res = client.request(method, path, json=body)
    if res.status_code != 200:
        raise SystemExit(f"{method} {path} answered {res.status_code}: {res.text[:300]}")
    return res.json()


def requests(client) -> list[tuple[str, str, dict | None]]:
    """Every request the site makes on the pages it can show from the recording."""
    models = ask(client, "GET", "/models?status=active&limit=50")["models"]
    r: list[tuple[str, str, dict | None]] = [
        ("GET", "/predict/ranking?top_n=100", None),
        ("GET", "/backtest/ranking?top_pct=0.1&cost_bps=10&long_short=false", None),
        ("GET", "/models?status=active&limit=50", None),
        ("GET", "/models/promoted", None),
        ("GET", "/models/types", None),
        ("GET", "/runs?limit=20", None),
        ("GET", "/api/strategies", None),
        ("GET", "/api/trading/portfolio", None),
        ("GET", "/api/trading/orders?limit=50", None),
        ("GET", "/api/trading/trades?limit=20", None),
        ("POST", "/api/ablation/run", ABLATION),
    ]
    for m in models:
        r.append(("GET", f"/models/{m['id']}", None))
        if m["label_type"] != "xs_strong":
            r.append(("GET", f"/models/{m['id']}/accuracy?window_days=30&resolve=true", None))
    for t in SITE:
        r += [
            ("GET", f"/data/market?ticker={t}&limit=260", None),
            ("POST", "/agents/technical", {"ticker": t, "model_id": None, "include_shap": True, "top_features": 5}),
            ("GET", f"/explain?ticker={t}", None),
            ("GET", f"/search?q={t}", None),
        ]
    volatility = next(m["id"] for m in models if m["label_type"] == "volatility")
    r += [("POST", "/predict/volatility", {"ticker": t, "model_id": volatility, "horizon_days": 5}) for t in MAIN]
    for s in ask(client, "GET", "/api/strategies"):
        r += [("GET", f"/api/strategies/{s['name']}", None), ("GET", f"/api/meta-label/coverage?strategy={s['name']}", None)]
    for s in STRATEGIES:
        schema = ask(client, "GET", f"/api/strategies/{s}")["parameters_schema"]["properties"]
        defaults = {k: whole(d["default"]) for k, d in schema.items() if "default" in d}
        r += [("POST", f"/api/strategies/{s}/backtest", {"ticker": t, "parameters": defaults}) for t in MAIN]
    for m in [m for m in models if m["label_type"] == "meta_label"]:
        t = m["tickers"][0]
        score = {"ticker": t, "meta_model_id": m["id"]}
        week = [row["date"] for row in ask(client, "GET", f"/data/market?ticker={t}&limit=7")]
        r += [("POST", "/api/signal-score", {**score, **more}) for more in (
            {"strategy_name": m["extras"]["meta_label"]["primary"]["strategy_name"]},  # SignalDetail.jsx
            {"signal": 1}, {"signal": -1},  # OrderForm.jsx
            *({"signal": 1, "timestamp": day} for day in week),  # MetaSparkline.jsx
        )]
    return r


def whole(v):
    """JavaScript writes 2.0 as 2."""
    return int(v) if isinstance(v, float) and v.is_integer() else v


def publishable(v):
    """Shorter numbers, and nothing about this computer."""
    if isinstance(v, dict):
        return {k: publishable(x) for k, x in v.items() if k != "artifact_path"}
    if isinstance(v, list):
        return [publishable(x) for x in v]
    return round(v, 5) if isinstance(v, float) else v


def key_of(method: str, path: str, body: dict | None) -> str:
    """The same key as keyOf() in quant-ai-ui/src/api/snapshot.js."""
    return f"{method} {path}" + ("" if body is None else " " + json.dumps(body, sort_keys=True, separators=(",", ":")))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--prices", type=Path, help="pickle to keep the downloaded prices in; used instead of a download when it exists")
    ap.add_argument("--serve", action="store_true", help="run the API on this data instead of recording it")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        quiet_environment(work)
        universe = lay_out_ranking_model(work)
        if args.prices and args.prices.exists():
            prices = pd.read_pickle(args.prices)
        else:
            prices = fetch_prices(sorted({*universe, *SITE}))
            if args.prices:
                pd.to_pickle(prices, args.prices)
        fill_database(work, {t: prices[t] for t in SITE if t in prices})

        from fastapi.testclient import TestClient

        from app.main import app
        from app.providers.market.yahoo import YahooMarketProvider
        from app.services import ranking_service

        # the batch query is written for Postgres; the same window, read from memory
        def batch(tickers, since_days: int = 520):
            since = (datetime.now(timezone.utc).date() - timedelta(days=since_days)).isoformat()
            return {t: df[df["date"] >= since].reset_index(drop=True) for t in tickers if (df := prices.get(t)) is not None}

        ranking_service.get_prices_batch = batch
        YahooMarketProvider.fetch = functools.cache(YahooMarketProvider.fetch)  # every training asks for the same history
        with TestClient(app, raise_server_exceptions=False) as client:
            train(client)
        if args.serve:
            import uvicorn

            uvicorn.run(app, port=8000)
            return 0
        responses, refused = {}, []
        with TestClient(app, raise_server_exceptions=False) as client:
            for method, path, body in requests(client):
                res = client.request(method, path, json=body)
                if res.status_code != 200:
                    refused.append(f"{res.status_code} {method} {path}")
                    continue
                responses[key_of(method, path, body)] = publishable(res.json())
            # one answer for every ticker (the endpoint takes 20 at a time); the site cuts out the ones it needs
            parts = [ask(client, "POST", "/agents/summary", {"tickers": SITE[i:i + 20]}) for i in range(0, len(SITE), 20)]
            responses["POST /agents/summary"] = publishable({**parts[0], "analyses": [a for p in parts for a in p["analyses"]]})

    ranking = responses.get("GET /predict/ranking?top_n=100") or {}
    if not ranking.get("success"):
        print("the ranking failed:", ranking.get("error"))
        return 1
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    out = {
        "as_of": ranking["as_of"], "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "commit": sha,
        "responses": dict(sorted(responses.items())),
    }
    text = json.dumps(out, separators=(",", ":"))
    for private in (Path.home().name, str(work.name)):
        if private in text:
            print(f"not written: the recording mentions {private!r}, near {text[text.index(private) - 80:][:160]!r}")
            return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    if args.out == OUT:
        OUT_DATE.write_text(json.dumps({"as_of": out["as_of"]}) + "\n", encoding="utf-8")
    print(f"{len(responses)} responses as of {out['as_of']}, {args.out.stat().st_size // 1024} KB -> {args.out}")
    for line in refused:
        print("  not recorded:", line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
