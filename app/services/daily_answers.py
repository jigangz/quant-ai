"""Answers about the whole universe, made once a day on a computer that has the power for it.

The ranking and its back-test read 500 stocks: seconds on a desktop, minutes on the free server. The script that loads the
new prices makes both and stores them (scripts/backfill_prices.py --universe live), and the API hands out what is stored.
Without a stored answer, on a developer's computer or for an unusual question, the API makes it itself, once a day.
"""

from __future__ import annotations

import json
import threading
from typing import Callable, Optional

from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from app.db.engine import engine
from app.db.prices_repo import newest_day

_made: dict[tuple, dict] = {}
_one_at_a_time = threading.Lock()  # two of them at once do not fit into the free server's memory


def stored(name: str) -> Optional[dict]:
    try:
        with engine.connect() as con:
            body = con.execute(text("select body from daily_answers where name = :name"), {"name": name}).scalar()
    except DBAPIError:  # a database without the table
        return None
    return json.loads(body) if body else None


def store(name: str, answer: dict) -> None:
    with engine.begin() as con:
        con.execute(text("insert into daily_answers (name, body) values (:name, :body) "
                         "on conflict (name) do update set body = excluded.body, made_at = current_timestamp"),
                    {"name": name, "body": json.dumps(answer, allow_nan=False)})


def answer(name: str, make: Callable[[], dict], asked: tuple, usual: tuple) -> dict:
    """The stored answer to the usual question, or what `make` returns, kept until there are newer prices."""
    if asked == usual and (known := stored(name)):
        return known
    day = newest_day()
    key = (day, name, asked)
    made = _made.get(key)
    if made is None:
        with _one_at_a_time:
            made = _made.get(key) or make()
            if made.get("success"):
                for old in [k for k in _made if k[0] != day]:
                    del _made[old]
                _made[key] = made
    return made
