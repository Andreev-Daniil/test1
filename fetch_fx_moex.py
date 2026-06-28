"""Загрузка FX USD/RUB и EUR/RUB с MOEX CETS (WAPRICE)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

MOEX_HISTORY = (
    "https://iss.moex.com/iss/history/engines/currency/markets/selt"
    "/boards/CETS/securities/{secid}.json"
)
FX_SECIDS = {"USD": "USD000UTSTOM", "EUR": "EUR_RUB__TOM"}
DEFAULT_START = "2021-01-01"
DEFAULT_END = "2025-12-31"


def fetch_moex_waprice(
    secid: str,
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    *,
    min_trades: int = 1,
) -> pd.Series:
    """Исторический WAPRICE по инструменту MOEX CETS."""
    url = MOEX_HISTORY.format(secid=secid)
    rows: list = []
    offset = 0
    while True:
        resp = requests.get(
            url,
            params={"from": start, "till": end, "start": offset, "iss.meta": "off"},
            timeout=60,
        )
        resp.raise_for_status()
        payload = resp.json()
        chunk = payload["history"]["data"]
        if not chunk:
            break
        rows.extend(chunk)
        cur = payload["history.cursor"]["data"][0]
        if cur[0] + cur[2] >= cur[1]:
            break
        offset += cur[2]

    cols = payload["history"]["columns"]
    df = pd.DataFrame(rows, columns=cols)
    df["TRADEDATE"] = pd.to_datetime(df["TRADEDATE"])
    df["WAPRICE"] = pd.to_numeric(df["WAPRICE"], errors="coerce")
    df["NUMTRADES"] = pd.to_numeric(df["NUMTRADES"], errors="coerce").fillna(0)
    ok = (df["WAPRICE"] > 0) & (df["NUMTRADES"] >= min_trades)
    s = df.loc[ok].set_index("TRADEDATE")["WAPRICE"].sort_index()
    return s[~s.index.duplicated(keep="last")]


def fetch_fx_moex(
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    out_path: str | Path = "data/fx_prices_moex.csv",
) -> pd.DataFrame:
    """Скачать USD/EUR WAPRICE и сохранить в CSV."""
    parts = {}
    for ccy, secid in FX_SECIDS.items():
        parts[ccy] = fetch_moex_waprice(secid, start, end)
    df = pd.concat(parts, axis=1).sort_index()
    df.index.name = "TRADEDATE"
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    return df


if __name__ == "__main__":
    out = fetch_fx_moex()
    print(f"saved {len(out)} rows → data/fx_prices_moex.csv")
    print(out.tail(3).round(4))
