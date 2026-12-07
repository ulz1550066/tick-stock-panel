"""Issue #574 的失败复现（只写红灯，不修）。

盘后管道在「当天已有盘中快照」时，把日 K 请求窗口收成 start_time == end_time，
上游空返回、入库 0 行，任务仍成功返回。

v0.4.3 评论里的第二种记录：kind=corp_action_reverted 的公司行为行没有 qty，
settle_day 重放台账时仍会 KeyError。kind=corp_action（带 factor、无 qty）在
当前 main 上已经能重放，不在这里再写一条会通过的用例。
"""
from __future__ import annotations

import json
from datetime import date, datetime, time
from pathlib import Path

import polars as pl
import pytest

from app.config import settings
from app.data_providers.capability_set import Cap, CapabilityLimits, CapabilitySet
from app.jobs import daily_pipeline
from app.jobs.daily_pipeline import PipelineStageError
from app.market_time import CN_TZ
from app.repository import DataStore, KlineRepository
from app.services import instrument_sync, kline_sync
from app.strategy import paper

# 独立字面量。不从生产代码反推期望值。
TRADE_DAY = date(2026, 12, 3)
SYMBOL = "601816.SH"
SNAPSHOT_CLOSE = 10.0
OFFICIAL_CLOSE = 12.5
SETTLE_DAY = "2026-12-03"


class _Klines:
    """日 K 边界：零宽窗口按上游 200 空包返回；窗口有宽度才给出定版收盘。"""

    def __init__(self) -> None:
        self.calls: list[tuple[int | None, int | None]] = []

    def batch(
        self,
        symbols,
        period="1d",
        adjust="none",
        start_time=None,
        end_time=None,
        count=10000,
        as_dataframe=False,
        show_progress=False,
    ):
        start = None if start_time is None else int(start_time)
        end = None if end_time is None else int(end_time)
        self.calls.append((start, end))
        if start is None or end is None or start >= end:
            return {}
        ts = int(datetime.combine(TRADE_DAY, time.min, tzinfo=CN_TZ).timestamp() * 1000)
        bar = {
            "timestamp": [ts],
            "open": [SNAPSHOT_CLOSE],
            "high": [OFFICIAL_CLOSE],
            "low": [SNAPSHOT_CLOSE],
            "close": [OFFICIAL_CLOSE],
            "volume": [180000.0],
            "amount": [OFFICIAL_CLOSE * 180000.0],
        }
        return {symbol: bar for symbol in symbols}


class _Exchanges:
    def get_instruments(self, *args, **kwargs):
        return []


class _Client:
    def __init__(self) -> None:
        self.klines = _Klines()
        self.exchanges = _Exchanges()

    def __getattr__(self, name: str):
        raise AssertionError(f"unexpected tickflow client attribute: {name}")


def _stored_closes(data_dir: Path) -> list[float]:
    part = data_dir / "kline_daily" / f"date={TRADE_DAY.isoformat()}"
    frames = [
        pl.read_parquet(path, columns=["symbol", "close"])
        for path in sorted(part.glob("*.parquet"))
    ]
    if not frames:
        return []
    frame = pl.concat(frames).filter(pl.col("symbol") == SYMBOL)
    return [float(value) for value in frame["close"].to_list()]


def test_post_market_with_intraday_snapshot_does_not_succeed_on_zero_rows(
    monkeypatch, tmp_path: Path,
) -> None:
    """当天分区已是 15:00 盘中快照时，盘后 run_now 不能在写入 0 行的同时报成功。

    通过条件二选一：日 K 收盘被写成定版价 12.5，或管道以失败/告警结束
    （PipelineStageError，或结果里的 stage_errors 非空）。
    """
    (tmp_path / "user_data").mkdir(parents=True)
    (tmp_path / "user_data" / "preferences.json").write_text(
        json.dumps({
            "pipeline_pull_a_share": True,
            "pipeline_pull_index": False,
            "pipeline_pull_etf": False,
            "minute_sync_enabled": False,
            "pipeline_regime_enabled": False,
            "daily_data_provider": "tickflow",
            "adj_factor_provider": "tickflow",
        }),
        encoding="utf-8",
    )
    instruments = tmp_path / "instruments"
    instruments.mkdir()
    pl.DataFrame({"symbol": [SYMBOL], "name": ["京沪高铁"]}).write_parquet(
        instruments / "instruments.parquet",
    )

    quote_ts = int(datetime.combine(TRADE_DAY, time(15, 0, 9), tzinfo=CN_TZ).timestamp() * 1000)
    part = tmp_path / "kline_daily" / f"date={TRADE_DAY.isoformat()}"
    part.mkdir(parents=True)
    pl.DataFrame({
        "symbol": [SYMBOL],
        "date": [TRADE_DAY],
        "open": [SNAPSHOT_CLOSE],
        "high": [SNAPSHOT_CLOSE],
        "low": [SNAPSHOT_CLOSE],
        "close": [SNAPSHOT_CLOSE],
        "volume": [1000.0],
        "amount": [SNAPSHOT_CLOSE * 1000.0],
        "quote_ts": [quote_ts],
    }).write_parquet(part / "part.parquet")

    # 与快照收盘一致的 enriched，避免本次断言被指标重算拖垮。
    enriched = tmp_path / "kline_daily_enriched" / f"date={TRADE_DAY.isoformat()}"
    enriched.mkdir(parents=True)
    pl.DataFrame({
        "symbol": [SYMBOL],
        "date": [TRADE_DAY],
        "open": [SNAPSHOT_CLOSE],
        "high": [SNAPSHOT_CLOSE],
        "low": [SNAPSHOT_CLOSE],
        "close": [SNAPSHOT_CLOSE],
        "volume": [1000.0],
        "amount": [SNAPSHOT_CLOSE * 1000.0],
        "raw_close": [SNAPSHOT_CLOSE],
        "raw_high": [SNAPSHOT_CLOSE],
        "raw_low": [SNAPSHOT_CLOSE],
        "turnover_rate": [0.0],
        "consecutive_limit_ups": [0],
        "consecutive_limit_downs": [0],
        "quote_ts": [quote_ts],
    }).write_parquet(enriched / "part.parquet")

    client = _Client()
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(daily_pipeline, "cn_today", lambda: TRADE_DAY)
    monkeypatch.setattr(kline_sync, "get_client", lambda: client)
    monkeypatch.setattr(instrument_sync, "get_client", lambda: client)

    repo = KlineRepository(DataStore(tmp_path))
    # 免费档：有日 K 批量，没有实时行情池。这是 issue 里走到零宽 batch 的分支。
    capset = CapabilitySet({Cap.KLINE_DAILY_BATCH: CapabilityLimits(batch=100)})

    reported_failure = False
    result: dict | None = None
    try:
        result = daily_pipeline.run_now(repo, capset)
    except PipelineStageError as exc:
        reported_failure = True
        result = {"stage_errors": list(exc.errors), "daily_days": None}
    else:
        reported_failure = bool(result.get("stage_errors"))

    closes = _stored_closes(tmp_path)
    wrote_official_close = closes == [OFFICIAL_CLOSE]
    window = client.klines.calls
    assert wrote_official_close or reported_failure, (
        "盘后 run_now 在已有盘中快照时写了 0 行仍报成功: "
        f"分区收盘仍为 {closes}（快照 {SNAPSHOT_CLOSE}），定版收盘 {OFFICIAL_CLOSE} 未入库; "
        f"daily_days={None if result is None else result.get('daily_days')}; "
        f"stage_errors={[] if result is None else result.get('stage_errors')}; "
        f"日K请求窗口(start_ms, end_ms)={window}"
    )


def test_settle_day_corporate_action_reverted_does_not_raise_qty_keyerror(tmp_path: Path) -> None:
    """公司行为回滚行没有 qty。settle_day 不得因此抛 KeyError('qty')。

    台账形状来自 issue #574 在 v0.4.3 上的补充：side=corp_action 且
    kind=corp_action_reverted，只有 qty_before / cost_before / factor。
    """
    paper.create_account(tmp_path, 1_000_000, slippage_bps=0)
    ledger = tmp_path / "paper" / "accounts" / paper.DEFAULT_ACCOUNT_ID / "fills.jsonl"
    rows = [
        {
            "seq": 1,
            "ts": "2026-12-02T15:00:00+08:00",
            "date": "2026-12-02",
            "order_id": "ord-buy",
            "symbol": SYMBOL,
            "asset_type": "stock",
            "side": "buy",
            "kind": "fill",
            "qty": 1800,
            "price": 5.21,
            "fee": 5.0,
        },
        {
            "seq": 1796228316909,
            "date": SETTLE_DAY,
            "symbol": SYMBOL,
            "side": "corp_action",
            "kind": "corp_action_reverted",
            "factor": 1.0,
            "qty_before": 1800,
            "cost_before": 5.215378,
        },
    ]
    ledger.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )

    try:
        summary = paper.settle_day(tmp_path, SETTLE_DAY)
    except KeyError as exc:
        pytest.fail(
            f"settle_day 在重放无 qty 的公司行为记录时抛出 KeyError {exc.args[0]!r}"
        )

    assert summary["nav"]["date"] == SETTLE_DAY
