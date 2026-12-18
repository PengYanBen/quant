"""增量15.3 · P0-04 回测证据指纹完整性（真实单元测试）。

断言：预测分布/OHLC/anchor/模型产物/标签快照/策略参数/成本参数/provider/vintage/复权 任一变化 → 指纹必变；
输入完全一致 → 指纹稳定；指纹为 32 位十六进制。
"""
from __future__ import annotations

from app.prediction.decision import decision_backtest as bt
from app.prediction.decision import formulas as F


def _ev(**over):
    d = {"prediction_event_id": "pe-1", "symbol": "600000", "horizon": "T+3", "anchor_close": 100.0,
         "pred_distribution": {"high": {"p50": 105.0, "p90": 112.0}, "low": {"p10": 90.0},
                               "close": {"p50": 101.0}},
         "evaluation_id": "oos-e1", "label_id": "lb1", "model_artifact_id": "art1",
         "training_dataset_fingerprint": "tf1", "label_snapshot_id": "ls1", "label_content_hash": "lch1",
         "ohlc_snapshot_id": "os1", "ohlc_content_hash": "och1", "provider": "eastmoney",
         "data_vintage_id": "dv1", "adjustment_version": "qfq_v1"}
    d.update(over)
    return d


def _fp(events, params=None, cost_cfg=None, bars_hashes=None, data_status="REAL"):
    return bt._evidence_fp(
        events, data_status,
        params=params if params is not None else {"position_fraction": 1.0, "entry_discount": 0.005},
        cost_cfg=cost_cfg if cost_cfg is not None else F.TradingCostConfig(),
        bars_hashes=bars_hashes if bars_hashes is not None else {"pe-1": "bh1"})


def test_fp_stable_when_identical():
    assert _fp([_ev()]) == _fp([_ev()])
    assert _fp([_ev()]) is not None


def test_fp_is_32_hex():
    fp = _fp([_ev()])
    assert isinstance(fp, str) and len(fp) == 32 and all(c in "0123456789abcdef" for c in fp)


def test_fp_changes_on_prediction_distribution():
    e2 = [_ev(pred_distribution={"high": {"p50": 106.0, "p90": 113.0}, "low": {"p10": 90.0},
                                 "close": {"p50": 101.0}})]
    assert _fp([_ev()]) != _fp(e2)


def test_fp_changes_on_ohlc_bars():
    assert _fp([_ev()], bars_hashes={"pe-1": "bh1"}) != _fp([_ev()], bars_hashes={"pe-1": "bh2"})


def test_fp_changes_on_label_snapshot():
    assert _fp([_ev()]) != _fp([_ev(label_snapshot_id="ls2")])
    assert _fp([_ev()]) != _fp([_ev(label_content_hash="lch2")])


def test_fp_changes_on_strategy_params():
    assert _fp([_ev()], params={"position_fraction": 1.0}) != _fp([_ev()], params={"position_fraction": 0.5})
    assert _fp([_ev()], params={"tp1_pct": 0.05}) != _fp([_ev()], params={"tp1_pct": 0.08})
    assert _fp([_ev()], params={"holding_mode": "anchor_fixed"}) != \
           _fp([_ev()], params={"holding_mode": "after_fill"})


def test_fp_changes_on_cost_params():
    assert _fp([_ev()], cost_cfg=F.TradingCostConfig(commission_rate=0.00025)) != \
           _fp([_ev()], cost_cfg=F.TradingCostConfig(commission_rate=0.001))
    assert _fp([_ev()], cost_cfg=F.TradingCostConfig(stamp_tax_rate=0.0005)) != \
           _fp([_ev()], cost_cfg=F.TradingCostConfig(stamp_tax_rate=0.001))


def test_fp_changes_on_identity_and_provenance():
    assert _fp([_ev()]) != _fp([_ev(anchor_close=101.0)])
    assert _fp([_ev()]) != _fp([_ev(model_artifact_id="art2")])
    assert _fp([_ev()]) != _fp([_ev(training_dataset_fingerprint="tf2")])
    assert _fp([_ev()]) != _fp([_ev(provider="sina")])
    assert _fp([_ev()]) != _fp([_ev(data_vintage_id="dv2")])
    assert _fp([_ev()]) != _fp([_ev(adjustment_version="qfq_v2")])
    assert _fp([_ev()]) != _fp([_ev(evaluation_id="oos-e2")])
    assert _fp([_ev()]) != _fp([_ev(label_id="lb2")])


def test_fp_changes_on_data_status():
    assert _fp([_ev()], data_status="REAL") != _fp([_ev()], data_status="SYNTHETIC_FIXTURE")
