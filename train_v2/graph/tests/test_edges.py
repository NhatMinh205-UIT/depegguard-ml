# -*- coding: utf-8 -*-
"""Bảng cạnh: mọi cạnh có nguồn, không tự vòng, đối xứng đúng chỗ, cạnh có hướng giữ hướng, loại trừ ghi lý do."""
import numpy as np
import pytest

from train_v2.graph import edges as E

COINS = ["DAI", "FRAX", "LUSD", "USDC", "USDT", "USDe", "UST"]


def test_every_edge_has_source_kind_and_no_self_loop():
    assert len(E.EDGES) > 0
    for e in E.EDGES:
        assert e.source.strip() and e.kind in E.KINDS and e.src != e.dst and e.verified is False


def test_invalid_edge_rejected():
    with pytest.raises(ValueError):
        E.Edge("shared_pool", "DAI", "USDC", False, "")
    with pytest.raises(ValueError):
        E.Edge("magic", "DAI", "USDC", False, "x")
    with pytest.raises(ValueError):
        E.Edge("shared_pool", "DAI", "DAI", False, "x")


def test_adjacency_shape_symmetry_and_direction():
    A = E.adjacency(COINS)
    i = {c: k for k, c in enumerate(COINS)}
    assert A.shape == (7, 7) and (np.diag(A) == 0).all()
    only_pool = E.adjacency(COINS, ["shared_pool"])
    assert (only_pool == only_pool.T).all()
    coll = E.adjacency(COINS, ["collateral_exposure"])
    assert coll[i["DAI"], i["USDC"]] == 1 and coll[i["USDC"], i["DAI"]] == 0     # USDC -> DAI, một chiều


def test_edges_restricted_to_listed_coins():
    A = E.adjacency(["DAI", "USDC"])
    assert A.shape == (2, 2) and A.sum() > 0


def test_ust_isolated_and_excluded_documented():
    assert "UST" in E.isolated_coins(COINS)           # chưa có dữ liệu pool UST-3CRV => không có cạnh
    assert any("UST" in x["src"] for x in E.EXCLUDED)
    assert all(x["reason"] for x in E.EXCLUDED)


def test_edge_table_records_dataset_source():
    t = E.edge_table(COINS)
    assert len(t) == len(E.EDGES) and all(r["source"] for r in t)


def test_direct_only_graph_isolates_lusd_frax_and_is_subset():
    full, direct = E.adjacency(COINS), E.adjacency(COINS, include_indirect=False)
    assert (direct <= full).all() and direct.sum() < full.sum()
    assert {"LUSD", "FRAX"} <= set(E.isolated_coins(COINS, include_indirect=False))
    assert not {"LUSD", "FRAX"} & set(E.isolated_coins(COINS))
    assert all(e.indirect for e in E.EDGES if e.src in ("LUSD", "FRAX"))
