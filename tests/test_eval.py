"""CPU tests for Part D's evaluation glue (no model is loaded)."""
import numpy as np
import pandas as pd
import pytest

from eval import compare_all, grid_table, score_all


def _run(d, hps, ir=None, cos=None, clipped=None):
    d.mkdir(parents=True)
    n = len(hps)
    meta = pd.DataFrame({"idx": range(n), "prompt": [f"p{i}" for i in range(n)],
                         "style": ["photo"] * n, "seed": range(n),
                         "file": [f"{i:05d}.png" for i in range(n)]})
    meta.to_csv(d / "metadata.csv", index=False)
    for f in meta["file"]:
        (d / f).write_bytes(b"")
    pd.DataFrame({**meta, "hpsv2": hps}).to_csv(d / score_all.HPS_FILE, index=False)
    if ir is not None:
        pd.DataFrame({"idx": range(n), "imagereward": ir}).to_csv(d / score_all.IR_FILE, index=False)
    if cos is not None:
        pd.DataFrame({"idx": range(n), "clip_cos": cos, "clipscore": 2.5 * np.maximum(cos, 0),
                      "clipped": clipped}).to_csv(d / score_all.CLIP_FILE, index=False)
    return d


def test_merge_joins_all_metrics(tmp_path):
    d = _run(tmp_path / "a", [0.2, 0.3], ir=[0.1, -0.1], cos=np.array([0.3, 0.31]), clipped=[0.0, 0.1])
    m = score_all.merge(d)
    assert list(m.columns) == ["idx", "prompt", "style", "seed", "file",
                               "hpsv21", "imagereward", "clip_cos", "clipscore", "clipped"]
    assert m.hpsv21.tolist() == [0.2, 0.3]
    assert (d / score_all.ALL_FILE).exists()
    assert score_all.complete(d) and score_all.done(d, score_all.HPS_FILE)


def test_merge_without_optional_metrics(tmp_path):
    m = score_all.merge(_run(tmp_path / "a", [0.2, 0.3]))
    assert "hpsv21" in m and "imagereward" not in m and "clip_cos" not in m


def test_incomplete_run_not_scored(tmp_path):
    d = _run(tmp_path / "a", [0.2, 0.3])
    (d / "00001.png").unlink()
    assert not score_all.complete(d)


def test_compare_diff_win_and_lower_is_better(tmp_path):
    rng = np.random.default_rng(0)
    n = 200
    base = rng.normal(0.25, 0.01, n)
    a = _run(tmp_path / "cfg", base, ir=np.zeros(n), cos=np.full(n, 0.3), clipped=np.full(n, 0.05))
    b = _run(tmp_path / "higs", base + 0.02, ir=np.zeros(n), cos=np.full(n, 0.3), clipped=np.full(n, 0.01))
    for d in (a, b):
        score_all.merge(d)
    r = compare_all.compare(a, b, tag="s20_cfg2.5").set_index("metric")
    assert r.loc["hpsv21", "diff"] == pytest.approx(0.02, abs=1e-4)
    assert r.loc["hpsv21", "win_b"] == 1.0 and bool(r.loc["hpsv21", "significant"])
    assert r.loc["imagereward", "win_b"] == 0.5 and not bool(r.loc["imagereward", "significant"])
    assert r.loc["clipped", "diff"] < 0 and r.loc["clipped", "win_b"] == 1.0  # fewer clipped = win


def test_upsert_replaces_same_key(tmp_path):
    out = tmp_path / "c.csv"
    row = dict(tag="s20_cfg2.5", run_a="cfg", run_b="higs", metric="hpsv21", diff=0.01)
    compare_all.upsert(pd.DataFrame([row]), out)
    compare_all.upsert(pd.DataFrame([{**row, "diff": 0.02}]), out)
    compare_all.upsert(pd.DataFrame([{**row, "tag": "s10_cfg2.5"}]), out)
    df = pd.read_csv(out)
    assert len(df) == 2
    assert df.set_index("tag").loc["s20_cfg2.5", "diff"] == 0.02


def test_grid_table_order_and_format():
    rows = []
    for tag in ["s30_cfg2.5", "s10_cfg7.5", "s10_cfg2.5"]:
        rows.append(dict(tag=tag, run_a="cfg", run_b="higs", metric="hpsv21", n=10, mean_a=0.24,
                         mean_b=0.27, diff=0.03, diff_lo=0.02, diff_hi=0.04, win_b=0.9, win_lo=0.8,
                         win_hi=1.0, significant=True))
    df = pd.DataFrame(rows)
    t = grid_table.grid_table(df)
    assert t.cell.tolist() == ["s10_cfg2.5", "s10_cfg7.5", "s30_cfg2.5"]
    assert t.loc[0, "HPS: HiGS-CFG"] == "+0.0300 [+0.0200, +0.0400]*"
    assert t.loc[0, "HPS win (HiGS)"] == "0.90"
    assert t.loc[0, "HPS: M1-w2.75"] == ""
    means = grid_table.means_table(df)
    assert set(means.method) == {"cfg", "higs"}
    assert "| cell |" in grid_table.to_markdown(t)


def test_merge_picks_up_edge_scores(tmp_path):
    d = _run(tmp_path / "a", [0.2, 0.3])
    pd.DataFrame({"idx": [0, 1], "edge_precision": [0.5, 0.6], "edge_recall": [0.4, 0.5],
                  "edge_f1": [0.44, 0.55]}).to_csv(d / score_all.EDGE_FILE, index=False)
    m = score_all.merge(d)
    assert m.edge_f1.tolist() == [0.44, 0.55]


def test_edge_scores():
    pytest.importorskip("cv2")
    from eval.edge_f1 import edge_scores

    c = np.zeros((50, 50), np.uint8)
    c[25, 5:45] = 255
    assert edge_scores(c, c)["edge_f1"] == pytest.approx(1.0)
    shifted = np.roll(c, 1, axis=0)                    # 1 px off: within tolerance
    assert edge_scores(shifted, c, tol=2)["edge_f1"] == pytest.approx(1.0)
    far = np.roll(c, 10, axis=0)                       # 10 px off: no match
    assert edge_scores(far, c, tol=2)["edge_f1"] == 0.0
    s = edge_scores(np.zeros_like(c), c)
    assert s["edge_recall"] == 0.0 and s["edge_f1"] == 0.0
