"""四種走勢和「上漲機會」對齊的兩段式（事先設定 docs/preregistration/chart_compare.md 的 2026-12-03 補充）。

前 15 個交易日漲的機會 = 頁面上的上漲機會（20 個交易日後上漲，照過去走勢比對、校正）；
後 15 個交易日漲的機會分「前 15 天漲之後」「前 15 天跌之後」，原始比例 = 200 個例子裡對應的那一群後 15 天也漲的比例，各自分組保序校準；
四種走勢 = 兩段相乘（一路漲＋先漲後跌 = 上漲機會）。
圖庫與每年的比對同 ml/chart_compare_check.py（只用結果在年初 50 天以前就已知的例子）；2016–2020 擬合、2021 起檢驗。
結果與上線用的後 15 天曲線寫入 data/chart_paths_check.json（ml/stock_turning.py 每天讀取）。

用法：ml/.venv/bin/python ml/chart_paths_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, "ml")
import shape_analog_check as sac  # noqa: E402
import turn_probability_check as tpc  # noqa: E402
from chart_compare_check import CAL_TO, CUT, HALF, SCEN, TEST_FROM, binned_iso, scenario  # noqa: E402

OUT = Path("data/chart_paths_check.json")


def curve(iso) -> dict:
    return {"x": list(map(float, iso.X_thresholds_)), "y": list(map(float, iso.y_thresholds_))}


def second_half(f15: np.ndarray, f30: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """每一列（一組 200 個例子）：前 15 天漲的例子裡後 15 天也漲的比例、前 15 天跌的例子裡後 15 天漲的比例（那一群沒有例子時是 NaN）。"""
    first, second = f15 > 0, (f30 - f15) > 0
    nu, nd = first.sum(axis=1), (~first).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (first & second).sum(axis=1) / nu, (~first & second).sum(axis=1) / nd


def main() -> None:
    df = sac.build()
    feats = [c for c in df.columns if c.startswith("x")] + ["trend", "gap"]
    known = df["f30"].notna()
    parts = []
    for year in sac.YEARS:
        start = pd.Timestamp(f"{year}-01-01")
        lib = df[(df["date"] < start - pd.Timedelta(days=CUT[30])) & known]
        q = df[(df["date"] >= start) & (df["date"] < pd.Timestamp(f"{year + 1}-01-01")) & known]
        if len(lib) < sac.K * 5 or q.empty:
            continue
        _, ind = NearestNeighbors(n_neighbors=sac.K).fit(sac.weighted(lib[feats])).kneighbors(sac.weighted(q[feats]))
        f15, f30 = lib[f"f{HALF}"].to_numpy()[ind], lib["f30"].to_numpy()[ind]
        code = scenario(f15, f30)
        out = pd.DataFrame(index=q.index)
        for s in range(4):
            out[f"raw{s}"] = (code == s).mean(axis=1)
        out["raw20"] = lib["up20"].to_numpy()[ind].mean(axis=1)
        out["raw_uu"], out["raw_du"] = second_half(f15, f30)
        parts.append(out)
        print(f"{year}：圖庫 {len(lib):,}，預測 {len(q):,}", flush=True)
    p = df.join(pd.concat(parts), how="inner").set_index("date").sort_index()
    p = p.dropna(subset=["f30", f"f{HALF}", "up20", "raw_uu", "raw_du"])
    y15 = (p[f"f{HALF}"] > 0).to_numpy(float)
    y2 = ((p["f30"] - p[f"f{HALF}"]) > 0).to_numpy(float)
    code = scenario(p[f"f{HALF}"].to_numpy(), p["f30"].to_numpy())
    Y = np.stack([(code == s).astype(float) for s in range(4)], axis=1)
    raw4, r20, ruu, rdu = (p[[f"raw{s}" for s in range(4)]].to_numpy(), p["raw20"].to_numpy(),
                           p["raw_uu"].to_numpy(), p["raw_du"].to_numpy())
    up20 = p["up20"].to_numpy(float)
    tr, te = (p.index <= CAL_TO), (p.index >= TEST_FROM)
    mu, md = tr & (y15 == 1), tr & (y15 == 0)
    p1 = binned_iso(r20[tr], up20[tr]).predict(r20[te])  # 上漲機會（20 個交易日後）
    puu = binned_iso(ruu[mu], y2[mu]).predict(ruu[te])
    pdu = binned_iso(rdu[md], y2[md]).predict(rdu[te])
    two = np.stack([p1 * puu, p1 * (1 - puu), (1 - p1) * pdu, (1 - p1) * (1 - pdu)], axis=1)
    # 現在的做法（描述用）：四種走勢各自校正、調回 100%
    now = np.stack([binned_iso(raw4[tr, s], Y[tr, s]).predict(raw4[te, s]) for s in range(4)], axis=1)
    now = now / now.sum(axis=1, keepdims=True)
    yt, idx = Y[te], p.index[te]
    base = Y[tr].mean(axis=0)
    calib = {SCEN[s]: tpc.calib(two[:, s], yt[:, s]) for s in range(4)}
    gap1 = max(abs(a - b) for v in calib.values() for a, b, _ in v)
    first = tpc.calib(p1, y15[te])
    gap3 = max(abs(a - b) for a, b, _ in first)
    b_two, b_base, b_now = ((two - yt) ** 2).sum(1), ((base - yt) ** 2).sum(1), ((now - yt) ** 2).sum(1)
    pb = tpc.month_boot(pd.Series(b_base - b_two, index=idx))
    pn = tpc.month_boot(pd.Series(b_now - b_two, index=idx))
    ok = gap1 <= 0.05 and pb >= 0.8 and gap3 <= 0.05
    # 上線用的後 15 天曲線：2016 起全部樣本外資料
    au, ad = (y15 == 1), (y15 == 0)
    rep = {"run_on": str(pd.Timestamp.today().date()), "樣本數（2021 起）": int(te.sum()),
           "平常比例（2016–2020）": dict(zip(SCEN, map(float, base))), "實際比例（2021 起）": dict(zip(SCEN, map(float, yt.mean(axis=0)))),
           "1 四種走勢的校準（2021 起）": calib, "1 最大差距": float(gap1),
           "2 Brier 相加": {"兩段式": float(b_two.mean()), "平常": float(b_base.mean()), "P(比平常準)": pb},
           "3 上漲機會對前 15 天漲的校準（2021 起）": first, "3 最大差距": float(gap3),
           "描述：和現在的做法比": {"Brier 現在": float(b_now.mean()), "P(兩段式比現在準)": pn},
           "四種走勢的範圍（2021 起，5%–95%）": {SCEN[s]: [float(np.percentile(two[:, s], 5)), float(np.percentile(two[:, s], 95))] for s in range(4)},
           "通過": bool(ok), "判定": "有歷史驗證" if ok else "僅供參考",
           "curves": {"after_up": curve(binned_iso(ruu[au], y2[au])), "after_down": curve(binned_iso(rdu[ad], y2[ad]))}}
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    fmt = lambda c: "、".join(f"{a:.0%}→{b:.0%}" for a, b, _ in c)  # noqa: E731
    print(f"2021 起 {te.sum():,} 筆")
    for k, v in calib.items():
        print(f"  1 {k}：{fmt(v)}")
    print(f"  1 最大差距 {gap1:.1%}（≤ 5%）")
    print(f"  2 Brier 相加 {b_two.mean():.5f} vs 平常 {b_base.mean():.5f}，P {pb:.0%}（≥ 80%）；描述：現在 {b_now.mean():.5f}，P(兩段式比現在準) {pn:.0%}")
    print(f"  3 上漲機會對前 15 天漲：{fmt(first)}；最大差距 {gap3:.1%}（≤ 5%）")
    print(f"判定：{rep['判定']}；後 15 天曲線範圍：漲之後 {min(rep['curves']['after_up']['y']):.0%}–{max(rep['curves']['after_up']['y']):.0%}、"
          f"跌之後 {min(rep['curves']['after_down']['y']):.0%}–{max(rep['curves']['after_down']['y']):.0%}")


if __name__ == "__main__":
    main()
