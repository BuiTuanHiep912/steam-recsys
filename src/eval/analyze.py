"""Phân tích chuyên sâu. NGƯỜI C — ngày 11-14, 18-20 và 21.

Một bảng điểm số không giải thích được hệ thống hoạt động ra sao. Phần này mới là
nội dung chính của báo cáo.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")                       # vẽ ra file, không cần cửa sổ
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.eval.evaluate import run_eval
from src.eval.metrics import ndcg_at_k, novelty_at_k

POP_LABELS = ["phổ biến", "giữa", "đuôi dài"]
BREADTH_LABELS = ["hẹp", "vừa", "rộng"]


# ---------------------------------------------------------------- ngày 11-14

def popularity_groups(item_pop: np.ndarray, n_groups: int = 3) -> np.ndarray:
    """Gán mỗi game vào một nhóm sao cho MỖI NHÓM CHIẾM ~1/n_groups SỐ TƯƠNG TÁC.

    Nhóm 0 = ít game nhưng rất phổ biến; nhóm cuối = rất nhiều game ít người chơi.
    """
    item_pop = np.asarray(item_pop, dtype=np.float64)
    order = np.argsort(-item_pop, kind="stable")
    # Tỷ lệ tích lũy TRƯỚC mỗi game: game thuộc nhóm nơi phần tương tác của nó BẮT ĐẦU.
    # (Dùng tích lũy tính cả chính nó thì game lớn nhất có thể bị đẩy khỏi nhóm đầu.)
    start = (np.cumsum(item_pop[order]) - item_pop[order]) / item_pop.sum()
    cuts = np.linspace(0, 1, n_groups + 1)[1:-1]
    group = np.empty(len(item_pop), dtype=int)
    group[order] = np.searchsorted(cuts, start, side="right")
    return group


def popularity_bias(preds: np.ndarray, item_pop: np.ndarray,
                    n_groups: int = 3) -> pd.DataFrame:
    """Gợi ý rơi vào nhóm game phổ biến hay nhóm đuôi dài?

    So tỷ lệ gợi ý rơi vào từng nhóm (share_recs) với tỷ lệ tương tác của nhóm đó
    trong train (share_train). share_recs > share_train: mô hình KHUẾCH ĐẠI nhóm đó.
    """
    item_pop = np.asarray(item_pop, dtype=np.float64)
    group = popularity_groups(item_pop, n_groups)
    n_in = np.bincount(group, minlength=n_groups)
    rec = np.bincount(group[np.asarray(preds).ravel()], minlength=n_groups)
    labels = POP_LABELS if n_groups == 3 else list(range(n_groups))
    return pd.DataFrame({
        "nhóm": labels,
        "số game": n_in,
        "% catalog": n_in / len(group),
        "% tương tác train": np.bincount(group, weights=item_pop, minlength=n_groups) / item_pop.sum(),
        "% gợi ý": rec / rec.sum(),
    })


def sample_recommendations(model, train_df: pd.DataFrame, items: pd.DataFrame,
                           user_ids: np.ndarray, k: int = 10, n_hist: int = 10) -> str:
    """In lịch sử của vài người dùng cạnh top-10 gợi ý, kèm TÊN GAME và THẺ."""
    title = items.set_index("i_idx")["title"]
    tags = items.set_index("i_idx")["tags"]
    recs = model.recommend(np.asarray(user_ids), k=k)
    lines = []
    for u, row in zip(user_ids, recs):
        h = train_df[train_df.u_idx == u].sort_values("hours", ascending=False)
        lines.append(f"=== user {u} — {len(h)} game trong train")
        lines.append("  LỊCH SỬ (giờ chơi nhiều nhất trước):")
        for i, hrs in zip(h.i_idx.head(n_hist), h.hours.head(n_hist)):
            lines.append(f"    {hrs:7.1f}h  {title[i]}  [{tags[i]}]")
        lines.append(f"  GỢI Ý top-{k} của {model.name}:")
        for r, i in enumerate(row, 1):
            lines.append(f"    {r:2d}. {title[i]}  [{tags[i]}]")
    return "\n".join(lines)


# ---------------------------------------------------------------- ngày 18-20

def split_items_by_release(items: pd.DataFrame, cutoff_ts: int
                           ) -> tuple[np.ndarray, np.ndarray]:
    """(game cũ, game mới) theo date_release so với mốc cắt.

    Dùng cho RQ3: game "mới" là game lọc cộng tác gần như không có dữ liệu để dựa vào.

    Mốc cắt phải khớp với tập model đã học:
      * học trên train          -> cutoff_ts = maps["cutoff_train"]
      * học trên train+valid    -> cutoff_ts = maps["cutoff_valid"]   (chấm test)
    """
    new = items["date_release"].to_numpy() >= cutoff_ts
    idx = items["i_idx"].to_numpy()
    return idx[~new], idx[new]


RQ3_GROUPS = ["game cũ", "mới, có train", "mới, cold thật"]


def rq3_groups(items: pd.DataFrame, cutoff_ts: int, train_df: pd.DataFrame
               ) -> dict[str, np.ndarray]:
    """Ba nhóm game cho RQ3.

    "Mới theo date_release" KHÔNG có nghĩa là cold: game Early Access có review trước
    ngày phát hành chính thức (dữ liệu thật: Vampire Survivors có 4114 tương tác train
    dù phát hành sau mốc cắt). Vì vậy tách game mới thành hai nhóm:

      * game cũ          : date_release <  cutoff_ts
      * mới, có train    : date_release >= cutoff_ts và có >= 1 tương tác trong train_df
      * mới, cold thật   : date_release >= cutoff_ts và KHÔNG có tương tác nào trong train_df
                           -> lọc cộng tác không có tín hiệu; đây là chỗ content-based
                              phải chứng minh giá trị.
    """
    old, new = split_items_by_release(items, cutoff_ts)
    seen = np.zeros(int(items["i_idx"].max()) + 1, dtype=bool)
    seen[train_df["i_idx"].to_numpy()] = True
    return {"game cũ": old,
            "mới, có train": new[seen[new]],
            "mới, cold thật": new[~seen[new]]}


class RandomRanker:
    """Mốc ngẫu nhiên: điểm mà một bảng xếp hạng vô nghĩa đạt được trong từng nhóm.

    Cần vì nDCG phụ thuộc cỡ catalog: nhóm 1000 game dễ trúng hơn nhóm 13000 game, nên
    KHÔNG được so một mô hình giữa các cột, chỉ so các mô hình trong cùng một cột.
    """
    name = "Ngẫu nhiên"

    def __init__(self, n_items: int, seed: int = 42):
        self.n_items, self.rng = n_items, np.random.default_rng(seed)

    def recommend(self, user_ids, k=10, exclude_seen=True):
        r = self.rng.random((len(user_ids), self.n_items))
        return np.argsort(r, axis=1)[:, :k].astype(np.int32)


class IndexOrderRanker:
    """Mốc "hòa điểm": mọi user nhận cùng một thứ tự theo i_idx tăng dần.

    Game không có tương tác train được WMF và ItemKNN cho điểm 0 như nhau; khi hòa điểm,
    thứ tự rơi về i_idx. Nếu một mô hình lọc cộng tác ra điểm xấp xỉ mốc này ở nhóm
    cold thật, điểm đó đến từ cách phá hòa, không phải từ mô hình.
    """
    name = "Thứ tự i_idx"

    def __init__(self, n_items: int):
        self.n_items = n_items

    def recommend(self, user_ids, k=10, exclude_seen=True):
        row = np.arange(self.n_items, dtype=np.int32)[:k]
        return np.tile(row, (len(user_ids), 1))


def rq3_table(models: dict, train_df, test_df, items: pd.DataFrame,
              cutoff_ts: int, k: int = 10, baselines: bool = True) -> pd.DataFrame:
    """Mỗi mô hình một dòng x ba cột nhóm game (RQ3_GROUPS), giá trị nDCG@k.

    baselines=True thêm hai dòng mốc: Ngẫu nhiên và Thứ tự i_idx.
    CHỈ SO CÁC DÒNG TRONG CÙNG MỘT CỘT — mỗi cột có cỡ catalog khác nhau.

    Mốc cắt phải khớp với tập model đã học (xem split_items_by_release). Khi chấm test,
    train_df là tập gộp train+valid và MỌI mô hình (kể cả content-based) học lại trên đó.
    """
    groups = rq3_groups(items, cutoff_ts, train_df)
    n_items = int(items["i_idx"].max()) + 1
    models = dict(models)
    if baselines:
        models["Ngẫu nhiên"] = RandomRanker(n_items)
        models["Thứ tự i_idx"] = IndexOrderRanker(n_items)
    metric = f"ndcg@{k}"
    # Nhóm không có game hoặc không có tương tác để chấm -> NaN (data_fake không có
    # game Early Access nên cột "mới, có train" rỗng).
    chấm_được = {g: len(sub) > 0 and test_df["i_idx"].isin(sub).any()
                 for g, sub in groups.items()}
    rows = {name: {g: (run_eval(m, train_df, test_df, k_list=(k,), item_subset=sub)[metric]
                       if chấm_được[g] else np.nan)
                   for g, sub in groups.items()}
            for name, m in models.items()}
    return pd.DataFrame(rows).T[RQ3_GROUPS]


def rq3_sizes(items: pd.DataFrame, cutoff_ts: int, train_df, test_df) -> pd.DataFrame:
    """Cỡ từng nhóm RQ3: số game, số tương tác và số user trong tập được chấm."""
    out = {}
    for g, sub in rq3_groups(items, cutoff_ts, train_df).items():
        t = test_df[test_df["i_idx"].isin(sub)]
        out[g] = {"số game": len(sub), "tương tác chấm": len(t), "số user": t["u_idx"].nunique()}
    return pd.DataFrame(out)[RQ3_GROUPS]


def profile_entropy(train_df: pd.DataFrame, items: pd.DataFrame) -> pd.Series:
    """H(u) = - sum_t pi_t * ln(pi_t), pi_t = tỷ lệ thẻ t trong lịch sử train của u."""
    tags = items.set_index("i_idx")["tags"].fillna("").str.split("|")
    t = (train_df[["u_idx", "i_idx"]]
         .assign(tag=train_df["i_idx"].map(tags))
         .explode("tag"))
    t = t[t["tag"].notna() & (t["tag"] != "")]
    cnt = t.groupby(["u_idx", "tag"]).size()
    p = cnt / cnt.groupby(level=0).transform("sum")
    return (-(p * np.log(p)).groupby(level=0).sum()).rename("entropy")


def metrics_by_breadth(preds, truth, user_ids, entropy: pd.Series, item_pop,
                       n_users: int, n_groups: int = 3, k: int = 10) -> pd.DataFrame:
    """nDCG@10 VÀ novelty@10 theo ba nhóm độ rộng sở thích (chia đều số user)."""
    user_ids = np.asarray(user_ids)
    e = entropy.reindex(user_ids).to_numpy()
    has = ~np.isnan(e)                          # user không có trong train -> bỏ
    labels = BREADTH_LABELS if n_groups == 3 else [str(g) for g in range(n_groups)]
    grp = np.full(len(user_ids), "", dtype=object)
    grp[has] = pd.qcut(e[has], n_groups, labels=labels).astype(str)
    out = []
    for g in labels:
        rows = [r for r in truth if grp[r] == g]
        out.append({
            "nhóm": g,
            "số user": len(rows),
            "entropy TB": float(np.mean(e[rows])),
            f"ndcg@{k}": float(np.mean([ndcg_at_k(preds[r], truth[r], k) for r in rows])),
            f"novelty@{k}": novelty_at_k(preds[rows, :k], item_pop, n_users),
        })
    return pd.DataFrame(out)


# ---------------------------------------------------------------- ngày 21

COLORS = {"binary": "#4C72B0", "log": "#DD8452", "linear": "#55A868", "capped": "#C44E52"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 200,
                     "savefig.bbox": "tight"})


def _save(fig, out_dir, name):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(out_dir) / name)
    plt.close(fig)


def fig_rq1(runs: pd.DataFrame, out_dir="reports/figures", metric="ndcg@10"):
    """Hình 1: nDCG@10 (tập kiểm định) theo alpha, mỗi hàm confidence một đường."""
    r = runs[(runs["model"] == "WMF") & (runs["split"] == "valid")]
    fig, ax = plt.subplots(figsize=(6, 4))
    for s, g in r.groupby("scheme"):
        g = g.sort_values("alpha")
        ax.plot(g["alpha"], g[metric], marker="o", label=s, color=COLORS.get(s))
    ax.set_xscale("log")
    ticks = sorted(r["alpha"].dropna().unique())   # dải alpha có thể đã mở rộng
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("alpha"); ax.set_ylabel(f"{metric} (tập kiểm định)")
    ax.set_title("RQ1 — nDCG@10 theo alpha"); ax.legend(title="confidence")
    _save(fig, out_dir, "fig1_rq1_ndcg_alpha.png")


def fig_long_tail(item_pop, out_dir="reports/figures"):
    """Hình 2: đường tích lũy — x% game đầu chiếm bao nhiêu % tương tác."""
    p = np.sort(np.asarray(item_pop, dtype=float))[::-1]
    x = np.arange(1, len(p) + 1) / len(p) * 100
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(x, np.cumsum(p) / p.sum() * 100, color=COLORS["binary"])
    ax.set_xlabel("% game (phổ biến nhất trước)"); ax.set_ylabel("% tương tác tích lũy")
    ax.set_title("Phân bố long-tail của catalog")
    _save(fig, out_dir, "fig2_long_tail.png")


def fig_rq3(table: pd.DataFrame, out_dir="reports/figures"):
    """Hình 3: mỗi nhóm game một ô riêng, trục y riêng — chỉ so mô hình trong cùng ô.

    Mốc (Ngẫu nhiên, Thứ tự i_idx) tô xám để mắt đọc mô hình trước.
    """
    groups = list(table.columns)
    fig, axes = plt.subplots(1, len(groups), figsize=(4 * len(groups), 4))
    palette = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    colors, i = [], 0
    for name in table.index:
        if name in ("Ngẫu nhiên", "Thứ tự i_idx"):
            colors.append("#BBBBBB" if name == "Ngẫu nhiên" else "#888888")
        else:
            colors.append(palette[i % len(palette)]); i += 1
    for ax, g in zip(np.atleast_1d(axes), groups):
        ax.bar(range(len(table)), table[g], color=colors)
        ax.set_xticks(range(len(table)), table.index, rotation=30, ha="right")
        ax.set_title(g); ax.set_ylabel("nDCG@10")
    fig.suptitle("RQ3 — chỉ so các mô hình trong cùng một ô (cỡ catalog mỗi ô khác nhau)")
    fig.tight_layout()
    _save(fig, out_dir, "fig3_rq3.png")
    table.round(4).to_csv(Path(out_dir) / "table_rq3.csv")


def fig_breadth(df: pd.DataFrame, out_dir="reports/figures", k=10):
    """Hình 4: nDCG@10 và novelty@10 theo nhóm độ rộng sở thích, hai trục."""
    fig, ax1 = plt.subplots(figsize=(6, 4))
    x = np.arange(len(df))
    ax1.bar(x - 0.2, df[f"ndcg@{k}"], 0.4, color=COLORS["binary"], label=f"nDCG@{k}")
    ax2 = ax1.twinx()
    ax2.bar(x + 0.2, df[f"novelty@{k}"], 0.4, color=COLORS["log"], label=f"novelty@{k}")
    ax1.set_xticks(x, df["nhóm"]); ax1.set_xlabel("độ rộng sở thích")
    ax1.set_ylabel(f"nDCG@{k}"); ax2.set_ylabel(f"novelty@{k}")
    # Trục novelty KHÔNG bắt đầu từ 0: khác biệt giữa các nhóm chỉ ~0,2 bit trên nền
    # ~5,8 nên trục từ 0 làm nó biến mất. Ghi rõ trên hình rằng trục bị cắt.
    nv = df[f"novelty@{k}"]; pad = max((nv.max() - nv.min()) * 0.6, 0.05)
    ax2.set_ylim(nv.min() - pad, nv.max() + pad)
    ax2.text(1.0, -0.13, "trục phải không bắt đầu từ 0", transform=ax2.transAxes,
             ha="right", fontsize=8, color="#666666")
    ax2.spines["right"].set_visible(True)
    fig.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02), frameon=False)
    _save(fig, out_dir, "fig4_breadth.png")
    df.round(4).to_csv(Path(out_dir) / "table_breadth.csv", index=False)


def make_all_figures(runs: pd.DataFrame, item_pop, rq3: pd.DataFrame,
                     breadth: pd.DataFrame, out_dir: str = "reports/figures") -> None:
    """Toàn bộ biểu đồ cho báo cáo, cùng một bảng màu và cùng cỡ chữ."""
    fig_rq1(runs, out_dir)
    fig_long_tail(item_pop, out_dir)
    fig_rq3(rq3, out_dir)
    fig_breadth(breadth, out_dir)