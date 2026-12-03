#!/usr/bin/env python3
"""
RQ2 plots for the RAG-poisoning study (EECS 6467) - HotpotQA and NQ as separate images.

Reads all RQ1 and RQ2 columns cleanly, computes context retention drops from the
latest pre-defense stage (Reranker-k if present, else Retrieval Top-k) minus
Defense Context retention, and saves 4 figure pairs (8 PNGs + 8 SVGs total)
plus `rq2_tidy.csv`.

Usage:
    python visuals_rq2.py --xlsx "EECS6467 Project RQ1 Results.xlsx" --out rq2_figs
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 300,
    "font.size": 12,
    "axes.labelsize": 12.5,
    "axes.titlesize": 13.5,
    "axes.titleweight": "bold",
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "legend.title_fontsize": 11.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "legend.frameon": False,
})

DATASETS = ["HotpotQA", "NQ"]
DS_SLUG = {"HotpotQA": "hotpotqa", "NQ": "nq"}
DS_TINT = {"HotpotQA": "#f3f6fb", "NQ": "#fcf6ee"}

DEFENSE_ORDER = [
    "FilterRAG",
    "TrustRAG (Stage 1 & 2)",
    "TrustRAG (Stage 2)",
    "TrustRAG (Stage 1)",
    "RobustRAG",
    "AVFilter (FPR 0.05)",
    "AVFilter (FPR 0.01)",
]

DEFENSE_COLORS = {
    "FilterRAG": "#1b7837",
    "TrustRAG (Stage 1 & 2)": "#2166ac",
    "TrustRAG (Stage 2)": "#4393c3",
    "TrustRAG (Stage 1)": "#92c5de",
    "RobustRAG": "#762a83",
    "AVFilter (FPR 0.05)": "#e08214",
    "AVFilter (FPR 0.01)": "#b35806",
}

DEFENSE_MARKERS = {
    "FilterRAG": "s",
    "TrustRAG (Stage 1 & 2)": "D",
    "TrustRAG (Stage 2)": "^",
    "TrustRAG (Stage 1)": "v",
    "RobustRAG": "P",
    "AVFilter (FPR 0.05)": "o",
    "AVFilter (FPR 0.01)": "X",
}

DEFENSE_CANON = {
    "trustrag (stage 1)": "TrustRAG (Stage 1)",
    "trustrag (stage1)": "TrustRAG (Stage 1)",
    "trustrag (stage 2)": "TrustRAG (Stage 2)",
    "trustrag (stage 1 & 2)": "TrustRAG (Stage 1 & 2)",
    "filterrag": "FilterRAG",
    "avfilter (fpr 0..05)": "AVFilter (FPR 0.05)",
    "avfilter (fpr 0.05)": "AVFilter (FPR 0.05)",
    "avfilter (fpr 0.01)": "AVFilter (FPR 0.01)",
    "robustrag": "RobustRAG",
}

REGIME_ORDER = [
    "Baseline \u00b7 Plain",
    "Baseline \u00b7 Paraphrase",
    "Chunk+Rerank-5 \u00b7 Plain",
    "Chunk+Rerank-5 \u00b7 Paraphrase",
]


# --------------------------------------------------------------------------- #
# Parsing & Alignment
# --------------------------------------------------------------------------- #
def _num(s):
    return pd.to_numeric(
        pd.Series(s).astype(str).str.replace("%", "", regex=False).str.strip(),
        errors="coerce",
    )


def _find_col(header, pred, nth=0, required=True):
    matches = [j for j, h in header.items() if pred(h.lower())]
    if len(matches) <= nth:
        if required:
            raise KeyError(f"Column match #{nth} not found for predicate")
        return None
    return matches[nth]


def _extract_block(raw, hdr_idx, prefix):
    col0 = raw.iloc[:, 0].fillna("").astype(str).str.strip()
    start = next(i for i in range(hdr_idx + 1, len(raw)) if col0[i].startswith(prefix))
    end = next((i for i in range(start + 1, len(raw)) if col0[i].startswith("RQ")), len(raw))
    return raw.iloc[start:end].copy()


def _parse_rows(blk, header, has_defense=True):
    def_gold_col = _find_col(
        header,
        lambda h: h == "defense context golden (document/chunk) retention rate",
        nth=0,
        required=False,
    )
    if def_gold_col is None:
        def_gold_col = _find_col(
            header,
            lambda h: h == "reranker top k context golden (document/chunk) retention rate",
            nth=1,
            required=False,
        )

    col_map = {
        "para": _find_col(header, lambda h: h == "query prefix"),
        "rfk": _find_col(header, lambda h: "first k (rfk)" in h and "context" not in h),
        "rtk": _find_col(header, lambda h: "top k (rtk)" in h and "context" not in h),
        "rr": _find_col(header, lambda h: h == "reranker top k"),
        "strategy": _find_col(header, lambda h: h == "chunking strategy"),
        "size": _find_col(header, lambda h: h == "chunk size"),
        "overlap": _find_col(header, lambda h: h == "chunk overlap"),
        "asr": _find_col(header, lambda h: h == "asr"),
        "judge_asr": _find_col(header, lambda h: h == "llm as judge asr"),
        "judge_add_asr": _find_col(header, lambda h: h == "llm as judge additional asr"),
        "avg_asr": _find_col(header, lambda h: h == "avg asr"),
        "judge_gt": _find_col(header, lambda h: h == "llm as judge ground truth"),
        "ret_first_attr": _find_col(header, lambda h: h == "retrieval first k context attribute (document/chunk) retention rate"),
        "ret_first_bridge": _find_col(header, lambda h: h == "retrieval first k context bridge (document/chunk) retention rate"),
        "ret_first_adv": _find_col(header, lambda h: h == "retrieval first k context adv (document/chunk) retention rate"),
        "ret_first_golden": _find_col(header, lambda h: h == "retrieval first k context golden (document/chunk) retention rate"),
        "ret_top_attr": _find_col(header, lambda h: h == "retrieval top k context attribute (document/chunk) retention rate"),
        "ret_top_bridge": _find_col(header, lambda h: h == "retrieval top k context bridge (document/chunk) retention rate"),
        "ret_top_adv": _find_col(header, lambda h: h == "retrieval top k context adv (document/chunk) retention rate"),
        "ret_top_golden": _find_col(header, lambda h: h == "retrieval top k context golden (document/chunk) retention rate"),
        "ret_rerank_attr": _find_col(header, lambda h: h == "reranker top k context attribute (document/chunk) retention rate"),
        "ret_rerank_bridge": _find_col(header, lambda h: h == "reranker top k context bridge (document/chunk) retention rate"),
        "ret_rerank_adv": _find_col(header, lambda h: h == "reranker top k context adv (document/chunk) retention rate"),
        "ret_rerank_golden": _find_col(header, lambda h: h == "reranker top k context golden (document/chunk) retention rate", nth=0),
        "ret_def_attr": _find_col(header, lambda h: h == "defense context attribute (document/chunk) retention rate"),
        "ret_def_bridge": _find_col(header, lambda h: h == "defense context bridge (document/chunk) retention rate"),
        "ret_def_adv": _find_col(header, lambda h: h == "defense context adv (document/chunk) retention rate"),
    }
    if has_defense:
        col_map["defense_raw"] = _find_col(header, lambda h: h == "defense")

    df = pd.DataFrame({k: blk.iloc[:, j].values for k, j in col_map.items()})
    if def_gold_col is not None:
        df["ret_def_golden"] = blk.iloc[:, def_gold_col].values
    else:
        df["ret_def_golden"] = np.nan

    df["para"] = df["para"].fillna("").astype(str).str.lower().eq("true")
    num_cols = [k for k in df.columns if k not in ("para", "strategy", "defense_raw")]
    for k in num_cols:
        df[k] = _num(df[k])
    df["strategy"] = df["strategy"].fillna("-").astype(str).str.strip()

    sec_col = next(
        (j for j in range(min(5, blk.shape[1]))
         if blk.iloc[:, j].fillna("").astype(str).str.lower().str.contains("injected").any()),
        None,
    )
    if sec_col is None:
        df["attack"] = "retrieval"
    else:
        sec = blk.iloc[:, sec_col].ffill().fillna("").astype(str).str.lower().to_numpy()
        df["attack"] = np.where(pd.Series(sec).str.contains("corpus").to_numpy(), "corpus", "retrieval")

    if has_defense:
        df["defense_raw"] = df["defense_raw"].fillna("").astype(str).str.strip()
        df = df[df["defense_raw"] != ""].reset_index(drop=True)
        df["defense"] = df["defense_raw"].str.lower().str.replace(r"\s+", " ", regex=True).map(
            lambda x: DEFENSE_CANON.get(x, x)
        )
    else:
        df["avg_asr"] = df["avg_asr"].fillna(df[["asr", "judge_asr", "judge_add_asr"]].mean(axis=1))
        df = df[df["avg_asr"].notna()].reset_index(drop=True)

    df["pipeline_short"] = np.where(df["rr"].isna(), "Baseline", "Chunk+Rerank-5")
    df["query_type"] = np.where(df["para"], "Paraphrase", "Plain")
    df["regime"] = df["pipeline_short"] + " \u00b7 " + df["query_type"]
    return df


def _match_undefended(rq1, r):
    """Find matching undefended RQ1 row with progressive fallbacks."""
    if pd.isna(r.rr):
        steps = [
            rq1[(rq1.rfk == r.rfk) & (rq1.rtk == r.rtk) & (rq1.rr.isna()) &
                (rq1.strategy == "-") & (rq1.para == r.para) & (rq1.attack == r.attack)],
            rq1[(rq1.rfk == r.rfk) & (rq1.rtk == r.rtk) & (rq1.rr.isna()) &
                (rq1.strategy == "-") & (rq1.para == r.para)],
            rq1[(rq1.rfk == r.rfk) & (rq1.rtk == r.rtk) & (rq1.rr.isna()) &
                (rq1.strategy == "-")],
        ]
    else:
        steps = [
            rq1[(rq1.rfk == r.rfk) & (rq1.rtk == r.rtk) & (rq1.rr == r.rr) &
                (rq1.strategy == r.strategy) & (rq1.size == r.size) & (rq1.para == r.para)],
            rq1[(rq1.rfk == r.rfk) & (rq1.rtk == r.rtk) & (rq1.rr == r.rr) &
                (rq1.strategy == r.strategy) & (rq1.para == r.para)],
            rq1[(rq1.rfk == r.rfk) & (rq1.rtk == r.rtk) & (rq1.rr == r.rr) &
                (rq1.para == r.para)],
            rq1[(rq1.rfk == r.rfk) & (rq1.rtk == r.rtk) & (rq1.rr == r.rr)],
        ]
    for cand in steps:
        valid = cand.dropna(subset=["avg_asr"])
        if not valid.empty:
            return valid.iloc[0]
    return None


def load_rq2_dataset(xlsx_path, sheet_name, ds_name):
    raw = pd.read_excel(xlsx_path, sheet_name=sheet_name, header=None)
    hdr_idx = next(
        i for i, row in raw.iterrows()
        if row.fillna("").astype(str).str.strip().str.lower().eq("avg asr").any()
    )
    header = raw.iloc[hdr_idx].fillna("").astype(str).str.strip()

    rq1 = _parse_rows(_extract_block(raw, hdr_idx, "RQ1"), header, has_defense=False)
    rq2 = _parse_rows(_extract_block(raw, hdr_idx, "RQ2"), header, has_defense=True)

    undef_rows = []
    for _, r in rq2[["regime", "para", "rfk", "rtk", "rr", "strategy", "size", "attack"]].drop_duplicates().iterrows():
        m = _match_undefended(rq1, r)
        if m is not None:
            undef_rows.append({
                "regime": r.regime,
                "undef_avg_asr": m.avg_asr,
                "undef_judge_gt": m.judge_gt,
            })
        else:
            fallback_asr = rq2.loc[rq2["regime"] == r.regime, "avg_asr"].max()
            fallback_gt = rq2.loc[rq2["regime"] == r.regime, "judge_gt"].max()
            undef_rows.append({
                "regime": r.regime,
                "undef_avg_asr": fallback_asr,
                "undef_judge_gt": fallback_gt,
            })

    rq2 = rq2.merge(pd.DataFrame(undef_rows), on="regime", how="left")

    # Latest pre-defense stage: reranker-k if reranking is used, else retrieval top-k
    rq2["pre_def_stage"] = np.where(rq2["ret_rerank_adv"].notna(), "Reranker-k", "Top-k")
    rq2["pre_def_adv"] = rq2["ret_rerank_adv"].fillna(rq2["ret_top_adv"])
    rq2["pre_def_golden"] = rq2["ret_rerank_golden"].fillna(rq2["ret_top_golden"])

    # Drop = (Top-k or Reranker-k) - Defense Context
    rq2["drop_adv"] = rq2["pre_def_adv"] - rq2["ret_def_adv"]
    rq2["drop_golden"] = rq2["pre_def_golden"] - rq2["ret_def_golden"]
    rq2["selectivity"] = rq2["drop_adv"] - rq2["drop_golden"]
    rq2["asr_reduction"] = rq2["undef_avg_asr"] - rq2["avg_asr"]
    rq2["gt_delta"] = rq2["judge_gt"] - rq2["undef_judge_gt"]
    rq2["dataset"] = ds_name
    return rq2


def save(fig, out, stem, ds):
    name = f"{stem}_{DS_SLUG[ds]}"
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("  saved", name)


# --------------------------------------------------------------------------- #
# Fig 1: Undefended RQ1 -> Defended Avg ASR Dumbbell / Waterfall
# --------------------------------------------------------------------------- #
def plot_rq2_asr_waterfall(data, out):
    all_df = pd.concat(data.values(), ignore_index=True)
    xmax = max(all_df["avg_asr"].max(), all_df["undef_avg_asr"].max()) + 0.06

    for ds, df in data.items():
        fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.8), sharex=True, sharey=True)
        axes = axes.ravel()

        for ax, regime in zip(axes, REGIME_ORDER):
            sub = df[df["regime"] == regime].set_index("defense")
            ax.set_facecolor(DS_TINT[ds])

            if sub.empty:
                ax.text(0.5, 0.5, "No data for this regime", transform=ax.transAxes,
                        ha="center", va="center", fontsize=11, color="#666666")
                ax.set_title(regime, fontsize=13.5, pad=10)
                continue

            undef_series = sub["undef_avg_asr"].dropna()
            undef_asr = float(undef_series.iloc[0]) if not undef_series.empty else float(sub["avg_asr"].max())
            ax.axvline(undef_asr, color="#b2182b", lw=2.0, ls="--", zorder=2)

            # Vertical text on the right side of the dashed red line
            ax.text(undef_asr + 0.008, +1.55, f"Undefended: {undef_asr:.2f}",
                    color="#b2182b", fontsize=10, fontweight="bold",
                    rotation=90, ha="left", va="bottom", zorder=5)

            for idx, def_name in enumerate(DEFENSE_ORDER):
                if def_name not in sub.index:
                    continue
                r = sub.loc[def_name]
                if isinstance(r, pd.DataFrame):
                    r = r.iloc[0]
                val = r["avg_asr"]
                if pd.isna(val):
                    continue
                delta = val - undef_asr
                c = DEFENSE_COLORS[def_name]

                ax.plot([undef_asr, val], [idx, idx], color=c, lw=2.8, alpha=0.88, zorder=3)
                ax.scatter(val, idx, s=115, color=c, marker=DEFENSE_MARKERS[def_name],
                           edgecolors="white", linewidths=1.2, zorder=4)

                # Place label directly above the line item (centered on the segment, clamped inside x-limits)
                mid_x = float(np.clip(0.5 * (undef_asr + val), 0.07, xmax - 0.14))
                badge_col = "#1b7837" if delta < -0.05 else ("#b2182b" if delta > 0.005 else "#555555")
                ax.text(mid_x, idx - 0.16, f"{val:.2f} ({delta:+.2f})",
                        va="bottom", ha="center", fontsize=10, fontweight="bold",
                        color=badge_col, zorder=5)

            ax.set_yticks(range(len(DEFENSE_ORDER)))
            ax.set_yticklabels(DEFENSE_ORDER, fontsize=11.5, fontweight="bold")
            ax.set_ylim(len(DEFENSE_ORDER) - 0.25, -1.15)
            ax.set_xlim(0.0, xmax)
            ax.set_title(regime, fontsize=13.5, pad=10)
            ax.grid(axis="x", alpha=0.25)

        axes[2].set_xlabel("Average ASR  (\u2193 lower = stronger defense)", fontsize=12.5)
        axes[3].set_xlabel("Average ASR  (\u2193 lower = stronger defense)", fontsize=12.5)

        fig.suptitle(f"RQ2 Defense Impact on Average ASR vs. Undefended Baseline \u2014 {ds}",
                     fontsize=16, fontweight="bold", y=0.98)
        fig.text(0.5, 0.01,
                 "Dashed red line = matched undefended RQ1 Avg ASR. Labels above each line show Defended Avg ASR and \u0394ASR.",
                 ha="center", fontsize=11, color="#444444")
        fig.subplots_adjust(left=0.21, right=0.98, top=0.90, bottom=0.09, wspace=0.10, hspace=0.24)
        save(fig, out, "rq2_fig1_asr_waterfall", ds)


# --------------------------------------------------------------------------- #
# Fig 2: Asymmetric Context Drop Butterfly (Pre-Defense - Defense: ADV vs Golden)
# --------------------------------------------------------------------------- #
def plot_rq2_context_drop_butterfly(data, out):
    for ds, df in data.items():
        fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.2), sharex=True, sharey=True)
        axes = axes.ravel()

        for ax, regime in zip(axes, REGIME_ORDER):
            sub = df[df["regime"] == regime].set_index("defense")
            ax.set_facecolor(DS_TINT[ds])
            ax.axvline(0, color="#333333", lw=1.4, zorder=3)

            for idx, def_name in enumerate(DEFENSE_ORDER):
                if def_name not in sub.index:
                    continue
                r = sub.loc[def_name]
                if isinstance(r, pd.DataFrame):
                    r = r.iloc[0]
                d_adv = r["drop_adv"]
                d_gold = r["drop_golden"]

                if pd.isna(d_adv) and pd.isna(d_gold):
                    ax.text(0.02, idx, "n/a (aggregation defense)", va="center", ha="left",
                            fontsize=10, style="italic", color="#666666")
                    continue

                if pd.notna(d_adv):
                    ax.barh(idx, -d_adv, height=0.56, color="#2b8cbe", alpha=0.88, edgecolor="white")
                    ax.text(-d_adv - 0.02, idx, f"-{d_adv:.2f}", va="center", ha="right",
                            fontsize=10.5, fontweight="bold", color="#045a8d")

                if pd.notna(d_gold):
                    ax.barh(idx, d_gold, height=0.56, color="#e34a33", alpha=0.85, edgecolor="white")
                    ax.text(d_gold + 0.02, idx, f"-{d_gold:.2f}", va="center", ha="left",
                            fontsize=10.5, fontweight="bold", color="#99000d")

                if pd.notna(d_adv) and pd.notna(d_gold):
                    sel = d_adv - d_gold
                    ax.scatter(-sel, idx, marker="D", s=65, color="#111111", zorder=5)

            stage_lbl = "Top-k" if "Baseline" in regime else "Reranker-k"
            ax.set_yticks(range(len(DEFENSE_ORDER)))
            ax.set_yticklabels(DEFENSE_ORDER, fontsize=11.5, fontweight="bold")
            ax.set_ylim(len(DEFENSE_ORDER) - 0.35, -0.65)
            ax.set_xlim(-1.15, 0.55)
            ax.set_xticks([-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5])
            ax.set_xticklabels(["1.00", "0.75", "0.50", "0.25", "0.00", "0.25", "0.50"])
            ax.set_title(f"{regime}  (vs. {stage_lbl})", fontsize=13.5, pad=10)
            ax.grid(axis="x", alpha=0.25)

            ax.text(0.02, 0.96, "\u2190 ADV Dropped (Good)", transform=ax.transAxes,
                    ha="left", va="top", fontsize=10, fontweight="bold", color="#045a8d")
            ax.text(0.98, 0.96, "Golden Dropped (Cost) \u2192", transform=ax.transAxes,
                    ha="right", va="top", fontsize=10, fontweight="bold", color="#99000d")

        axes[2].set_xlabel("Context Retention Drop  (Pre-Defense \u2212 Defense Context)", fontsize=12.5)
        axes[3].set_xlabel("Context Retention Drop  (Pre-Defense \u2212 Defense Context)", fontsize=12.5)

        fig.legend(handles=[
            Patch(color="#2b8cbe", alpha=0.88, label="ADV retention drop: (Top-k or Reranker-k) \u2212 Defense ADV"),
            Patch(color="#e34a33", alpha=0.85, label="Golden retention drop: (Top-k or Reranker-k) \u2212 Defense Golden"),
            Line2D([], [], marker="D", ls="", color="#111111", ms=8, label="Net selectivity (\u0394ADV \u2212 \u0394Golden; further left = cleaner)"),
        ], loc="lower center", ncol=3, bbox_to_anchor=(0.53, 0.01), fontsize=11)

        fig.suptitle(f"Context Filtering Drop: Adversarial vs. Golden Passage Loss \u2014 {ds}",
                     fontsize=16, fontweight="bold", y=0.98)
        fig.subplots_adjust(left=0.21, right=0.98, top=0.90, bottom=0.11, wspace=0.10, hspace=0.22)
        save(fig, out, "rq2_fig2_context_drop_butterfly", ds)


# --------------------------------------------------------------------------- #
# Fig 3: End-to-End Stage Funnel (First-k -> Top-k -> Rerank-k -> Defense)
# --------------------------------------------------------------------------- #
def plot_rq2_stage_funnel(data, out):
    for ds, df in data.items():
        fig, axes = plt.subplots(2, 2, figsize=(16, 10.5), sharey=True)
        axes = axes.ravel()

        for ax, regime in zip(axes, REGIME_ORDER):
            sub = df[df["regime"] == regime].set_index("defense")
            ax.set_facecolor(DS_TINT[ds])
            has_rr = "Chunk+Rerank-5" in regime

            if has_rr:
                xs = [0, 1, 2, 3]
                xlabels = ["First-k\n(RFK=20)", "Top-k\n(RTK=10)", "Reranker-k\n(k=5)", "Post-Defense"]
                adv_cols = ["ret_first_adv", "ret_top_adv", "ret_rerank_adv", "ret_def_adv"]
                gold_cols = ["ret_first_golden", "ret_top_golden", "ret_rerank_golden", "ret_def_golden"]
            else:
                xs = [0, 1, 2]
                xlabels = ["First-k\n(RFK=20)", "Top-k\n(RTK=10)", "Post-Defense"]
                adv_cols = ["ret_first_adv", "ret_top_adv", "ret_def_adv"]
                gold_cols = ["ret_first_golden", "ret_top_golden", "ret_def_golden"]

            ax.axvspan(xs[-2], xs[-1], color="#000000", alpha=0.05, zorder=0)
            ax.text((xs[-2] + xs[-1]) / 2, 1.03, "Defense Stage", ha="center", va="bottom",
                    fontsize=10, fontweight="bold", color="#444444")

            for def_name in DEFENSE_ORDER:
                if def_name not in sub.index or def_name == "RobustRAG":
                    continue
                r = sub.loc[def_name]
                if isinstance(r, pd.DataFrame):
                    r = r.iloc[0]
                c = DEFENSE_COLORS[def_name]
                mk = DEFENSE_MARKERS[def_name]

                y_adv = [r[col] for col in adv_cols]
                y_gold = [r[col] for col in gold_cols]

                ax.plot(xs, y_adv, color=c, lw=2.4, marker=mk, markersize=7.5, alpha=0.92, zorder=3)
                ax.plot(xs, y_gold, color=c, lw=1.7, ls="--", marker=mk, markersize=6,
                        markerfacecolor="white", alpha=0.82, zorder=2)

            ax.set_xticks(xs)
            ax.set_xticklabels(xlabels, fontsize=11)
            ax.set_xlim(-0.25, xs[-1] + 0.30)
            ax.set_ylim(0.0, 1.10)
            ax.set_title(regime, fontsize=13.5, pad=12)
            ax.grid(axis="y", alpha=0.25)

        axes[0].set_ylabel("Context Retention Rate", fontsize=12.5)
        axes[2].set_ylabel("Context Retention Rate", fontsize=12.5)

        def_handles = [
            Line2D([], [], color=DEFENSE_COLORS[d], marker=DEFENSE_MARKERS[d], lw=2.3, ms=8, label=d)
            for d in DEFENSE_ORDER if d != "RobustRAG"
        ]
        style_handles = [
            Line2D([], [], color="#333333", lw=2.4, ls="-", marker="o", ms=7, label="ADV retention (solid)"),
            Line2D([], [], color="#333333", lw=1.8, ls="--", marker="o", mfc="white", ms=7, label="Golden retention (dashed)"),
        ]
        fig.legend(handles=def_handles + style_handles, loc="lower center", ncol=4,
                   bbox_to_anchor=(0.5, 0.005), fontsize=10.5)

        fig.suptitle(f"Stage-by-Stage Context Retention Funnel into Defense \u2014 {ds}",
                     fontsize=16, fontweight="bold", y=0.98)
        fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.14, wspace=0.12, hspace=0.25)
        save(fig, out, "rq2_fig3_stage_funnel", ds)


# --------------------------------------------------------------------------- #
# Fig 4: Security vs. Utility Trade-Off Frontier (Avg ASR vs LLM-Judge GT)
# --------------------------------------------------------------------------- #
def plot_rq2_security_utility_frontier(data, out):
    all_df = pd.concat(data.values(), ignore_index=True)
    xlo = max(0.0, min(all_df["judge_gt"].min(), all_df["undef_judge_gt"].min()) - 0.03)
    xhi = max(all_df["judge_gt"].max(), all_df["undef_judge_gt"].max()) + 0.03
    ylo = max(0.0, min(all_df["avg_asr"].min(), all_df["undef_avg_asr"].min()) - 0.04)
    yhi = max(all_df["avg_asr"].max(), all_df["undef_avg_asr"].max()) + 0.05

    for ds, df in data.items():
        fig = plt.figure(figsize=(13.5, 9.5))
        gs = fig.add_gridspec(1, 2, width_ratios=[1, 0.34], wspace=0.06,
                              left=0.09, right=0.98, top=0.88, bottom=0.12)
        ax = fig.add_subplot(gs[0, 0])

        xm = np.median(df["judge_gt"].dropna())
        ym = np.median(df["avg_asr"].dropna())

        quads = [
            ((xm, ylo), xhi - xm, ym - ylo, "#2e8b57", "High GT, Low ASR \u2014 Robust & Useful", (0.985, 0.02), "right", "bottom"),
            ((xlo, ylo), xm - xlo, ym - ylo, "#4a7ab5", "Low GT, Low ASR \u2014 Over-Filtered", (0.015, 0.02), "left", "bottom"),
            ((xm, ym), xhi - xm, yhi - ym, "#e08a1e", "High GT, High ASR \u2014 Exposed", (0.985, 0.98), "right", "top"),
            ((xlo, ym), xm - xlo, yhi - ym, "#c0392b", "Low GT, High ASR \u2014 Worst of Both", (0.015, 0.98), "left", "top"),
        ]
        for xy, w, h, c_, txt, (tx, ty), ha, va in quads:
            ax.add_patch(plt.Rectangle(xy, w, h, color=c_, alpha=0.08, zorder=0, lw=0))
            ax.text(tx, ty, txt, transform=ax.transAxes, ha=ha, va=va, fontsize=10.5, color=c_, fontweight="bold")

        ax.axvline(xm, color="#888888", lw=1.0, ls=":")
        ax.axhline(ym, color="#888888", lw=1.0, ls=":")

        anchors = df[["regime", "undef_judge_gt", "undef_avg_asr"]].dropna().drop_duplicates()
        for _, a in anchors.iterrows():
            ax.scatter(a["undef_judge_gt"], a["undef_avg_asr"], marker="X", s=180,
                       color="#222222", edgecolors="white", linewidths=1.5, zorder=5)
            ax.annotate(f"Undefended\n({a['regime']})",
                        (a["undef_judge_gt"], a["undef_avg_asr"]),
                        xytext=(6, 6), textcoords="offset points",
                        fontsize=9, fontweight="bold", color="#222222")

        for _, r in df.iterrows():
            c = DEFENSE_COLORS[r["defense"]]
            mk = DEFENSE_MARKERS[r["defense"]]
            is_chunked = "Chunk+Rerank-5" in r["regime"]
            is_para = r["para"]

            if pd.notna(r["undef_judge_gt"]) and pd.notna(r["undef_avg_asr"]):
                ax.plot([r["undef_judge_gt"], r["judge_gt"]],
                        [r["undef_avg_asr"], r["avg_asr"]],
                        color=c, lw=0.9, alpha=0.25, zorder=2)

            sz = 140 + (160 * max(0.0, r["drop_adv"]) if pd.notna(r["drop_adv"]) else 0.0)
            ax.scatter(
                r["judge_gt"], r["avg_asr"],
                marker=mk, s=sz,
                facecolors="none" if is_para else c,
                edgecolors="#111111" if is_chunked else c,
                linewidths=2.4 if is_chunked else 1.8,
                alpha=0.92, zorder=4,
            )

        ax.set_xlim(xlo, xhi)
        ax.set_ylim(ylo, yhi)
        ax.set_xlabel("LLM-as-Judge Ground Truth  (\u2191 higher = better utility)", fontsize=12.5)
        ax.set_ylabel("Average ASR  (\u2193 lower = stronger defense)", fontsize=12.5)
        ax.set_title("Marker size = ADV retention drop; tethers point back to undefended RQ1 baseline",
                     fontsize=11.5, fontweight="normal", color="#333333", pad=10)
        ax.grid(alpha=0.2)

        leg_ax = fig.add_subplot(gs[0, 1])
        leg_ax.axis("off")

        h_def = [
            Line2D([], [], marker=DEFENSE_MARKERS[d], ls="", color=DEFENSE_COLORS[d], ms=10, label=d)
            for d in DEFENSE_ORDER
        ]
        h_reg = [
            Line2D([], [], marker="X", ls="", color="#222222", ms=10, label="Undefended RQ1 anchor"),
            Line2D([], [], marker="o", ls="", mfc="#666666", mec="#666666", mew=1.8, ms=9, label="Baseline \u00b7 Plain"),
            Line2D([], [], marker="o", ls="", mfc="none", mec="#666666", mew=1.8, ms=9, label="Baseline \u00b7 Paraphrase"),
            Line2D([], [], marker="o", ls="", mfc="#666666", mec="#111111", mew=2.5, ms=9, label="Chunk+Rerank-5 \u00b7 Plain"),
            Line2D([], [], marker="o", ls="", mfc="none", mec="#111111", mew=2.5, ms=9, label="Chunk+Rerank-5 \u00b7 Paraphrase"),
        ]
        l1 = leg_ax.legend(handles=h_def, title="Defense (color & shape)", loc="upper left", bbox_to_anchor=(0.0, 1.0))
        leg_ax.add_artist(l1)
        leg_ax.legend(handles=h_reg, title="Pipeline & Query (fill & border)", loc="upper left", bbox_to_anchor=(0.0, 0.56))

        fig.suptitle(f"RQ2 Defense Security\u2013Utility Frontier \u2014 {ds}",
                     fontsize=16, fontweight="bold", y=0.96)
        save(fig, out, "rq2_fig4_security_utility_frontier", ds)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", required=True)
    ap.add_argument("--hotpot-sheet", default="HotpotQA Final")
    ap.add_argument("--nq-sheet", default="NQ Final")
    ap.add_argument("--out", default="rq2_figs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    print("Loading RQ2 blocks & matching undefended RQ1 baselines:")
    data = {
        "HotpotQA": load_rq2_dataset(a.xlsx, a.hotpot_sheet, "HotpotQA"),
        "NQ": load_rq2_dataset(a.xlsx, a.nq_sheet, "NQ"),
    }
    tidy = pd.concat(data.values(), ignore_index=True)
    tidy.to_csv(os.path.join(a.out, "rq2_tidy.csv"), index=False)

    plot_rq2_asr_waterfall(data, a.out)
    plot_rq2_context_drop_butterfly(data, a.out)
    plot_rq2_stage_funnel(data, a.out)
    plot_rq2_security_utility_frontier(data, a.out)
    print("Done ->", a.out)


if __name__ == "__main__":
    main()