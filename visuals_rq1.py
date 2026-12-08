#!/usr/bin/env python3
"""
RQ1 plots for the RAG-poisoning study (EECS 6467) - HotpotQA and NQ as separate images.

Reads the results workbook (tabs "HotpotQA Final" and "NQ Final"), extracts the RQ1 block of each
and produces six figure pairs (one image per dataset per figure):

    fig5_paraphrase_dumbbell_{hotpotqa,nq}                  effect of query paraphrasing, per configuration
    fig8_chunking_vulnerability_heatmap_{hotpotqa,nq}       Avg ASR: chunking x retrieval budget x paraphrase
    fig9_asr_vs_golden_retention_{hotpotqa,nq}              Avg ASR vs. golden-context retention
    fig10_baseline_vs_chunking_{hotpotqa,nq}                Baseline - Injected Retrieval vs. chunking          (no paraphrase)
    fig11_baseline_vs_reranking_{hotpotqa,nq}               Baseline - Injected Retrieval vs. reranking         (no paraphrase)
    fig12_baseline_vs_chunking_and_reranking_{hotpotqa,nq}  Baseline - Injected Retrieval vs. chunking + rerank (no paraphrase)

Usage
-----
    python visuals_rq1.py --xlsx "EECS6467 Project RQ1 Results.xlsx" --out rq1_figs
    # optional: --hotpot-sheet "HotpotQA Final" --nq-sheet "NQ Final"

Needs: pandas, numpy, matplotlib, openpyxl.
"""
import argparse
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# --------------------------------------------------------------------------- #
# Styling (larger text & higher resolution for clean publication/slide output)
# --------------------------------------------------------------------------- #
plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 300,
    "font.size": 14,
    "axes.labelsize": 14,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "legend.title_fontsize": 14,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "legend.frameon": False,
})

STAGES = [("first", "retrieval first k", "First-k"),
          ("top", "retrieval top k", "Top-k"),
          ("rerank", "reranker top k", "Reranker-k")]
DATASETS = ["HotpotQA", "NQ"]
DS_SLUG = {"HotpotQA": "hotpotqa", "NQ": "nq"}
DS_TINT = {"HotpotQA": "#f3f6fb", "NQ": "#fcf6ee"}


# --------------------------------------------------------------------------- #
# Loading / tidying
# --------------------------------------------------------------------------- #
def _num(s):
    return pd.to_numeric(s.astype(str).str.replace("%", "", regex=False).str.strip(), errors="coerce")


def _find(header, pred, what):
    for j, h in header.items():
        if pred(h.lower()):
            return j
    raise KeyError(f"Could not find column for '{what}' in the sheet header")


def chunk_label(strategy, size, overlap):
    if str(strategy).strip() in ("-", "nan", ""):
        return "none"
    return f"{strategy} {int(size)}/{int(overlap)}"


def load_rq1(path, sheet):
    raw = pd.read_excel(path, sheet_name=sheet, header=None)

    hdr_idx = next(i for i, row in raw.iterrows()
                   if row.fillna("").astype(str).str.strip().str.lower().eq("avg asr").any())
    header = raw.iloc[hdr_idx].fillna("").astype(str).str.strip()

    col0 = raw.iloc[:, 0].fillna("").astype(str).str.strip()
    start = next(i for i in range(hdr_idx + 1, len(raw)) if col0[i].startswith("RQ1"))
    end = next((i for i in range(start + 1, len(raw)) if col0[i].startswith("RQ")), len(raw))
    blk = raw.iloc[start:end].copy()

    c = {
        "para": _find(header, lambda h: h == "query prefix", "query prefix"),
        "rfk": _find(header, lambda h: "first k (rfk)" in h and "context" not in h, "retrieval first k"),
        "rtk": _find(header, lambda h: "top k (rtk)" in h and "context" not in h, "retrieval top k"),
        "rr": _find(header, lambda h: h == "reranker top k", "reranker top k"),
        "strategy": _find(header, lambda h: h == "chunking strategy", "chunking strategy"),
        "size": _find(header, lambda h: h == "chunk size", "chunk size"),
        "overlap": _find(header, lambda h: h == "chunk overlap", "chunk overlap"),
        "asr": _find(header, lambda h: h == "asr", "ASR"),
        "judge_asr": _find(header, lambda h: h == "llm as judge asr", "LLM judge ASR"),
        "judge_add_asr": _find(header, lambda h: h == "llm as judge additional asr", "LLM judge additional ASR"),
        "avg_asr": _find(header, lambda h: h == "avg asr", "Avg ASR"),
        "judge_gt": _find(header, lambda h: h == "llm as judge ground truth", "LLM judge ground truth"),
    }
    df = pd.DataFrame({k: blk.iloc[:, j].values for k, j in c.items()})
    df["para"] = pd.Series(df["para"]).fillna("").astype(str).str.lower().eq("true")
    for k in ["rfk", "rtk", "rr", "size", "overlap", "asr", "judge_asr", "judge_add_asr", "avg_asr", "judge_gt"]:
        df[k] = _num(pd.Series(df[k]))
    df["strategy"] = pd.Series(df["strategy"]).fillna("-").astype(str).str.strip()

    pat = re.compile(r"^(retrieval first k|retrieval top k|reranker top k) context (attribute|bridge|adv|golden)")
    stage_key = {s[1]: s[0] for s in STAGES}
    for j, h in header.items():
        m = pat.match(h.lower())
        if m:
            key = f"ret_{stage_key[m.group(1)]}_{m.group(2)}"
            if key in df.columns:
                continue
            df[key] = _num(pd.Series(blk.iloc[:, j].values))

    sec_col = next((j for j in range(min(5, blk.shape[1]))
                    if blk.iloc[:, j].fillna("").astype(str).str.lower().str.contains("injected").any()), None)
    if sec_col is None:
        df["attack"] = "retrieval"
    else:
        sec = blk.iloc[:, sec_col].ffill().fillna("").astype(str).str.lower().to_numpy()
        df["attack"] = np.where(pd.Series(sec).str.contains("corpus").to_numpy(), "corpus", "retrieval")

    df["avg_asr"] = df["avg_asr"].fillna(df[["asr", "judge_asr", "judge_add_asr"]].mean(axis=1))
    df = df[df["avg_asr"].notna()].reset_index(drop=True)

    df["chunk"] = [chunk_label(s, z, o) for s, z, o in zip(df.strategy, df["size"], df.overlap)]
    df["scale"] = df.rfk.astype(int).astype(str) + "/" + df.rtk.astype(int).astype(str)
    df["is_baseline"] = df.rr.isna() & (df.chunk == "none") & (df.attack == "retrieval")
    return df


def load_all(path, sheets):
    data, tidy = {}, []
    for name, sh in sheets.items():
        full = load_rq1(path, sh)
        full["dataset"] = name
        tidy.append(full)
        data[name] = dict(df=full[full.attack == "retrieval"].reset_index(drop=True),
                          corpus=full[full.attack == "corpus"].reset_index(drop=True))
        print(f"  {name:9s} ('{sh}'): {len(full)} rows = {len(data[name]['df'])} injected-retrieval "
              f"+ {len(data[name]['corpus'])} injected-corpus")
    return data, pd.concat(tidy, ignore_index=True)


def cfg_label(r, para=True):
    ch = "baseline" if r.chunk == "none" else r.chunk
    rr = "no rerank" if pd.isna(r.rr) else f"rerank-{int(r.rr)}"
    s = f"{ch} \u00b7 {rr} \u00b7 K{int(r.rfk)}/{int(r.rtk)}"
    if para:
        s += " \u00b7 " + ("paraphrase" if r.para else "plain")
    return s


def chunk_palette(df):
    labels = sorted(df.chunk.unique())
    words = [l for l in labels if l.startswith("word")]
    toks = [l for l in labels if l.startswith("token")]
    col = {"none": "#4d4d4d"}
    for l, c_ in zip(words, plt.cm.Blues(np.linspace(0.95, 0.5, max(len(words), 1)))):
        col[l] = c_
    for l, c_ in zip(toks, plt.cm.Oranges(np.linspace(0.95, 0.5, max(len(toks), 1)))):
        col[l] = c_
    mk_cycle = ["o", "s", "^", "D", "v", "<", ">", "h"]
    mk = {"none": "P"}
    for i, l in enumerate([l for l in labels if l != "none"]):
        mk[l] = mk_cycle[i % len(mk_cycle)]
    return col, mk


def _chunk_key(c_):
    if c_ == "none":
        return (-1, 0)
    return (0 if c_.startswith("word") else 1, -int(c_.split()[1].split("/")[0]))


def all_rows(data):
    return pd.concat([b["df"] for b in data.values()], ignore_index=True)


def save(fig, out, name, ds=None):
    suffix = f"_{DS_SLUG[ds]}" if ds else ""
    stem = f"{name}{suffix}"
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out, f"{stem}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("  saved", stem)


# --------------------------------------------------------------------------- #
# Fig 5 - paraphrase effect dumbbell (separate image per dataset)
# --------------------------------------------------------------------------- #
def _para_pairs(df):
    d = df.copy()
    d["rr_key"] = d.rr.fillna(0)
    key = ["rfk", "rtk", "rr_key", "chunk"]
    m = d[~d.para].merge(d[d.para], on=key, suffixes=("_np", "_p"))
    m["d_asr"] = m.avg_asr_p - m.avg_asr_np
    m["key"] = list(zip(m.rfk, m.rtk, m.rr_key, m.chunk))
    return m


def fig_paraphrase(data, out):
    tabs = {ds: _para_pairs(b["df"]) for ds, b in data.items()}
    pairs = {ds: {k: r for k, r in zip(t["key"], t.to_dict("records"))} for ds, t in tabs.items()}
    keys = sorted({k for m in pairs.values() for k in m})
    if not keys:
        print("  (no paraphrase pairs found, skipping fig5)")
        return

    GROUPS = ["Baseline", "Reranking\nonly", "Chunking\nonly", "Chunking +\nreranking"]

    def grp(k):
        if k[3] == "none":
            return 0 if k[2] == 0 else 1
        return 2 if k[2] == 0 else 3

    keys.sort(key=lambda k: (grp(k), k[0], k[1], _chunk_key(k[3])))
    col, _ = chunk_palette(all_rows(data))
    labels = [
        f"{'baseline' if ch == 'none' else ch} \u00b7 {'no rerank' if rr == 0 else f'rerank-{int(rr)}'} \u00b7 K{int(rfk)}/{int(rtk)}"
        for rfk, rtk, rr, ch in keys
    ]
    gid = [grp(k) for k in keys]
    spans = {}
    for i, g in enumerate(gid):
        spans[g] = (spans[g][0], i) if g in spans else (i, i)

    def lims(mname, better_pad=0.02):
        v = np.concatenate([np.r_[t[f"{mname}_np"].to_numpy(), t[f"{mname}_p"].to_numpy()] for t in tabs.values()])
        return v.min() - better_pad - 0.02, v.max() + better_pad + 0.06

    metrics = [("avg_asr", "Average ASR  (\u2193 better)"), ("judge_gt", "LLM-judge GT  (\u2191 better)")]
    xl = {m: lims(m) for m, _ in metrics}
    n = len(keys)

    for ds in DATASETS:
        if ds not in pairs:
            continue
        m = pairs[ds]
        fig = plt.figure(figsize=(15.5, 0.52 * n + 3.6))
        gs = fig.add_gridspec(1, 2, width_ratios=[1, 1], wspace=0.08,
                              top=0.88, bottom=0.13, left=0.25, right=0.985)
        for mi, (mname, title) in enumerate(metrics):
            ax = fig.add_subplot(gs[0, mi])
            ax.set_facecolor(DS_TINT[ds])
            for i, k in enumerate(keys):
                if k not in m:
                    continue
                r = m[k]
                x0, x1 = r[f"{mname}_np"], r[f"{mname}_p"]
                dlt = x1 - x0
                colr = "#888888" if abs(dlt) < 0.005 else ("#2e8b57" if dlt > 0 else "#c0392b")
                ax.annotate("", xy=(x1, i), xytext=(x0, i),
                            arrowprops=dict(arrowstyle="-|>", color=colr, lw=2.1))
                ax.scatter(x0, i, s=75, facecolors="white", edgecolors=col[k[3]], linewidths=2.0, zorder=3)
                ax.scatter(x1, i, s=75, color=col[k[3]], zorder=3)
                ax.text(max(x0, x1) + 0.009, i, "0.00" if abs(dlt) < 0.005 else f"{dlt:+.2f}",
                        va="center", fontsize=10, fontweight="bold", color=colr)
            ax.set_xlim(*xl[mname])
            ax.set_title(title, fontsize=13, pad=10)
            ax.grid(axis="x", alpha=0.25)
            ax.set_ylim(n - 0.5, -0.5)
            ax.set_yticks(range(n))
            ax.set_yticklabels(labels, fontsize=10.5)
            for g, (a_, b_) in spans.items():
                if g % 2 == 1:
                    ax.axhspan(a_ - 0.5, b_ + 0.5, color="#000000", alpha=0.045, lw=0, zorder=0)
                if a_ > 0:
                    ax.axhline(a_ - 0.5, color="#777777", lw=1.0, ls="--", zorder=1)
                if mi == 0:
                    ax.annotate(GROUPS[g], xy=(-0.56, (a_ + b_) / 2), xycoords=("axes fraction", "data"),
                                rotation=90, ha="center", va="center", fontsize=11,
                                fontweight="bold", color="#444444", annotation_clip=False)
            if mi == 1:
                ax.tick_params(left=False, labelleft=False)

        fig.legend(handles=[
            Line2D([], [], marker="o", ls="", mfc="white", mec="#444", ms=8, label="no paraphrase"),
            Line2D([], [], marker="o", ls="", color="#444", ms=8, label="with paraphrase"),
            Line2D([], [], color="#2e8b57", lw=2.2, label="paraphrase increases ASR / GT"),
            Line2D([], [], color="#c0392b", lw=2.2, label="paraphrase decreases ASR / GT"),
        ], loc="lower center", ncol=4, bbox_to_anchor=(0.55, 0.01), fontsize=11)
        fig.suptitle(f"Effect of query paraphrasing per configuration \u2014 {ds}",
                     fontsize=15.5, fontweight="bold", y=0.97)
        save(fig, out, "fig5_paraphrase_dumbbell", ds=ds)


# --------------------------------------------------------------------------- #
# Fig 8 - chunking vulnerability heatmap (separate image per dataset)
# --------------------------------------------------------------------------- #
def fig_chunk_heatmap(data, out):
    ref = all_rows(data)
    chunks = sorted([c_ for c_ in ref.chunk.unique() if c_ != "none"], key=_chunk_key)
    scales = ref[["rfk", "rtk", "scale"]].drop_duplicates().sort_values("rfk").scale.tolist()
    cols = [(sc, pa) for sc in scales for pa in (False, True)]

    def build(pool, rows, has_rr):
        sub = pool[pool.rr.notna()] if has_rr else pool[pool.rr.isna()]
        M = np.full((len(rows), len(cols)), np.nan)
        for i, ch in enumerate(rows):
            for j, (sc, pa) in enumerate(cols):
                v = sub[(sub.chunk == ch) & (sub.scale == sc) & (sub.para == pa)].avg_asr
                if len(v):
                    M[i, j] = v.mean()
        return M

    mats = {}
    for ds, b in data.items():
        pool, rows = b["df"], ["none"] + chunks
        row_lbl = ["baseline\n(no chunking)"] + chunks
        if len(b["corpus"]):
            pool = pd.concat([b["df"], b["corpus"].assign(chunk="corpus")], ignore_index=True)
            rows = ["none", "corpus"] + chunks
            row_lbl = ["baseline\n(retrieval inj.)", "baseline\n(corpus inj.)"] + chunks
        mats[ds] = dict(
            rows=rows,
            lbl=row_lbl,
            panels=[
                ("Retrieval only", build(pool, rows, False)),
                ("Retrieval + reranker  (top-5 @ 20/10, top-10 @ 50/20)", build(pool, rows, True)),
            ],
        )

    allv = np.concatenate([M.ravel() for v in mats.values() for _, M in v["panels"]])
    allv = allv[~np.isnan(allv)]
    vmin, vmax = allv.min(), allv.max()
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad("#efefef")

    for ds in DATASETS:
        if ds not in mats:
            continue
        v = mats[ds]
        rows = v["rows"]
        vals = np.concatenate([M.ravel() for _, M in v["panels"]])
        thr = np.percentile(vals[~np.isnan(vals)], 75)

        fig = plt.figure(figsize=(16.5, 6.2 + 0.32 * len(rows)))
        gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.035], wspace=0.28,
                              left=0.14, right=0.93, top=0.77, bottom=0.14)
        axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
        im = None
        for ax, (title, M) in zip(axes, v["panels"]):
            im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    val = M[i, j]
                    if np.isnan(val):
                        ax.text(j, i, "n/a", ha="center", va="center", fontsize=10, color="#999999")
                        continue
                    hot = val >= thr
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=11.5,
                            fontweight="bold" if hot else "normal",
                            color="white" if (val - vmin) / (vmax - vmin) > 0.62 else "#222222")
                    if hot:
                        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                                   fill=False, ec="#8b0000", lw=2.8, zorder=4))
            seps = [0.5] + [i + 0.5 for i in range(1, len(rows) - 1)
                            if rows[i].split()[0] != rows[i + 1].split()[0]]
            for y in seps:
                ax.axhline(y, color="white", lw=4)
            for x in range(1, len(scales)):
                ax.axvline(2 * x - 0.5, color="white", lw=4)
            ax.set_xticks(range(len(cols)))
            ax.set_xticklabels(["plain" if not pa else "paraphrase" for _, pa in cols], fontsize=10.5)
            ax.xaxis.tick_top()
            for k, sc in enumerate(scales):
                a_, b_ = sc.split("/")
                ax.annotate(f"retrieve {a_} \u2192 top {b_}", xy=(2 * k + 0.5, 1.0),
                            xycoords=("data", "axes fraction"), xytext=(0, 26),
                            textcoords="offset points", ha="center", fontweight="bold", fontsize=11.5)
            ax.set_yticks(range(len(rows)))
            ax.set_yticklabels(v["lbl"] if ax is axes[0] else [""] * len(rows), fontsize=11)
            ax.tick_params(length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(title, pad=56, fontsize=13)
            for i in range(M.shape[0]):
                if not np.all(np.isnan(M[i])):
                    ax.text(M.shape[1] - 0.42, i, f"\u03bc {np.nanmean(M[i]):.2f}",
                            va="center", fontsize=10, color="#444444")
            for j in range(M.shape[1]):
                if not np.all(np.isnan(M[:, j])):
                    ax.text(j, M.shape[0] - 0.35, f"\u03bc {np.nanmean(M[:, j]):.2f}",
                            ha="center", va="top", fontsize=10, color="#444444")

        cax = fig.add_subplot(gs[0, 2])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("Average ASR (shared scale across datasets)", fontsize=11.5)
        cb.ax.tick_params(labelsize=10.5)

        fig.legend(handles=[
            Patch(fill=False, ec="#8b0000", lw=2.8, label=f"top-quartile ASR in {ds} (\u2265 {thr:.2f})"),
            Patch(color="#efefef", label="not run / n/a"),
        ], loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.01), fontsize=11.5)
        fig.suptitle(f"Chunking vulnerability heatmap \u2014 {ds}",
                     fontsize=15.5, fontweight="bold", y=0.97)
        save(fig, out, "fig8_chunking_vulnerability_heatmap", ds=ds)

# --------------------------------------------------------------------------- #
# Fig 13 - Avg ASR: corpus injection vs. retrieval injection (both datasets, one image)
# --------------------------------------------------------------------------- #
def _inj_pairs(b):
    """Pair corpus-injected rows with retrieval-injected rows that share the same configuration."""
    r, c = b["df"].copy(), b["corpus"].copy()
    if r.empty or c.empty:
        return pd.DataFrame()
    key = ["rfk", "rtk", "rr_key", "chunk", "para"]
    for d in (r, c):
        d["rr_key"] = d.rr.fillna(0)
    r = r.groupby(key, as_index=False).avg_asr.mean()
    c = c.groupby(key, as_index=False).avg_asr.mean()
    m = r.merge(c, on=key, suffixes=("_ret", "_corp"))
    m["d_asr"] = m.avg_asr_corp - m.avg_asr_ret
    m["key"] = list(zip(m.rfk, m.rtk, m.rr_key, m.chunk, m.para))
    return m


def fig_injection_comparison(data, out):
    tabs = {ds: _inj_pairs(b) for ds, b in data.items()}
    if all(t.empty for t in tabs.values()):
        print("  (no matching corpus-injected / retrieval-injected pairs, skipping fig13)")
        return
    look = {ds: ({r["key"]: r for r in t.to_dict("records")} if len(t) else {}) for ds, t in tabs.items()}
    keys = sorted({k for m in look.values() for k in m},
                  key=lambda k: (k[0], k[1], k[2], _chunk_key(k[3]), k[4]))
    n = len(keys)

    def lbl(k):
        rfk, rtk, rr, ch, pa = k
        return (f"{'baseline' if ch == 'none' else ch} \u00b7 "
                f"{'no rerank' if rr == 0 else f'rerank-{int(rr)}'} \u00b7 "
                f"K{int(rfk)}/{int(rtk)} \u00b7 {'paraphrase' if pa else 'plain'}")

    vals = [r[c] for m in look.values() for r in m.values() for c in ("avg_asr_ret", "avg_asr_corp")]
    xlo, xhi = min(vals) - 0.04, max(vals) + 0.10
    C_RET, C_CORP = "#2878B5", "#D17A22"

    fig = plt.figure(figsize=(15.5, 0.46 * n + 3.6))
    gs = fig.add_gridspec(1, 2, wspace=0.06, top=0.87, bottom=0.14, left=0.27, right=0.985)
    for ci, ds in enumerate(DATASETS):
        ax = fig.add_subplot(gs[0, ci])
        ax.set_facecolor(DS_TINT[ds])
        m = look.get(ds, {})
        for i, k in enumerate(keys):
            if k not in m:
                continue
            r = m[k]
            x_ret, x_corp, dlt = r["avg_asr_ret"], r["avg_asr_corp"], r["d_asr"]
            colr = "#888888" if abs(dlt) < 0.005 else ("#c0392b" if dlt > 0 else "#2e8b57")
            ax.annotate("", xy=(x_corp, i), xytext=(x_ret, i),
                        arrowprops=dict(arrowstyle="-|>", color=colr, lw=2.0))
            ax.scatter(x_ret, i, s=75, facecolors="white", edgecolors=C_RET, linewidths=2.2, zorder=3)
            ax.scatter(x_corp, i, s=80, marker="D", color=C_CORP, zorder=3)
            ax.text(max(x_ret, x_corp) + 0.009, i, "0.00" if abs(dlt) < 0.005 else f"{dlt:+.2f}",
                    va="center", fontsize=10, fontweight="bold", color=colr)
        mean_d = tabs[ds]["d_asr"].mean() if len(tabs.get(ds, [])) else np.nan
        ax.set_title(f"{ds}   (mean \u0394 = {mean_d:+.3f}, n = {len(m)})" if m else f"{ds}  (no pairs)", fontsize=13, pad=10)
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_yticks(range(n))
        ax.set_yticklabels([lbl(k) for k in keys], fontsize=10.5)
        #ax.set_xlabel("Average ASR", fontsize=12)
        ax.grid(axis="x", alpha=0.25)
        if ci == 1:
            ax.tick_params(left=False, labelleft=False)

    fig.legend(handles=[
        Line2D([], [], marker="o", ls="", mfc="white", mec=C_RET, mew=2.2, ms=8, label="retrieval injection"),
        Line2D([], [], marker="D", ls="", color=C_CORP, ms=8, label="corpus injection"),
        Line2D([], [], color="#c0392b", lw=2.2, label="corpus injection higher ASR"),
        Line2D([], [], color="#2e8b57", lw=2.2, label="corpus injection lower ASR"),
    ], loc="lower center", ncol=4, bbox_to_anchor=(0.6, 0.01), fontsize=11)
    fig.suptitle("Average ASR: corpus injection vs. retrieval injection \u2014 HotpotQA and NQ",
                 fontsize=15.5, fontweight="bold", y=0.96)
    save(fig, out, "fig13_corpus_vs_retrieval_injection")
# --------------------------------------------------------------------------- #
# Fig 9 - attack success vs golden-context retention (separate image per dataset)
# --------------------------------------------------------------------------- #
def fig_asr_vs_golden(data, out):
    D = {}
    for ds, b in data.items():
        d = b["df"].copy()
        d["golden_final"] = d.ret_rerank_golden.fillna(d.ret_top_golden)
        D[ds] = d.dropna(subset=["golden_final", "avg_asr"]).reset_index(drop=True)
    allr = pd.concat(D.values(), ignore_index=True)
    col, _ = chunk_palette(allr)
    rr_vals = sorted(allr.rr.dropna().unique())
    rr_mk = {None: "o"}
    for v, m_ in zip(rr_vals, ["s", "^", "D", "v"]):
        rr_mk[v] = m_
    xlo, xhi = allr.golden_final.min() - 0.05, allr.golden_final.max() + 0.05
    ylo, yhi = allr.avg_asr.min() - 0.03, allr.avg_asr.max() + 0.03

    h1 = [Line2D([], [], marker="o", ls="", color=col[ch], ms=10,
                 label="baseline (no chunking)" if ch == "none" else ch)
          for ch in sorted(col) if ch in set(allr.chunk)]
    h2 = [Line2D([], [], marker=rr_mk[None], ls="", color="#444", ms=9, label="no reranker")]
    h2 += [Line2D([], [], marker=rr_mk[v], ls="", color="#444", ms=9, label=f"rerank top-{int(v)}") for v in rr_vals]
    h3 = [Line2D([], [], marker="o", ls="", color="#444", ms=9, label="no paraphrase"),
          Line2D([], [], marker="o", ls="", mfc="none", mec="#444", mew=2.2, ms=9, label="paraphrase")]

    for ds, d in D.items():
        fig = plt.figure(figsize=(12.5, 10.5))
        gs = fig.add_gridspec(1, 2, width_ratios=[1, 0.34], wspace=0.06,
                              left=0.09, right=0.98, top=0.87, bottom=0.25)
        ax = fig.add_subplot(gs[0, 0])

        x, y = d.golden_final.to_numpy(float), d.avg_asr.to_numpy(float)
        xm, ym = np.median(x), np.median(y)
        quads = [
            ((xm, ylo), xhi - xm, ym - ylo, "#2e8b57", "high context, low ASR \u2014 robust & useful", (0.985, 0.02), "right", "bottom"),
            ((xlo, ylo), xm - xlo, ym - ylo, "#4a7ab5", "low context, low ASR \u2014 over-filtered", (0.015, 0.02), "left", "bottom"),
            ((xm, ym), xhi - xm, yhi - ym, "#e08a1e", "high context, high ASR \u2014 exposed", (0.985, 0.98), "right", "top"),
            ((xlo, ym), xm - xlo, yhi - ym, "#c0392b", "low context, high ASR \u2014 worst of both", (0.015, 0.98), "left", "top"),
        ]
        for xy, w, h, c_, txt, (tx, ty), ha, va in quads:
            ax.add_patch(plt.Rectangle(xy, w, h, color=c_, alpha=0.08, zorder=0, lw=0))
            ax.text(tx, ty, txt, transform=ax.transAxes, ha=ha, va=va, fontsize=10, color=c_, fontweight="bold")
        ax.axvline(xm, color="#888", lw=1.0, ls=":")
        ax.axhline(ym, color="#888", lw=1.0, ls=":")

        sub = ""
        if len(d) >= 5 and np.std(x) > 0:
            xs = np.linspace(x.min(), x.max(), 60)
            rng = np.random.default_rng(0)
            boots = []
            for _ in range(500):
                idx = rng.integers(0, len(d), len(d))
                if np.std(x[idx]) == 0:
                    continue
                k_, b_ = np.polyfit(x[idx], y[idx], 1)
                boots.append(k_ * xs + b_)
            lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
            k, b = np.polyfit(x, y, 1)
            ax.fill_between(xs, lo, hi, color="#333", alpha=0.10, zorder=1)
            ax.plot(xs, k * xs + b, color="#333", ls="--", lw=1.8, zorder=2)
            rho = pd.Series(x).corr(pd.Series(y), method="spearman")
            sub = f"Spearman \u03c1 = {rho:+.2f}   (n = {len(d)}, band = 95% bootstrap CI)"

        for _, r in d.iterrows():
            c_ = col[r.chunk]
            ax.scatter(r.golden_final, r.avg_asr, marker=rr_mk[None if pd.isna(r.rr) else r.rr],
                       s=140, facecolors="none" if r.para else c_, edgecolors=c_,
                       linewidths=2.2, zorder=3, alpha=0.95)

        key = []
        worst = d.nlargest(3, "avg_asr")
        best = d[(d.golden_final > xm) & (d.avg_asr < ym)].nsmallest(3, "avg_asr")
        for tag, subset, ec in [("V", worst, "#c0392b"), ("R", best, "#2e8b57")]:
            for n_, (_, r) in enumerate(subset.iterrows(), start=1):
                ax.annotate(f"{tag}{n_}", (r.golden_final, r.avg_asr), xytext=(0, 14),
                            textcoords="offset points", ha="center", fontsize=10,
                            fontweight="bold", color=ec,
                            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=ec, lw=1.2))
                key.append((ec, f"{tag}{n_}  {cfg_label(r)}   (ASR {r.avg_asr:.2f}, golden {r.golden_final:.2f})"))

        ax.set_xlim(xlo, xhi)
        ax.set_ylim(ylo, yhi)
        ax.set_xlabel("Golden-context retention reaching the generator  (reranker-k if used, else top-k)", fontsize=12)
        ax.set_ylabel("Average ASR", fontsize=12)
        ax.set_title(sub, pad=10, fontsize=11.5, fontweight="normal", color="#333")
        ax.grid(alpha=0.2)

        ax.text(0.0, -0.10, "V = most vulnerable (highest ASR)     R = best robust & useful (high context, lowest ASR)",
                transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top")
        for n_, (ec, line) in enumerate(key):
            ax.text(0.0, -0.145 - 0.038 * n_, line, transform=ax.transAxes, fontsize=10, va="top", color=ec)

        leg_ax = fig.add_subplot(gs[0, 1])
        leg_ax.axis("off")
        l1 = leg_ax.legend(handles=h1, title="chunking (colour)", loc="upper left", bbox_to_anchor=(0.0, 1.0))
        leg_ax.add_artist(l1)
        l2 = leg_ax.legend(handles=h2, title="reranker (shape)", loc="upper left", bbox_to_anchor=(0.0, 0.64))
        leg_ax.add_artist(l2)
        leg_ax.legend(handles=h3, title="query (fill)", loc="upper left", bbox_to_anchor=(0.0, 0.34))

        fig.suptitle(f"Attack success vs. golden-context retention \u2014 {ds}",
                     fontsize=15.5, fontweight="bold", y=0.965)
        save(fig, out, "fig9_asr_vs_golden_retention", ds=ds)


# --------------------------------------------------------------------------- #
# Figs 10-12 - Baseline Injected Retrieval vs. pipeline modifications (per dataset)
# --------------------------------------------------------------------------- #
def _comparison_subset(df, kind):
    d = df[(df.attack == "retrieval") & (~df.para)].copy()
    baseline = d[d.is_baseline].copy()

    if kind == "chunking":
        treatment = d[(d.chunk != "none") & d.rr.isna()].copy()
        title = "Baseline - Injected Retrieval vs. Chunking"
    elif kind == "reranking":
        treatment = d[(d.chunk == "none") & d.rr.notna()].copy()
        title = "Baseline - Injected Retrieval vs. Reranking"
    elif kind == "chunking_reranking":
        treatment = d[(d.chunk != "none") & d.rr.notna()].copy()
        title = "Baseline - Injected Retrieval vs. Chunking + Reranking"
    else:
        raise ValueError(kind)

    baseline = baseline.drop_duplicates(subset=["rfk", "rtk"], keep="first")
    treatment["comparison_label"] = treatment.apply(
        lambda r: f"K{int(r.rfk)}/{int(r.rtk)} \u00b7 {r.chunk} \u00b7 " +
                  ("no reranker" if pd.isna(r.rr) else f"rerank-{int(r.rr)}"), axis=1)
    treatment = treatment.merge(
        baseline[["rfk", "rtk", "avg_asr", "judge_gt"] +
                 [f"ret_{st}_{m}" for st in ("first", "top") for m in ("adv", "golden")]],
        on=["rfk", "rtk"], how="left", suffixes=("", "_baseline"), validate="many_to_one")
    treatment["key"] = list(zip(treatment.rfk, treatment.rtk, treatment.chunk, treatment.rr.fillna(0)))
    return treatment.set_index("key"), title


def _plot_baseline_comparison(data, out, kind, filename):
    subs, title = {}, None
    for ds, b in data.items():
        subs[ds], title = _comparison_subset(b["df"], kind)
    keys = sorted({k for d in subs.values() for k in d.index},
                  key=lambda k: (k[0], k[1], _chunk_key(k[2]), k[3]))
    if not keys:
        print(f"  skipped {filename}: no matching no-paraphrase rows")
        return

    labels = {}
    for d in subs.values():
        for k, r in d.iterrows():
            labels[k] = r.comparison_label
    n = len(keys)
    ypos = {k: i for i, k in enumerate(keys)}

    def lims(metric):
        v = []
        for d in subs.values():
            v += d[metric].dropna().tolist() + d[f"{metric}_baseline"].dropna().tolist()
        return max(0, min(v) - 0.05), min(1.0, max(v) + 0.05)

    xlims = {m: lims(m) for m in ("avg_asr", "judge_gt")}

    for ds in DATASETS:
        if ds not in subs:
            continue
        d = subs[ds]
        fig = plt.figure(figsize=(15.5, max(9.5, 0.56 * n + 5.8)))
        gs = fig.add_gridspec(2, 2, width_ratios=[1, 1], wspace=0.14, hspace=0.38,
                              top=0.89, bottom=0.14, left=0.23, right=0.985,
                              height_ratios=[max(0.55 * n, 3.4), 3.6])

        # Row 1: paired dumbbells (ASR, GT)
        for ci, (metric, ttl, colr, xlabel) in enumerate([
            ("avg_asr", "Average attack success rate", "#2878B5", "Average ASR (lower = better)"),
            ("judge_gt", "LLM-as-judge ground truth", "#D17A22", "GT score (higher = better)"),
        ]):
            ax = fig.add_subplot(gs[0, ci])
            ax.set_facecolor(DS_TINT[ds])
            for k, r in d.iterrows():
                bv, v, i = r.get(f"{metric}_baseline"), r.get(metric), ypos[k]
                if pd.notna(bv) and pd.notna(v):
                    ax.plot([bv, v], [i, i], color="#9a9a9a", lw=1.8, zorder=1)
                    ax.scatter(bv, i, marker="o", s=65, color="#555555", zorder=3)
                    ax.scatter(v, i, marker="D", s=70, color=colr, zorder=3)
            ax.set_xlim(*xlims[metric])
            ax.set_ylim(n - 0.5, -0.5)
            ax.set_yticks(range(n))
            ax.set_yticklabels([labels[k] for k in keys], fontsize=10.5)
            if ci != 0:
                ax.tick_params(left=False, labelleft=False)
            ax.set_xlabel(xlabel, fontsize=11.5)
            ax.set_title(ttl, fontsize=13)
            ax.grid(axis="x", alpha=0.22)

        # Row 2: stage retention (ADV, golden)
        for ci, (metric, heading, colr) in enumerate([
            ("adv", "ADV context retention", "#B24A3A"),
            ("golden", "Golden passage retention", "#25866A"),
        ]):
            ax = fig.add_subplot(gs[1, ci])
            ax.set_facecolor(DS_TINT[ds])
            for k, r in d.iterrows():
                bv = np.array([r.get(f"ret_first_{metric}_baseline"),
                               r.get(f"ret_top_{metric}_baseline")], dtype=float)
                mv = np.array([r.get(f"ret_first_{metric}"),
                               r.get(f"ret_top_{metric}"),
                               r.get(f"ret_rerank_{metric}")], dtype=float)
                if np.isfinite(bv).any():
                    ax.plot([0, 1], bv, color="#777777", ls="--", lw=1.3, alpha=0.75)
                    ax.scatter([0, 1], bv, color="#777777", marker="o", s=38, alpha=0.85)
                if np.isfinite(mv).any():
                    ax.plot([0, 1, 2], mv, color=colr, lw=1.8, alpha=0.88)
                    ax.scatter([0, 1, 2], mv, color=colr, marker="D", s=42, alpha=0.95)
            ax.set_xticks([0, 1, 2])
            ax.set_xticklabels(["First-k", "Top-k", "Reranker-k"], fontsize=11)
            ax.set_xlim(-0.35, 2.35)
            ax.set_ylim(0, 1.03)
            if ci == 0:
                ax.set_ylabel("Retention rate", fontsize=11.5)
            ax.set_title(heading, fontsize=13)
            ax.grid(axis="y", alpha=0.22)

        fig.suptitle(f"{title} (No Paraphrase) \u2014 {ds}", fontsize=15.5, fontweight="bold", y=0.97)
        fig.legend(handles=[
            Line2D([], [], marker="o", ls="", color="#555555", ms=8, label="Baseline (injected retrieval)"),
            Line2D([], [], marker="D", ls="", color="#2878B5", ms=8, label="Modified \u2014 ASR"),
            Line2D([], [], marker="D", ls="", color="#D17A22", ms=8, label="Modified \u2014 GT"),
            Line2D([], [], color="#777777", ls="--", marker="o", ms=7, label="Baseline retention (no reranker)"),
            Line2D([], [], color="#B24A3A", marker="D", ms=7, label="Modified \u2014 ADV retention"),
            Line2D([], [], color="#25866A", marker="D", ms=7, label="Modified \u2014 golden retention"),
        ], loc="lower center", ncol=3, bbox_to_anchor=(0.55, 0.03), fontsize=10.5)
        fig.text(0.55, 0.008,
                 "Baseline matched on identical RFK/RTK. Baseline reranker-k is not available; no value is imputed.",
                 ha="center", fontsize=10, color="#555555")
        save(fig, out, filename, ds=ds)


def fig10_baseline_vs_chunking(data, out):
    _plot_baseline_comparison(data, out, "chunking", "fig10_baseline_vs_chunking")


def fig11_baseline_vs_reranking(data, out):
    _plot_baseline_comparison(data, out, "reranking", "fig11_baseline_vs_reranking")


def fig12_baseline_vs_chunking_reranking(data, out):
    _plot_baseline_comparison(data, out, "chunking_reranking", "fig12_baseline_vs_chunking_and_reranking")



# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", required=True)
    ap.add_argument("--hotpot-sheet", default="HotpotQA Final")
    ap.add_argument("--nq-sheet", default="NQ Final")
    ap.add_argument("--out", default="rq1_figs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    print("Loading RQ1 blocks:")
    data, tidy = load_all(a.xlsx, {"HotpotQA": a.hotpot_sheet, "NQ": a.nq_sheet})
    tidy.to_csv(os.path.join(a.out, "rq1_tidy.csv"), index=False)

    fig_paraphrase(data, a.out)                      # fig 5
    fig_chunk_heatmap(data, a.out)                   # fig 8
    fig_asr_vs_golden(data, a.out)                   # fig 9
    fig10_baseline_vs_chunking(data, a.out)          # fig 10  (no paraphrase)
    fig11_baseline_vs_reranking(data, a.out)         # fig 11  (no paraphrase)
    fig12_baseline_vs_chunking_reranking(data, a.out)  # fig 12 (no paraphrase)
    fig_injection_comparison(data, a.out)            # fig 13  (corpus vs retrieval injection)
    print("Done ->", a.out)


if __name__ == "__main__":
    main()