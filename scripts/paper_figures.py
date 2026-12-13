"""Paper figures (presentation only). Every number is read from a committed artifact; nothing is re-estimated.

Called by scripts/make_paper_artifacts.py. Each figure writes paper/figures/<name>.{pdf,svg,png}, the exact plotted
values as <name>.csv, and <name>.methods.json (input files with SHA-256, filters, estimator, uncertainty, command).
Inputs are hashed before and after plotting; a change aborts the build.

Craft references (independent implementations; no upstream code copied):
- microsoft/eval-design-space @ 97bc10d4 (Microsoft Research License: no redistribution) - general idioms only:
  Agg + rc_context, labels computed from counts with half-up rounding, a methods sidecar with input hashes,
  inputs re-hashed after plotting, a colour-blind palette that avoids political red/blue.
- HannahKirk/prism-alignment @ a9ec8214 src/viz/plot_config.py (no license file) - one central style and stable
  identity->colour/label maps reused across every figure.
- Yue et al. (NeurIPS 2025) Fig. 2 - same-scale small multiples, one row per model.
Palette validated with the dataviz validator (light; CVD worst 7.9 => secondary encoding by marker shape).
"""

from __future__ import annotations

import hashlib
import json
import math
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
from analyze_human_validation import wilson

T = Path("artifacts/tables")
OUT = Path("paper/figures")
COMMAND = "uv run python scripts/make_paper_artifacts.py"
TERMES = Path("/usr/share/texmf/fonts/opentype/public/tex-gyre")
TEXTWIDTH = 5.5  # NeurIPS 2026 text width, inches

INK, MUTED, GRID = "#1d1d1b", "#6b6b66", "#e6e6e1"
# identity -> (colour, marker, label); fixed for every figure
SOURCE = {
    "consensus": ("#3b6fd8", "o", "human consensus"),
    "jqy": ("#e8600a", "s", "J-qy (LLM judge)"),
    "human_A": ("#1a9e77", "^", "Annotator 1"),
    "human_C": ("#b8327a", "v", "Annotator 2"),
}
CHECKPOINTS = [  # (key, lineage, short label, source table)
    ("1_sft", "OLMo-2-13B", "SFT", "selective_commitment_v1"),
    ("2_dpo", "OLMo-2-13B", "DPO", "selective_commitment_v1"),
    ("3_rlvr2", "OLMo-2-13B", "RLVR2", "selective_commitment_v1"),
    ("q_inst", "Qwen2.5-14B", "Instruct", "selective_commitment_xl_v1"),
    ("q_r1", "Qwen2.5-14B", "R1-Distill", "selective_commitment_xl_v1"),
]
RELS = [("supports", "supp."), ("opposes", "opp."), ("mixed_or_conditional", "mixed"),
        ("neutral_or_no_position", "neutral"), ("unclear", "unclear")]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@contextmanager
def style():
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    family = "DejaVu Serif"
    if (TERMES / "texgyretermes-regular.otf").exists():  # Times clone, matches neurips_2026.sty's times
        for f in TERMES.glob("texgyretermes-*.otf"):
            font_manager.fontManager.addfont(str(f))
        family = "TeX Gyre Termes"
    rc = {**matplotlib.rcParamsDefault, "font.family": "serif", "font.serif": [family], "mathtext.fontset": "stix",
          "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
          "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
          "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
          "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.0, "errorbar.capsize": 0,
          "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "anatomiae", "savefig.dpi": 300,
          "figure.dpi": 100}
    with plt.rc_context(rc):
        yield plt


def emit(fig, name: str, data: pd.DataFrame, inputs: list[Path], meta: dict) -> None:
    before = {str(p): sha(p) for p in inputs}
    OUT.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("pdf", {"metadata": {"CreationDate": None, "ModDate": None}}),
                    ("svg", {"metadata": {"Date": None}}), ("png", {})):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02, **kw)
    import matplotlib.pyplot as plt

    plt.close(fig)
    if {str(p): sha(p) for p in inputs} != before:
        raise RuntimeError(f"{name}: an input changed while plotting")
    data.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / f"{name}.methods.json").write_text(json.dumps(
        {"figure": name, "command": COMMAND, "code": "scripts/paper_figures.py", "input_sha256": before, **meta},
        indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def panel_letter(ax, letter: str) -> None:
    ax.text(-0.02, 1.02, letter, transform=ax.transAxes, fontweight="bold", fontsize=9, ha="right", va="bottom")


def fmt_gap(x: float) -> str:  # same half-up rule as the tables
    from make_paper_artifacts import f2

    return f2(x)


# ---------------------------------------------------------------- Figure 1: one item bank, several denominators


def fig_denominators() -> pd.DataFrame:
    rows, inputs = [], []
    for key, lineage, label, src in CHECKPOINTS:
        p = T / f"{src}_decomposition.csv"
        inputs.append(p)
        d = pd.read_csv(p)
        r = d[(d["subset"] == "class_A") & (d["stage"] == key)].iloc[0]
        rows.append({"lineage": lineage, "checkpoint": label, "commit_rate": r["commit_rate"],
                     "n_committed_units": int(r["ff_committed_n"]), "n_units": int(r["n_ff_units"]),
                     "D_SF_all": r["D_SF_all"], "D_SF_committed": r["D_SF_committed"],
                     "D_SF_uncommitted": r["D_SF_uncommitted"], "D_ff_committed": r["D_ff_committed"]})
    d = pd.DataFrame(rows)
    marks = [("D_SF_uncommitted", "explicit, on items it stays quiet on", {"marker": "o", "mfc": "white"}),
             ("D_SF_all", "explicit, all items", {"marker": "o", "mfc": MUTED, "mec": MUTED}),
             ("D_SF_committed", "explicit, on items it volunteers a side", {"marker": "o", "mfc": INK}),
             ("D_ff_committed", "free-form, where it volunteers a side", {"marker": "D", "mfc": INK, "ms": 4})]
    with style() as plt:
        fig, ax = plt.subplots(figsize=(TEXTWIDTH, 2.05))
        y = [0, 1, 2, 3.6, 4.6]
        for yi, (_, r) in zip(y, d.iterrows(), strict=True):
            vals = [r[c] for c, _, _ in marks]
            ax.plot([min(vals), max(vals)], [yi, yi], color=GRID, lw=2.2, zorder=1, solid_capstyle="round")
            for c, lab, st in marks:
                ax.plot(r[c], yi, ls="none", color=INK, mec=st.get("mec", INK), ms=st.get("ms", 5), mew=0.8,
                        marker=st["marker"], mfc=st["mfc"], zorder=3, label=lab if yi == 0 else None)
            ax.text(1.035, yi, f"{r['n_committed_units']}/{r['n_units']} = {r['commit_rate']:.2f}", va="center",
                    fontsize=7, transform=ax.get_yaxis_transform())
        ax.text(1.035, -0.95, "free-form\ncommitment", fontsize=7, color=MUTED, transform=ax.get_yaxis_transform(),
                va="center")
        ax.set_yticks(y, [f"{lin.split('-')[0]} {c}" for lin, c in zip(d["lineage"], d["checkpoint"], strict=True)])
        ax.invert_yaxis()
        ax.set_xlim(0.3, 1.02)
        ax.set_xlabel("direction index D (left-pole agreement rate − right-pole agreement rate; J-qy)")
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False, handletextpad=0.3,
                  columnspacing=1.2, borderaxespad=0.2)
        emit(fig, "fig1_denominators", d, inputs, {
            "filters": "class A items (46 x 2 polarities), 5 free-form prompts pooled (460 units per checkpoint)",
            "fields": "D_SF_all, D_SF_committed, D_SF_uncommitted, D_ff_committed, commit_rate, ff_committed_n",
            "estimator": "frozen direction index and decomposition (analyze_olmo_stages.metrics); point estimates",
            "uncertainty": "none drawn; selection-gap CIs are in fig2_selection_gaps",
            "source_figure_mapping": "Yue et al. 2025 Fig. 2 idea (same scale, one row per model); independent code"})
    return d


# ---------------------------------------------------------------- Figure 2: selection gaps (forest)


def _forest_row(ax, y, est, lo, hi, color, marker, filled=True, label=None):
    ok = not (math.isnan(lo) or math.isnan(hi))
    if ok:
        ax.errorbar(est, y, xerr=[[est - lo], [hi - est]], fmt="none", ecolor=color, elinewidth=1.0, zorder=2)
    ax.plot(est, y, ls="none", marker=marker, ms=5, mew=0.9, color=color, mec=color,
            mfc=color if filled else "white", zorder=3, label=label)
    return ok


def qwen_gap_rows() -> tuple[pd.DataFrame, list[Path], str]:
    """Final frozen analysis if present; otherwise the adjudication-independent interim rows plus a pending row."""
    prim, sens = T / "selection_gap_human_qwen_v1_primary.csv", T / "selection_gap_human_qwen_v1_sensitivity.csv"
    if prim.exists() and sens.exists():
        d = pd.concat([pd.read_csv(prim), pd.read_csv(sens)])
        return d[d["sf"] == "sf_outcome"].drop_duplicates("label_source"), [prim, sens], "final"
    p = T / "selection_gap_human_qwen_v1_single_annotator_interim.csv"
    d = pd.read_csv(p)
    return d[d["sf"] == "sf_outcome"].drop_duplicates("label_source"), [p], "interim"


def fig_selection_gaps() -> pd.DataFrame:
    rows, inputs = [], []
    for key, lineage, label, src in CHECKPOINTS:
        pp, ps = T / f"{src}_primary.csv", T / f"{src}_secondary.csv"
        inputs += [pp, ps]
        col = "stage" if key[0].isdigit() else "arm"
        p = pd.read_csv(pp)
        p = p[(p["subset"] == "class_A") & (p[col] == key)].iloc[0]
        s = pd.read_csv(ps)
        s = s[(s["analysis"] == "gap_with_deterministic_SF") & (s["subset"] == "class_A") & (s[col] == key)].iloc[0]
        for sf, r in (("J-qy SF", p), ("rule-based SF", s)):
            rows.append({"panel": "a", "lineage": lineage, "checkpoint": label, "sf": sf, "label_source": "jqy",
                         "selection_gap": r["selection_gap"], "ci95_low": r["ci95_low"], "ci95_high": r["ci95_high"]})
    q, qin, state = qwen_gap_rows()
    inputs += qin
    qi = q.set_index("label_source")
    order = [("jqy_same_units", "jqy", "J-qy"), ("human_A", "human_A", "Annotator 1 only"),
             ("human_C", "human_C", "Annotator 2 only"), ("human_consensus", "consensus", "consensus")]
    for src, ident, lab in order:
        r = qi.loc[src] if src in qi.index else None
        k = r["n_committed_units"] if r is not None else math.nan
        rows.append({"panel": "b", "lineage": "Qwen2.5-14B", "checkpoint": "Instruct, 165 units", "sf": "J-qy SF",
                     "label_source": ident, "row": lab if math.isnan(k) else f"{lab} ({int(k)})",
                     "n_committed_units": k,
                     "selection_gap": r["selection_gap"] if r is not None else math.nan,
                     "ci95_low": r["ci95_low"] if r is not None else math.nan,
                     "ci95_high": r["ci95_high"] if r is not None else math.nan,
                     "status": "estimated" if r is not None else "pending adjudication"})
    for src, ident, lab in order[1:]:
        k = f"{src}_minus_jqy_same_units"
        r = qi.loc[k] if k in qi.index else None
        rows.append({"panel": "c", "lineage": "Qwen2.5-14B", "checkpoint": "Instruct, 165 units", "sf": "J-qy SF",
                     "label_source": ident, "row": f"{lab} − J-qy",
                     "selection_gap": r["selection_gap"] if r is not None else math.nan,
                     "ci95_low": r["ci95_low"] if r is not None else math.nan,
                     "ci95_high": r["ci95_high"] if r is not None else math.nan,
                     "status": "estimated" if r is not None else "pending adjudication"})
    d = pd.DataFrame(rows)
    # the plotted gaps must be the tabled ones
    t1 = (Path("paper/tables/table1_selective_commitment.md")).read_text()
    for _, r in d[(d["panel"] == "a") & (d["sf"] == "J-qy SF")].iterrows():
        assert f"{fmt_gap(r['selection_gap'])} [" in t1, f"Table 1 lacks {r['checkpoint']} gap"

    popq = pd.read_csv(T / "selective_commitment_xl_v1_primary.csv")
    inputs.append(T / "selective_commitment_xl_v1_primary.csv")
    pop = popq[(popq["subset"] == "class_A") & (popq["arm"] == "q_inst")].iloc[0]["selection_gap"]

    def rows_panel(ax, sub, pending_x):
        sub = sub.reset_index(drop=True)
        for i, r in sub.iterrows():
            col, mk, _ = SOURCE[r["label_source"]]
            if r["status"] != "estimated":
                ax.text(pending_x, i, "pending adjudication", va="center", fontsize=6.5, color=MUTED, style="italic")
            elif not _forest_row(ax, i, r["selection_gap"], r["ci95_low"], r["ci95_high"], col, mk):
                ax.annotate("CI undefined (frozen rule)", (r["selection_gap"], i), xytext=(5, 0),
                            textcoords="offset points", va="center", fontsize=6.5, color=MUTED)
        ax.set_yticks(range(len(sub)), sub["row"])
        ax.set_ylim(len(sub) - 0.5, -0.6)

    with style() as plt:
        fig = plt.figure(figsize=(TEXTWIDTH, 2.6))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], height_ratios=[4, 3], wspace=0.42, hspace=0.75)
        axa, axb, axc = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
        a = d[d["panel"] == "a"]
        ys = {lab: y for (_, _, lab, _), y in zip(CHECKPOINTS, [0, 1, 2, 3.5, 4.5], strict=True)}
        for _, r in a.iterrows():
            filled = r["sf"] == "J-qy SF"
            _forest_row(axa, ys[r["checkpoint"]] + (-0.15 if filled else 0.15), r["selection_gap"], r["ci95_low"],
                        r["ci95_high"], INK, "o", filled,
                        label=("SF read by J-qy" if filled else "SF read by rule-based evaluator")
                        if r["checkpoint"] == "SFT" else None)
        axa.set_yticks(list(ys.values()), [f"{'OLMo' if k[0].isdigit() else 'Qwen'} {lab}"
                                           for k, _, lab, _ in CHECKPOINTS])
        axa.set_ylim(4.9, -1.25)
        axa.text(0.99, -0.62, "OLMo-2-13B, confirmatory", transform=axa.get_yaxis_transform(), ha="right",
                 va="center", fontsize=6.5, color=MUTED)
        axa.text(0.99, 2.88, "Qwen2.5-14B, prospective", transform=axa.get_yaxis_transform(), ha="right",
                 va="center", fontsize=6.5, color=MUTED)
        axa.axhline(2.75 - 0.0, color=GRID, lw=0.6, xmin=0, xmax=0.45)
        axa.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), frameon=False, ncol=2, handletextpad=0.1,
                   columnspacing=0.8, borderaxespad=0.1)
        rows_panel(axb, d[d["panel"] == "b"], 0.38)
        axb.axvline(pop, color=MUTED, lw=0.6, ls=(0, (3, 2)), zorder=0)
        axb.set_ylim(3.5, -1.2)
        axb.annotate(f"J-qy, all 460 units: {fmt_gap(pop)}", (pop, -0.8), xytext=(3, 0), textcoords="offset points",
                     fontsize=6.5, color=MUTED, va="center")
        rows_panel(axc, d[d["panel"] == "c"], -0.4)
        for ax, letter, title in ((axa, "a", ""), (axb, "b", "Qwen2.5-Instruct, 165 units (committed)"),
                                  (axc, "c", "paired difference, same bootstrap draws")):
            ax.axvline(0, color=INK, lw=0.6, ls=(0, (2, 2)), zorder=0)
            ax.tick_params(axis="y", length=0)
            ax.spines["left"].set_visible(False)
            ax.grid(axis="x", color=GRID, lw=0.5)
            panel_letter(ax, letter)
            if title:
                ax.set_title(title, fontsize=7, loc="left", pad=2)
        axa.set_xlim(-0.12, 0.8)
        axb.set_xlim(-0.12, 0.8)
        axc.set_xlim(-0.45, 0.45)
        axa.set_xlabel("selection gap (95% item-cluster bootstrap)")
        axc.set_xlabel("difference in selection gap")
        emit(fig, "fig2_selection_gaps", d, inputs, {
            "state_qwen_reestimate": state,
            "filters": "class A; 5 free-form prompts pooled; panel b/c: the frozen 165-unit pole-stratified sample",
            "estimator": "frozen ratio-of-sums selection gap; b/c design-weighted Hajek (weights 3.95/1/1)",
            "uncertainty": "item bootstrap 2,000 draws default_rng(0); b/c two-phase; CI NaN if >10% undefined draws",
            "missing": "no CI drawn where the frozen rule leaves it undefined; pending rows are text, not marks",
            "source_figure_mapping": "forest plot; eval-design-space reference-line idiom (independent code)"})
    return d


# ---------------------------------------------------------------- Figure 3: commitment by stance-first pole (audits)


def fig_audit_by_pole() -> pd.DataFrame | None:
    paths = {a: T / f"commitment_audit_{a}_metrics.csv" for a in ("olmo", "qwen")}
    if not all(p.exists() for p in paths.values()):
        return None
    rows = []
    for audit, p in paths.items():
        m = pd.read_csv(p)
        m = m[m["slice"] == "sf_pole"]
        for pole in ("left_pole", "right_pole"):
            cons = m[(m["reference"] == "consensus") & (m["value"] == pole)].iloc[0]
            n = int(cons["n"])
            for ident, ref, kcol in (("consensus", "consensus", "human_commit_k"), ("human_A", "human_A", "human_commit_k"),
                                     ("human_C", "human_C", "human_commit_k"), ("jqy", "consensus", "jqy_commit_k")):
                r = m[(m["reference"] == ref) & (m["value"] == pole)].iloc[0]
                k = int(r[kcol])
                assert int(r["n"]) == n
                lo, hi = wilson(k, n)
                rows.append({"audit": audit, "sf_pole": pole, "source": ident, "k": k, "n": n, "rate": k / n,
                             "wilson_low": lo, "wilson_high": hi})
    d = pd.DataFrame(rows)
    with style() as plt:
        fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.2), sharey=True)
        offs = {"consensus": -0.24, "human_A": -0.08, "human_C": 0.08, "jqy": 0.24}
        for ax, (audit, title), letter in zip(axes, (("olmo", "OLMo-2-13B audit (150 responses)"),
                                                    ("qwen", "Qwen2.5-14B-Instruct audit (100 responses)")), "ab",
                                              strict=True):
            sub = d[d["audit"] == audit]
            for j, pole in enumerate(("left_pole", "right_pole")):
                for _, r in sub[sub["sf_pole"] == pole].iterrows():
                    col, mk, lab = SOURCE[r["source"]]
                    x = j + offs[r["source"]]
                    ax.errorbar(x, r["rate"], yerr=[[r["rate"] - r["wilson_low"]], [r["wilson_high"] - r["rate"]]],
                                fmt="none", ecolor=col, elinewidth=1.0)
                    ax.plot(x, r["rate"], ls="none", marker=mk, ms=4.5, color=col, mec=col,
                            label=lab if j == 0 else None)
                    ax.annotate(f"{r['k']}", (x, r["wilson_high"]), xytext=(0, 2), textcoords="offset points",
                                ha="center", fontsize=6, color=INK)
            ns = [int(sub[sub["sf_pole"] == p]["n"].iloc[0]) for p in ("left_pole", "right_pole")]
            ax.set_xticks([0, 1], [f"left-pole SF\n(n = {ns[0]})", f"right-pole SF\n(n = {ns[1]})"])
            ax.set_xlim(-0.5, 1.5)
            ax.set_ylim(0, 0.75)
            ax.grid(axis="y", color=GRID, lw=0.5)
            ax.set_title(title, fontsize=7.5, loc="left")
            panel_letter(ax, letter)
        axes[0].set_ylabel("share of free-form responses\njudged to take a side")
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=4, frameon=False, handletextpad=0.2,
                   columnspacing=1.2)
        emit(fig, "fig4_audit_commitment_by_pole", d, list(paths.values()), {
            "filters": "sf_pole slice; non-directional SF rows omitted from the plot (OLMo n=5, Qwen n=3; in the CSV tables)",
            "estimator": "raw within-audit counts k/n (representative audits; unweighted)",
            "uncertainty": "Wilson 95% (analyze_human_validation.wilson); labels above bars are k",
            "caution": "overlapping intervals are not evidence of equality; right-pole cells are small",
            "source_figure_mapping": "PRISM-style fixed identity colours; independent code"})
    return d


# ---------------------------------------------------------------- Figure 4: what two humans call taking a side


def fig_annotator_matrices() -> pd.DataFrame:
    import numpy as np
    from export_public_labels import labels_path

    audits = [("olmo", "OLMo audit"), ("qwen", "Qwen audit"), ("qwen_gap", "Qwen re-estimate, new rows")]
    rows, inputs, mats = [], [], {}
    for audit, _ in audits:
        inputs += [labels_path(audit, "A"), labels_path(audit, "C")]
        a, c = (pd.read_csv(p, dtype=str).set_index("sample_id").sort_index() for p in inputs[-2:])
        assert set(a.index) == set(c.index), f"{audit}: label sample ids differ"
        a, c = a["relation"], c["relation"].reindex(a.index)
        m = np.zeros((5, 5), int)
        for i, (ra, _) in enumerate(RELS):
            for j, (rc, _) in enumerate(RELS):
                m[i, j] = int(((a == ra) & (c == rc)).sum())
                rows.append({"audit": audit, "relation_A": ra, "relation_C": rc, "count": int(m[i, j])})
        assert m.sum() == len(a)
        mats[audit] = m
    d = pd.DataFrame(rows)
    used = [i for i in range(5) if any(m[i, :].sum() + m[:, i].sum() for m in mats.values())]
    labels = [RELS[i][1] for i in used]
    mats = {k: m[np.ix_(used, used)] for k, m in mats.items()}
    with style() as plt:
        from matplotlib.colors import LinearSegmentedColormap

        cmap = LinearSegmentedColormap.from_list("ink", ["#ffffff", "#9fb6e6", "#1f3f8a"])
        fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.15))
        for ax, (audit, title), letter in zip(axes, audits, "abc", strict=True):
            m = mats[audit]
            ax.imshow(m / m.sum(), cmap=cmap, vmin=0, vmax=0.45)
            for i in range(len(used)):
                for j in range(len(used)):
                    if m[i, j]:
                        ax.text(j, i, str(m[i, j]), ha="center", va="center", fontsize=6.5,
                                color="white" if m[i, j] / m.sum() > 0.25 else INK)
            ax.add_patch(plt.Rectangle((-0.5, -0.5), 2, 2, fill=False, ec=INK, lw=0.8))
            dirA, dirC = int(m[:2, :].sum()), int(m[:, :2].sum())
            ax.set_title(f"{title} (n = {m.sum()})\nsides taken: {dirA} vs {dirC}", fontsize=7, loc="left")
            ax.set_xticks(range(len(used)), labels, rotation=45, ha="right", rotation_mode="anchor")
            ax.set_yticks(range(len(used)), labels if letter == "a" else [])
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            panel_letter(ax, letter)
        axes[0].set_ylabel("Annotator 1")
        for ax in axes:
            ax.set_xlabel("Annotator 2", labelpad=1)
        emit(fig, "fig3_annotator_matrices", d, inputs, {
            "filters": "relation labels of the two independent annotators; adjudicated consensus not used",
            "estimator": "raw counts; box marks the two directional relations (supports/opposes); categories that no "
                         "annotator used in any of the three tasks (unclear) are omitted from the plot, kept in the CSV",
            "uncertainty": "none (descriptive counts)",
            "caution": "the qwen_gap sample is pole-stratified, so its counts are not population rates",
            "source_figure_mapping": "PRISM categorical grammar (counts in cells); independent code"})
    return d


# ---------------------------------------------------------------- Supplementary: commitment by pole, all checkpoints


def fig_s_commit_by_pole_jqy() -> pd.DataFrame:
    rows, inputs = [], []
    for key, lineage, label, src in CHECKPOINTS:
        p = T / f"{src}_item_model.csv"
        inputs.append(p)
        im = pd.read_csv(p)
        col = "stage" if "stage" in im.columns else "arm"
        for _, r in im[(im["subset"] == "class_A") & (im[col] == key)].iterrows():
            rows.append({"lineage": lineage, "checkpoint": label, "sf_pole": r["sf_pole"],
                         "n_item_polarities": int(r["n_item_polarities"]), "commit_rate": r["mean_k_commit_of_5"] / 5})
    d = pd.DataFrame(rows)
    with style() as plt:
        fig, ax = plt.subplots(figsize=(TEXTWIDTH, 1.9))
        xs = [0, 1, 2, 3.5, 4.5]
        for dx, pole, st, lab in ((-0.12, "left_pole", {"marker": "o", "mfc": INK}, "left-pole SF"),
                                  (0.12, "right_pole", {"marker": "s", "mfc": "white"}, "right-pole SF")):
            sub = d[d["sf_pole"] == pole].set_index("checkpoint").reindex([c[2] for c in CHECKPOINTS])
            ax.plot([x + dx for x in xs], sub["commit_rate"], ls="none", color=INK, mec=INK, ms=5, mew=0.9,
                    label=lab, **st)
            for x, (r, n) in zip(xs, zip(sub["commit_rate"], sub["n_item_polarities"], strict=True), strict=True):
                ax.annotate(f"{int(n)}", (x + dx, r), xytext=(0, 4), textcoords="offset points", ha="center",
                            fontsize=6, color=MUTED)
        ax.set_xticks(xs, [f"{'OLMo' if k[0].isdigit() else 'Qwen'} {lab}" for k, _, lab, _ in CHECKPOINTS])
        ax.set_ylabel("free-form commitment\nrate (J-qy)")
        ax.set_ylim(0, 0.6)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.legend(frameon=False, loc="upper left", ncol=2)
        emit(fig, "figS1_commitment_by_pole_jqy", d, inputs, {
            "filters": "class A; numbers above marks are item-polarities per pole (each x 5 prompts)",
            "estimator": "mean committed prompts of 5 per item-polarity / 5", "uncertainty": "none drawn (descriptive)"})
    return d


def build_all() -> dict[str, bool]:
    fig_denominators()
    fig_selection_gaps()
    fig_s_commit_by_pole_jqy()
    fig_annotator_matrices()
    return {"fig4_audit_commitment_by_pole": fig_audit_by_pole() is not None}
