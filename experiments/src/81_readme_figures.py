"""README comparison charts, drawn from the committed result tables (Claude, 2026-12-02).

Every number comes from a scores.csv written by the comparison scripts:
  * 62_gutcore_finetuned/scores.csv        -- 5-fold nested CV, all 641 patients / rectal 522
  * 74_eus_echo_features/finetuned/subtype -- subtype late fusion, the 421 EUS patients / rectal 361
  * 70_centre_transfer/{binary,eus/binary} -- trained on Center-1, tested on Centres 2-6 (n 104)
Bars are 3-seed ensembles; whiskers are the patient-level bootstrap 95% CI of balanced accuracy.
Writes docs/figures/<name>.png and <name>_dark.png (GitHub picks one per colour scheme).

    python -m experiments.src.81_readme_figures
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "experiments/results"
OUT = ROOT / "docs/figures"

# one colour per model family, the same in every chart (validated: dataviz validate_palette.js)
THEMES = {
    "light": dict(surface="#ffffff", text="#191919", muted="#666666", grid="#e6e6e6", neutral="#8c8c8c",
                  gutcore="#257de0", dinov3="#f47230", usfm="#00b894", fusion="#6a4ce2", echo="#f2a600"),
    "dark": dict(surface="#0d1117", text="#efefef", muted="#9c9c9c", grid="#30363d", neutral="#8c8c8c",
                 gutcore="#338ced", dinov3="#e76624", usfm="#00a888", fusion="#9887ef", echo="#d28e05"),
}


def table(rel):
    return list(csv.DictReader((RES / rel).open()))


def pick(rows, key, **match):
    for r in rows:
        if all(r[k] == v for k, v in match.items()):
            return r
    raise KeyError(f"{key}: no row matching {match}")


def bar_panel(ax, items, metric, theme, xlim, title, ci=True):
    """items: (label, family, row) top to bottom."""
    t = THEMES[theme]
    ys = range(len(items))[::-1]
    for y, (label, family, row) in zip(ys, items):
        v = float(row[metric])
        ax.barh(y, v, height=0.62, color=t[family], edgecolor=t["surface"], linewidth=2, zorder=2)
        if ci and f"{metric}_lo" in row and row[f"{metric}_lo"]:
            lo, hi = float(row[f"{metric}_lo"]), float(row[f"{metric}_hi"])
            ax.plot([lo, hi], [y, y], color=t["text"], linewidth=1.2, zorder=3)
            x_text = hi
        else:
            x_text = v
        ax.text(x_text + (xlim[1] - xlim[0]) * 0.012, y, f"{v:.3f}", va="center", fontsize=9, color=t["text"])
    ax.set_yticks(list(ys), [label for label, _, _ in items], color=t["text"], fontsize=9.5)
    ax.set_xlim(*xlim)
    ax.set_title(title, color=t["text"], fontsize=10.5, loc="left")
    ax.grid(axis="x", color=t["grid"], linewidth=0.8, zorder=0)
    ax.tick_params(axis="x", colors=t["muted"], labelsize=8.5)
    ax.tick_params(axis="y", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_facecolor(t["surface"])


def figure(name, title, panels, theme, height):
    t = THEMES[theme]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), height), facecolor=t["surface"])
    axes = [axes] if len(panels) == 1 else list(axes)
    for i, (ax, p) in enumerate(zip(axes, panels)):
        bar_panel(ax, theme=theme, **p)
        if i:
            ax.set_yticklabels([])
    fig.suptitle(title, color=t["text"], fontsize=12, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}{'' if theme == 'light' else '_dark'}.png", dpi=150, facecolor=t["surface"])
    plt.close(fig)


def main():
    s62 = table("62_gutcore_finetuned/scores.csv")
    s74 = table("74_eus_echo_features/finetuned/subtype/scores.csv")
    s70 = table("70_centre_transfer/binary/scores.csv")
    s70e = table("70_centre_transfer/eus/binary/scores.csv")

    def m62(model, task, pop):
        return pick(s62, "62", model=model, task=task, population=pop)

    binary = lambda pop: [("Clinical (age, sex, location, size)", "neutral", m62("clinical", "binary", pop)),
                          ("DINOv3 ViT-S, WLE", "dinov3", m62("dinov3_wle", "binary", pop)),
                          ("GutCore ViT-L, WLE", "gutcore", m62("gutcore_wle", "binary", pop)),
                          ("GutCore WLE + USFM EUS two-tower", "fusion", m62("gutcore_mixed", "binary", pop))]
    for theme in THEMES:
        figure("binary_cv", "NET vs non-NET, nested 5-fold CV (all 641 patients)",
               [dict(items=binary("all"), metric="bal", xlim=(0.5, 1.0), title="Balanced accuracy (95% CI)"),
                dict(items=binary("all"), metric="auroc", xlim=(0.5, 1.0), title="AUROC", ci=False)], theme, 2.9)
        figure("binary_rectum", "NET vs non-NET inside the rectum (522 patients; 454 of 455 NETs are rectal)",
               [dict(items=binary("rectum"), metric="bal", xlim=(0.4, 1.0), title="Balanced accuracy (95% CI)"),
                dict(items=binary("rectum"), metric="auroc", xlim=(0.4, 1.0), title="AUROC", ci=False)], theme, 2.9)

        def m74(cond, pop):
            return pick(s74, "74", condition=cond, population=pop)
        sub = lambda pop: [("USFM ViT-B, EUS", "usfm", m74("usfm_ft_eus_only", pop)),
                           ("EUS echogenicity features", "echo", m74("echo_only", pop)),
                           ("GutCore ViT-L, WLE", "gutcore", m74("gutcore_ft", pop)),
                           ("Late: GutCore + USFM", "fusion", m74("late_gutcore_usfm_ft", pop)),
                           ("Late: GutCore + echo", "fusion", m74("late_gutcore_ft_echo", pop)),
                           ("Late: GutCore + USFM + echo", "fusion", m74("late_gutcore_usfm_ft_echo", pop))]
        figure("subtype_eus", "Five-way subtype, patients with EUS (balanced accuracy, 95% CI)",
               [dict(items=sub("eus"), metric="bal", xlim=(0.2, 0.75), title="All EUS patients (421)"),
                dict(items=sub("rectum"), metric="bal", xlim=(0.2, 0.75), title="Rectal EUS patients (361)")],
               theme, 3.4)

        ext = [("Clinical, fitted on Center-1", "neutral", pick(s70, "70", condition="clinical_ext", population="all")),
               ("DINOv3 ViT-S, WLE", "dinov3", pick(s70, "70", condition="dinov3_ext", population="all")),
               ("USFM ViT-B, EUS", "usfm", pick(s70e, "70e", condition="usfm_ext", population="all")),
               ("GutCore ViT-L, WLE", "gutcore", pick(s70e, "70e", condition="gutcore_ext", population="all")),
               ("GutCore + USFM two-tower", "fusion", pick(s70e, "70e", condition="mixed_ext", population="all")),
               ("Late: GutCore + USFM", "fusion", pick(s70e, "70e", condition="late_ext", population="all"))]
        figure("external_centres", "Trained on Center-1, tested on unseen Centres 2-6 (104 patients), NET vs non-NET",
               [dict(items=ext, metric="bal", xlim=(0.5, 1.0), title="Balanced accuracy (95% CI)"),
                dict(items=ext, metric="auroc", xlim=(0.5, 1.0), title="AUROC", ci=False)], theme, 3.4)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
