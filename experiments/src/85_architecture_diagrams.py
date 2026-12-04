"""Architecture diagrams for the README and the paper (Claude, 2026-12-04).

Drawn from the code, not from memory: every block, size and option below names what
``cadsel/joint_fusion_model.py``, ``cadsel/fusion.py``, ``cadsel/fusion_ops.py``, ``cadsel/models.py`` /
``cadsel/config.py`` (detectors), experiment 74 (echo features), 82 (lesion detector) and 83 (open-data
pretraining) build. Style: journal double-column width (190 mm), Arial, 5.5-7.5 pt text,
colour-blind-safe hues shared with the README charts (81): WLE blue, EUS green, fusion violet, echo amber,
everything else neutral; frozen weights hatched.

Writes ``docs/figures/arch_<name>.{png,svg,pdf}`` (light) and ``arch_<name>_dark.png`` (GitHub dark mode):
  * two_tower        -- the gated two-tower model, the nested CV split and the warm start
  * fusion_variants  -- the fusion operators that were tested, and the late-fusion subtype ensemble
  * detectors        -- the two-stage (Faster R-CNN) and one-stage (FCOS, YOLO11) detectors
  * box_free         -- experiment 82: lesion detector -> predicted crop -> classifier, per outer fold
  * open_pretraining -- experiment 83: continued DINO pretraining of DINOv2-L on open colonoscopy data

    python -m experiments.src.85_architecture_diagrams
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/figures"
MM = 1 / 25.4
W = 190.0

plt.rcParams.update({
    # Arial where installed (Windows, macOS), else a metric-compatible fallback
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic", "mathtext.bf": "sans:bold",
    "svg.fonttype": "none", "pdf.fonttype": 42, "hatch.linewidth": 0.45,
    "svg.hashsalt": "cadsel-85",          # stable SVG ids, so reruns give identical files
})
NO_DATE = {"png": None, "svg": {"Date": None}, "pdf": {"CreationDate": None}}

# the README charts' palette (81, validated with the dataviz skill's validator) plus neutrals
THEMES = {
    "light": dict(bg="#ffffff", text="#1f2328", muted="#59636e", line="#3d444d", neutral="#818b98",
                  wle="#257de0", eus="#00b894", fusion="#6a4ce2", echo="#f2a600", detect="#f47230", tint=0.13),
    "dark": dict(bg="#0d1117", text="#e6edf3", muted="#9198a1", line="#c9d1d9", neutral="#8b949e",
                 wle="#338ced", eus="#00a888", fusion="#9887ef", echo="#d28e05", detect="#e76624", tint=0.24),
}
T_TITLE, T_BODY, T_SMALL = 7.0, 6.2, 5.5


def _mix(c1, c2, t):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x * t + y * (1 - t)):02x}" for x, y in zip(a, b))


class Box:
    def __init__(self, x, y, w, h):
        self.x, self.y, self.w, self.h = x, y, w, h

    def l(self, dy=0.0):
        return (self.x, self.y + self.h / 2 + dy)

    def r(self, dy=0.0):
        return (self.x + self.w, self.y + self.h / 2 + dy)

    def t(self, dx=0.0):
        return (self.x + self.w / 2 + dx, self.y + self.h)

    def b(self, dx=0.0):
        return (self.x + self.w / 2 + dx, self.y)

    @property
    def cx(self):
        return self.x + self.w / 2

    @property
    def cy(self):
        return self.y + self.h / 2


class Canvas:
    """A figure in millimetres, origin bottom-left."""

    def __init__(self, height, theme):
        self.t = THEMES[theme]
        self.fig = plt.figure(figsize=(W * MM, height * MM), facecolor=self.t["bg"])
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(0, height)
        self.ax.set_aspect("equal")
        self.ax.axis("off")

    def c(self, role):
        return self.t.get(role, role)

    def fill(self, role):
        return _mix(self.c(role), self.t["bg"], self.t["tint"]) if role != "none" else self.t["bg"]

    def text(self, x, y, s, size=T_BODY, color="text", ha="center", va="center", weight="normal", style="normal",
             z=6):
        self.ax.text(x, y, s, fontsize=size, color=self.c(color), ha=ha, va=va, fontweight=weight,
                     fontstyle=style, zorder=z, linespacing=1.15)

    def box(self, x, y, w, h, title=None, sub=None, role="neutral", hatch=None, dashed=False, fill=True,
            title_size=T_TITLE, sub_size=T_SMALL, lw=0.8, radius=1.2, z=3):
        stroke = self.c(role if role != "none" else "neutral")
        patch = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", linewidth=lw,
                               edgecolor=stroke, facecolor=self.fill(role) if fill else "none",
                               linestyle=(0, (3, 2)) if dashed else "-", hatch=hatch, zorder=z)
        self.ax.add_patch(patch)
        if title and sub:
            n_sub = sub.count("\n") + 1
            gap = 1.25 + 1.0 * (n_sub - 1)
            self.text(x + w / 2, y + h / 2 + gap, title, size=title_size, weight="bold")
            self.text(x + w / 2, y + h / 2 - 1.55 - 0.15 * (n_sub - 1), sub, size=sub_size, color="muted")
        elif title:
            self.text(x + w / 2, y + h / 2, title, size=title_size, weight="bold")
        return Box(x, y, w, h)

    def group(self, x, y, w, h, label=None, role="neutral"):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=2", linewidth=0.6,
                                         edgecolor=self.c(role), facecolor="none", linestyle=(0, (2, 2)), zorder=1))
        if label:
            self.text(x + 2, y + h - 2.4, label, size=T_SMALL, color="muted", ha="left")
        return Box(x, y, w, h)

    def arrow(self, pts, label=None, at=0, side=1, color="line", dashed=False, lw=0.8, head=True, lsize=T_SMALL,
              loff=1.5, lcolor="muted", z=4):
        codes = [MPath.MOVETO] + [MPath.LINETO] * (len(pts) - 1)
        style = "-|>,head_length=0.42,head_width=0.2" if head else "-"
        self.ax.add_patch(FancyArrowPatch(path=MPath(pts, codes), arrowstyle=style, mutation_scale=10,
                                          color=self.c(color), linewidth=lw, shrinkA=0, shrinkB=0.2,
                                          linestyle=(0, (3, 2)) if dashed else "-", joinstyle="miter",
                                          capstyle="butt", zorder=z))
        if label:
            (x1, y1), (x2, y2) = pts[at], pts[at + 1]
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            if abs(y2 - y1) < 1e-6:   # horizontal: above (side 1) or below (-1)
                self.text(mx, my + side * loff, label, size=lsize, color=lcolor, va="bottom" if side > 0 else "top")
            else:                       # vertical: right (1) or left (-1)
                self.text(mx + side * loff, my, label, size=lsize, color=lcolor, ha="left" if side > 0 else "right")

    def node(self, x, y, symbol, role="line", r=2.1, size=7.5):
        self.ax.add_patch(Circle((x, y), r, facecolor=self.t["bg"], edgecolor=self.c(role), linewidth=0.8, zorder=5))
        self.text(x, y + 0.05, symbol, size=size, color=role, z=6)
        return Box(x - r, y - r, 2 * r, 2 * r)

    def frames(self, x, y, s, role, n=3, step=1.5, lesion=True, label=None):
        """A stack of n frames; the front one is (x, y, s, s)."""
        for i in reversed(range(n)):
            ox, oy = i * step, i * step
            self.ax.add_patch(FancyBboxPatch((x + ox, y + oy), s, s, boxstyle="round,pad=0,rounding_size=0.8",
                                             linewidth=0.7, edgecolor=self.c(role),
                                             facecolor=self.fill(role) if i else _mix(self.c(role), self.t["bg"], 0.07),
                                             zorder=3 + (n - i) * 0.01))
        if lesion:
            from matplotlib.patches import Ellipse
            self.ax.add_patch(Ellipse((x + s * 0.5, y + s * 0.45), s * 0.42, s * 0.32, facecolor=self.c(role),
                                      alpha=0.55, edgecolor="none", zorder=3.1))
        return Box(x, y, s + (n - 1) * step, s + (n - 1) * step)

    def bar(self, x, y, w, h, role, hatch=None, label=None, lcolor="text", size=T_SMALL, solid=False):
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor=self.c(role) if solid else self.fill(role),
                                    edgecolor=self.c(role if role != "none" else "neutral"), linewidth=0.6,
                                    hatch=hatch, zorder=3))
        if label:
            self.text(x + w / 2, y + h / 2, label, size=size, color=lcolor)

    def tower(self, x, y, w, h, name, frozen, trained, role, frozen_label, trained_label):
        """Encoder box: name, then a bar split into frozen (hatched) and trained blocks."""
        self.box(x, y, w, h, role=role)
        self.text(x + w / 2, y + h - 3.6, name, size=T_TITLE, weight="bold")
        bx, bw, by, bh = x + 3, w - 6, y + h / 2 - 3.4, 4.2
        fw = bw * frozen / (frozen + trained)
        self.bar(bx, by, fw, bh, "neutral", hatch="//////")
        self.bar(bx + fw, by, bw - fw, bh, role, solid=True)
        self.text(bx, by - 2.0, frozen_label, size=T_SMALL - 0.3, color="muted", ha="left")
        self.text(bx + bw, by - 2.0, trained_label, size=T_SMALL - 0.3, color="muted", ha="right")
        return Box(x, y, w, h)

    def panel(self, x, y, letter, title=None):
        self.text(x, y, letter, size=9, weight="bold", ha="left")
        if title:
            self.text(x + 4.2, y - 0.1, title, size=T_TITLE + 0.3, weight="bold", ha="left")

    def save(self, name, theme):
        OUT.mkdir(parents=True, exist_ok=True)
        if theme == "light":
            for ext in ("png", "svg", "pdf"):
                self.fig.savefig(OUT / f"arch_{name}.{ext}", dpi=300, facecolor=self.t["bg"], metadata=NO_DATE[ext])
        else:
            self.fig.savefig(OUT / f"arch_{name}_dark.png", dpi=300, facecolor=self.t["bg"])
        plt.close(self.fig)


# ----------------------------------------------------------------------------------------- two-tower

def two_tower(theme):
    d = Canvas(128, theme)
    d.panel(2, 125, "a", "Gated two-tower model (34; cadsel/joint_fusion_model.py, cadsel/fusion.py)")
    yW, yE, yF = 104, 68, 86
    rows = (("wle", yW, "WLE", "≤ 4 lesion crops, 224 px", "GutCore ViT-L/14", 20, 4, "blocks 1–20 frozen",
             "21–24 + norm", "1024", ("alternatives: DINOv3 ViT-S/B/L, DINOv2-L (open-data",
                                      "pretraining, 83), DeiT-S, MobileViT-S, four CNNs")),
            ("eus", yE, "EUS", "≤ 4 crops; none for 220 of 641", "USFM ViT-B/16", 8, 4, "blocks 1–8 frozen",
             "9–12 + norm", "768", ("alternatives: USF-MAE ViT-B/16, TinyUSFM,", "and the WLE encoders")))
    for role, y, name, note, enc, nf, nt, fl, tl, dim, alts in rows:
        d.text(14, y + 10.5, name, size=T_TITLE, weight="bold")
        fr = d.frames(6, y - 6.5, 12, role)
        d.text(14, y - 10.2, note, size=T_SMALL, color="muted")
        tw = d.tower(30, y - 11, 40, 22, enc, nf, nt, role, fl, tl)
        d.text(tw.cx, y - 8.3, "shared by all frames of a patient", size=T_SMALL - 0.3, color="muted")
        d.text(tw.cx, y - 14.0, alts[0], size=T_SMALL - 0.3, color="muted")
        d.text(tw.cx, y - 16.3, alts[1], size=T_SMALL - 0.3, color="muted")
        d.arrow([(fr.x + fr.w + 1.2, y), tw.l()])
        pool = d.box(80, y - 6.5, 25, 13, "Attention pool", "softmax over frames,\nmasked", role=role)
        d.arrow([tw.r(), pool.l()], label=f"T × {dim}")
        enc_b = d.box(113, y - 6.5, 17, 13, "Linear", "256-d, ReLU,\ndropout 0.3", role=role)
        d.arrow([pool.r(), enc_b.l()], label=dim)
        sym = "$w$" if role == "wle" else "$e$"
        d.node(137, y, "×", role="muted", r=1.9, size=7)
        d.arrow([enc_b.r(), (135.1, y)], label=sym, lsize=T_BODY, lcolor="text")
        d.arrow([(138.9, y), (142, y), (142, yF + (4 if role == "wle" else -4)), (147, yF + (4 if role == "wle" else -4))],
                head=True)
    d.text(137, yF + 0.9, "modality", size=T_SMALL - 0.3, color="muted")
    d.text(137, yF - 1.3, "dropout", size=T_SMALL - 0.3, color="muted")
    d.text(137, yF - 3.5, "p 0.3", size=T_SMALL - 0.3, color="muted")
    fus = d.box(147, yF - 10, 20, 20, "Gated", "fusion", role="fusion")
    d.text(157, yF + 18.5, "availability flags $m$", size=T_SMALL, color="muted")
    d.arrow([(157, yF + 16.6), fus.t()], color="muted", lw=0.6)
    d.text(162, yF - 15.0, r"$g=\sigma\,(\mathrm{MLP}[w;\,e;\,m])$", size=T_BODY)
    d.text(162, yF - 19.0, r"$h=g\odot W[w;\,e]+(1-g)\odot w$", size=T_BODY)
    cls = d.box(173, yF - 7, 15, 14, "Classifier", "MLP\n256→256→K", role="fusion")
    d.arrow([fus.r(), cls.l()], label="$h$", lsize=T_BODY, lcolor="text")
    d.text(188, yF + 12.2, "K = 2: NET / non-NET", size=T_SMALL, color="muted", ha="right")
    d.text(188, yF + 9.7, "K = 5: subtype", size=T_SMALL, color="muted", ha="right")
    d.text(162, yF - 23.0, "EUS absent: $e=0$, $m_E=0$", size=T_SMALL, color="muted")

    # b: nested CV and warm start
    d.panel(2, 45, "b", "Nested patient-level CV (one outer fold) and warm start")
    x0, sw = 8, 15
    d.text(x0, 39.5, "641 patients, 5 outer folds (stratified by subtype × EUS availability)", size=T_SMALL,
           color="muted", ha="left")
    for i in range(5):
        test = i == 4
        d.bar(x0 + i * sw, 31, sw, 5.5, "line" if test else "neutral", solid=test,
              label="test" if test else f"outer-train", lcolor="bg" if test else "text")
    d.arrow([(x0 + 0.3, 30.2), (x0 + 0.3, 28.8), (x0 + 59.7, 28.8), (x0 + 59.7, 30.2)], color="muted", lw=0.6,
            head=False)
    d.arrow([(x0 + 30, 28.8), (x0 + 30, 24.9)], color="muted", lw=0.6)
    d.text(x0 + 31.5, 26.8, "split again by patient, same strata", size=T_SMALL - 0.3, color="muted", ha="left")
    d.bar(x0, 19, 48, 5.5, "neutral", label="fit (80%)")
    d.bar(x0 + 48, 19, 12, 5.5, "echo", label="select")
    d.bar(x0 + 60, 19, sw, 5.5, "line", solid=True, label="test", lcolor="bg")
    d.text(x0, 14.0, "fit: weights   select: checkpoint, LR plateau, early stop   test: scored once",
           size=T_SMALL, color="muted", ha="left")
    d.text(x0, 10.6, "class weights / priors from fit only; seeds 42, 123, 7 change the folds;",
           size=T_SMALL, color="muted", ha="left")
    d.text(x0, 7.6, "the three seeds' out-of-fold probabilities are averaged (3-seed ensemble)",
           size=T_SMALL, color="muted", ha="left")
    a = d.box(104, 27, 34, 11, "WLE-only model", "tower + pool + Linear + head", role="wle")
    b = d.box(104, 9, 34, 11, "EUS-only model", "tower + pool + Linear + head", role="eus")
    c = d.box(152, 15.5, 36, 16, "Two-tower model", "towers, pools, Linear layers copied;\n"
                                                     "fusion + classifier new;\nfine-tuned end to end",
              role="fusion")
    d.arrow([a.r(), (145, a.cy), (145, c.cy + 3), c.l(3)])
    d.arrow([b.r(), (145, b.cy), (145, c.cy - 3), c.l(-3)])
    d.text(121, 41.0, "same fold k, seed s, fit/select split", size=T_SMALL, color="muted")
    d.save("two_tower", theme)


# ----------------------------------------------------------------------------------- fusion variants

def _io(d, x0, y0, wy=34, ey=14, labels=("$w$", "$e$")):
    w = d.box(x0 + 2, y0 + wy - 3.5, 7, 7, labels[0], role="wle", title_size=T_BODY + 0.4)
    e = d.box(x0 + 2, y0 + ey - 3.5, 7, 7, labels[1], role="eus", title_size=T_BODY + 0.4)
    return w, e


def fusion_variants(theme):
    d = Canvas(103, theme)
    cw, ch = 62.5, 58
    cells = [(1.5 + i * cw, 54 - j * 52) for j in range(2) for i in range(3)]

    # a: concatenation
    x0, y0 = cells[0]
    d.panel(x0 + 1, y0 + 46, "a", "Concatenation (concat)")
    w, e = _io(d, x0, y0)
    d.text(x0 + 5.5, y0 + 24, "$m$", size=T_BODY, color="muted")
    m = d.box(x0 + 22, y0 + 17, 20, 14, "MLP", "[w; e; m] →\nLinear, ReLU", role="fusion")
    d.arrow([w.r(), (x0 + 16, w.cy), (x0 + 16, m.cy + 3), m.l(3)])
    d.arrow([e.r(), (x0 + 16, e.cy), (x0 + 16, m.cy - 3), m.l(-3)])
    d.arrow([(x0 + 8, y0 + 24), m.l()], color="muted", lw=0.6)
    h = d.box(x0 + 50, m.cy - 3.5, 7, 7, "$h$", role="fusion", title_size=T_BODY + 0.4)
    d.arrow([m.r(), h.l()])

    # b: bilinear
    x0, y0 = cells[1]
    d.panel(x0 + 1, y0 + 46, "b", "Bilinear pooling (MLB, MFB)")
    w, e = _io(d, x0, y0)
    u = d.box(x0 + 14, w.cy - 4, 11, 8, "U", "tanh", role="wle")
    v = d.box(x0 + 14, e.cy - 4, 11, 8, "V", "tanh", role="eus")
    d.arrow([w.r(), u.l()])
    d.arrow([e.r(), v.l()])
    prod = d.node(x0 + 31, y0 + 24, r"$\odot$", role="fusion")
    d.arrow([u.r(), (prod.cx, u.cy), prod.t()])
    d.arrow([v.r(), (prod.cx, v.cy), prod.b()])
    p = d.box(x0 + 37, y0 + 17, 15, 14, "Output", "MLB: Linear P\nMFB: sum k=5,\n√, L2", role="fusion",
              sub_size=T_SMALL - 0.3)
    d.arrow([prod.r(), p.l()])
    h = d.box(x0 + 54.5, p.cy - 3.5, 6.5, 7, "$h$", role="fusion", title_size=T_BODY + 0.4)
    d.arrow([p.r(), h.l()])
    d.text(x0 + 31, y0 + 4.5, "an absent stream is replaced by a learned vector", size=T_SMALL, color="muted")

    # c: symmetric attention
    x0, y0 = cells[2]
    d.panel(x0 + 1, y0 + 46, "c", "Symmetric attention (symmetric)")
    w, e = _io(d, x0, y0)
    att = d.box(x0 + 21, y0 + 13, 20, 22, "Self-attn", "over the 2\ntokens, 4 heads,\n+ FFN", role="fusion")
    d.arrow([w.r(), (x0 + 15.5, w.cy), (x0 + 15.5, att.cy + 4), att.l(4)])
    d.arrow([e.r(), (x0 + 15.5, e.cy), (x0 + 15.5, att.cy - 4), att.l(-4)])
    mean = d.node(x0 + 47, att.cy, "μ", role="fusion", size=6.5)
    d.arrow([att.r(), mean.l()])
    d.text(mean.cx, att.cy - 4.6, "mean", size=T_SMALL, color="muted")
    h = d.box(x0 + 53, att.cy - 3.5, 7, 7, "$h$", role="fusion", title_size=T_BODY + 0.4)
    d.arrow([mean.r(), h.l()])
    d.text(x0 + 31, y0 + 6.6, "no fallback stream: the mean is order-free;", size=T_SMALL, color="muted")
    d.text(x0 + 31, y0 + 4.0, "an absent stream becomes a learned token", size=T_SMALL, color="muted")

    # d: frame cross-attention
    x0, y0 = cells[3]
    d.panel(x0 + 1, y0 + 46, "d", "Frame cross-attention (xattn)")
    fw = d.frames(x0 + 2, y0 + 31, 6.5, "wle", n=3, step=1.1, lesion=False)
    fe = d.frames(x0 + 2, y0 + 11, 6.5, "eus", n=3, step=1.1, lesion=False)
    d.text(x0 + 6.5, y0 + 42.5, "WLE frames", size=T_SMALL, color="muted")
    d.text(x0 + 6.5, y0 + 7.3, "EUS frames", size=T_SMALL, color="muted")
    q1 = d.box(x0 + 17, y0 + 31, 17, 10, "Cross-attn", "WLE queries\n+ FFN", role="wle", title_size=T_BODY,
               sub_size=T_SMALL - 0.3)
    q2 = d.box(x0 + 17, y0 + 11, 17, 10, "Cross-attn", "EUS queries\n+ FFN", role="eus", title_size=T_BODY,
               sub_size=T_SMALL - 0.3)
    d.arrow([fw.r(-0.5), q1.l()])
    d.arrow([fe.r(-0.5), q2.l()])
    d.arrow([(fe.x + 3, fe.y + fe.h), (fe.x + 3, y0 + 27), (q1.x + 4, y0 + 27), q1.b(-4.5)],
            color="eus", lw=0.6)
    d.arrow([(fw.x + fw.w - 2, fw.y), (fw.x + fw.w - 2, y0 + 24), (q2.x + 13, y0 + 24), q2.t(4.5)],
            color="wle", lw=0.6)
    d.text(x0 + 15, y0 + 25.5, "keys", size=T_SMALL - 0.3, color="muted")
    pool = d.box(x0 + 38.5, y0 + 15, 11, 18, "Pool", "attention\npool per\nstream", role="fusion",
                 sub_size=T_SMALL - 0.3)
    d.arrow([q1.r(), (x0 + 36.2, q1.cy), (x0 + 36.2, pool.cy + 4), pool.l(4)])
    d.arrow([q2.r(), (x0 + 36.2, q2.cy), (x0 + 36.2, pool.cy - 4), pool.l(-4)])
    g = d.box(x0 + 52.5, pool.cy - 5, 9, 10, "Gated", None, role="fusion", title_size=T_SMALL + 0.2)
    d.arrow([pool.r(), g.l()])
    d.text(x0 + 31, y0 + 2.6, "a learned null key stands in for an absent stream", size=T_SMALL, color="muted")

    # e: BiFiLM
    x0, y0 = cells[4]
    d.panel(x0 + 1, y0 + 46, "e", "Bidirectional FiLM (film)")
    fw = d.frames(x0 + 2, y0 + 31, 6.5, "wle", n=3, step=1.1, lesion=False)
    fe = d.frames(x0 + 2, y0 + 11, 6.5, "eus", n=3, step=1.1, lesion=False)
    d.text(x0 + 6.5, y0 + 42.5, "WLE frames", size=T_SMALL, color="muted")
    d.text(x0 + 6.5, y0 + 7.3, "EUS frames", size=T_SMALL, color="muted")
    n1 = d.node(x0 + 25, fw.cy, "×", role="wle", size=6.5)
    n2 = d.node(x0 + 25, fe.cy, "×", role="eus", size=6.5)
    d.arrow([fw.r(), n1.l()])
    d.arrow([fe.r(), n2.l()])
    # each stream's unmodulated descriptor drives the other stream's scale and shift
    d.arrow([(fe.x + 3, fe.y + fe.h), (fe.x + 3, y0 + 27.5), (n1.cx, y0 + 27.5), n1.b()], color="eus", lw=0.6)
    d.arrow([(fw.x + fw.w - 2, fw.y), (fw.x + fw.w - 2, y0 + 23), (n2.cx, y0 + 23), n2.t()], color="wle", lw=0.6)
    d.text(n1.cx + 1.2, y0 + 30.2, "γ, β", size=T_SMALL, color="muted", ha="left")
    d.text(n2.cx + 1.2, y0 + 20.3, "γ, β", size=T_SMALL, color="muted", ha="left")
    p1 = d.box(x0 + 31, n1.cy - 4, 13, 8, "Pool", "+ Linear", role="wle", sub_size=T_SMALL - 0.3)
    p2 = d.box(x0 + 31, n2.cy - 4, 13, 8, "Pool", "+ Linear", role="eus", sub_size=T_SMALL - 0.3)
    d.arrow([n1.r(), p1.l()])
    d.arrow([n2.r(), p2.l()])
    g = d.box(x0 + 52.5, y0 + 20, 9, 10, "Gated", None, role="fusion", title_size=T_SMALL + 0.2)
    d.arrow([p1.r(), (x0 + 48, p1.cy), (x0 + 48, g.cy + 2.5), g.l(2.5)])
    d.arrow([p2.r(), (x0 + 48, p2.cy), (x0 + 48, g.cy - 2.5), g.l(-2.5)])
    d.text(x0 + 31, y0 + 2.6, "frames · (1 + tanh γ) + β, with γ, β a zero-initialised", size=T_SMALL,
           color="muted")
    d.text(x0 + 31, y0 + 0.0, "Linear of the other stream; identity when it is absent", size=T_SMALL,
           color="muted")

    # f: late fusion
    x0, y0 = cells[5]
    d.panel(x0 + 1, y0 + 46, "f", "Late fusion (best subtype model)")
    m1 = d.box(x0 + 2, y0 + 36, 25, 9, "GutCore WLE", "fine-tuned (34)", role="wle", sub_size=T_SMALL - 0.3)
    m2 = d.box(x0 + 2, y0 + 23, 25, 9, "USFM EUS", "fine-tuned (34)", role="eus", sub_size=T_SMALL - 0.3)
    m3 = d.box(x0 + 2, y0 + 10, 25, 9, "Echo features", "logistic (74)", role="echo", sub_size=T_SMALL - 0.3)
    mean = d.node(x0 + 40, y0 + 27.5, "μ", role="fusion", size=6.5)
    for m, lab in ((m1, "$p_W$"), (m2, "$p_E$"), (m3, "$p_{echo}$")):
        d.arrow([m.r(), (x0 + 33, m.cy), (x0 + 33, mean.cy), mean.l()] if m is not m2 else [m.r(), mean.l()])
        d.text(m.x + m.w + 2.6, m.cy + 1.8, lab, size=T_SMALL, color="muted")
    out = d.box(x0 + 47, mean.cy - 4.5, 14, 9, "Subtype", "5 classes", role="fusion", sub_size=T_SMALL - 0.3)
    d.arrow([mean.r(), out.l()])
    d.text(x0 + 31, y0 + 2.6, "echo: 11 grey-level statistics, lesion box vs ring", size=T_SMALL, color="muted")
    d.save("fusion_variants", theme)


# ------------------------------------------------------------------------------------------ detectors

def _fpn(d, x, y, role="neutral"):
    """Feature pyramid: four bars, finest at the bottom."""
    for i, wd in enumerate((14, 11, 8, 5)):
        d.bar(x + (14 - wd) / 2, y + i * 3.6, wd, 2.6, role)
    return Box(x, y, 14, 4 * 3.6 - 1)


def detectors(theme):
    d = Canvas(94, theme)
    d.panel(2, 91, "a", "Two-stage: Faster R-CNN (cadsel/models.py; the dataset paper's four baselines and extensions)")
    yc = 68
    f = d.frames(4, yc - 6.5, 13, "neutral", n=1)
    d.text(10.5, yc - 10.5, "one frame", size=T_SMALL, color="muted")
    bb = d.box(24, yc - 8, 27, 16, "Backbone", "baselines: whole\ndetector COCO-trained", role="neutral",
               sub_size=T_SMALL - 0.3)
    d.arrow([f.r(), bb.l()])
    fp = _fpn(d, 58, yc - 7.4)
    d.text(65, yc + 9.5, "FPN", size=T_SMALL, color="muted")
    d.arrow([bb.r(), (fp.x - 0.5, yc)])
    rpn = d.box(82, yc + 5, 24, 12, "RPN", "anchors → proposals", role="detect")
    roi = d.box(113, yc - 9, 23, 12, "RoI Align", "7 × 7 per proposal", role="detect")
    d.arrow([(fp.x + 14.5, yc + 3), (77, yc + 3), (77, rpn.cy), rpn.l()])
    d.arrow([(fp.x + 14.5, yc - 3), roi.l()], label="features", side=-1)
    d.arrow([rpn.r(), (roi.cx, rpn.cy), roi.t()], label="proposals", at=0)
    head = d.box(143, yc - 9, 19, 12, "Box head", "per-RoI layers", role="detect", sub_size=T_SMALL - 0.3)
    d.arrow([roi.r(), head.l()])
    c1 = d.box(169, yc - 1, 19, 7, "class, K + 1", None, role="detect", title_size=T_SMALL + 0.2)
    c2 = d.box(169, yc - 11, 19, 7, "box offsets", None, role="detect", title_size=T_SMALL + 0.2)
    d.arrow([head.r(), (165.5, head.cy), (165.5, c1.cy), c1.l()])
    d.arrow([(165.5, head.cy), (165.5, c2.cy), c2.l()])
    d.text(178.5, yc - 15.5, "→ NMS → boxes", size=T_SMALL, color="muted")
    d.text(24, yc - 12.0, "baselines: ResNet-50, ResNet-50 v2, MobileNetV3-L, MobileNetV3-L 320",
           size=T_SMALL, color="muted", ha="left")
    d.text(24, yc - 14.4, "extensions: EfficientNet-B0 + FPN; frozen DINOv3 ViT-S/16 (one scale, no FPN)",
           size=T_SMALL, color="muted", ha="left")
    d.text(94, yc + 19.5, "COCO anchors, or anchors fitted to CAD-SEL box sizes", size=T_SMALL, color="muted")
    d.text(188, yc + 13.0, "K = 5 subtypes (Table 4)", size=T_SMALL, color="muted", ha="right")
    d.text(188, yc + 10.6, "or NET / non-NET (Table 5)", size=T_SMALL, color="muted", ha="right")

    d.panel(2, 41, "b", "One-stage, anchor-free: FCOS and YOLO11 (Ultralytics), same frames and boxes")
    yc = 20
    f = d.frames(4, yc - 6.5, 13, "neutral", n=1)
    d.text(10.5, yc - 10.5, "one frame", size=T_SMALL, color="muted")
    bb = d.box(24, yc - 8, 30, 16, "Backbone", "FCOS: ResNet-50\nYOLO11: C3k2, SPPF,\nC2PSA", role="neutral",
               sub_size=T_SMALL - 0.3)
    d.arrow([f.r(), bb.l()])
    fp = _fpn(d, 62, yc - 7.4)
    d.text(69, yc + 9.5, "neck", size=T_SMALL, color="muted")
    d.text(69, yc - 11.0, "FCOS: FPN", size=T_SMALL, color="muted")
    d.text(69, yc - 13.4, "YOLO11: PAN", size=T_SMALL, color="muted")
    d.arrow([bb.r(), (fp.x - 0.5, yc)])
    hd = d.box(86, yc - 8, 30, 16, "Dense head", "every location of\nevery level", role="detect")
    d.arrow([(fp.x + 14.5, yc), hd.l()])
    o1 = d.box(126, yc + 2, 30, 7, "class scores", None, role="detect", title_size=T_SMALL + 0.2)
    o2 = d.box(126, yc - 9, 30, 7, "box: l, t, r, b distances", None, role="detect", title_size=T_SMALL + 0.2)
    d.arrow([hd.r(), (121, hd.cy), (121, o1.cy), o1.l()])
    d.arrow([(121, hd.cy), (121, o2.cy), o2.l()])
    d.text(141, yc + 13.5, "FCOS: + centre-ness", size=T_SMALL, color="muted")
    d.text(141, yc + 11.1, "YOLO11: decoupled head, DFL box", size=T_SMALL, color="muted")
    d.text(141, yc - 13.0, "→ NMS → boxes", size=T_SMALL, color="muted")
    d.text(175, yc + 2.0, "YOLO11 n and m,", size=T_SMALL, color="muted")
    d.text(175, yc - 0.4, "rare subtypes", size=T_SMALL, color="muted")
    d.text(175, yc - 2.8, "oversampled", size=T_SMALL, color="muted")
    d.save("detectors", theme)


# ------------------------------------------------------------------------------------------- box-free

def box_free(theme):
    d = Canvas(102, theme)
    d.panel(2, 99, "", "Box-free inference (82): a lesion detector trained inside each outer fold")
    x0 = 66
    d.text(x0 - 2, 89.7, "outer fold k (the classifiers' own split, per seed)", size=T_SMALL, color="muted",
           ha="right")
    d.bar(x0, 87, 64, 5.5, "neutral", label="fit")
    d.bar(x0 + 64, 87, 16, 5.5, "echo", label="select")
    d.bar(x0 + 80, 87, 20, 5.5, "line", solid=True, label="test", lcolor="bg")

    # top lane: the detector, trained on fit, its epoch picked on select
    d.text(4, 74.5, "train the\ndetector", size=T_SMALL + 0.2, color="muted", ha="left", weight="bold")
    a1 = d.box(26, 66, 34, 14, "Fit frames + boxes", "subtype ignored:\none 'lesion' class", role="neutral")
    det = d.box(70, 66, 40, 14, "Faster R-CNN R50-FPN v2", "COCO weights, 16 epochs,\nflip, brightness/contrast",
                role="detect", title_size=T_BODY + 0.2)
    sel = d.box(120, 66, 40, 14, "Keep the best epoch", "mean IoU of the top box,\nselect patients", role="echo")
    d.arrow([a1.r(), det.l()])
    d.arrow([det.r(), sel.l()])

    # middle lane: a test patient, never seen by either model
    d.text(4, 44.5, "test", size=T_SMALL + 0.2, color="muted", ha="left", weight="bold")
    tf = d.frames(14, 37.5, 12, "neutral", n=3)
    d.text(21, 34.0, "test patient", size=T_SMALL, color="muted")
    dt = d.box(38, 37, 26, 14, "Detector k", "top-scoring box\nper frame", role="detect")
    cr = d.box(74, 37, 24, 14, "Crop", "same rule as the\ntraining crops", role="neutral")
    ct = d.box(108, 37, 26, 14, "Classifier k", "per frame, then\nattention pool", role="fusion")
    out = d.box(144, 37, 30, 14, "Patient prediction", "binary or subtype", role="fusion")
    d.arrow([(tf.x + tf.w + 1, dt.cy), dt.l()])
    d.arrow([dt.r(), cr.l()], label="box")
    d.arrow([cr.r(), ct.l()])
    d.arrow([ct.r(), out.l()])
    d.arrow([sel.b(), (sel.cx, 59), (dt.cx, 59), dt.t()], color="detect", lw=0.7)
    d.arrow([(tf.x + 4, tf.y - 4.5), (tf.x + 4, 31), (cr.x + 4, 31), cr.b(-8)], color="muted", dashed=True, lw=0.6,
            label="control: the whole frame", at=1, side=-1, loff=0.8)

    # bottom lane: the classifier, trained once on annotated crops and left unchanged
    d.text(4, 15.5, "train the\nclassifier", size=T_SMALL + 0.2, color="muted", ha="left", weight="bold")
    a2 = d.box(26, 9, 34, 14, "Fit crops", "at the annotated boxes", role="neutral")
    clf = d.box(70, 9, 90, 14, "Classifiers of fold k, as reported (34, 74)",
                "GutCore WLE · USFM EUS · two-tower · echo model; checkpoint picked on select",
                role="fusion", title_size=T_BODY + 0.2)
    d.arrow([a2.r(), clf.l()])
    d.arrow([(ct.cx, clf.y + clf.h), ct.b()], color="fusion", lw=0.7)
    d.save("box_free", theme)


# --------------------------------------------------------------------------------- open pretraining

def open_pretraining(theme):
    d = Canvas(84, theme)
    d.panel(2, 81, "", "Open-data WLE encoder (83): continued DINO pretraining of DINOv2 ViT-L/14")
    s1 = d.box(4, 52, 31, 12, "HyperKvasir", "110,079 images (Norway)", role="wle")
    s2 = d.box(4, 35, 31, 12, "REAL-Colon", "60 videos × 2,000 frames", role="wle")
    d.text(19.5, 30.5, "unlabelled; no CAD-SEL images", size=T_SMALL, color="muted")
    mc = d.box(43, 39, 25, 21, "Multi-crop", "2 global, 224 px\n6 local, 98 px\nflip, colour jitter,\nblur, solarise",
               role="neutral", sub_size=T_SMALL - 0.3)
    d.arrow([s1.r(), (39, s1.cy), (39, mc.cy + 3), mc.l(3)])
    d.arrow([s2.r(), (39, s2.cy), (39, mc.cy - 3), mc.l(-3)])
    st = d.tower(84, 54, 40, 18, "Student ViT-L/14", 20, 4, "wle", "blocks 1–20 frozen", "21–24 + norm")
    te = d.tower(84, 24, 40, 18, "Teacher ViT-L/14", 20, 4, "neutral", "", "")
    d.text(te.cx, te.y + 2.8, "EMA of the student, momentum 0.996 → 1", size=T_SMALL - 0.3, color="muted")
    d.arrow([mc.r(3), (75, mc.cy + 3), (75, st.cy), st.l()])
    d.arrow([mc.r(-3), (75, mc.cy - 3), (75, te.cy), te.l()])
    d.text(76.2, (mc.cy + 3 + st.cy) / 2, "all 8\ncrops", size=T_SMALL - 0.3, color="muted", ha="left")
    d.text(76.2, (mc.cy - 3 + te.cy) / 2, "2 global\ncrops", size=T_SMALL - 0.3, color="muted", ha="left")
    h1 = d.box(131, 57, 21, 12, "DINO head", "student, τ 0.1", role="wle", sub_size=T_SMALL - 0.3)
    h2 = d.box(131, 27, 21, 12, "DINO head", "EMA; centred, τ 0.04", role="neutral", sub_size=T_SMALL - 0.3)
    d.arrow([st.r(), h1.l()])
    d.arrow([te.r(), h2.l()])
    loss = d.box(162, 41, 24, 14, "Loss", "DINO cross-entropy\n+ 0.1 KoLeo", role="fusion", sub_size=T_SMALL - 0.3)
    d.arrow([h1.r(), (157, h1.cy), (157, loss.cy + 2.5), loss.l(2.5)])
    d.arrow([h2.r(), (157, h2.cy), (157, loss.cy - 2.5), loss.l(-2.5)])
    d.arrow([(loss.cx, loss.y + loss.h), (loss.cx, 76), (st.cx + 8, 76), (st.cx + 8, st.y + st.h)], color="muted",
            dashed=True, lw=0.6, label="gradients (student only)", at=1, side=1, loff=0.6)
    d.arrow([te.b(), (te.cx, 14.5)], color="muted")
    d.box(62, 3, 108, 11.5, "Teacher backbone → WLE tower of the two-tower model",
          "hkv_dinov2_vitl14: HyperKvasir.  hkvrc_dinov2_vitl14: continues it on HyperKvasir + REAL-Colon.\n"
          "Frozen heads in 59; partly fine-tuned in 34 (last 4 blocks), like GutCore.",
          role="wle", sub_size=T_SMALL - 0.3)
    d.save("open_pretraining", theme)


def main():
    for theme in ("light", "dark"):
        for draw in (two_tower, fusion_variants, detectors, box_free, open_pretraining):
            draw(theme)
    print(f"wrote {len(list(OUT.glob('arch_*')))} files to {OUT}")


if __name__ == "__main__":
    main()
