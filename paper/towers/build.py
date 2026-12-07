"""Build the towers paper in both languages: its five figures (two drawings, and three charts from results/M304,
results/M308 and results/M314), then the HTML page and the PDF of each copy, with the PDF's own properties.

    models\\venv-q35\\Scripts\\python.exe paper\\towers\\build.py

paper.md is the paper in English; paper-ar.md is the same paper in Arabic, kept in step with it. (The earlier
drafts are in old-drafts\\, for the record.)
Needs: the python-markdown, matplotlib and PyMuPDF (fitz) packages (all in models\\venv-q35) and Microsoft Edge, used
headless to print each HTML page to PDF. Nothing is downloaded; the fonts are the system's (Cambria for English,
Sakkal Majalla for Arabic).
"""
import json, os, re, shutil, subprocess, sys, tempfile, time

import markdown
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(ROOT, "results", "M304")
EDGE = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"]

# the four split arms in a fixed order; colours are the validated categorical slots 1-4 (light surface)
ARMS = [("late", "#2a78d6", "o"), ("pt2", "#eb6834", "s"), ("sync", "#1baf7a", "^"), ("nolinks", "#eda100", "D")]
WORDS = {
    "en": {"font": ["Cambria", "Times New Roman", "DejaVu Serif"], "late": "late (ours)", "dense": "dense",
           "x": "training step (thousands)", "y": "gap to dense (%)", "file": "fig_gap.svg"},
    "ar": {"font": ["Sakkal Majalla", "Segoe UI", "DejaVu Sans"], "late": "late (تصميمنا)", "dense": "العادي",
           "x": "جولة التدريب (بالآلاف)", "y": "الفرق عن النموذج العادي (%)", "file": "fig_gap_ar.svg"},
}


def curve(arm):
    with open(os.path.join(RES, f"{arm}-s0", "result.json"), encoding="utf-8") as f:
        return {c["step"]: c["valid_part"] for c in json.load(f)["curve"]}


def figure(lang):
    w = WORDS[lang]
    plt.rcParams.update({"font.family": w["font"], "font.size": 9 if lang == "en" else 11,
                         "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#555555", "axes.linewidth": 0.6, "xtick.color": "#333333",
                         "ytick.color": "#333333", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "axes.unicode_minus": False})
    fs = 8.5 if lang == "en" else 10.5
    d = curve("dense")
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    ax.axhline(0, color="#777777", lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.text(20.4, 0, w["dense"], va="center", ha="left", fontsize=fs, color="#333333")
    ax.grid(axis="y", color="#e4e4e4", lw=0.5, zorder=0)
    ends = []
    for arm, col, mk in ARMS:
        label = w["late"] if arm == "late" else arm
        c = curve(arm); steps = sorted(c)
        x = [s / 1000 for s in steps]; y = [100 * (c[s] / d[s] - 1) for s in steps]
        ax.plot(x, y, color=col, lw=1.5, marker=mk, ms=3.2, mew=0, zorder=3, label=label)
        ends.append([y[-1], label])
    ends.sort()
    for i in range(1, len(ends)):                                   # keep the end labels at least 0.42 points apart
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.42)
    for yv, label in ends:
        ax.text(20.4, yv, label, va="center", ha="left", fontsize=fs, color="#222222")
    ax.set_xlim(0.5, 20.3); ax.set_xticks([1, 4, 8, 12, 16, 20])
    ax.set_xlabel(w["x"]); ax.set_ylabel(w["y"])
    ax.legend(frameon=False, fontsize=fs - 0.5, loc="upper right", ncol=2)
    fig.subplots_adjust(left=0.1, right=0.83, bottom=0.17, top=0.97)
    out = os.path.join(HERE, w["file"])
    fig.savefig(out); plt.close(fig)
    return out


M308 = os.path.join(ROOT, "results", "M308")
PWORDS = {
    "en": {"x": "median ms per token, two machines in different homes", "y": "gap to dense (%)", "file": "fig_pareto.svg",
           "one": "one machine", "two": "two machines", "dense": "dense, split by layers", "dense1": "dense",
           "late1": "late"},
    "ar": {"x": "الوسيط بالمللي ثانية لكل رمز، جهازان في بيتين", "y": "الفرق عن النموذج العادي (%)",
           "file": "fig_pareto_ar.svg", "one": "جهاز واحد", "two": "جهازان", "dense": "العادي مقسَّمًا بالطبقات",
           "dense1": "العادي", "late1": "late"},
}


def pooled_median(arm, wire):
    """the median of every token's time over the three runs of one way of running (M308's raw.jsonl)"""
    t = []
    with open(os.path.join(M308, "raw.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["arm"] == arm and r["wire"] == wire:
                t += r["token_ms"]
    t.sort(); k = (len(t) - 1) / 2
    return (t[int(k)] + t[min(int(k) + 1, len(t) - 1)]) / 2


def mean_test(arm):
    v = [json.load(open(os.path.join(RES, f"{arm}-s{s}", "result.json"), encoding="utf-8"))["test_bpc"]
         for s in (0, 1) if os.path.exists(os.path.join(RES, f"{arm}-s{s}", "result.json"))]
    return sum(v) / len(v)


def figure_pareto(lang):
    """Figure 2: quality against speed. The gap is the mean test bits per byte of the two runs against the dense
    model's (towers without links: one run); the time is M308's pooled median on two machines in different homes,
    and, as hollow marks, the same models whole on one machine (M308's 'alone_here' medians)."""
    w = PWORDS[lang]
    plt.rcParams.update({"font.family": WORDS[lang]["font"], "font.size": 9 if lang == "en" else 11})
    fs = 8.5 if lang == "en" else 10.5
    def gap(arm):                                                   # an arm with one run is set against the dense model's same run
        one = not os.path.exists(os.path.join(RES, f"{arm}-s1", "result.json"))
        d = json.load(open(os.path.join(RES, "dense-s0", "result.json"), encoding="utf-8"))["test_bpc"] if one else mean_test("dense")
        return 100 * (mean_test(arm) / d - 1)
    alone = json.loads(open(os.path.join(M308, "runs.jsonl"), encoding="utf-8").read())["alone_here"]
    col = dict((a, c) for a, c, _ in ARMS); mk = dict((a, m) for a, _, m in ARMS)
    pts = [("late", "q4", "late q4"), ("late", "f32", "late 32-bit"), ("nolinks", "q8", "nolinks q8"),
           ("pt2", "f16", "pt2"), ("sync", "q8", "sync")]
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    ax.grid(color="#e4e4e4", lw=0.5, zorder=0)
    for arm, wire, label in pts:
        x, y = pooled_median(arm, wire), gap(arm)
        ax.plot([x], [y], marker=mk[arm], color=col[arm], ms=6, mew=0, ls="none", zorder=3)
        off, ha = ((0, 8), "center") if (arm, wire) == ("late", "q4") else ((5, 4), "left")   # q4 and 32-bit sit side by side
        ax.annotate(label, (x, y), xytext=off, textcoords="offset points", fontsize=fs, color="#222222", ha=ha)
    x = pooled_median("dense", "f16")
    ax.plot([x], [0], marker="o", color="#555555", ms=6, mew=0, ls="none", zorder=3)
    ax.annotate(w["dense"], (x, 0), xytext=(5, 4), textcoords="offset points", fontsize=fs, color="#222222")
    for arm, y, label in (("dense", 0.0, w["dense1"]), ("late", gap("late"), w["late1"])):
        x = alone[arm + "{}"]["token_ms"]["median"]
        ax.plot([x], [y], marker="o", mfc="none", mec="#555555", ms=6, mew=1.0, ls="none", zorder=3)
        ax.annotate(label + " (" + w["one"] + ")", (x, y), xytext=(5, -10), textcoords="offset points", fontsize=fs - 0.5,
                    color="#555555")
    ax.set_xscale("log"); ax.set_xlim(5, 130); ax.set_ylim(-0.6, 6.0)
    ax.set_xticks([5, 10, 20, 40, 80]); ax.set_xticklabels(["5", "10", "20", "40", "80"])
    ax.set_xlabel(w["x"]); ax.set_ylabel(w["y"])
    fig.subplots_adjust(left=0.1, right=0.97, bottom=0.17, top=0.97)
    out = os.path.join(HERE, w["file"])
    fig.savefig(out); plt.close(fig)
    return out


SWORDS = {
    "en": {"font": ["Cambria", "Times New Roman", "DejaVu Serif"], "fs": 8.5,
           "a": "(a) Split by layers: the machines work one after another",
           "b": "(b) Towers: the machines work at the same time",
           "m": "machine", "lay": "layers {a}-{b}", "tow": "tower", "tok": "chosen byte goes back",
           "share": "every machine adds the output shares and chooses the same next byte",
           "link": "links, used one token later", "state": "hidden state", "file": "fig_towers.svg"},
    "ar": {"font": ["Sakkal Majalla", "Segoe UI", "DejaVu Sans"], "fs": 10.5,
           "a": "(أ) التقسيم بالطبقات: الأجهزة تعمل واحدًا بعد الآخر",
           "b": "(ب) الأعمدة: الأجهزة تعمل في الوقت نفسه",
           "m": "جهاز", "lay": "الطبقات من {a} إلى {b}", "tow": "عمود", "tok": "يعود البايت المختار",
           "share": "كل جهاز يجمع أنصبة المخرج ويختار البايت التالي نفسه",
           "link": "وصلات، تُستعمل في الرمز التالي", "state": "الحالة الداخلية", "file": "fig_towers_ar.svg"},
}


def figure_towers(lang):
    """Figure 1: the idea. (a) a model split by layers over two machines; (b) four towers on four machines."""
    from matplotlib.patches import FancyArrowPatch, Rectangle
    w = SWORDS[lang]; fs = w["fs"]
    plt.rcParams.update({"font.family": w["font"], "font.size": fs + 0.5})
    if lang == "ar":                                                # right to left: (a) on the right
        fig, (b, a) = plt.subplots(1, 2, figsize=(6.6, 2.9), gridspec_kw={"width_ratios": [1.25, 1]})
    else:
        fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.9), gridspec_kw={"width_ratios": [1, 1.25]})
    for ax in (a, b):
        ax.set_xlim(0, 10); ax.set_ylim(-0.9, 10); ax.axis("off")
    lay = "#c9d7ea"; tw = "#2a78d6"; ink = "#222222"; grey = "#666666"
    # (a) two machines, six layers each, one after the other
    for k, (x0, l0) in enumerate(((1.0, 1), (5.6, 7))):
        a.add_patch(Rectangle((x0 - 0.35, 1.1), 3.1, 6.9, fill=False, ec=grey, lw=0.8, ls=(0, (3, 2))))
        a.text(x0 + 1.2, 8.35, f"{w['m']} {k + 1}", ha="center", fontsize=fs, color=ink)
        for i in range(6):
            a.add_patch(Rectangle((x0, 1.4 + i * 1.05), 2.4, 0.85, color=lay, ec="#8aa5c8", lw=0.6))
        a.text(x0 + 1.2, 0.55, w["lay"].format(a=l0, b=l0 + 5), ha="center", fontsize=fs - 0.5, color=grey)
    a.add_patch(FancyArrowPatch((3.5, 7.3), (5.5, 7.3), arrowstyle="-|>", mutation_scale=9, color=ink, lw=0.9,
                                connectionstyle="arc3,rad=-0.25"))
    a.text(4.5, 8.6 if lang == "en" else 8.7, w["state"], ha="center", fontsize=fs - 0.5, color=ink)
    a.add_patch(FancyArrowPatch((5.5, 1.6), (3.5, 1.6), arrowstyle="-|>", mutation_scale=9, color="#b3261e", lw=0.9,
                                connectionstyle="arc3,rad=-0.25"))
    a.text(4.5, -0.45, w["tok"], ha="center", fontsize=fs - 0.5, color="#b3261e")
    a.set_title(w["a"], fontsize=fs, loc="center", pad=16)
    # (b) four machines, one tower each: full height, narrow; links between them; outputs added on every machine
    xs = [0.9, 3.15, 5.4, 7.65]
    for k, x0 in enumerate(xs):
        b.add_patch(Rectangle((x0 - 0.35, 1.1), 1.4, 6.9, fill=False, ec=grey, lw=0.8, ls=(0, (3, 2))))
        b.text(x0 + 0.35, 8.35, f"{w['m']} {k + 1}", ha="center", fontsize=fs, color=ink)
        for i in range(12):
            b.add_patch(Rectangle((x0, 1.4 + i * 0.525), 0.7, 0.42, color=tw, alpha=0.85, lw=0))
        b.text(x0 + 0.35, 0.55, f"{w['tow']} {k + 1}", ha="center", fontsize=fs - 0.5, color=grey)
    for k in range(3):                                              # links both ways between neighbours (every tower
        for yl in (2.5, 5.6):                                       # sends to every other; two layers drawn)
            b.add_patch(FancyArrowPatch((xs[k] + 0.75, yl), (xs[k + 1] - 0.05, yl + 0.5), arrowstyle="-|>",
                                        mutation_scale=7, color="#eb6834", lw=0.8))
            b.add_patch(FancyArrowPatch((xs[k + 1] - 0.05, yl + 1.0), (xs[k] + 0.75, yl + 1.5), arrowstyle="-|>",
                                        mutation_scale=7, color="#eb6834", lw=0.8))
    b.text(5.0, 9.2, w["share"], ha="center", fontsize=fs - 0.5, color=ink)
    b.text(5.0, -0.45, w["link"], ha="center", fontsize=fs - 0.5, color="#eb6834")
    b.set_title(w["b"], fontsize=fs, loc="center", pad=16)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.06, top=0.86, wspace=0.08)
    out = os.path.join(HERE, w["file"]); fig.savefig(out); plt.close(fig)
    return out


TWORDS = {
    "en": {"x": "time within one token (ms)", "rows": ["split by layers", "towers (ours)", "tracks joined\nevery 2 layers"],
           "m": ["A", "B"], "comp": "compute", "net": "one-way trip", "file": "fig_timeline.svg", "ms": "ms",
           "note": "illustrative: 6 ms of compute\nper token in all, 5 ms one way"},
    "ar": {"x": "الزمن داخل رمز واحد (مللي ثانية)", "rows": ["التقسيم بالطبقات", "الأعمدة (تصميمنا)", "مسارات تُجمع\nكل طبقتين"],
           "m": ["أ", "ب"], "comp": "حساب", "net": "رحلة في اتجاه واحد", "file": "fig_timeline_ar.svg", "ms": "مللي ثانية",
           "note": "للتوضيح: 6 مللي ثوانٍ من الحساب\nلكل رمز، و5 في اتجاه واحد"},
}


def figure_timeline(lang):
    """Figure 2: one token's time on two machines, for three ways of splitting the same model (an illustration of
    Section 3.3's cost model: compute 6 ms in all, a 5 ms one-way trip)."""
    from matplotlib.patches import FancyArrowPatch, Rectangle
    w = TWORDS[lang]; fs = 8.5 if lang == "en" else 10.5
    plt.rcParams.update({"font.family": WORDS[lang]["font"], "font.size": fs + 0.5})
    C, D = 6.0, 5.0; comp = "#2a78d6"; net = "#eb6834"
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    lanes = {}; y = 0
    for r in range(3):
        for m in range(2):
            lanes[(r, m)] = y; y += 1
        y += 0.8
    def bar(r, m, t0, dt):
        ax.add_patch(Rectangle((t0, lanes[(r, m)] - 0.32), dt, 0.64, color=comp, lw=0))
    def trip(r, m0, m1, t0):
        ax.add_patch(FancyArrowPatch((t0, lanes[(r, m0)]), (t0 + D, lanes[(r, m1)]), arrowstyle="-|>",
                                     mutation_scale=7, color=net, lw=0.9))
    ends = []
    # split by layers: A computes half, sends, B computes half, sends the byte back
    bar(0, 0, 0, C / 2); trip(0, 0, 1, C / 2); bar(0, 1, C / 2 + D, C / 2); trip(0, 1, 0, C + D); ends.append(C + 2 * D)
    # towers: both compute at once, one exchange
    bar(1, 0, 0, C / 2); bar(1, 1, 0, C / 2); trip(1, 0, 1, C / 2); trip(1, 1, 0, C / 2); ends.append(C / 2 + D)
    # tracks joined every two layers: six exchanges inside the token
    t = 0.0
    for j in range(6):
        bar(2, 0, t, C / 12); bar(2, 1, t, C / 12); t += C / 12
        trip(2, 0, 1, t); trip(2, 1, 0, t); t += D
    ends.append(t)
    for r, e in enumerate(ends):
        yy = (lanes[(r, 0)] + lanes[(r, 1)]) / 2
        ax.plot([e, e], [lanes[(r, 0)] - 0.45, lanes[(r, 1)] + 0.45], color="#222222", lw=0.9)
        ax.text(e + 0.5, yy, f"{e:.0f} {w['ms']}", va="center", fontsize=fs, color="#222222")
    ticks, labels = [], []
    for (r, m), yv in lanes.items():
        ticks.append(yv); labels.append(f"{w['m'][m]}")
    ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=fs - 0.5)
    for r in range(3):
        ax.text(-2.2, (lanes[(r, 0)] + lanes[(r, 1)]) / 2, w["rows"][r], ha="right", va="center", fontsize=fs)
    ax.set_xlim(0, 40); ax.set_ylim(y - 0.4, -0.7); ax.set_xlabel(w["x"])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.add_patch(Rectangle((26.5, 0.55), 1.2, 0.5, color=comp, lw=0)); ax.text(28.1, 0.8, w["comp"], va="center", fontsize=fs - 0.5)
    ax.add_patch(FancyArrowPatch((26.5, 1.75), (27.7, 1.75), arrowstyle="-|>", mutation_scale=7, color=net, lw=0.9))
    ax.text(28.1, 1.75, w["net"], va="center", fontsize=fs - 0.5)
    ax.text(26.5, 2.75, w["note"], ha="left", va="center", fontsize=fs - 1.5, color="#666666", wrap=True)
    fig.subplots_adjust(left=0.25, right=0.98, bottom=0.17, top=0.97)
    out = os.path.join(HERE, w["file"]); fig.savefig(out); plt.close(fig)
    return out


FWORDS = {
    "en": {"y": "cost against no fault (%)", "groups": ["one tower always stale", "one tower failed"],
           "no": "trained without faults", "yes": "trained with mild faults (the recipe)", "run": "run", "file": "fig_faults.svg"},
    "ar": {"y": "الكلفة مقارنة بلا عطل (%)", "groups": ["عمود قديم دائمًا", "عمود متعطل"],
           "no": "دُرِّب بلا أعطال", "yes": "دُرِّب مع أعطال خفيفة (الوصفة)", "run": "تشغيلة", "file": "fig_faults_ar.svg"},
}


def figure_faults(lang):
    """Figure 5: what a stale or failed tower costs, with and without training for faults (M314's two runs of each,
    on test's first 512K bytes)."""
    w = FWORDS[lang]; fs = 8.5 if lang == "en" else 10.5
    plt.rcParams.update({"font.family": WORDS[lang]["font"], "font.size": fs + 0.5})
    rd = lambda p: json.load(open(os.path.join(ROOT, "results", p, "result.json"), encoding="utf-8"))
    late = [rd(f"M314\\late-s{s}-conds")["against_clean"] for s in (0, 1)]
    rec = [rd(f"M314\\recipe-s{s}")["conds_against_clean"] for s in (0, 1)]
    keys = ["late1", "gone"]
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    ax.grid(axis="y", color="#e4e4e4", lw=0.5, zorder=0)
    width = 0.18
    for g, k in enumerate(keys):
        for s in (0, 1):
            x1 = g + (s - 1.5) * width; x2 = g + (s + 0.5) * width
            ax.bar(x1, late[s][k], width * 0.92, color="#b3b3b3", zorder=3, label=w["no"] if (g, s) == (0, 0) else None)
            ax.bar(x2, rec[s][k], width * 0.92, color="#2a78d6", zorder=3, label=w["yes"] if (g, s) == (0, 0) else None)
            for x, v in ((x1, late[s][k]), (x2, rec[s][k])):
                ax.text(x, v + 1, f"{v:.1f}", ha="center", fontsize=fs - 1, color="#222222")
    ax.set_xticks(range(len(keys))); ax.set_xticklabels(w["groups"])
    ax.set_ylabel(w["y"]); ax.set_ylim(0, 72)
    ax.legend(frameon=False, fontsize=fs - 0.5, loc="upper left")
    fig.subplots_adjust(left=0.11, right=0.98, bottom=0.12, top=0.97)
    out = os.path.join(HERE, w["file"]); fig.savefig(out); plt.close(fig)
    return out


CSS = """
@page { size: A4; margin: 22mm 21mm 24mm 21mm;
  @bottom-center { content: counter(page); font-family: Cambria, 'Times New Roman', serif; font-size: 9pt; color: #555; } }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: Cambria, 'Times New Roman', serif; font-size: 10.5pt; line-height: 1.4; color: #111;
  background: #fff; text-align: justify; hyphens: auto; margin: 0; }
h1.title { font-size: 17pt; line-height: 1.25; text-align: center; font-weight: 700; margin: 0 6% 8pt; hyphens: none; }
.authors { text-align: center; font-size: 10pt; color: #333; margin-bottom: 14pt; }
.draftbox { border: 0.7pt solid #b06a5a; background: #fbf3f0; padding: 6pt 9pt; font-size: 8.8pt; line-height: 1.35;
  margin: 0 0 16pt; text-align: start; }
.draftbox p { text-indent: 0; margin: 0 0 3pt; }
.gloss { border: 0.6pt solid #9aa7b8; background: #f4f6f9; padding: 6pt 9pt; font-size: 9.2pt; line-height: 1.35;
  margin: 0 0 14pt; text-align: start; break-inside: avoid; }
.gloss p { text-indent: 0; margin: 0 0 3pt; }
.gloss ul { margin: 2pt 0 0; }
.abstract { margin: 0 7% 14pt; font-size: 9.8pt; }
.abstract h2 { text-align: center; font-size: 10.5pt; margin: 0 0 4pt; }
.abstract p { text-indent: 0; }
h2 { font-size: 12pt; margin: 15pt 0 5pt; break-after: avoid; }
h3 { font-size: 10.5pt; margin: 10pt 0 3pt; break-after: avoid; }
p { margin: 0; text-indent: 1.3em; orphans: 2; widows: 2; }
h2 + p, h3 + p, .caption + p, figure + p, table + p, .eq + p, ul + p, ol + p, .draftbox p:first-child { text-indent: 0; }
ul, ol { margin: 3pt 0 4pt; padding-inline-start: 1.6em; }
li { margin: 1.5pt 0; }
.eq { text-align: center; margin: 7pt 0; position: relative; font-family: Cambria, 'Times New Roman', serif; }
.eqno { position: absolute; right: 0; }
.caption { font-size: 9pt; line-height: 1.35; margin: 10pt 4% 4pt; text-indent: 0; break-after: avoid; page-break-after: avoid; }
table { border-collapse: collapse; margin: 0 auto 10pt; font-size: 9.2pt; line-height: 1.3; break-inside: avoid; }
th { font-weight: 700; }
th, td { padding: 2.4pt 7pt; text-align: left; }
thead th { border-top: 1.1pt solid #000; border-bottom: 0.6pt solid #000; }
tbody tr:last-child td { border-bottom: 1.1pt solid #000; }
figure { margin: 10pt 0; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; }
figcaption { font-size: 9pt; line-height: 1.35; margin: 4pt 4% 0; text-align: justify; }
.chk { font-family: 'Segoe UI', Arial, sans-serif; font-size: 6.8pt; color: #b3261e; border: 0.5pt solid #e0a39c;
  border-radius: 2pt; padding: 0 2pt; vertical-align: 1pt; white-space: nowrap; }
.refs ol { font-size: 9pt; line-height: 1.35; text-align: left; padding-left: 2em; }
.refs li { margin: 2pt 0; }
code { font-family: Consolas, 'Courier New', monospace; font-size: 8.8pt; }
"""

# the Arabic copy: right to left, Sakkal Majalla (its letters run small, so the sizes are larger), no hyphens,
# table cells centred but the first column, the equations and the references left to right
CSS_AR = """
body { font-family: 'Sakkal Majalla', 'Segoe UI', Tahoma, sans-serif; font-size: 14pt; line-height: 1.5; hyphens: none; }
h1.title { font-size: 21pt; }
.authors { font-size: 12.5pt; }
.draftbox { font-size: 12pt; }
.gloss { font-size: 12.5pt; }
.abstract { font-size: 13.3pt; }
.abstract h2 { font-size: 14pt; }
h2 { font-size: 16pt; }
h3 { font-size: 14pt; }
.caption, figcaption { font-size: 12pt; }
table { font-size: 12.3pt; }
th, td { text-align: center !important; }
th:first-child, td:first-child { text-align: right !important; }
.eq { font-size: 10.5pt; }
.eq .eqno { right: auto; left: 0; }
.chk { font-size: 8pt; }
.gr { font-family: Cambria, 'Times New Roman', serif; font-size: 0.72em; }
.eq .gr { font-size: 1em; }
.refs [dir=ltr] ol { font-family: Cambria, 'Times New Roman', serif; font-size: 9pt; text-align: left; }
code { font-size: 9pt; direction: ltr; unicode-bidi: embed; }
"""


def page(name, lang):
    with open(os.path.join(HERE, name + ".md"), encoding="utf-8") as f:
        body = markdown.markdown(f.read(), extensions=["extra", "sane_lists"])
    if lang == "ar":                                                   # Sakkal Majalla's Greek letters are large
        body = body.replace("&delta;", '<span class="gr">&delta;</span>').replace("δ", '<span class="gr">δ</span>')
    import html as _h
    m = META[lang]
    head = ("<!doctype html>\n<html lang=\"%s\" dir=\"%s\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            "<meta name=\"author\" content=\"%s\"><meta name=\"description\" content=\"%s\">"
            "<meta name=\"keywords\" content=\"%s\">"
            "<title>%s</title><style>%s</style></head><body>\n"
            % (lang, "rtl" if lang == "ar" else "ltr", _h.escape(m["author"]), _h.escape(m["subject"]),
               _h.escape(m["keywords"]), _h.escape(m["title"]), CSS + (CSS_AR if lang == "ar" else "")))
    out = os.path.join(HERE, name + ".html")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(head + body + "\n</body></html>\n")
    return out


def pdf(html):
    edge = next((p for p in EDGE if os.path.exists(p)), None)
    if not edge:
        sys.exit("Microsoft Edge not found: the HTML is built, the PDF is not")
    out = html[:-5] + ".pdf"
    if os.path.exists(out):
        os.replace(out, out + ".old")                                 # the last build's PDF, kept until the new one is whole
    prof = tempfile.mkdtemp(prefix="towers-pdf-")
    try:
        url = "file:///" + html.replace("\\", "/")
        subprocess.run([edge, "--headless", "--disable-gpu", "--no-first-run", "--no-pdf-header-footer",
                        "--user-data-dir=" + prof, "--print-to-pdf=" + out, url],
                       check=True, timeout=120, capture_output=True)
        for _ in range(60):                                           # Edge may hand the printing to a child and return first
            if os.path.exists(out) and os.path.getsize(out) > 0:
                break
            time.sleep(0.5)
    finally:
        shutil.rmtree(prof, ignore_errors=True)
    if not (os.path.exists(out) and os.path.getsize(out) > 0):
        if os.path.exists(out + ".old"):
            os.replace(out + ".old", out)
        sys.exit("Edge wrote no PDF for " + os.path.basename(html) + ": the last one is kept")
    if os.path.exists(out + ".old"):
        os.remove(out + ".old")
    return out


META = {
    "en": {"title": "One Token Late: Splitting a Language Model Across Home Computers with One Network Exchange per Token",
           "author": "Mohamed Taha Mohamed Ahmed Elrazky (ORCID 0009-0007-7019-5121), MT THEMES LTD (DeepNile)",
           "subject": "Width-split transformers whose parts exchange messages once per token, for decoding across home internet connections",
           "keywords": "decentralized inference, model parallelism, transformers, latency, fault tolerance, DeepNile"},
    "ar": {"title": "متأخرة خطوة واحدة: تقسيم نموذج لغوي على حواسيب البيوت بتبادل واحد على الشبكة لكل رمز",
           "author": "محمد طه محمد احمد الرازقي (ORCID 0009-0007-7019-5121)، MT THEMES LTD (DeepNile)",
           "subject": "نموذج لغوي مقسَّم بالعرض تتبادل أجزاؤه رسالة واحدة لكل رمز، ليعمل على حواسيب في بيوت مختلفة",
           "keywords": "الاستدلال الموزَّع، تقسيم النماذج، المحوِّلات، زمن الشبكة، تحمّل الأعطال، DeepNile"},
}


def stamp(pdf_path, lang):
    """the PDF's own properties: title, author with the ORCID iD, subject and keywords"""
    import fitz
    doc = fitz.open(pdf_path)
    doc.set_metadata({**doc.metadata, **META[lang], "creator": "build.py (python-markdown, Microsoft Edge)"})
    tmp = pdf_path + ".meta"
    doc.save(tmp, garbage=3, deflate=True); doc.close()
    os.replace(tmp, pdf_path)
    return pdf_path


if __name__ == "__main__":
    for name, lang in (("paper", "en"), ("paper-ar", "ar")):
        if not os.path.exists(os.path.join(HERE, name + ".md")):
            continue
        for f in (figure_towers, figure_timeline, figure, figure_pareto, figure_faults):
            print("figure:", f(lang))
        h = page(name, lang); print("page:", h)
        print("pdf:", stamp(pdf(h), lang))
