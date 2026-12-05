"""Builds slides.pdf (16:9) from results/metrics.json and results/figures/*.png.

Usage, from the repository root: python make_slides.py .
"""
import json, sys, textwrap
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["text.parse_math"] = False   # "$" is a dollar sign here, not math
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(sys.argv[1])
M = json.loads((ROOT / "results/metrics.json").read_text())
FIG = ROOT / "results/figures"
INK, MUTED, ACCENT = "#1f2933", "#52606d", "#4c78a8"
W, H = 13.333, 7.5

def slide(pdf, title, kicker=None):
    fig = plt.figure(figsize=(W, H))
    fig.text(0.05, 0.93, title, fontsize=26, weight="bold", color=INK, va="top")
    if kicker:
        fig.text(0.05, 0.855, kicker, fontsize=14, color=MUTED, va="top")
    fig.text(0.95, 0.03, "COMP 333 · NYC Taxi Fare Prediction", fontsize=9, color=MUTED, ha="right")
    return fig

def bullets(fig, items, x=0.06, y=0.78, size=15, width=70, gap=0.065):
    for it in items:
        lines = textwrap.wrap(it, width)
        fig.text(x, y, "•  " + lines[0], fontsize=size, color=INK, va="top")
        for ln in lines[1:]:
            y -= gap * 0.62; fig.text(x + 0.018, y, ln, fontsize=size, color=INK, va="top")
        y -= gap
    return y

def table(fig, rows, header, box, col_w=None, size=12):
    ax = fig.add_axes(box); ax.axis("off")
    t = ax.table(cellText=rows, colLabels=header, loc="upper left", cellLoc="left", colLoc="left",
                 colWidths=col_w)
    t.auto_set_font_size(False); t.set_fontsize(size); t.scale(1, 1.7)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#d9e2ec")
        if r == 0: cell.set_text_props(weight="bold", color="white"); cell.set_facecolor(ACCENT)
    return t

def image(fig, path, box):
    ax = fig.add_axes(box); ax.imshow(mpimg.imread(path)); ax.axis("off")

money = lambda v: f"${v:,.3f}"
imp = M["improvement"]; comp = M["model_comparison"]; ft = M["final_test"]
best = comp[0]; base = imp[0]["test_RMSE"]
direct = M["direct_llm_prediction"]; tc = M["time_based_check"]; fs = M["feature_selection"]

with PdfPages(ROOT / "slides.pdf") as pdf:
    # 1 Title
    fig = plt.figure(figsize=(W, H))
    fig.text(0.06, 0.62, "Predicting NYC Yellow Taxi Fares", fontsize=40, weight="bold", color=INK)
    fig.text(0.06, 0.53, "An LLM-assisted machine learning pipeline · November 2025 trips",
             fontsize=20, color=MUTED)
    fig.text(0.06, 0.36, "COMP 333 Data Analytics · Concordia University · Fall 2026", fontsize=15, color=INK)
    fig.text(0.06, 0.29, "Bangxian Zhang · Diego Chidiac · Mamadou Camara · Adam Sleiman · "
             "Brandon Hakong · Yassin Khanji", fontsize=13, color=MUTED)
    pdf.savefig(fig); plt.close(fig)

    # 2 Task and data
    fig = slide(pdf, "Task and data", "Regression on fare_amount (USD), evaluated with RMSE on one fixed test set")
    table(fig, [["Yellow taxi trips, Nov 2025", "NYC TLC", "4,181,444 rows, 20 columns"],
                ["Taxi zone lookup", "NYC TLC", "265 zones"],
                ["Hourly weather, Central Park", "Open-Meteo", "720 hours"],
                ["Federal holidays 2025", "U.S. OPM", "11 dates"]],
          ["Dataset", "Source", "Size"], [0.06, 0.45, 0.88, 0.32], [0.38, 0.22, 0.4], size=14)
    bullets(fig, ["Joined on pickup hour (weather), pickup date (holidays) and zone IDs, all left joins: "
                  "4,181,420 trips kept, none duplicated.",
                  "Cleaning removed 540,364 impossible trips (12.92%): non-positive fares, zero distance, "
                  "durations ≤ 0 or > 3 h, speeds > 80 mph."], y=0.36, size=14, width=110)
    pdf.savefig(fig); plt.close(fig)

    # 3 Pipeline
    fig = slide(pdf, "Pipeline", "Split first, then learn everything from the training set only")
    steps = ["Integrate", "Split\n80 / 20", "Clean", "Transform", "Select\nfeatures", "Model", "Test"]
    for i, s in enumerate(steps):
        x = 0.06 + i * 0.128
        fig.patches.append(plt.Rectangle((x, 0.52), 0.11, 0.17, transform=fig.transFigure,
                                         facecolor=ACCENT if i != 1 else "#e45756", edgecolor="none"))
        fig.text(x + 0.055, 0.605, s, ha="center", va="center", fontsize=14, color="white", weight="bold")
    sz = M["sizes"]
    bullets(fig, [f"Test set: {sz['test (cleaned)']:,} trips, drawn before cleaning and used for every number "
                  "reported.",
                  f"Validation set: {sz['validation (cleaned)']:,} trips (10% of train), used for every "
                  "choice: features, model, early stopping.",
                  f"Training set: {sz['train_sub (cleaned)']:,} trips. Fill values, scaling and one-hot "
                  "categories are fitted here only (no leakage)."], y=0.43, size=14, width=110)
    pdf.savefig(fig); plt.close(fig)

    # 4 Improvement
    fig = slide(pdf, "Improvement over the baseline",
                "Same LightGBM model for every step, so only the data preparation changes")
    image(fig, FIG / "improvement_steps.png", [0.03, 0.08, 0.55, 0.72])
    rows = [[r["step"], money(r["test_RMSE"]), f"{r['delta_vs_baseline']:+.3f}"] for r in imp]
    table(fig, rows, ["Step (cumulative)", "Test RMSE", "Δ vs baseline"], [0.58, 0.5, 0.37, 0.3],
          [0.46, 0.25, 0.29], size=13)
    fig.text(0.6, 0.36, f"Feature selection kept {fs['k_selected']} of {len(fs['gain_ranking'])} features.",
             fontsize=13, color=INK, va="top")
    pdf.savefig(fig); plt.close(fig)

    # 5 Models
    fig = slide(pdf, "Comparing model types",
                "LazyPredict screen on 20k trips, then the main candidates and FLAML AutoML on the full data")
    image(fig, FIG / "model_comparison.png", [0.02, 0.08, 0.56, 0.72])
    rows = [[r["model"], f"{r['val_RMSE']:.3f}", f"{r['test_RMSE']:.3f}", f"{r['train_seconds']:.0f}"]
            for r in comp]
    table(fig, rows, ["Model", "Val RMSE", "Test RMSE", "Seconds"], [0.58, 0.2, 0.4, 0.6],
          [0.52, 0.16, 0.16, 0.16], size=11)
    pdf.savefig(fig); plt.close(fig)

    # 6 Final model
    fig = slide(pdf, f"Final model: {best['model']}",
                f"Test RMSE {money(ft['test_RMSE'])} vs baseline {money(base)} · "
                f"MAE {money(ft['test_MAE'])} · R² {ft['test_R2']:.3f}")
    image(fig, FIG / "final_model_test.png", [0.03, 0.12, 0.94, 0.68])
    pdf.savefig(fig); plt.close(fig)

    # 7 Errors and robustness
    fig = slide(pdf, "Where it errs, and does it hold up later in the month?")
    seg = M["error_by_segment"]["distance_band"]
    rows = [[r["distance_band"], f"{r['trips']:,}", f"{r['mean_fare']:.2f}", f"{r['RMSE']:.2f}"] for r in seg]
    table(fig, rows, ["Distance", "Trips", "Mean fare", "RMSE"], [0.05, 0.42, 0.45, 0.4],
          [0.3, 0.25, 0.22, 0.22], size=13)
    air = {str(r["is_airport_trip"]): r for r in M["error_by_segment"]["is_airport_trip"]}
    bullets(fig, [f"Airport trips: RMSE {air['1']['RMSE']:.2f} vs {air['0']['RMSE']:.2f} for other trips. "
                  "Airport fares mix flat rates, negotiated prices and long meters.",
                  f"Trained before Nov 24, tested on Nov 24 to 30 (Thanksgiving week): RMSE "
                  f"{tc['test_RMSE_last_week']:.3f} vs {tc['random_split_RMSE_same_rows']:.3f} with the random "
                  "split on the same trips.",
                  f"Train RMSE {ft['train_RMSE_500k_sample']:.3f} vs test {ft['test_RMSE']:.3f}: "
                  "only a small gap."], x=0.55, y=0.78, size=13, width=52)
    pdf.savefig(fig); plt.close(fig)

    # 8 Direct LLM prediction
    fig = slide(pdf, "Trained pipeline vs direct LLM prediction", "The same 30 test trips, fares hidden from the LLM")
    names = {"baseline_model": "Baseline model", "final_pipeline": "Final trained pipeline",
             "claude_direct": "Claude, direct prediction"}
    rows = [[names[k], f"{v['rows_scored']}", "pending" if v["RMSE"] is None else money(v["RMSE"])]
            for k, v in direct.items()]
    table(fig, rows, ["Method", "Trips scored", "RMSE"], [0.06, 0.45, 0.6, 0.3], [0.55, 0.2, 0.25], size=14)
    bullets(fig, ["Claude applied the NYC meter rules (base fare + per mile + per slow minute, $70 JFK flat "
                  "rate) to each trip.",
                  "The trained pipeline learns the same rules from 2.6M trips, plus the cases the rules miss "
                  "(unknown rate codes, negotiated fares)."],
            y=0.36, size=14, width=110)
    pdf.savefig(fig); plt.close(fig)

    # 9 Claude's advice vs our experiments
    fig = slide(pdf, "Claude's advice vs our experiments",
                "Claude was the only LLM; experiments and AutoML were the check (see results/comparisons.md)")
    byname = {r["model"]: r for r in comp}
    rf_v, lgb_v = byname["Random forest"]["val_RMSE"], byname["LightGBM (early stopping)"]["val_RMSE"]
    bullets(fig, ["Cleaning and transformation (Claude: keep the incomplete records, remove impossible trips, add "
                  "duration, log-transform the fare): confirmed, −0.94 and −1.33 RMSE.",
                  "Feature selection (Claude: a priority ranking): 25 of 44 features kept by gain on validation; "
                  "same RMSE, simpler model.",
                  f"Modeling (Claude: LightGBM first): partly confirmed. FLAML AutoML also picked LightGBM, but a "
                  f"random forest edged it out on validation ({rf_v:.3f} vs {lgb_v:.3f}).",
                  "Dataset awareness: described the schema correctly, but reproduced 0 of 15 hidden values in "
                  "5 real rows. It knows the rules, not the data."], size=14, width=100)
    pdf.savefig(fig); plt.close(fig)

    # 10 Conclusions
    fig = slide(pdf, "Conclusions")
    bullets(fig, [f"Final test RMSE {money(ft['test_RMSE'])}, down from {money(base)} for the baseline "
                  f"({(ft['test_RMSE'] - base) / base * 100:+.1f}%).",
                  "Cleaning (−0.94) and transformation (−1.33) give the gain; feature selection only simplifies (25 of 44 "
                  "features, same RMSE).",
                  "Tree ensembles win by far. A random forest edged out tuned LightGBM and FLAML AutoML; linear models "
                  "cannot capture flat airport fares and slow-traffic minutes.",
                  "Splitting before cleaning and scaling keeps the test set honest.",
                  "Claude was a useful adviser and knows the fare rules, but a trained model is more accurate "
                  "than asking it to predict directly."], size=15, width=95)
    pdf.savefig(fig); plt.close(fig)
print("slides.pdf written")
