"""Builds report/electricity_forecast_report.pdf (final version) from the figures, result files and source code.
Run make_figures.py first."""
import json, numpy as np
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.utils import ImageReader
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak,
                                Preformatted, KeepTogether)

R = "../report"
LB_V1 = "1.3583"
LB_V2 = None          # fill in the public leaderboard score of submissions/sub_lgb_v2.csv once submitted
FOLDS = [33, 36, 37, 38]

base = json.load(open(f"{R}/baselines.json"))
exp = {k: json.load(open(f"{R}/exp_{k}.json")) for k in ["v1", "v2", "v2_more", "v2_more_res"]}
imp = json.load(open(f"{R}/importance.json"))
mean = lambda k: np.mean([exp[k][str(t)]["mae"] for t in FOLDS])
best_base = np.mean([base[str(t)]["Median of same weekday, last 4 weeks"] for t in FOLDS])
gain_v1 = (1 - mean("v2_more") / mean("v1")) * 100
gain_base = (1 - mean("v2_more") / best_base) * 100

ss = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=14, spaceBefore=10, spaceAfter=6, keepWithNext=1)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=11.5, spaceBefore=8, spaceAfter=4, keepWithNext=1)
B = ParagraphStyle("b", parent=ss["BodyText"], fontSize=10, leading=14, spaceAfter=5)
CAP = ParagraphStyle("cap", parent=B, fontSize=8.5, textColor=colors.HexColor("#52514e"), spaceAfter=10)
CODE = ParagraphStyle("code", fontName="Courier", fontSize=6.8, leading=8.3, backColor=colors.HexColor("#f4f3ef"),
                      borderPadding=4, spaceAfter=10)
P = lambda t: Paragraph(t, B)
f4 = lambda v: f"{v:.4f}"


def fig(path, cap, w=17):
    iw, ih = ImageReader(path).getSize()
    return KeepTogether([Image(path, w * cm, w * cm * ih / iw), Paragraph(cap, CAP)])


def table(rows, widths, bold_last=False):
    def style(i):
        bold = i == 0 or (bold_last and i == len(rows) - 1)
        return ParagraphStyle("tc", parent=B, fontSize=9, leading=11, fontName="Helvetica-Bold" if bold else "Helvetica")
    rows = [[Paragraph(str(c), style(i)) for c in r] for i, r in enumerate(rows)]
    t = Table(rows, colWidths=[w * cm for w in widths])
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), .8, colors.black),
                           ("LINEBELOW", (0, -1), (-1, -1), .4, colors.grey),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t


s = [Paragraph("Electricity Consumption Forecasting", ss["Title"]),
     Paragraph("Large Homework - final report", ParagraphStyle("st", parent=B, alignment=1)),
     Paragraph("Nour Ounissi (Neptun: RSPN69) | Kaggle team: BME_EN_RSPN69_Nour | 28 November 2026",
               ParagraphStyle("st2", parent=CAP, alignment=1)),
     Spacer(1, 4),
     table([["Summary", ""],
            ["Model", "One global LightGBM model, L1 (MAE) objective, average of 3 seeds"],
            ["Local validation (4 folds)", f"MAE {mean('v2_more'):.3f}: {gain_base:.0f}% better than the best simple "
             f"baseline ({best_base:.3f}) and {gain_v1:.1f}% better than our first model ({mean('v1'):.3f})"],
            ["Kaggle public LB", f"first model (v1): {LB_V1}; final model (v2): "
             + (LB_V2 if LB_V2 else "to be submitted")],
            ["Main ideas", "weekday and holidays detected from the data; recent days of the same type; "
             "the same consumer in other etaps; 2.6x more training days"]], [4.6, 12.4]),
     Spacer(1, 6)]

s += [Paragraph("1. Task", H1),
      P("The goal is to forecast the electricity consumption of anonymised, mostly non-residential consumers "
        "(companies, public institutions, municipalities). Each day has 96 quarter-hourly values. Data is grouped "
        "into 8 periods called <i>etaps</i>; every etap contains days 1-38, and within an etap the same day number "
        "is the same calendar date for every consumer. We must predict all 96 values of <b>day 40</b>. Day 39 is "
        "missing, so this is a <b>two-day-ahead</b> forecast."),
      P("The metric is Mean Absolute Error (MAE), lower is better. The public leaderboard uses 50% of the test rows; "
        "the final ranking uses the other 50%. Tuning to the public score is therefore risky, so all decisions are "
        "made on our own local validation. The course requires a <b>LightGBM</b> model; no external data "
        "(calendars, weather) is used.")]

s += [Paragraph("2. Data", H1),
      table([["File", "Rows", "Content"],
             ["timeseries_train.csv", "17,163,840", "rowID, name, etap, daynum (1-38), quarternum (0-95), load"],
             ["timeseries_validation.csv", "451,680", "same columns, daynum = 40, load = NaN (rows to predict)"],
             ["submission_example.csv", "451,680", "rowID, prediction"]], [4.6, 2.2, 10.2]),
      Spacer(1, 6),
      P("&bull; 652 consumers and 4,705 consumer-etap series; every series has all 38 x 96 = 3,648 values (no missing data).<br/>"
        "&bull; Load is normalised per consumer (range 0-57, mean 8.8); about 6.5% of values are exactly zero.<br/>"
        "&bull; 523 consumers appear in all 8 etaps; the rest appear in 1-7.<br/>"
        "&bull; A strong <b>weekly cycle</b>: two low days every 7 days (weekends), plus occasional extra low "
        "working days (holidays)."),
      Paragraph("2.1 Calendar inferred from the data", H2),
      P("<b>Weekday.</b> Etaps start on different weekdays. For each etap we try the 7 possible shifts and keep the "
        "one where the two 'weekend' days of every week have the lowest mean load. This gives the weekday "
        "(Sat, Sun, Mon, ...) of every day number, including day 40. Day 40 turns out to be a working day in six "
        "etaps and a weekend day in two (ETAP-1, ETAP-3)."),
      P("<b>Holidays.</b> A working day whose etap-wide mean load is below 85% of the median working-day level of "
        "that etap is marked as a holiday. This finds 7 days: ETAP-1 days 18 and 21, ETAP-4 day 30, ETAP-5 days 29-30 "
        "and ETAP-7 days 1-2. They are detected as anomalies in the training data, not looked up in a calendar."),
      fig(f"{R}/fig/weekly.png", "Figure 1. Mean load per day for two etaps. Weekends are shaded; orange points are "
          "the working days detected as holidays.")]

s += [Paragraph("3. Validation strategy", H1),
      P("We cannot score day 40 locally, so we imitate the real setting inside the training data: to evaluate a "
        "<b>target day t</b>, the model only sees days 1..t-2, i.e. it keeps the same one-day gap as the real task, "
        "and it is trained only on earlier target days (up to t-2), so the validation day is never used for "
        "training. We use four folds: t = 33 (same weekday as day 40), 36, 37 and 38, and report their average MAE. "
        "The numbers of trees and other settings were fixed in advance (no early stopping on the validation day).")]

rows = [["Method"] + [f"Day {t}" for t in FOLDS] + ["Mean"]]
for k in base["33"]:
    v = [base[str(t)][k] for t in FOLDS]
    rows.append([k] + [f"{x:.3f}" for x in v] + [f"{np.mean(v):.3f}"])
s += [Paragraph("4. Baselines", H1),
      P("Simple rules give a reference point (a <i>baseline</i>): a model is only useful if it beats them."),
      table(rows, [7.3, 1.9, 1.9, 1.9, 1.9, 2.1]), Spacer(1, 6),
      P("The weekly pattern dominates: the most recent day is a poor forecast (often a different type of day), "
        "while the median of the same weekday over 4 weeks is strong. The median beats the mean because it ignores "
        "a single unusual week, which suits the absolute-error metric. The last two rows use the holiday "
        "detection of Section 2.1. Removing holidays from the weekly median alone does not help (the median "
        "already ignores one bad week, and the replacement comes from 5 weeks back). The 'same type' rule "
        "(recent clean working days for a working-day target) is the best simple rule by far and became the "
        "most important input of the final model.")]

s += [Paragraph("5. Model: global LightGBM", H1),
      P("We train <b>one</b> gradient-boosted tree model (LightGBM) over all series. Each training row is one "
        "(series, target day, quarter-hour); the target is the actual load. The <b>L1 (absolute error) "
        "objective</b> matches the MAE metric and makes the model predict a conditional median. All features of "
        "target day t are computed only from days &lt;= t-2."),
      table([["Group", "Features", "Version"],
             ["Same-weekday lags", "load at t-7, t-14, t-21, t-28 (same quarter); their median (3 and 4 weeks), mean, "
              "min, max, std; smoothed versions (average with neighbouring quarters)", "v1"],
             ["Recent days", "load at t-2 and t-3 (plus smoothed); median of the last 7 and 14 days", "v1"],
             ["Daily level", "daily mean of t-2, t-3, of the last same weekday and of the median same weekday; "
              "14-day mean and std; trend (last week vs the week before)", "v1"],
             ["Series profile", "overall mean, std and share of zeros in the history", "v1"],
             ["Calendar", "quarter of day (0-95); weekday of the target (Section 2.1)", "v1"],
             ["Holiday-aware lags", "same-weekday median/mean with holidays removed (looks back up to 5 weeks); "
              "number of holidays among the lags; whether t-2 was a holiday; working-day flag", "v2"],
             ["Same day type", "the last, median of last 5 and of last 10 clean days of the same type (any working "
              "day for a working-day target, the same weekend day otherwise), smoothed; their daily level", "v2"],
             ["Cross-etap", "the consumer's median curve for the target weekday in its other etaps; their level; "
              "ratio of the current level to it; number of other etaps", "v2"]], [3.4, 12.0, 1.6]),
      Spacer(1, 6),
      P("Settings: learning rate 0.08, 600 trees in the validation runs and 700 in the final model (which has "
        "more training days), 127 leaves, at least 200 rows per leaf, 80% feature and 70% row "
        "sampling. In v1 the training target days were 29..t-2 (all four weekly lags exist). In v2 they start at day "
        "16; missing lags are left as NaN, which LightGBM handles natively. This gives 2.6x more training rows "
        "(about 9.5 million for fold 38).")]

exp_rows = [["Experiment"] + [f"Day {t}" for t in FOLDS] + ["Mean"]]
names = {"v1": "v1: first model (targets 29+)", "v2": "v2 features (targets 29+)",
         "v2_more_res": "v2, targets 16+, predict residual", "v2_more": "v2 features, targets 16+ (final)"}
for k in ["v1", "v2", "v2_more_res", "v2_more"]:
    v = [exp[k][str(t)]["mae"] for t in FOLDS]
    exp_rows.append([names[k]] + [f"{x:.4f}" for x in v] + [f"{np.mean(v):.4f}"])
s += [Paragraph("6. Experiments and results", H1),
      P("Every change was kept only if it lowered the mean validation MAE:"),
      table(exp_rows, [6.7, 1.95, 1.95, 1.95, 1.95, 2.5], bold_last=True), Spacer(1, 6),
      P(f"The new features improve all four folds ({mean('v1'):.3f} to {mean('v2'):.3f}); the extra training days "
        f"improve them again ({mean('v2_more'):.3f}), with the largest gain on day 33, which had only 3 training "
        f"days in v1. Predicting the residual over the same-weekday median instead of the load itself gives the "
        f"same accuracy ({mean('v2_more_res'):.4f}), so we keep the simpler direct target."),
      fig(f"{R}/fig/mae.png", "Figure 2. Validation MAE per fold: two baselines, the first model and the final model."),
      fig(f"{R}/fig/example.png", "Figure 3. The series with the median model error on validation day 38. The "
          "model follows the night base load and the morning peak, but misses the short afternoon spike, which "
          "did not appear in the recent history; on this particular series the baseline happens to be slightly "
          "better. Averaged over all series the model is 23% better than this baseline (1.285 vs 1.675)."),
      fig(f"{R}/fig/importance.png", "Figure 4. Feature importance (share of total gain) of the day-38 backtest "
          "model. The recent clean days of the same type (type_med5 and its smoothed version) dominate: they "
          "describe the current behaviour of the consumer better than lags taken from up to 4 weeks ago. The "
          "same-weekday statistics and the cross-etap profile then refine it.")]

s += [Paragraph("7. Final prediction for day 40", H1),
      P("The final model is trained on all target days 16-38 (about 10.4 million rows) with the settings above. "
        "Three models with different random seeds are averaged to reduce variance, predictions are clipped at 0 "
        "(load cannot be negative), joined to the rowIDs of <font face='Courier'>timeseries_validation.csv</font> "
        "and written as <font face='Courier'>rowID,prediction</font>, sorted by rowID, without an index column "
        "(<font face='Courier'>submissions/submission.csv</font>, 451,680 rows)."),
      P(f"The first model scored <b>{LB_V1}</b> on the public leaderboard, close to its local validation, so the "
        f"validation is a reliable guide. "
        + (f"The final model scored <b>{LB_V2}</b>." if LB_V2 else
           f"Based on the {gain_v1:.1f}% local improvement, the final model is expected to score about "
           f"{float(LB_V1) * mean('v2_more') / mean('v1'):.2f}."))]

s += [Paragraph("8. Limitations", H1),
      P("&bull; <b>Holiday on day 40.</b> If day 40 is a holiday in some etap, the forecast will be too high; with "
        "day 39 missing and no external calendar this cannot be known in advance.<br/>"
        "&bull; <b>Holiday threshold.</b> The 85% rule is simple; partial holidays or holidays that only affect some "
        "consumers are not detected.<br/>"
        "&bull; <b>Individual anomalies.</b> A single consumer can have its own unusual days (closure, outage); these "
        "are handled only by the robust medians.<br/>"
        "&bull; <b>Tuning.</b> The hyper-parameters were chosen by hand; a systematic search could add a little.")]

s += [PageBreak(), Paragraph("Appendix: source code (electricity_forecast.py)", H1),
      P("The complete pipeline in one file. <font face='Courier'>python electricity_forecast.py</font> creates the "
        "submission; add <font face='Courier'>--val</font> to run the four validation folds first.")]
s += [Preformatted(open("../electricity_forecast.py", encoding="utf-8").read().rstrip(), CODE, maxLineLength=120)]


def footer(c, d):
    c.setFont("Helvetica", 8)
    c.setFillColor(colors.HexColor("#52514e"))
    c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, str(d.page))


SimpleDocTemplate(f"{R}/electricity_forecast_report.pdf", pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                  topMargin=1.8 * cm, bottomMargin=1.8 * cm, title="Electricity Consumption Forecasting"
                  ).build(s, onFirstPage=footer, onLaterPages=footer)
print("ok")
