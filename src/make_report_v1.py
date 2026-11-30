"""Builds report/electricity_forecast_report.pdf from the figures and the source files."""
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.utils import ImageReader
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak,
                                Preformatted, KeepTogether)

R = "../report"
ss = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=14, spaceBefore=10, spaceAfter=6, keepWithNext=1)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=11.5, spaceBefore=8, spaceAfter=4, keepWithNext=1)
B = ParagraphStyle("b", parent=ss["BodyText"], fontSize=10, leading=14, spaceAfter=5)
CAP = ParagraphStyle("cap", parent=B, fontSize=8.5, textColor=colors.HexColor("#52514e"), spaceAfter=10)
CODE = ParagraphStyle("code", fontName="Courier", fontSize=7, leading=8.6, backColor=colors.HexColor("#f4f3ef"),
                      borderPadding=4, spaceAfter=10)


def P(t):
    return Paragraph(t, B)


def fig(path, cap, w=17):
    iw, ih = ImageReader(path).getSize()
    return KeepTogether([Image(path, w * cm, w * cm * ih / iw), Paragraph(cap, CAP)])


def table(rows, widths):
    rows = [[Paragraph(c, ParagraphStyle("tc", parent=B, fontSize=9, leading=11,
                                         fontName="Helvetica-Bold" if i == 0 else "Helvetica")) for c in r]
            for i, r in enumerate(rows)]
    t = Table(rows, colWidths=[w * cm for w in widths])
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), .8, colors.black),
                           ("LINEBELOW", (0, -1), (-1, -1), .4, colors.grey),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t


s = []
s += [Paragraph("Electricity Consumption Forecasting", ss["Title"]),
      Paragraph("Large Homework - first submission write-up (working draft)", ParagraphStyle("st", parent=B, alignment=1)),
      Paragraph("Nour Ounissi (Neptun: RSPN69) | Kaggle team: BME_EN_RSPN69_Nour | 19 November 2026",
                ParagraphStyle("st2", parent=CAP, alignment=1)),
      Spacer(1, 8)]

s += [Paragraph("1. Task", H1),
      P("The goal is to forecast the electricity consumption of anonymised, mostly non-residential consumers "
        "(companies, public institutions, municipalities). Each day has 96 quarter-hourly values. Data is grouped "
        "into 8 periods called <i>etaps</i>; every etap contains days 1-38, and within an etap the same day number "
        "is the same calendar date for every consumer. We must predict all 96 values of <b>day 40</b>. Day 39 is "
        "missing, so this is effectively a <b>two-day-ahead</b> forecast."),
      P("The metric is Mean Absolute Error (MAE), lower is better. The public leaderboard uses 50% of the test rows; "
        "the final ranking uses the other 50%. Tuning to the public score is therefore risky, so we rely on our own "
        "local validation instead.")]

s += [Paragraph("2. Data", H1),
      table([["File", "Rows", "Content"],
             ["timeseries_train.csv", "17,163,840", "rowID, name, etap, daynum (1-38), quarternum (0-95), load"],
             ["timeseries_validation.csv", "451,680", "same columns, daynum = 40, load = NaN (rows to predict)"],
             ["submission_example.csv", "451,680", "rowID, prediction"]], [4.6, 2.2, 10.2]),
      Spacer(1, 6),
      P("Key facts found during exploration:"),
      P("&bull; 652 consumers and 4,705 consumer-etap series; every series has all 38 x 96 = 3,648 values (no missing data).<br/>"
        "&bull; Load is normalised per consumer (range 0-57, mean 8.8); about 6.5% of values are exactly zero.<br/>"
        "&bull; 523 consumers appear in all 8 etaps; the rest appear in 1-7.<br/>"
        "&bull; A strong <b>weekly cycle</b>: two low days every 7 days (weekends), plus occasional extra low days "
        "(public holidays, e.g. ETAP-1 days 18-21, ETAP-5 days 29-30)."),
      fig(f"{R}/fig/weekly.png", "Figure 1. Mean load per day for two etaps. Weekends are shaded; the extra dips "
          "(ETAP-1 days 18-21, ETAP-5 days 29-30) are holidays."),
      P("Because etaps start on different weekdays, we detect the weekday of each etap automatically: for each etap we "
        "pick the offset that makes the two 'weekend' days of each week have the lowest mean load. This gives an "
        "absolute weekday feature (Sat, Sun, Mon, ...) for any day number, including day 40.")]

s += [Paragraph("3. Validation strategy", H1),
      P("We cannot score day 40 locally, so we imitate the real setting inside the training data: to evaluate a "
        "<b>target day t</b> (36, 37 or 38), the model only sees days 1..t-2 for that target, i.e. it keeps the "
        "same one-day gap as the real task. Training examples use target days 29..t-2, so no training target "
        "overlaps the validation day. Scoring three different target days gives a more stable estimate than one day.")]

s += [Paragraph("4. Baselines", H1),
      P("Simple rules give a reference point and are strong for MAE:"),
      table([["Method", "Day 36", "Day 37", "Day 38"],
             ["Value of day t-2 (most recent day)", "2.628", "2.637", "2.398"],
             ["Same weekday one week before (t-7)", "2.040", "2.342", "1.833"],
             ["Median of last 7 days", "1.971", "1.991", "1.949"],
             ["Mean of same weekday, last 3 weeks", "1.858", "1.902", "1.700"],
             ["Median of same weekday, last 3 weeks", "1.814", "1.819", "1.686"],
             ["Median of same weekday, last 4 weeks", "1.836", "1.796", "1.675"]], [8.5, 2.5, 2.5, 2.5]),
      Spacer(1, 6),
      P("The weekly pattern dominates: the most recent day is a poor forecast (it is often a different type of day), "
        "while the median of the same weekday over 3-4 weeks is best. The median beats the mean because it ignores "
        "a single unusual week (for example a holiday), which suits the absolute-error metric.")]

s += [Paragraph("5. Model: LightGBM", H1),
      P("We train one global gradient-boosted tree model (LightGBM) over all series. Each training row is one "
        "(series, target day, quarter-hour). The target is the actual load; the model uses the <b>L1 (absolute error) "
        "objective</b>, which matches MAE and makes it predict a conditional median."),
      table([["Group", "Features (all computed only from days &lt;= t-2)"],
             ["Same-weekday lags", "load at t-7, t-14, t-21, t-28 (same quarter); their median (3 and 4 weeks), mean, "
              "min, max, std; smoothed versions (average with neighbouring quarters)"],
             ["Recent days", "load at t-2 and t-3 (same quarter, plus smoothed); median of the last 7 and 14 days"],
             ["Daily level", "daily mean of day t-2, t-3, of the last same weekday and median of same weekdays; "
              "14-day mean and std; trend (last week vs the week before)"],
             ["Series profile", "overall mean, std and share of zeros in the history"],
             ["Calendar", "quarter of day (0-95); absolute weekday of the target (Section 2)"]], [3.6, 13.4]),
      Spacer(1, 6),
      P("Settings: learning rate 0.05, 127 leaves, at least 200 rows per leaf, 80% feature and 70% row sampling. "
        "Each validation run trains on 4,705 series x 96 quarters x 5-7 target days (about 2-3 million rows).")]

s += [KeepTogether([Paragraph("6. Results", H1),
                    fig(f"{R}/fig/mae.png", "Figure 2. Local validation MAE for three target days.")]),
      P("LightGBM reduces MAE by 17-20% compared with the best baseline on every validation day "
        "(1.52 / 1.51 / 1.34 vs 1.84 / 1.80 / 1.67). The number of trees was chosen with early stopping on the "
        "validation day, which can be slightly optimistic; re-running day 38 with a fixed 900 trees gives 1.343, so "
        "the effect is negligible."),
      fig(f"{R}/fig/example.png", "Figure 3. A typical series (median error) on validation day 38. The baseline is "
          "pulled off by one unusual week (night-time values, midday level); the model corrects it using recent days."),
      fig(f"{R}/fig/importance.png", "Figure 4. Feature importance (gain). The same-weekday median dominates; the "
          "model adds value by adjusting it with the recent level, trend and variability.")]

s += [Paragraph("7. Final prediction for day 40", H1),
      P("For the submission, the model is trained on all available target days 29-38 (features from days &lt;= t-2) "
        "with 900 trees. Three models with different random seeds are averaged to reduce variance, predictions are "
        "clipped at 0, and the result is written as <font face='Courier'>rowID,prediction</font>, sorted by rowID "
        "(file <font face='Courier'>submissions/sub_lgb_v1.csv</font>, 451,680 rows)."),
      P("<b>Kaggle public leaderboard score: 1.3583</b> (submitted 19 November 2026; rank 24 of 33 at submission "
        "time). This is very close to the local validation MAE (1.34-1.52), which suggests the validation setup "
        "is a reliable guide for further experiments.")]

s += [Paragraph("8. Limitations and next steps", H1),
      P("&bull; <b>Holidays.</b> If day 40 is a public holiday in some etap the forecast will be far too high. "
        "The pattern of holidays could reveal the real calendar dates of each etap.<br/>"
        "&bull; <b>Contaminated history.</b> Holidays inside days 1-38 distort the same-weekday lags; replacing them "
        "with a normal-day estimate should help.<br/>"
        "&bull; <b>Cross-etap information.</b> Most consumers appear in several etaps; a consumer's typical weekly "
        "profile from other etaps could be added as features.<br/>"
        "&bull; <b>Tuning and ensembling.</b> Hyper-parameter search, more validation days, and blending with the "
        "median baseline or other models.")]

s += [PageBreak(), Paragraph("Appendix: source code (electricity_forecast.py)", H1),
      P("The complete pipeline in one file. Run <font face='Courier'>python electricity_forecast.py</font> "
        "for validation and submission, or add <font face='Courier'>--no-val</font> to only create the submission.")]
s += [Preformatted(open("../electricity_forecast.py", encoding="utf-8").read().rstrip(), CODE, maxLineLength=118)]


def footer(c, d):
    c.setFont("Helvetica", 8)
    c.setFillColor(colors.HexColor("#52514e"))
    c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, str(d.page))


SimpleDocTemplate(f"{R}/electricity_forecast_report.pdf", pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                  topMargin=1.8 * cm, bottomMargin=1.8 * cm, title="Electricity Consumption Forecasting"
                  ).build(s, onFirstPage=footer, onLaterPages=footer)
print("ok")
