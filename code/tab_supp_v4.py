"""Supplement Tables S11 and S12: the blocks removed from main-text Tables 4 and 5 in draft v4.

  S11  prior edge by project and estimator (old Table 4, Block B) and the spread of the prior
       edge slope, the volume term and bootstrap convergence by unit (old Block C)
  S12  prior edge within labeled groups, by project (the per-project blocks of old Table 5)

Nothing is fitted. Values are read from the checked paper tables written by tab_paper.py
(outputs/tables_paper/paper/table_4.csv, table_5.csv). One value is taken from its source file
instead: the rust without-bots interval, which the manuscript reports from the without-bots
bootstrap (outputs/round_b/full/g4/g4_summary.csv, run nobots_boot) and table_5.csv reports from
the extended-flag subgroup fit; both are given in the S12 note.

  PYTHONUTF8=1 python code/tab_supp_v4.py
Writes table_S11 / table_S12 (.csv, .md) to outputs/tables_paper/paper/ and a Word copy to
outputs/tables_paper/paper/supplement_tables_S11_S12.docx.
"""
import io
import os

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.shared import Pt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
PAPER = os.path.join(ROOT, "outputs", "tables_paper", "paper")
G4 = os.path.join(ROOT, "outputs", "round_b", "full", "g4", "g4_summary.csv")
DOCX = os.path.join(PAPER, "supplement_tables_S11_S12.docx")
PROJECTS = ["pytorch", "home-assistant", "rust", "scikit-learn"]
UNITS = ["all four projects"] + PROJECTS

t4 = pd.read_csv(os.path.join(PAPER, "table_4.csv"), dtype=str).fillna("")
t5 = pd.read_csv(os.path.join(PAPER, "table_5.csv"), dtype=str).fillna("")
g4 = pd.read_csv(G4)


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


# ---------------- S11 ----------------
b = t4[t4.block.str.startswith("B")]
est_order = list(dict.fromkeys(b.estimator))
est_order = [e for e in est_order if not e.startswith("actors")]
s11a = pd.DataFrame({"Estimator": est_order})
for p in PROJECTS:
    col = b[b.unit == p].set_index("estimator")["prior edge"]
    s11a[p] = [col.get(e, "") for e in est_order]
s11a["Estimator"] = s11a["Estimator"].str.replace("activity-interacted pooled fit (post hoc), at average activity",
                                                  "activity-interacted pooled fit (at mean activity)", regex=False)
assert s11a.loc[s11a.Estimator.str.startswith("pooled fit"), "pytorch"].iloc[0] == "0.74 [0.50, 1.26]"
assert s11a.loc[s11a.Estimator.str.startswith("random-slope"), "home-assistant"].iloc[0] == "2.81 [2.44, 3.68]"

c = t4[t4.block.str.startswith("C")]
ccols = [x for x in t4.columns if "SD of the prior edge" in x or "volume term" in x or "stopping rule" in x or x.startswith("same:")]
s11b = c[["unit"] + ccols].copy()
s11b.columns = ["Unit", "Random-slope fit: SD of prior-edge slope", "Volume-adjusted fit: SD of prior-edge slope",
                "Volume term γ on prior edge", "Converged resamples (of 200): random slope",
                "Converged resamples (of 200): volume-adjusted"]
s11b["Unit"] = pd.Categorical(s11b["Unit"], UNITS, ordered=True)
s11b = s11b.sort_values("Unit").astype(str)
for _c in s11b.columns[-2:]:
    s11b[_c] = s11b[_c].str.replace(r"\.0$", "", regex=True)
assert s11b.iloc[0, 3] == "-0.94 [-1.13, -0.79]" and len(s11b) == 5

CAP11 = ("Table S11. Prior-edge estimates by project, and the spread of the prior-edge slope, the volume "
         "term and bootstrap convergence by unit.")
NOTE11 = ("Note. Panel A reports prior-edge estimates with 95% percentile intervals from an actor bootstrap within "
          "project (B = 200); Figure 4b plots the same values. The activity-interacted pooled fit is exploratory "
          "and reports naive standard errors in parentheses. The two-stage fit uses actors with 100 or more events "
          "only. Panel B reports, for each unit, the standard deviation of the prior-edge slope across actors in "
          "the two random-slope fits, the volume term γ (the change in an actor’s expected prior-edge "
          "slope per standard deviation of log event count), and the number of bootstrap resamples that met the "
          "stopping rule. Intervals in Panel B use all 200 resamples, converged or not.")

# ---------------- S12 ----------------
row = g4[(g4.run == "nobots_boot") & (g4.unit == "rust-lang/rust") & (g4.fit == "pooled_E1") & (g4.stat == "prior_edge")].iloc[0]
rust_nb = "%.2f [%.2f, %.2f]" % (row.estimate, row.lo95, row.hi95)
assert rust_nb == "1.12 [1.05, 1.23]", rust_nb
s12 = {}
shares = {}
for p in PROJECTS:
    x = t5[t5.unit == p]
    body = x[x.block != "share of whole-unit gap"] if "share of whole-unit gap" in set(x.block) else x
    body = body[body["pooled fit [95% interval]"] != ""]
    tab = body[["row", "actors", "events", "share of events", "pooled fit [95% interval]", "random-slope fit",
                "gap (random slope minus pooled)"]].copy()
    tab.columns = ["Group", "Actors", "Events", "Event share", "Pooled fit [95% interval]", "Random-slope mean",
                   "Gap (RS − pooled)"]
    if p == "rust":
        old = tab.loc[tab.Group == "without bot accounts", "Pooled fit [95% interval]"].iloc[0]
        assert old == "1.12 [1.05, 1.24]", old
        tab.loc[tab.Group == "without bot accounts", "Pooled fit [95% interval]"] = rust_nb
    s12[p] = tab
    rest = x[x.block == "gap remaining within tiers"]
    if len(rest):
        ev = rest[rest.row.str.contains("event-weighted")].iloc[0]
        ac = rest[rest.row.str.contains("actor-weighted")].iloc[0]
        whole = tab.loc[tab.Group == "all actors", "Gap (RS − pooled)"].iloc[0]
        g = "gap (random slope minus pooled)"
        shares[p] = ("Share of whole-unit gap (%s) remaining within tiers: event-weighted %d%% (mean gap %s); "
                     "actor-weighted %d%% (%s)." % (whole, round(100 * float(ev["share of whole-unit gap"])), ev[g],
                                                    round(100 * float(ac["share of whole-unit gap"])), ac[g]))
    else:
        shares[p] = ""
assert s12["pytorch"].iloc[0]["Pooled fit [95% interval]"] == "0.74 [0.50, 1.26]"
assert len(s12["scikit-learn"]) == 2

CAP12 = "Table S12. Prior-edge slopes within labeled groups, by project: pooled fits against random-slope means."
NOTE12 = ("Note. The pooled unit is in main-text Table 5, and Figure 5 plots the values shown here. Activity "
          "tiers are terciles of activity in the history period and were not fitted in scikit-learn (32 actors). "
          "Without-bot fits exclude the flagged bot accounts and, in rust, two further automation accounts. Pooled "
          "intervals are 95% percentile intervals from 200 within-project actor resamples (185 for home-assistant tier 1, where 15 resamples could not be fitted); random-slope fits "
          "without bots and within tiers are point estimates. ‡ Fit did not meet the stopping rule. Gaps are "
          "computed from unrounded estimates. The rust without-bots interval is from the without-bots bootstrap; "
          "the same group fitted as a subgroup on the main resamples gives [1.05, 1.24]. Upper bounds near 10 to "
          "11 in tier 1 reflect near-separation in some low-event resamples.")

# ---------------- write csv / md ----------------
s11a.assign(panel="A").to_csv(os.path.join(PAPER, "table_S11_panelA.csv"), index=False, encoding="utf-8")
s11b.assign(panel="B").to_csv(os.path.join(PAPER, "table_S11_panelB.csv"), index=False, encoding="utf-8")
with io.open(os.path.join(PAPER, "table_S11.md"), "w", encoding="utf-8", newline="\n") as f:
    f.write("# %s\n\n**Panel A. Prior edge by project**\n\n%s\n\n**Panel B. Slope spread, volume term and convergence**\n\n%s\n\n%s\n"
            % (CAP11, md(s11a), md(s11b), NOTE11))
pd.concat([v.assign(project=k) for k, v in s12.items()]).to_csv(os.path.join(PAPER, "table_S12.csv"), index=False, encoding="utf-8")
with io.open(os.path.join(PAPER, "table_S12.md"), "w", encoding="utf-8", newline="\n") as f:
    f.write("# %s\n\n" % CAP12)
    for p in PROJECTS:
        f.write("**%s**\n\n%s\n\n" % (p, md(s12[p])))
        if shares[p]:
            f.write(shares[p] + "\n\n")
    f.write(NOTE12 + "\n")


# ---------------- Word copy ----------------
def add_table(doc, df):
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Table Grid"
    for j, c in enumerate(df.columns):
        t.rows[0].cells[j].text = str(c)
    for r in df.itertuples(index=False):
        cells = t.add_row().cells
        for j, v in enumerate(r):
            cells[j].text = str(v).replace("-", "−") if j else str(v)
    for r in t.rows:
        for cell in r.cells:
            for par in cell.paragraphs:
                for run in par.runs:
                    run.font.size = Pt(10)
    for cell in t.rows[0].cells:
        for par in cell.paragraphs:
            for run in par.runs:
                run.font.bold = True


def para(doc, text, bold=False, size=10):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.font.bold = bold
    return p


doc = Document()
st = doc.styles["Normal"]
st.font.name = "Times New Roman"
st.font.size = Pt(10)
sec = doc.sections[0]
sec.orientation = WD_ORIENT.LANDSCAPE
sec.page_width, sec.page_height = sec.page_height, sec.page_width
para(doc, CAP11, bold=True)
para(doc, "Panel A. Prior edge by project")
add_table(doc, s11a)
para(doc, "")
para(doc, "Panel B. Slope spread, volume term and convergence")
add_table(doc, s11b)
para(doc, NOTE11)
doc.add_page_break()
para(doc, CAP12, bold=True)
for p in PROJECTS:
    para(doc, p)
    add_table(doc, s12[p])
    para(doc, shares[p])
para(doc, NOTE12)
doc.save(DOCX)
print("wrote S11 (%d x %d; %d x %d), S12 (%s), %s" % (s11a.shape + s11b.shape + ({k: len(v) for k, v in s12.items()}, DOCX)))
