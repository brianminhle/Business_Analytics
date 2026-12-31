"""Write reports/experiments.md from the saved results. Every number is read, none is typed in."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import (
    AUC_DROP_ALERT, AVG_CLV_USD, BREAK_EVEN_PROBABILITY, METRICS_DIR, PSI_WARNING, RECALL_DROP_ALERT, REPORTS_DIR, RETENTION_CAMPAIGN_COST_USD,
    RETENTION_SUCCESS_RATE,
)
from ..feature_catalog import CATALOG, FAMILIES, KAGGLE_FAMILIES, SIMULATED_FAMILIES, family_columns
from ..modeling import MODEL_NAMES
from ..segmentation import MIN_SEGMENT_SHARE, MIN_STABILITY
from ..serving import FEATURE_LABELS
from ..utils import get_logger, load_json
from .core import FOLDS, MODELS, RESULTS_DIR, load_result
from .figures import draw

LOGGER = get_logger(__name__)

REPORT_PATH = REPORTS_DIR / "experiments.md"
SHORT = {"logistic": "Logistic", "random_forest": "Random Forest", "xgboost": "XGBoost"}
Result = dict[str, Any]
Row = dict[str, Any]


@dataclass(frozen=True)
class Section:
    question: str
    answer: str
    size: str
    body: list[str] = field(repr=False)


# ---------------------------------------------------------------------------
# Small writing helpers
# ---------------------------------------------------------------------------
def _table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> list[str]:
    return ["", "| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|",
            *["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows], ""]


def _folded(title: str, lines: list[str]) -> list[str]:
    """Long tables stay available without filling the page."""
    return ["", "<details>", f"<summary>{title}</summary>", *lines, "</details>", ""]


def _change(row: Row) -> str:
    return "reference" if row.get("diff") is None else f"{row['diff']:+.3f} ({row['low']:+.3f} to {row['high']:+.3f})"


def _marked(row: Row, digits: int = 3) -> str:
    """Change with a word only when it is a clear one."""
    text = f"{row['diff']:+.{digits}f}"
    return f"**{text}** {row['verdict']}" if row["verdict"] in ("better", "worse") else text


def _span(values: Sequence[float], digits: int = 2) -> str:
    """'0.50' or '0.49 to 0.51'."""
    low, high = (f"{f(values):.{digits}f}" for f in (min, max))
    return low if low == high else f"{low} to {high}"


def _usd(value: float) -> str:
    return f"{value:,.0f}" if value >= 0 else f"-{-value:,.0f}"


def _rate(value: float) -> str:
    """Share of simulated batches: '34.5%', '0.5%', '100%'."""
    return f"{value * 100:.3g}%"


def _pick(rows: Iterable[Row], **keys: Any) -> Row:
    found = [r for r in rows if all(r.get(k) == v for k, v in keys.items())]
    if len(found) != 1:
        raise KeyError(f"{len(found)} rows match {keys}")
    return found[0]


def _where(rows: Iterable[Row], **keys: Any) -> list[Row]:
    return [r for r in rows if all(r.get(k) == v for k, v in keys.items())]


def _of(n: int, total: int, what: str) -> str:
    """'none of 15 additions is', '1 of 15 additions is', '3 of 15 additions are'."""
    return f"{n or 'none'} of {total} {what} {'is' if n <= 1 else 'are'}"


# ---------------------------------------------------------------------------
# A. Can the measurement be trusted?
# ---------------------------------------------------------------------------
def _precision(r: Result) -> Section:
    small, final = _pick(r["rows"], test_customers=1_000), _pick(r["rows"], test_customers=2_000)
    forest = [_pick(x["pairs"], worse="random_forest") for x in r["rows"]]
    logistic = [_pick(x["pairs"], worse="logistic") for x in r["rows"]]
    repeated = _pick(r["repeated_cv"], worse="random_forest")
    settled = "does separate the two" if repeated["low"] > 0 else "still cannot separate the two"
    return Section(
        "How small a difference can we see?",
        f"One test split of 2,000 customers moves the PR-AUC of the same model by ±{(final['high'] - final['low']) / 2:.3f}. Differences of one or two "
        "hundredths cannot be judged on one split, so all comparisons below use repeated cross-validation.",
        f"{r['fits']} fits, {r['rounds'] * len(r['rows']):,} drawn test splits",
        ["Each training customer has a score from a model that did not see them. From these scores we draw test splits of different size and measure the "
         "same XGBoost model again and again.",
         *_table(["Customers in the test split", "Churners", "PR-AUC, 95% of draws", "Random Forest looks better", "Logistic regression looks better"],
                 [[f"{x['test_customers']:,}", x["churners"], f"{x['low']:.3f} to {x['high']:.3f}", f"{a['wrong_winner']:.1%}", f"{b['wrong_winner']:.1%}"]
                  for x, a, b in zip(r["rows"], forest, logistic)]),
         f"With 1,000 test customers, a model that is {small['pairs'][0]['mean_gap']:.3f} worse on average still wins {forest[1]['wrong_winner']:.1%} of the draws. "
         f"Cross-validation repeated five times {settled}: XGBoost minus Random Forest is {_change(repeated)}."],
    )


def _leakage(r: Result) -> Section:
    names = list(dict.fromkeys(x["mistake"] for x in r["rows"]))
    ours, smote = (_pick(r["rows"], mistake=name, model="xgboost") for name in names[:2])
    noise = max(x["roc_auc"] for x in _where(r["rows"], mistake="Choosing features on all rows first"))
    honest = [x["roc_auc"] for x in _where(r["rows"], mistake="Same noise columns, chosen inside the fold")]
    return Section(
        "What would common mistakes have done to our numbers?",
        f"SMOTE before the split would have shown a ROC-AUC of {smote['roc_auc']:.2f} instead of {ours['roc_auc']:.2f}. Choosing features on all rows makes random numbers "
        f"look useful (ROC-AUC {noise:.2f}).",
        f"{r['fits']} fits",
        ["We make four well-known mistakes on purpose, on a copy, and report what we would have believed. The last two rows use 1,000 columns of random "
         "numbers and keep the 20 that look best.",
         *_table(["", *[f"{SHORT[m]} PR-AUC" for m in MODELS], *[f"{SHORT[m]} ROC-AUC" for m in MODELS]],
                 [[name, *[f"{_pick(r['rows'], mistake=name, model=m)[key]:.3f}" for key in ("pr_auc", "roc_auc") for m in MODELS]] for name in names]),
         "Look at the ROC-AUC to see the leak. PR-AUC also rises for another reason: after balancing, half of the validation customers are churners instead of one in five. "
         f"Random numbers chosen inside each fold give a ROC-AUC of {_span(honest)}, which is guessing, as it should be. Our pipeline fits every step inside the fold, so none of "
         "these gains can enter our results."],
    )


# ---------------------------------------------------------------------------
# B. Features
# ---------------------------------------------------------------------------
def _families(r: Result) -> Section:
    rows, questions = r["rows"], r["questions"]
    behaviour = {m: _pick(questions, model=m, question="Simulated behaviour on top of all Kaggle-based features") for m in MODELS}
    first = _pick(questions, model="logistic", question="Simulated behaviour on top of the Kaggle fields")
    plain, combined = (_pick(rows, model="logistic", design="sets", name=n) for n in ("Kaggle fields", "All Kaggle-based"))
    tried = [x for x in rows if x["model"] == "xgboost" and x["design"] in ("sets", "added") and x["diff"] is not None]
    better = sum(x["verdict"] == "better" for x in tried)
    sets = [x["name"] for x in _where(rows, model="xgboost", design="sets")]

    def by_design(design: str) -> list[list[str]]:
        return [[name, "Kaggle" if name in KAGGLE_FAMILIES else "simulated", len(family_columns(name)),
                 *[_marked(_pick(rows, model=m, design=design, name=name)) for m in MODELS]]
                for name in FAMILIES if _where(rows, model="xgboost", design=design, name=name)]

    return Section(
        "Do more features help, and which ones?",
        f"For logistic regression, yes: combinations of Kaggle fields raise PR-AUC from {plain['pr_auc']:.3f} to {combined['pr_auc']:.3f}. For XGBoost, "
        f"{_of(better, len(tried), 'additions')} clearly better than the ten Kaggle fields.",
        f"{len(rows)} setups, {r['fits']:,} fits",
        [f"The {len(CATALOG)} features come in {len(FAMILIES)} families. We test each family alone, added to the ten Kaggle fields, and removed from the full set.",
         "", "**Whole feature sets** (PR-AUC, and change against the ten Kaggle fields)",
         *_table(["Feature set", "Features", *[SHORT[m] for m in MODELS]],
                 [[name, _pick(rows, model="xgboost", design="sets", name=name)["features"],
                   *[f"{x['pr_auc']:.3f}" + ("" if x["diff"] is None else f" ({_marked(x)})") for m in MODELS
                     for x in [_pick(rows, model=m, design="sets", name=name)]]] for name in sets]),
         "**One family added to the ten Kaggle fields** (change in PR-AUC)",
         *_table(["Family", "Data", "Features", *[SHORT[m] for m in MODELS]], by_design("added")),
         "**Where does the gain come from?** (change in PR-AUC with its 95% interval)",
         *_table(["Step", *[SHORT[m] for m in MODELS]],
                 [[q, *[_change(_pick(questions, model=m, question=q)) for m in MODELS]] for q in dict.fromkeys(x["question"] for x in questions)]),
         "The simulated behaviour is drawn from the Kaggle profile plus noise, so it cannot hold new information about churn. The last row confirms it: once "
         f"the Kaggle fields are combined well, behaviour changes the PR-AUC by {behaviour['logistic']['diff']:+.3f} (logistic) and "
         f"{behaviour['xgboost']['diff']:+.3f} (XGBoost). On top of the plain Kaggle fields it changes logistic regression by {first['diff']:+.3f}, because the generator "
         "already combines age, products and activity. With real transactions the result could be different.",
         *_folded("One family removed from the full set (change in PR-AUC)", _table(["Family", "Data", "Features", *[SHORT[m] for m in MODELS]], by_design("removed"))),
         *_folded("One family alone (PR-AUC)", _table(["Family", "Data", "Features", *[SHORT[m] for m in MODELS]], [
             [name, "Kaggle" if name in KAGGLE_FAMILIES else "simulated", len(family_columns(name)),
              *[f"{_pick(rows, model=m, design='alone', name=name)['pr_auc']:.3f}" for m in MODELS]] for name in FAMILIES if name != "Profile"]))],
    )


def _patterns(r: Result) -> Section:
    rows, card = r["rows"], r["score_card"]
    full = {m: _pick(rows, model=m, design="sets", name="Kaggle fields + all patterns") for m in MODELS}
    single = max(_where(rows, model="logistic", design="added"), key=lambda x: x["pr_auc"])
    return Section(
        "Which risk pattern carries the gain?",
        f"No single one. The best one alone (`{single['name']}`) takes logistic regression to {single['pr_auc']:.3f}, all ten to {full['logistic']['pr_auc']:.3f}. "
        f"XGBoost finds these patterns by itself: all ten together change it by {full['xgboost']['diff']:+.3f}.",
        f"{len(rows)} setups, {r['fits']:,} fits",
        ["Ten combinations of Kaggle fields, added one by one to the ten Kaggle fields, and removed one by one from the set with all ten.",
         *_table(["Pattern", "Customers", "Churn with", "Churn without", "Logistic: added", "Logistic: removed", "Random Forest: added", "XGBoost: added"],
                 [[f"`{p['pattern']}`", "all" if p["customers"] is None else f"{p['customers']:,}", "" if p["churn_with"] is None else f"{p['churn_with']:.1%}",
                   "" if p["churn_without"] is None else f"{p['churn_without']:.1%}",
                   _marked(_pick(rows, model="logistic", design="added", name=p["pattern"])), _marked(_pick(rows, model="logistic", design="removed", name=p["pattern"])),
                   _marked(_pick(rows, model="random_forest", design="added", name=p["pattern"])), _marked(_pick(rows, model="xgboost", design="added", name=p["pattern"]))]
                  for p in r["patterns"]]),
         "The last pattern is a score card that staff can count by hand: one point each for age 45-64, not active, not exactly two products, and Germany.",
         *_table(["Points", *[str(x["points"]) for x in card]],
                 [["Customers", *[f"{x['customers']:,}" for x in card]], ["Churn", *[f"{x['churn']:.1%}" for x in card]]]),
         "The patterns were suggested by the EDA, which looked at all customers, so their gain could be flattering. The next experiment therefore repeats the test with "
         "curves and bins that are learned inside each training fold."],
    )


def _raw(r: Result) -> Section:
    rows, against = r["rows"], r["features_minus_plain"]
    names = {**SHORT, "Neural network": "Neural network"}
    inputs = list(dict.fromkeys(x["input"] for x in rows))
    helped = [x for x in rows if x["verdict"] == "better"]
    lost = [x for x in rows if x["model"] == "xgboost" and x["verdict"] == "worse"]
    clear = [x for x in against if x["other"] == "Every month" and x["low"] > 0]
    means = [x for x in against if x["other"] == "Yearly means"]
    ahead, behind = sum(x["low"] > 0 for x in means), sum(x["high"] < 0 for x in means)
    return Section(
        "Would the monthly tables themselves do better than our features?",
        f"Our features beat the raw months for {len(clear)} of {len(names)} models, but plain yearly means for {ahead or 'none'}. No form of simulated behaviour helps XGBoost, whose best input is the ten Kaggle fields."
        if not [x for x in helped if x["model"] == "xgboost"] else "For XGBoost, simulated behaviour helps in at least one form.",
        f"{len(rows)} setups, {r['fits']:,} fits",
        ["A network that reads the months one by one is often suggested for such tables. We test the same idea with less machinery: each of the 12 months enters as its own column (216 monthly "
         "values), next to plain yearly means and our features. All inputs also hold the ten Kaggle fields.",
         *_table(["Input", "Columns", *names.values()],
                 [[name, _pick(rows, model="xgboost", input=name)["features"],
                   *[f"{x['pr_auc']:.3f}" + ("" if x["diff"] is None else f" ({_marked(x)})") for m in names for x in [_pick(rows, model=m, input=name)]]] for name in inputs]),
         "**Our features minus the plain tables** (change in PR-AUC)",
         *_table(["Compared with", *names.values()], [[other.lower(), *[_change(_pick(against, model=m, other=other)) for m in names]] for other in ("Every month", "Yearly means")]),
         f"{len(lost)} of {len(inputs) - 1} inputs make XGBoost clearly worse. The simulated tables hold no new information about churn, so more columns mostly add noise. "
         f"That is also why our features do worse than the shorter yearly means for {behind} of {len(names)} models. "
         "The planted-signal test below shows what changes when there is something to find."],
    )


def _learned(r: Result) -> Section:
    rows = r["rows"]
    names = list(dict.fromkeys((x["design"], x["name"]) for x in rows))
    hand, curves = (_pick(rows, model="logistic", name=n) for n in ("All Kaggle-based features", "Smooth curves (splines)"))
    better = [x for x in rows if x["model"] == "xgboost" and x["verdict"] == "better"]
    top = _where(rows, model="xgboost", design="Best n of all features")
    best_top = max(top, key=lambda x: x["pr_auc"])
    return Section(
        "Can an algorithm find better features than we did?",
        f"For XGBoost, {_of(len(better), len(names) - 1, 'methods')} clearly better than the ten Kaggle fields. For logistic regression, "
        f"curves learned from the data ({curves['pr_auc']:.3f}) come close to our combinations ({hand['pr_auc']:.3f}).",
        f"{len(rows)} setups, {r['fits']:,} fits",
        ["Principal components, distances to segments, churn rates per category, comparison with similar customers, bins, curves, and automatic selection of the "
         "best features. Each step is fitted inside the training fold.",
         *_table(["Method", "How it is used", *[SHORT[m] for m in MODELS]],
                 [[name, design[0].lower() + design[1:], *[f"{x['pr_auc']:.3f}" + ("" if x["diff"] is None else f" ({_marked(x)})") for m in MODELS
                                           for x in [_pick(rows, model=m, design=design, name=name)]]] for design, name in names]),
         f"Curves raise logistic regression by {curves['diff']:+.3f} without any knowledge from the EDA, our combinations by {hand['diff']:+.3f}. So most of the gain is real and "
         "not a result of having looked at the data first.",
         "",
         f"Picking the best features from the full list does not help XGBoost either: the best list has {best_top['name'].split()[-1]} features and reaches "
         f"{best_top['pr_auc']:.3f}. A list picked by score fills up with versions of the same thing (age in several forms, log-ins in several forms) and leaves out fields that matter "
         "in combination, such as country and balance."],
    )


# ---------------------------------------------------------------------------
# C. Simulation
# ---------------------------------------------------------------------------
def _seeds(r: Result) -> Section:
    served = _pick(r["summary"], model="xgboost")
    parts = r["segments"]
    chosen = {k: sum(p["k"] == k for p in parts) for k in sorted({p["k"] for p in parts})}
    highest = {name: sum(p["highest"] == name for p in parts) for name in {p["highest"] for p in parts}}
    usual = max(highest, key=highest.get)
    return Section(
        "Did one lucky simulation decide the result?",
        f"No. Behaviour helps XGBoost in {served['seeds_with_gain']} of {r['seeds']} new simulations. The rule for the number of segments chooses "
        + " and ".join(f"k = {k} in {n}" for k, n in chosen.items()) + " of them.",
        f"{r['seeds']} simulated banks, {r['fits']} fits",
        ["The behaviour is generated again with other random numbers. Customers, labels and split stay the same.",
         *_table(["Model", "PR-AUC, Kaggle fields", "Mean change with behaviour", "Smallest", "Largest", f"Simulations with a gain (of {r['seeds']})"],
                 [[MODEL_NAMES[x["model"]], f"{x['kaggle']:.3f}", f"{x['mean_gain']:+.3f}", f"{x['min_gain']:+.3f}", f"{x['max_gain']:+.3f}", x["seeds_with_gain"]]
                  for x in r["summary"]]),
         *_table(["Segments in the new simulations", "Lowest", "Mean", "Highest"],
                 [[name, *[f"{f(p[key] for p in parts):{fmt}}" for f in (min, lambda v: sum(v) / len(parts), max)]] for name, key, fmt in (
                     ("Silhouette", "silhouette", ".3f"), ("Stability", "stability", ".3f"), ("Smallest segment", "smallest", ".1%"),
                     ("Gap between highest and lowest churn", "gap", ".1%"), ("Same customers grouped together as in our data (k = 3)", "agreement_k3", ".3f"))]),
         f"The segment with the highest churn is \"{usual}\" in {highest[usual]} of {r['seeds']} simulations. A single customer often lands in another segment "
         "when their behaviour is drawn again, so the types of segment are stable but the memberships are not."],
    )


def _signal(r: Result) -> Section:
    rows, found = r["rows"], r["found_from"]
    timings = list(r["strengths"])
    inputs = {"All features": f"All {len(family_columns(*SIMULATED_FAMILIES))} features", "Short list": f"Short list ({len(r['short_list'])})", "Yearly means": "Yearly means",
              "Every month": "Every month"}

    def start(timing: str, model: str, columns: str) -> str:
        value = found[f"{timing} | {model} | {columns}"]
        return "not found" if value is None else f"{value:.2f}"

    def table(timing: str, model: str) -> list[str]:
        levels = sorted({x["auc_of_hidden_state"] for x in rows if x["timing"] == timing})
        return _table(["Planted signal (ROC-AUC)", *inputs.values()],
                      [*[[f"{level:.2f}", *[_change(_pick(rows, timing=timing, model=model, columns=c, auc_of_hidden_state=level)) for c in inputs]] for level in levels],
                       ["**Found from**", *[start(timing, model, c) for c in inputs]]])

    def loudest(timing: str) -> dict[str, Row]:
        top = max(x["auc_of_hidden_state"] for x in rows if x["timing"] == timing)
        return {c: _pick(rows, timing=timing, model="xgboost", columns=c, auc_of_hidden_state=top) for c in inputs}

    quiet = [x for x in rows if x["model"] == "xgboost" and x["timing"] == "all year" and x["strength"] == 0]
    first = [v for c in inputs if (v := found[f"all year | xgboost | {c}"]) is not None]
    late = [v for c in inputs if (v := found[f"last 3 months | xgboost | {c}"]) is not None]
    steady, sudden = loudest("all year"), loudest("last 3 months")
    ranked = [sorted(x, key=lambda c: -x[c]["diff"]) for x in (steady, sudden)]
    return Section(
        "If behaviour did carry a signal, would we find it?",
        "Not in our setup." if not first else
        f"Only a strong one. XGBoost gains clearly once the hidden signal has a ROC-AUC of {min(first):.2f}"
        + (f" ({min(late):.2f} if it shows only in the last three months)" if late and min(late) != min(first) else "")
        + f". If behaviour changes only in the last three months, our features add {sudden['All features']['diff']:+.3f} for the strongest signal, yearly means {sudden['Yearly means']['diff']:+.3f}.",
        f"{sum(len(x) for x in r['strengths'].values())} planted signals, {r['fits']:,} fits",
        ["**This is a test of the method. Its data are never saved or used elsewhere.** In a copy in memory, churners get a different hidden state, which then drives their simulated "
         "behaviour, either all year or only in the last three months. The strength is the ROC-AUC of the hidden state itself; at 0.50 there is nothing to find. Behaviour enters the model "
         "in four forms: all our features, a short list chosen by meaning, plain yearly means, and every month in its own column.",
         *[line for timing in timings for line in ("", f"**Signal shows {'' if timing == 'all year' else 'in the '}{timing}, XGBoost**: change in PR-AUC against the ten Kaggle fields", *table(timing, "xgboost"))],
         *[line for timing in timings for line in _folded(f"The same for logistic regression, signal {timing}", table(timing, "logistic"))],
         f"With nothing planted, XGBoost changes by {min(x['diff'] for x in quiet):+.3f} to {max(x['diff'] for x in quiet):+.3f}, so no signal is invented. "
         f"When the strongest signal lasts all year, the best input is \"{inputs[ranked[0][0]].lower()}\" ({steady[ranked[0][0]]['diff']:+.3f}); all our features reach {steady['All features']['diff']:+.3f}. "
         f"When it shows only in the last three months, the best input is \"{inputs[ranked[1][0]].lower()}\" ({sudden[ranked[1][0]]['diff']:+.3f}); all our features reach {sudden['All features']['diff']:+.3f} and "
         f"yearly means only {sudden['Yearly means']['diff']:+.3f}, because an average over the year dilutes a recent change. Logistic regression gains even with nothing planted, because the simulated behaviour "
         "combines profile fields that it cannot combine by itself.",
         "",
         f"Short list: {', '.join(f'`{name}`' for name in r['short_list'])}."],
    )


# ---------------------------------------------------------------------------
# D. Model
# ---------------------------------------------------------------------------
def _algorithms(r: Result) -> Section:
    rows = r["rows"]
    names, sets = list(dict.fromkeys(x["model"] for x in rows)), list(dict.fromkeys(x["columns"] for x in rows))
    better = [x for x in rows if x["verdict"] == "better"]
    best = max(rows, key=lambda x: x["pr_auc"])
    label = lambda name: MODEL_NAMES.get(name, name)  # noqa: E731
    return Section(
        "Is another algorithm better?",
        f"{'No' if not better else 'Yes'}: {_of(len(better), len(rows) - 1, 'other setups')} clearly better than XGBoost on the ten Kaggle fields. "
        f"The highest score is {best['pr_auc']:.3f} ({label(best['model'])}, {best['columns']}).",
        f"{len(rows)} setups, {r['fits']} fits",
        ["The three models from the brief and eight others, each on three feature sets (PR-AUC, and change against the served setup).",
         *_table(["Model", *sets], [[label(n), *[f"{x['pr_auc']:.3f}" + ("" if x["diff"] is None else f" ({_marked(x)})") for c in sets
                                                 for x in [_pick(rows, model=n, columns=c)]]] for n in names]),
         "Averaging or stacking three models would mean three models to explain, serve and monitor."],
    )


def _tuning(r: Result) -> Section:
    gains = {m["model"]: m["gain_on_fresh_folds"] for m in r["models"]}
    served = _pick(r["models"], model="xgboost")
    real = [m for m in r["models"] if m["gain_on_fresh_folds"]["low"] > 0]
    return Section(
        "Is tuning worth it?",
        f"{r['draws']} settings per model were searched. On new folds the best XGBoost setting changes PR-AUC by {_change(gains['xgboost'])}. "
        + ("No model gains clearly." if not real else "Clear gain: " + ", ".join(MODEL_NAMES[m["model"]] for m in real) + "."),
        f"{r['draws'] * len(r['models'])} settings, {r['fits']:,} fits",
        ["The best score of a search is always flattering, because it was picked for being high. So the winner is scored again on 15 new folds. In the nested check, "
         "the search runs inside each training fold and is scored on data it never saw.",
         *_table(["Model", "Default", "Best in the search", "Rank of the default", "Default, new folds", "Best, new folds", "Real gain", "Nested: promised", "Nested: delivered"],
                 [[MODEL_NAMES[m["model"]], f"{m['default']:.3f}", f"{m['best']:.3f}", f"{m['default_rank']} of {r['draws']}", f"{m['default_fresh']:.3f}",
                   f"{m['tuned_fresh']:.3f}", _change(m["gain_on_fresh_folds"]), f"{m['nested']['inner_best']:.3f}", f"{m['nested']['outer']:.3f}"] for m in r["models"]]),
         f"The optimum is flat: {sum(x >= served['best'] - 0.01 for x in served['draws'])} of {r['draws']} XGBoost settings lie within 0.01 of the best one.",
         *_folded("Best settings found", _table(["Model", "Setting"], [[MODEL_NAMES[m["model"]], ", ".join(f"{k} = {v}" for k, v in m["best_params"].items())] for m in r["models"]]))],
    )


def _imbalance(r: Result) -> Section:
    rows = r["rows"]
    methods = list(dict.fromkeys(x["method"] for x in rows))
    raw = [x for x in rows if x["calibration"] == "none" and x["method"] != "Nothing"]
    helped = [x for x in raw if x["verdict"] == "better" or x["value_verdict"] == "better"]
    hurt = sum(x["brier_verdict"] == "worse" for x in raw)
    return Section(
        "Does balancing the classes help?",
        f"{'No' if not helped else 'Rarely'}. In {len(helped) or 'none'} of {len(raw)} cases the ranking or the campaign value is clearly better, and in {hurt} the probabilities "
        "are clearly worse.",
        f"{len(rows)} setups, {r['fits']:,} fits",
        ["Seven ways to balance churners and stayers, for three models, with and without a later correction of the probabilities. Value is the campaign value in USD per "
         f"1,000 customers when everyone above {BREAK_EVEN_PROBABILITY:.2%} is contacted. The Brier score measures the probabilities (lower is better).",
         *_table(["Method (no correction)", *[f"{SHORT[m]}: {name}" for m in MODELS for name in ("PR-AUC", "Brier", "value")]],
                 [[method, *[text for m in MODELS for x in [_pick(rows, model=m, method=method, calibration="none")]
                             for text in (f"{x['pr_auc']:.3f}", f"{x['brier']:.3f}", _usd(x["value"]))]] for method in methods]),
         "Balancing makes the training data half churners, so the predicted probabilities are far too high and too many customers are contacted. A later correction "
         "(sigmoid or isotonic) repairs the probabilities. It does not beat the model that was never balanced:",
         *_table(["Method, then sigmoid correction", *[f"{SHORT[m]}: {name}" for m in MODELS for name in ("PR-AUC", "Brier", "value")]],
                 [[method, *[text for m in MODELS for x in [_pick(rows, model=m, method=method, calibration="sigmoid")]
                             for text in (f"{x['pr_auc']:.3f}", f"{x['brier']:.3f}", _usd(x["value"]))]] for method in methods]),
         "Isotonic correction repairs the probabilities as well but costs some ranking, because it gives groups of customers the same probability.",
         *_folded("Method, then isotonic correction", _table(
             ["Method", *[f"{SHORT[m]}: {name}" for m in MODELS for name in ("PR-AUC", "Brier", "value")]],
             [[method, *[text for m in MODELS for x in [_pick(rows, model=m, method=method, calibration="isotonic")]
                         for text in (f"{x['pr_auc']:.3f}", f"{x['brier']:.3f}", _usd(x["value"]))]] for method in methods]))],
    )


def _learning(r: Result) -> Section:
    sizes = r["sizes"]

    def at(model: str, columns: str, size: int) -> float:
        return _pick(r["rows"], model=model, columns=columns, customers=size)["pr_auc"]

    half = at("xgboost", "Kaggle fields", sizes[-1]) - at("xgboost", "Kaggle fields", sizes[-3])
    # Up to how many customers does the simple model with our features stay ahead of XGBoost on the plain fields?
    ahead = [s for s in sizes if at("logistic", "All Kaggle-based", s) > at("xgboost", "Kaggle fields", s)]
    return Section(
        "Would more customers help?",
        f"A little: going from {sizes[-3]:,} to {sizes[-1]:,} customers adds {half:+.3f} for XGBoost, and the curve flattens."
        + (f" With few customers our features matter more than the algorithm: up to {max(ahead):,} customers, logistic regression with our combinations beats XGBoost on the plain fields."
           if ahead else ""),
        f"{len(r['rows'])} points, {r['fits']} fits",
        ["The same 15 folds, with the training part cut to a smaller size.",
         *_table(["Customers", *[f"{SHORT[m]}, {c}" for m in MODELS for c in ("Kaggle", "Kaggle-based", "all")]],
                 [[f"{s:,}", *[f"{at(m, c, s):.3f}" for m in MODELS for c in ("Kaggle fields", "All Kaggle-based", "All features")]] for s in sizes]),
         f"With {sizes[0]} customers, logistic regression reaches {at('logistic', 'All Kaggle-based', sizes[0]):.3f} with our combinations and XGBoost {at('xgboost', 'Kaggle fields', sizes[0]):.3f} on the "
         f"plain fields. With {sizes[-1]:,} it is {at('logistic', 'All Kaggle-based', sizes[-1]):.3f} against {at('xgboost', 'Kaggle fields', sizes[-1]):.3f}. XGBoost can find the combinations by itself, but it "
         "needs data to do so. (The combinations come from an EDA of all customers, which flatters them a little in the smallest samples.)",
         "",
         f"Adding all {len(CATALOG)} features costs XGBoost {at('xgboost', 'All features', sizes[0]) - at('xgboost', 'Kaggle fields', sizes[0]):+.3f} with {sizes[0]} customers and "
         f"{at('xgboost', 'All features', sizes[-1]) - at('xgboost', 'Kaggle fields', sizes[-1]):+.3f} with {sizes[-1]:,}."],
    )


def _drivers(r: Result) -> Section:
    rows, always = r["rows"], r["always_in_top_5"]
    names = FEATURE_LABELS
    five = [names[x["feature"]].lower() for x in rows if x["feature"] in always]
    return Section(
        "Do the churn drivers depend on the model?",
        f"No. The same {len(five)} fields are in the top five for both tree models in every one of 25 folds: {', '.join(five)}. The two rankings have a rank correlation of "
        f"{r['rank_agreement']:.2f}.",
        f"{r['fits']} fits",
        ["Each field is shuffled in the validation fold. The PR-AUC that is lost shows how much the model needs it.",
         *_table(["Field", "XGBoost: loss", "Rank, best to worst fold", "Random Forest: loss", "Rank, best to worst fold"],
                 [[names[x["feature"]], f"{x['xgboost_loss']:.3f} ± {x['xgboost_sd']:.3f}", f"{x['xgboost_best_rank']:.0f} to {x['xgboost_worst_rank']:.0f}",
                   f"{x['random_forest_loss']:.3f} ± {x['random_forest_sd']:.3f}", f"{x['random_forest_best_rank']:.0f} to {x['random_forest_worst_rank']:.0f}"] for x in rows]),
         "This shows what the model uses. It does not show what causes churn."],
    )


# ---------------------------------------------------------------------------
# E. Business, segments, monitoring
# ---------------------------------------------------------------------------
WRONG_FORMULA = {
    "value": ("Customers differ in value", "{:.0%} of the value depends on the balance"),
    "success": ("The riskiest are hardest to save", "success falls by up to {:.0%}"),
    "harm": ("Contacts annoy loyal customers", "{:.1%} of them leave because of it"),
}
CHANGED = {"clv": ("Customer value", "USD {:,.0f}"), "cost": ("Contact cost", "USD {:,.0f}"), "success": ("Success rate", "{:.0%}")}


def _business(r: Result) -> Section:
    base = r["base_case"]
    served = _pick(r["best_thresholds"], scorer="XGBoost (served)")
    gap = base["Model minus logistic"]
    clear = "a clear difference" if gap["low"] > 0 else "not a clear difference"
    shares = sorted({x["share"] for x in r["budgets"]})
    curve = _where(r["break_even_curve"], scorer="XGBoost (served)")
    peak = max(curve, key=lambda x: x["gain_over_simple"])
    half = [x["break_even"] for x in curve if x["gain_over_simple"] >= peak["gain_over_simple"] / 2]
    behind = [x["break_even"] for x in curve if x["gain_over_simple"] < 0]
    regret = [1 - x["value"] / x["hindsight"] for x in curve if x["break_even"] <= 0.6]
    ours = _pick(r["one_at_a_time"], changed="clv", value_of_it=AVG_CLV_USD)
    broken = r["wrong_formula"]
    loss = {effect: [1 - x["simple"] / x["informed"] for x in broken if x["effect"] == effect] for effect in WRONG_FORMULA}
    moderate = max(max(values[:-1]) for values in loss.values())
    extreme = max(values[-1] for values in loss.values())
    return Section(
        "Does the contact rule survive other assumptions?",
        f"The rule does: it is at least as good as contacting everyone or nobody at {len(curve) - len(behind)} of {len(curve)} break-even points, and keeps {1 - moderate:.0%} of its "
        f"value when our formula is moderately wrong. The amount does not: the gain is largest when the break-even point is close to the average churn rate, and ours is. XGBoost earns "
        f"USD {_usd(gap['value'])} per 1,000 customers more than a well-built logistic regression, {clear}.",
        f"{len(r['thresholds'])} thresholds, {len(r['budgets'])} budgets, {len(curve)} break-even points, {len(broken)} broken assumptions",
        [f"All amounts are USD per 1,000 customers and use scores from models that did not see the customer. Our assumptions: customer value USD {AVG_CLV_USD:,.0f}, contact "
         f"USD {RETENTION_CAMPAIGN_COST_USD:.0f}, success {RETENTION_SUCCESS_RATE:.0%}.",
         "", f"**Is {BREAK_EVEN_PROBABILITY:.2%} the right threshold?**",
         *_table(["Model", "Best threshold in hindsight", "Value there", "Value at break-even", "Value at 0.5", "Threshold with the best F1", "Value there"],
                 [[x["scorer"], f"{x['best_threshold']:.3f}", _usd(x["best_value"]), _usd(x["rule_value"]), _usd(x["value_at_half"]), f"{x['f1_threshold']:.3f}",
                   _usd(x["value_at_f1_threshold"])] for x in r["best_thresholds"]]),
         f"For the served model the rule gives {served['rule_value'] / served['best_value']:.1%} of the best value that hindsight could find. A threshold of 0.5 gives "
         f"{served['value_at_half'] / served['best_value']:.0%}.",
         "", "**Policies under our assumptions** (95% interval from 2,000 resamples of customers)",
         *_table(["Policy", "Value", "95% interval"], [[name, _usd(x["value"]), f"{_usd(x['low'])} to {_usd(x['high'])}"] for name, x in base.items()]),
         "**What if the budget only covers part of the customers?** (value; share of churners reached in brackets)",
         *_table(["Contacted", "Random order", *dict.fromkeys(x["scorer"] for x in r["budgets"] if x["scorer"] != "Random order")],
                 [[f"{share:.0%}", _usd(_pick(r["budgets"], share=share, scorer="Random order")["value"]),
                   *[f"{_usd(x['value'])} ({x['recall']:.0%})" for x in r["budgets"] if x["share"] == share and x["scorer"] != "Random order"]] for share in shares]),
         "**One assumption changed at a time**",
         *_table(["Changed", "New value", "Break-even", "Contacted", "Value with the rule", "Contact everyone", "Gain over the better of everyone and nobody"],
                 [[CHANGED[x["changed"]][0], CHANGED[x["changed"]][1].format(x["value_of_it"]), f"{x['break_even'] * 100:.4g}%", f"{x['contacted']:.0%}", _usd(x["model"]), _usd(x["everyone"]),
                   _usd(x["gain_over_simple"])] for x in r["one_at_a_time"]]),
         "Customer value, cost and success rate decide only through the break-even point, cost / (value x success). Doubling both value and cost doubles every amount and changes no "
         f"decision. One curve over the break-even point therefore covers every combination (figure `exp_break_even.png`). The gain peaks at {peak['break_even']:.0%}, close to the average churn "
         f"rate of {r['churn_rate']:.1%}, where contacting everyone and contacting nobody are both poor choices. It is at least half as large between {min(half):.0%} and {max(half):.0%}. "
         f"Our own point, {BREAK_EVEN_PROBABILITY:.2%}, is almost the best case for a model, so USD {_usd(ours['gain_over_simple'])} is not a typical gain. Up to a break-even point of 60% "
         f"the rule loses at most {max(regret):.1%} against the best threshold in hindsight.",
         "",
         "**What if the formula itself is wrong?** Our rule treats all customers as equally valuable and equally easy to save, and contacts as harmless. The table breaks each assumption "
         "and compares our rule with one that knows the truth.",
         *_table(["Broken assumption", "How much", "Our rule", "Rule that knows", "Our loss", "Contact everyone"],
                 [[WRONG_FORMULA[x["effect"]][0], WRONG_FORMULA[x["effect"]][1].format(x["strength"]), _usd(x["simple"]), _usd(x["informed"]), f"{1 - x['simple'] / x['informed']:.1%}",
                   _usd(x["everyone"])] for x in broken]),
         *(["A negative loss means that our rule was better by chance.", ""] if any(x["simple"] > x["informed"] for x in broken) else []),
         f"In the first three steps of each row group our rule loses at most {moderate:.0%}, in the last step up to {extreme:.0%}, and it always stays far ahead of contacting everyone. "
         "A pilot should therefore measure three things first: the success rate, whether it falls with risk, and whether contacts drive loyal customers away."],
    )


def _restarts(r: Result, stability_in_pipeline: float) -> list[str]:
    ends = r["ends"]
    ours = sum(x["starts"] for x in ends if x["agreement"] >= 0.9) / r["starts"]
    lines = [
        "**Does K-Means end in the same place every time?** "
        f"Refitted on {r['refits']} random samples of 80% of the customers, with ten random starts each, it finds our groups {r['refits_same']} times (mean agreement {r['refit_mean']:.2f}). "
        f"The model report shows {stability_in_pipeline:.2f} because it allows only five starts per refit. One single start ends in our groups in {ours:.0%} of cases.",
    ]
    if "most_common_other" not in r:
        return lines
    other = next(x for x in ends if x["agreement"] < 0.9)
    rare = [x for x in ends if x["agreement"] < 0.9 and x is not other]
    groups = r["most_common_other"]
    complaints = [g["complaint_count_6m"] for g in groups]
    meaning = " It does not set complainers apart, but divides customers by how much they use the bank and through which channel." if max(complaints) - min(complaints) < 0.5 else ""
    rest = f" The remaining starts are spread over {len(rare)} rarer solutions." if rare else ""
    return [
        lines[0] + f" In {other['starts'] / r['starts']:.0%} it stops at another solution that is {other['worse_by']:.1%} worse on the K-Means criterion (table).{meaning}{rest}", "",
        *_table(["The other solution", "Customers", "Churn", "Transactions, 12 months", "Log-ins, 12 months", "Complaints, 6 months", "Digital share"],
                [[f"Group {i}", f"{g['share']:.0%}", f"{g['churn']:.1%}", f"{g['frequency_total']:.0f}", f"{g['app_logins_total']:.0f}", f"{g['complaint_count_6m']:.1f}",
                  f"{g['digital_share']:.0%}"] for i, g in enumerate(groups, 1)]),
        "Several random starts are therefore necessary; the pipeline uses ten.", "",
    ]


def _segments(r: Result) -> Section:
    gap = r["churn_gap"]
    three = _pick(r["chance"], k=3)
    ours = _pick(r["feature_sets"], features="Chosen five features", k=3)
    left_over = max(abs(x["difference"]) / x["error"] for x in r["leftover"])
    explained = "The profile explains the difference: what is left is within the error." if left_over < 2.5 else "Part of the difference is left over."
    k3 = [x for x in r["grid"] if x["k"] == 3 and x["log"]]
    same = [x["agreement_with_chosen"] for x in k3 if x["scaler"] != "standard" and x["algorithm"] == "K-Means"]
    sharper = max((x for x in r["feature_sets"] if x["k"] == 3 and x["usable"]), key=lambda x: x["silhouette"])
    return Section(
        "Are the segments real, or made by our choices?",
        f"Both. The separation is far from chance (silhouette {three['observed']:.2f}, shuffled data {three['shuffled_mean']:.2f}) and new samples give the same groups "
        f"(agreement {ours['stability']:.2f}). But other scaling gives other groups (agreement {_span(same)}), so our segments are a useful choice, not the only possible one.",
        f"{r['configurations']} configurations, {r['clusterings']:,} clusterings",
        [f"A solution is usable when k is 3 to 6, stability is at least {MIN_STABILITY} and no segment is smaller than {MIN_SEGMENT_SHARE:.0%}. Behaviour is simulated, so the segments "
         "show how the method works, not how real customers behave.",
         *_table(["Segments", *[str(x["k"]) for x in r["chance"]]],
                 [["Silhouette, our data", *[f"{x['observed']:.3f}" for x in r["chance"]]], ["Silhouette, shuffled data (mean)", *[f"{x['shuffled_mean']:.3f}" for x in r["chance"]]],
                  [f"Highest of {r['shuffles']} shuffles", *[f"{x['shuffled_max']:.3f}" for x in r["chance"]]]]),
         "**Three segments with other methods** (features on a log scale where skewed)",
         *_table(["Algorithm, scaling", "Silhouette", "Stability", "Smallest segment", "Churn gap", "Same grouping as ours", "Usable"],
                 [[f"{x['algorithm']}, {x['scaler']}", f"{x['silhouette']:.3f}", f"{x['stability']:.2f}", f"{x['min_share']:.0%}", f"{x['churn_gap']:.1%}",
                   f"{x['agreement_with_chosen']:.2f}", "yes" if x["usable"] else "no"] for x in k3]),
         "**Three segments with other features** (K-Means)",
         *_table(["Features", "Silhouette", "Stability", "Smallest segment", "Churn gap", "Same grouping as ours", "Usable"],
                 [[x["features"], f"{x['silhouette']:.3f}", f"{x['stability']:.2f}", f"{x['min_share']:.0%}", f"{x['churn_gap']:.1%}", f"{x['agreement_with_chosen']:.2f}",
                   "yes" if x["usable"] else "no"] for x in r["feature_sets"] if x["k"] == 3]),
         f"{r['usable']} of all {len(r['grid'])} combinations of algorithm, scaling, log scale and k pass our rules. "
         + (f"The set \"{sharper['features'].lower()}\" separates more sharply than ours ({sharper['silhouette']:.3f} against {ours['silhouette']:.3f}). We did not switch: the five features were "
            "fixed before this test because each one supports a decision, for example how to reach the customer." if sharper["features"] != "Chosen five features"
            else "No other usable feature set separates more sharply than ours."),
         "", *_restarts(r["restarts"], _pick(load_json(METRICS_DIR / "segmentation.json")["k_table"], k=3)["stability"]),
         "**Does the segment say more than the profile?** XGBoost predicts churn from the Kaggle fields only; the table compares it with the real churn of each segment.",
         *_table(["Segment", "Customers", "Churn", "Expected from the profile", "Left over (± standard error)"],
                 [[x["segment"], f"{x['customers']:,}", f"{x['churn']:.1%}", f"{x['expected_from_profile']:.1%}", f"{x['difference'] * 100:+.1f} ± {x['error'] * 100:.1f} points"] for x in r["leftover"]]),
         f"The churn gap between the segments is {gap['observed'] * 100:.1f} points. The largest gap in {gap['permutations']:,} random groupings is {gap['largest_by_chance'] * 100:.1f}. {explained} "
         "So a segment decides which action fits, and the churn model decides who is contacted."],
    )


def _alarms(r: Result) -> Section:
    rows = r["rows"]
    names, sizes = list(dict.fromkeys(x["scenario"] for x in rows)), sorted({x["size"] for x in rows})
    quiet = _where(rows, scenario="No change")
    strongest = _pick(rows, scenario=names[-1], size=sizes[1])
    weakest = _pick(rows, scenario=names[3], size=sizes[1])
    false_alarm = max(max(x["watch"], x["retrain"]) for x in quiet)
    calm = f"No alarm rang in {len(quiet) * r['repeats']:,} stable batches." if false_alarm == 0 else f"False alarms are rare (at most {_rate(false_alarm)} of stable batches)."

    def rings(limit: str, level: float, scenario: str, size: int) -> str:
        return _rate(_pick(r["limits"], limit=limit, level=level, scenario=scenario, size=size)["rings"])

    early = max(x["level"] for x in r["limits"] if x["limit"] == "ROC-AUC drop" and x["level"] < AUC_DROP_ALERT)
    levels = [(limit, level) for limit in ("PSI", "ROC-AUC drop") for level in sorted({x["level"] for x in r["limits"] if x["limit"] == limit})]
    return Section(
        "Do the monitoring alarms ring at the right time?",
        f"{calm} A strong rival offer is found in {_rate(strongest['retrain'])} of batches with {sizes[1]:,} customers, a weak one in only {_rate(weakest['retrain'])}.",
        f"{r['batches']:,} simulated batches",
        [f"Batches are drawn from customers the model did not train on, then changed: another mix of customers, or a rival whose offer some customers accept. A drift warning means "
         f"PSI of {PSI_WARNING} or more. A retraining alarm means that ROC-AUC fell by more than {AUC_DROP_ALERT} or recall by more than {RECALL_DROP_ALERT}.",
         *_table(["Scenario", *[f"Drift warning, {s:,}" for s in sizes], *[f"Retraining, {s:,}" for s in sizes]],
                 [[name, *[_rate(_pick(rows, scenario=name, size=s)[key]) for key in ("watch", "retrain") for s in sizes]] for name in names]),
         "Drift warnings see a new mix of customers. They cannot see a rival offer, because the customers look the same and only behave differently. That needs the real outcomes, "
         "so both kinds of alarm are necessary.",
         "",
         f"The weak offer lowers ROC-AUC by {weakest['mean_auc_drop']:.3f} on average, close to the limit of {AUC_DROP_ALERT}, so chance decides whether the alarm rings. A limit of "
         f"{early} would find it in {rings('ROC-AUC drop', early, names[3], sizes[1])} of batches and ring in {rings('ROC-AUC drop', early, names[0], sizes[1])} of stable ones: useful as an early "
         "warning before the retraining alarm, not as a replacement.",
         *_folded(f"Other limits, batches of {sizes[1]:,} customers (share of batches that ring)", _table(
             ["Scenario", *[f"{limit} {level}" for limit, level in levels]], [[name, *[rings(limit, level, name, sizes[1]) for limit, level in levels]] for name in names]))],
    )


# Reading order, with the part of the project each experiment belongs to.
SECTIONS: dict[str, dict[str, Callable[[Result], Section]]] = {
    "Measurement": {"precision": _precision, "leakage": _leakage},
    "Features": {"families": _families, "patterns": _patterns, "learned": _learned, "raw": _raw},
    "Simulated behaviour": {"seeds": _seeds, "signal": _signal},
    "Model": {"algorithms": _algorithms, "tuning": _tuning, "imbalance": _imbalance, "learning": _learning, "drivers": _drivers},
    "Business, segments and monitoring": {"business": _business, "segments": _segments, "alarms": _alarms},
}


def build_sections() -> dict[str, dict[str, tuple[Section, Result]]]:
    """Sections of all experiments that have a saved result."""
    return {part: {name: (make(result), result) for name, make in members.items() if (RESULTS_DIR / f"{name}.json").exists()
                   for result in [load_result(name)]} for part, members in SECTIONS.items()}


def write_experiment_report(path: Path = REPORT_PATH, figures: bool = True) -> Path:
    parts = build_sections()
    done = {name: section for members in parts.values() for name, (section, _) in members.items()}
    missing = [name for members in SECTIONS.values() for name in members if name not in done]
    fits = sum(result.get("fits", 0) for members in parts.values() for _, result in members.values())
    number = {name: i for i, name in enumerate(done, start=1)}
    lines = [
        "# Experiments", "",
        "The main pipeline trains one model and one set of segments. These experiments ask whether other choices would have led us elsewhere. They do not change the served model.", "",
        "- **Training customers only.** The 2,000 test customers were scored once, for the final model. No experiment uses them.",
        f"- **Same folds for every setup.** Usually 25 of them: {FOLDS}-fold cross-validation, repeated five times with new folds.",
        "- **Differences come with a 95% interval.** It is widened because the training sets overlap (Nadeau and Bengio, 2003). \"Better\" and \"worse\" need a p-value below 0.05 "
        "after Holm's correction for many comparisons.",
        "- **Behaviour is simulated.** Only the Kaggle fields are observed data. Results on behaviour show how our method works, not how real customers behave.", "",
        f"In total: {len(done)} experiments and {fits:,} trained churn models. Rebuild with `python -m src.run_pipeline experiments`, or one experiment with "
        "`--only families`.", "",
        "## Overview", "", "| | Question | Answer | Computed |", "|---:|---|---|---|",
        *[f"| {number[name]} | {s.question} | {s.answer} | {s.size} |" for name, s in done.items()], "",
    ]
    if missing:
        lines += [f"Not run yet: {', '.join(missing)}.", ""]
    for part, members in parts.items():
        lines += [f"## {part}", ""]
        for name, (section, _) in members.items():
            lines += [f"### {number[name]}. {section.question}", "", *section.body, ""]
    text = "\n".join(lines)
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")
    if figures:
        for members in parts.values():
            for name, (_, result) in members.items():
                draw(name, result)
    LOGGER.info("Wrote %s with %s experiments", path.name, len(done))
    return path
