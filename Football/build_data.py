"""Build the dashboard snapshot from the two Eclipse Analytics project CSVs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, SplineTransformer


POSITIONS = {
    "QB": ("Quarterbacks", "Passing yards", ("passing_yards",), ("passing_tds",)),
    "WR": ("Wide receivers", "Receiving yards", ("receiving_yards",), ("receiving_tds",)),
    "RB": ("Running backs", "Scrimmage yards", ("rushing_yards", "receiving_yards"), ("rushing_tds", "receiving_tds")),
}
FIRST_DRAFT = 2000
LAST_DRAFT = 2021
FIRST_HOLDOUT = 2017
WINDOW = 4
MODELS = {
    "spline": (
        "Spline regression",
        "A smooth cubic curve in log draft pick, regularized to limit sharp changes.",
        lambda: make_pipeline(
            FunctionTransformer(np.log),
            SplineTransformer(n_knots=6, knots="uniform", extrapolation="constant"),
            Ridge(alpha=2.0),
        ),
    ),
    "linear": (
        "Log-linear regression",
        "A straight-line fit in log draft pick, which allows expectations to fall faster near the top of the draft.",
        lambda: make_pipeline(FunctionTransformer(np.log), LinearRegression()),
    ),
    "knn": (
        "Nearest neighbors",
        "The average production of the 32 training picks closest in overall draft slot.",
        lambda: KNeighborsRegressor(n_neighbors=32, weights="uniform", algorithm="kd_tree"),
    ),
}
COL_YARDS = {
    "passing_yards": "pass_yards",
    "rushing_yards": "rush_yards",
    "receiving_yards": "rec_yards",
}
COL_TDS = {
    "passing_tds": "pass_tds",
    "rushing_tds": "rush_tds",
    "receiving_tds": "rec_tds",
}


def pick_features(picks):
    return np.asarray(picks, dtype=float).reshape(-1, 1)


def predict(model, picks):
    # An expected production total has a floor of zero.
    return np.maximum(0, model.predict(pick_features(picks)))


def filter_stats(draft, stats):
    stats = stats[stats["season_type"].eq("REG")]
    expected_seasons = set(range(FIRST_DRAFT, LAST_DRAFT + WINDOW))
    if not expected_seasons.issubset(stats["season"]):
        raise ValueError("Regular-season data does not cover the complete observation window")
    if stats.duplicated(["player_id", "season"]).any():
        raise ValueError("Expected one regular-season stats row per player and season")
    if draft.duplicated(["draft_year", "pick"]).any() or draft["gsis_id"].dropna().duplicated().any():
        raise ValueError("Duplicate draft pick or player ID")
    return {key: group.set_index("season") for key, group in stats.groupby("player_id")}


def can_infer_zero(pick, yard_columns, td_columns):
    if pd.isna(pick.games) or pick.games == 0:
        return True
    career_fields = [COL_YARDS[column] for column in yard_columns] + [COL_TDS[column] for column in td_columns]
    return all(getattr(pick, column) == 0 for column in career_fields)


def collect_players(draft, player_stats, yard_columns, td_columns):
    players = []
    for pick in draft.itertuples(index=False):
        seasons = list(range(pick.draft_year, pick.draft_year + WINDOW))
        history = player_stats.get(pick.gsis_id)
        year_rows = history.reindex(seasons) if history is not None else None
        matched = year_rows is not None and year_rows["player_id"].notna().any()
        inferred_zero = not matched and can_infer_zero(pick, yard_columns, td_columns)
        if matched:
            yards = year_rows[list(yard_columns)].sum(axis=1).astype(int).tolist()
            touchdowns = year_rows[list(td_columns)].sum(axis=1).astype(int).tolist()
        elif inferred_zero:
            yards = [0] * WINDOW
            touchdowns = [0] * WINDOW
        else:
            yards = touchdowns = [None] * WINDOW

        players.append({
            "id": f"{pick.draft_year}-{pick.pick}",
            "name": pick.pfr_player_name,
            "team": pick.team,
            "college": pick.college if pd.notna(pick.college) else None,
            "year": pick.draft_year,
            "round": pick.round,
            "pick": pick.pick,
            "actual": sum(yards) if yards[0] is not None else None,
            "touchdowns": sum(touchdowns) if touchdowns[0] is not None else None,
            "seasons": yards,
            "source": "season_stats" if matched else "zero" if inferred_zero else "missing",
            "scores": {},
        })
    return players


def fit_position(players, max_pick):
    scored = [player for player in players if player["actual"] is not None]
    picks = np.array([player["pick"] for player in scored])
    years = np.array([player["year"] for player in scored])
    actual = np.array([player["actual"] for player in scored])
    training = years < FIRST_HOLDOUT
    results = {}

    for key, (label, description, factory) in MODELS.items():
        benchmark = factory().fit(pick_features(picks[training]), actual[training])
        # Calibrate categories from predictions that exclude the player's whole draft class.
        calibration = []
        for year in np.unique(years[training]):
            fold = years == year
            fit = training & ~fold
            model = factory().fit(pick_features(picks[fit]), actual[fit])
            calibration.extend(actual[fold] - predict(model, picks[fold]))
        lower, upper = np.quantile(calibration, [0.25, 0.75])
        lower, upper = min(0, float(lower)), max(0, float(upper))

        curve = predict(benchmark, range(1, max_pick + 1))
        for player in players:
            expected = int(np.rint(curve[player["pick"] - 1]))
            delta = None if player["actual"] is None else player["actual"] - expected
            category = "unscored"
            if delta is not None:
                category = "steal" if delta > upper else "bust" if delta < lower else "typical"
            player["scores"][key] = {"expected": expected, "value": delta, "category": category}

        displayed_errors = np.array([
            player["scores"][key]["value"] for player in scored if player["year"] >= FIRST_HOLDOUT
        ])
        results[key] = {
            "label": label,
            "description": description,
            "curve": np.rint(curve).astype(int).tolist(),
            "cutoffs": [lower, upper],
            "mae": round(float(np.mean(np.abs(displayed_errors))), 1),
            "rmse": round(float(np.sqrt(np.mean(displayed_errors ** 2))), 1),
        }
    counts = {"training": int(training.sum()), "holdout": int((~training).sum())}
    return results, counts


def build(draft_path, stats_path):
    draft = pd.read_csv(draft_path)
    draft = draft[draft["draft_year"].between(FIRST_DRAFT, LAST_DRAFT)]
    stats = pd.read_csv(stats_path)
    player_stats = filter_stats(draft, stats)
    max_pick = int(draft["pick"].max())
    result = {
        "firstDraft": FIRST_DRAFT,
        "lastDraft": LAST_DRAFT,
        "firstHoldout": FIRST_HOLDOUT,
        "window": WINDOW,
        "maxPick": max_pick,
        "positions": {},
    }
    for position, (label, metric, yards, touchdowns) in POSITIONS.items():
        players = collect_players(draft[draft["position"].eq(position)], player_stats, yards, touchdowns)
        models, counts = fit_position(players, max_pick)
        result["positions"][position] = {
            "label": label, "metric": metric, "players": players, "models": models, "counts": counts,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Directory containing both project CSVs")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(build(args.data / "draft_picks.csv", args.data / "player_season_stats.csv"),
                   separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
