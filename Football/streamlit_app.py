import json
from math import ceil, floor
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


DATA_PATH = Path(__file__).with_name("draft-data.json")
COLORS = {"Steal": "#b9ed83", "Typical": "#a7bbab", "Bust": "#ffa38e"}


@st.cache_data
def load_snapshot():
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


def player_table(position, model_key):
    rows = []
    for player in position["players"]:
        score = player["scores"][model_key]
        rows.append({
            "ID": player["id"],
            "Player": player["name"],
            "Team": player["team"],
            "College": player["college"],
            "Draft season": player["year"],
            "Round": player["round"],
            "Pick": player["pick"],
            "Actual yards": player["actual"],
            "Expected yards": score["expected"],
            "Draft value": score["value"],
            "Result": score["category"].capitalize(),
            "Touchdowns": player["touchdowns"],
            "Season yards": player["seasons"],
            "Source": player["source"],
        })
    return pd.DataFrame(rows).set_index("ID")


def production_chart(cohort, model, metric, max_pick, y_min, y_max):
    fig = go.Figure()
    for category, color in COLORS.items():
        group = cohort[cohort["Result"].eq(category)]
        if group.empty:
            continue
        fig.add_scatter(
            x=group["Pick"].tolist(), y=group["Actual yards"].tolist(),
            mode="markers", name=category,
            marker={"color": color, "size": 8, "opacity": 0.72},
            customdata=list(zip(group.index, group["Player"], group["Draft season"], group["Draft value"])),
            hovertemplate=(
                "<b>%{customdata[1]}</b> · %{customdata[2]}<br>"
                "Pick %{x} · %{y:,.0f} yd<br>Draft value %{customdata[3]:+,.0f} yd<extra></extra>"
            ),
        )
    fig.add_scatter(
        x=list(range(1, max_pick + 1)), y=model["curve"],
        mode="lines", name="Expected",
        line={"color": "#bfcaff", "dash": "dash", "width": 2},
        hoverinfo="skip",
    )
    fig.update_layout(
        height=380, margin={"l": 12, "r": 12, "t": 10, "b": 12},
        xaxis={"title": "Overall draft pick", "range": [0, max_pick + 4]},
        yaxis={"title": metric, "range": [y_min, y_max]},
        legend={"orientation": "h", "y": 1.11},
        clickmode="event+select",
    )
    return fig


def format_yards(value, signed=False):
    if pd.isna(value):
        return "—"
    return f"{value:+,.0f} yd" if signed and value else f"{value:,.0f} yd"


def compare_players(players, selected_ids, window):
    records = {}
    for player_id in selected_ids:
        player = players.loc[player_id]
        name = f"{player['Player']} · {player['Draft season']}"
        stats = {
            "Draft": f"{player['Draft season']} · R{player['Round']} · #{player['Pick']}",
            "Draft team": player["Team"],
            "College": player["College"] or "—",
            "Actual yards": format_yards(player["Actual yards"]),
            "Expected yards": format_yards(player["Expected yards"]),
            "Draft value": format_yards(player["Draft value"], signed=True),
            "Result": player["Result"],
            "Touchdowns": "—" if pd.isna(player["Touchdowns"]) else f"{player['Touchdowns']:,.0f}",
        }
        for index in range(window):
            stats[f"Season {index + 1} yards"] = format_yards(player["Season yards"][index])
        records[name] = stats
    return pd.DataFrame(records)


def main():
    st.set_page_config(page_title="NFL Draft Steals & Busts", layout="wide")
    st.caption("ECLIPSE ANALYTICS · NFL DRAFT VALUE")
    st.title("NFL Draft Steals & Busts")

    try:
        data = load_snapshot()
    except (OSError, json.JSONDecodeError):
        st.error("Put draft-data.json beside streamlit_app.py, or regenerate it using build_data.py.")
        st.stop()

    first_year, last_year = data["firstDraft"], data["lastDraft"]
    first_holdout, window = data["firstHoldout"], data["window"]
    position_labels = {key: group["label"] for key, group in data["positions"].items()}
    st.write(f"Compare the first {window} NFL seasons with draft-slot expectations. Draft classes {first_year}–{last_year}.")
    pos_col, year_col, round_col, model_col = st.columns([1.15, 1, 1, 1.3])
    position_key = pos_col.radio("Position", list(position_labels), horizontal=True)
    position = data["positions"][position_key]
    year = year_col.selectbox("Draft season", [None, *range(last_year, first_year - 1, -1)],
                              format_func=lambda value: "All seasons" if value is None else str(value))
    draft_round = round_col.selectbox("Draft round", [None, *range(1, 8)],
                                     format_func=lambda value: "All rounds" if value is None else f"Round {value}")
    model_key = model_col.selectbox("Benchmark model", list(position["models"]),
                                   format_func=lambda key: position["models"][key]["label"])
    model = position["models"][model_key]
    metric = position["metric"]
    players = player_table(position, model_key)
    cohort = players
    if year is not None:
        cohort = cohort[cohort["Draft season"].eq(year)]
    if draft_round is not None:
        cohort = cohort[cohort["Round"].eq(draft_round)]
    cohort = cohort.sort_values(["Draft value", "Pick", "Draft season"], ascending=[False, True, False])
    counts = cohort["Result"].value_counts()

    picks_metric, steals_metric, busts_metric, top_metric = st.columns(4)
    picks_metric.metric("Draft picks", f"{len(cohort):,}")
    steals_metric.metric("Steals", f"{counts.get('Steal', 0):,}")
    busts_metric.metric("Busts", f"{counts.get('Bust', 0):,}")
    top_metric.metric("Highest draft value", format_yards(cohort["Draft value"].max(), signed=True))

    chart_col, detail_col = st.columns([3, 2], gap="large")
    spotlight_key = f"spotlight_{position_key}"
    compare_key = f"comparison_{position_key}"
    remembered_key = f"pins_{position_key}"
    if compare_key not in st.session_state:
        st.session_state[compare_key] = st.session_state.get(remembered_key, []).copy()

    def remember_pins():
        st.session_state[remembered_key] = st.session_state[compare_key].copy()

    def pin_player(player_id):
        ids = st.session_state[compare_key]
        if player_id not in ids and len(ids) < 3:
            st.session_state[compare_key] = [*ids, player_id]
            remember_pins()

    def remember_chart_selection():
        points = st.session_state[chart_key]["selection"]["points"]
        if points and points[-1].get("customdata"):
            st.session_state[spotlight_key] = points[-1]["customdata"][0]

    def option_label(player_id):
        player = players.loc[player_id]
        return f"{player['Player']} · {player['Draft season']} · #{player['Pick']}"

    with chart_col:
        st.subheader("Production by draft pick")
        scored = cohort[cohort["Actual yards"].notna()]
        if scored.empty:
            st.info("No scored players match these filters.")
        else:
            chart_key = f"chart_{position_key}_{year}_{draft_round}_{model_key}"
            max_pick = data["maxPick"]
            minimum = min(0, players["Actual yards"].min()) * 1.05
            maximum = max(players["Actual yards"].max(), max(model["curve"])) * 1.05
            fig = production_chart(scored, model, metric, max_pick, minimum, maximum)
            st.plotly_chart(fig, width="stretch", key=chart_key,
                            on_select=remember_chart_selection, selection_mode="points",
                            config={"displayModeBar": False})
            st.caption("Click a player dot to update the spotlight. Hover to see their draft value.")

    with detail_col:
        st.subheader("Player spotlight")
        if cohort.empty:
            st.caption("Choose another draft season or round to see players.")
        else:
            if st.session_state.get(spotlight_key) not in cohort.index:
                st.session_state[spotlight_key] = cohort.index[0]
            player_id = st.selectbox("Player", cohort.index.tolist(), format_func=option_label,
                                     key=spotlight_key)
            player = players.loc[player_id]
            st.write(f"**{player['Result']}** · {player['Team']} · {format_yards(player['Draft value'], signed=True)} vs expected")
            actual_col, expected_col = st.columns(2)
            actual_col.metric("Actual yards", format_yards(player["Actual yards"]))
            expected_col.metric("Expected yards", format_yards(player["Expected yards"]))
            if player["Source"] == "missing":
                st.caption("Four-season production is unavailable for this player.")
            else:
                seasons = pd.DataFrame({
                    "NFL season": [str(player["Draft season"] + i) for i in range(window)],
                    "Yards": player["Season yards"],
                }).set_index("NFL season")
                st.bar_chart(seasons, height=142)
                if player["Source"] == "zero":
                    st.caption("Draft records support zero credited production.")
            pins = st.session_state[compare_key]
            st.button("Pin player for comparison", on_click=pin_player, args=(player_id,),
                      disabled=player_id in pins or len(pins) >= 3)

    rankings_tab, compare_tab, lab_tab = st.tabs(["Player rankings", "Compare players", "Model lab"])
    with rankings_tab:
        st.caption(f"{position['label']} · {metric} · Draft value = actual yards − expected yards")
        search_col, class_col, sort_col = st.columns([2, 1, 1])
        search = search_col.text_input("Search players").strip()
        category = class_col.selectbox("Result", ["All players", "Steal", "Bust", "Typical", "Unscored"])
        sort = sort_col.selectbox("Sort by", ["Highest value", "Lowest value", "Most yards", "Earliest pick"])
        ranked = cohort[cohort["Player"].str.contains(search, case=False, regex=False)]
        if category != "All players":
            ranked = ranked[ranked["Result"].eq(category)]
        sort_field, ascending = {
            "Highest value": ("Draft value", False),
            "Lowest value": ("Draft value", True),
            "Most yards": ("Actual yards", False),
            "Earliest pick": ("Pick", True),
        }[sort]
        ranked = ranked.sort_values(sort_field, ascending=ascending, kind="stable")
        st.caption(f"{len(ranked):,} matching players")
        columns = ["Player", "Team", "Draft season", "Round", "Pick",
                   "Actual yards", "Expected yards", "Draft value", "Result"]
        st.dataframe(ranked[columns], hide_index=True, width="stretch", height=440,
                     placeholder="—", column_config={
                         field: st.column_config.NumberColumn(format="localized")
                         for field in ("Actual yards", "Expected yards", "Draft value")
                     })

    with compare_tab:
        selected_ids = st.multiselect("Compare up to three players at this position",
                                      players.index.tolist(), format_func=option_label,
                                      max_selections=3, key=compare_key, on_change=remember_pins)
        if selected_ids:
            st.dataframe(compare_players(players, selected_ids, window), width="stretch")
        else:
            st.caption("Choose names above or pin a player from the spotlight.")

    with lab_tab:
        counts = position["counts"]
        st.caption(f"{counts['training']:,} training picks ({first_year}–{first_holdout - 1}) and "
                   f"{counts['holdout']:,} held-out picks ({first_holdout}–{last_year}). Errors are in yards.")
        scores = pd.DataFrame([
            {"Benchmark model": item["label"], "MAE (yd)": item["mae"], "RMSE (yd)": item["rmse"]}
            for item in position["models"].values()
        ])
        st.dataframe(scores, hide_index=True, width="stretch")
        st.write(f"**{model['label']}** · {model['description']}")
        lower, upper = model["cutoffs"]
        st.caption(f"Steal ≥ {floor(upper) + 1:+,} yd · Bust ≤ {ceil(lower) - 1:+,} yd")

    with st.expander("Data and methodology"):
        st.write(
            f"Production sums regular-season yards from the draft year through the next {window - 1} seasons, "
            "across teams. QBs use passing yards, WRs use receiving yards, and RBs use rushing plus receiving yards."
        )
        st.write(
            "Benchmarks use overall pick within each position. Steal and bust cutoffs use the upper and lower "
            "quarters of training residuals, with each draft class left out of its own calibration fit. "
            "MAE and RMSE measure performance on held-out draft classes."
        )
        st.write(
            "Season gaps contribute zero credited yards. Picks with no matched production are scored at zero "
            "where the draft record supports it. Three players with unavailable production are marked unscored."
        )
        st.markdown("[Eclipse Analytics data and notebooks](https://github.com/rbrbrb2005-create/Eclipse-Project---Football)")


if __name__ == "__main__":
    main()
