import os
from datetime import date

import pandas as pd
import streamlit as st

import nbalib

st.set_page_config(page_title="NBA Score Predictor", layout="wide")
st.title("NBA Score Predictor")

# ---------------- Load the trained model ----------------
if not os.path.exists(nbalib.DATA_FILE):
    st.error("games_all.csv not found. Put it in the same folder as app.py.")
    st.stop()


@st.cache_resource
def get_state(mtime):
    """Load the saved model. If it's missing or unreadable (for example a web host running a
    different Python or scikit-learn version), train a fresh one from games_all.csv."""
    try:
        s = nbalib.load_state()
        if "retro" in s:        # older saved models don't have the past-game estimates
            return s
    except Exception:
        pass
    with st.spinner("Setting up the model (about 30 seconds)..."):
        return nbalib.train_final()


@st.cache_data
def get_results(mtime):
    return nbalib.results_table()


@st.cache_data(ttl=600, show_spinner=False)
def get_schedule(day_iso, id_items):
    d = date.fromisoformat(day_iso)
    saved, saved_at = nbalib.load_saved_schedule(d)     # schedule.json first (works on web hosts)
    if saved is not None:
        return saved, saved_at
    return nbalib.fetch_schedule(d, dict(id_items), timeout=10), None   # otherwise try NBA.com live


state_mtime = os.path.getmtime(nbalib.STATE_FILE) if os.path.exists(nbalib.STATE_FILE) else 0
state = get_state(state_mtime)
results = get_results(os.path.getmtime(nbalib.DATA_FILE))
id_to_abbr = {info["id"]: abbr for abbr, info in state["teams"].items()}


def team_name(abbr):
    return state["teams"].get(abbr, {}).get("name", abbr)


# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Model")
    st.write(f"Trained on {state['n_games']:,} games")
    st.write(f"Data through {state['trained_through']:%b %d, %Y}")
    st.write(f"Elo settings: K={state['K']}, home edge={state['edge']}")
    hosted = nbalib.is_hosted()
    if hosted:
        st.caption("Game data and schedule are updated by the app's owner every few days.")
    else:
        st.caption("Click below to pull the newest games and retrain. Takes under a minute.")
    refreshed = False
    if (not hosted) and st.button("Refresh data and retrain"):
        with st.spinner("Pulling the latest games and retraining..."):
            try:
                nbalib.update_data()
                nbalib.train_final()
                refreshed = True
            except Exception as e:
                st.error(f"Refresh failed: {e}")
    if refreshed:
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()


# ---------------- Helpers ----------------
def show_prediction(home, away, day, status=""):
    p = nbalib.predict_game(state, home, away, day)
    margin = p["pred_margin"]
    fav = home if p["p_home"] >= 0.5 else away
    fav_prob = max(p["p_home"], 1 - p["p_home"])
    spread = f"{home} -{margin:.1f}" if margin > 0 else f"{away} -{abs(margin):.1f}"
    with st.container(border=True):
        c1, c2, c3 = st.columns([2, 2, 2])
        c1.markdown(f"**{team_name(away)}**  \n@ **{team_name(home)}**")
        if status:
            c1.caption(status)
        c2.metric("Predicted score", f"{away} {p['pred_away']:.0f} - {home} {p['pred_home']:.0f}")
        c3.markdown(f"**{fav}** to win, **{fav_prob * 100:.0f}%**")
        c3.progress(fav_prob)
        c3.caption(f"Spread: {spread}   |   Total: {p['pred_total']:.1f}")
        notes = []
        if p["rest_home"] == 1:
            notes.append(f"{home} is on a back-to-back")
        if p["rest_away"] == 1:
            notes.append(f"{away} is on a back-to-back")
        if notes:
            c3.caption("Note: " + "; ".join(notes))
    return p


def show_finished(home, away, day, row=None):
    """A finished game: first whether the prediction was right (green/red), then the final score."""
    pred = nbalib.past_prediction(state, home, away, day)
    with st.container(border=True):
        c1, c2 = st.columns([2, 4])
        c1.markdown(f"**{team_name(away)}**  \n@ **{team_name(home)}**")
        if row is None:
            c2.markdown("Game finished. The final score isn't in the data yet.")
            return
        home_won = row["home_pts"] > row["away_pts"]
        if pred is not None:
            picked = home if pred["pred_margin"] > 0 else away
            pct = max(pred["p_home"], 1 - pred["p_home"]) * 100
            if (pred["pred_margin"] > 0) == home_won:
                c2.markdown(f":green[**Prediction correct**] (picked {picked}, {pct:.0f}%)")
            else:
                c2.markdown(f":red[**Prediction incorrect**] (picked {picked}, {pct:.0f}%)")
        c2.markdown(f"**Final:** {away} {int(row['away_pts'])} - {home} {int(row['home_pts'])}")
        if pred is not None:
            note = ("Saved before the game." if pred["source"] == "saved" else
                    "Estimate from data available before the game, by a model trained on earlier "
                    "seasons only. Not part of your track record.")
            c2.caption(f"Predicted score: {away} {pred['pred_away']:.0f} - {home} {pred['pred_home']:.0f}. {note}")


tab_games, tab_match, tab_record, tab_teams = st.tabs(
    ["Games", "Any matchup", "Track record", "Team ratings"])

# ---------------- Games tab ----------------
with tab_games:
    day = st.date_input("Date", value=nbalib.nba_today(), key="games_date")
    # Finished games come straight from the data, so past dates work without any schedule lookup
    finished = results[results["game_date"] == pd.Timestamp(day)]
    games_list, err, saved_at = [], None, None
    if not (len(finished) and day < nbalib.nba_today()):
        try:
            games_list, saved_at = get_schedule(day.isoformat(), tuple(sorted(id_to_abbr.items())))
        except Exception as e:
            err = str(e)
    if saved_at:
        st.caption(f"Schedule saved on {saved_at}.")

    if err and not len(finished):
        st.warning("This date isn't in the saved schedule and NBA.com couldn't be reached. "
                   "Pick another date, or use the 'Any matchup' tab to choose teams yourself.")
    elif not games_list and not len(finished) and not err:
        st.info("No games found for this date. Try another date, or use the 'Any matchup' tab.")

    played = set(zip(finished["home"], finished["away"]))
    remaining = [g for g in games_list
                 if g[0] in state["teams"] and g[1] in state["teams"]
                 and (g[0], g[1]) not in played and "final" not in g[2].lower()]

    if len(finished):
        right, total, estimated = nbalib.day_record(state, results, day)
        if total:
            line = f"Daily record {day.month}/{day.day}: {right}/{total} {100 * right / total:.0f}%"
            if remaining:
                line += f"  ({len(remaining)} still to play)"
            st.subheader(line)
            if estimated:
                st.caption(f"{estimated} of these {total} are pre-game estimates for games you didn't "
                           "save before tip-off, so they aren't part of your track record.")

    for _, r in finished.iterrows():
        if r["home"] in state["teams"] and r["away"] in state["teams"]:
            show_finished(r["home"], r["away"], day, r)

    to_save = []
    for home, away, status in games_list:
        if home not in state["teams"] or away not in state["teams"] or (home, away) in played:
            continue
        if "final" in status.lower():      # finished, but the result isn't in the data yet
            show_finished(home, away, day)
            continue
        to_save.append(show_prediction(home, away, day, status))

    if to_save:
        if day < nbalib.nba_today():
            st.caption("Predictions for past dates can't be saved to the track record.")
        elif st.button("Save these predictions to my track record", key="save_games"):
            n = nbalib.save_predictions(to_save)
            st.success(f"Saved {n} predictions. They'll be graded after the games are played "
                       "and you refresh the data.")

# ---------------- Any matchup tab ----------------
with tab_match:
    abbrs = sorted(state["teams"], key=team_name)
    c1, c2, c3 = st.columns(3)
    fmt = lambda a: f"{team_name(a)} ({a})"
    m_home = c1.selectbox("Home team", abbrs, format_func=fmt, key="m_home")
    m_away = c2.selectbox("Away team", abbrs, index=1, format_func=fmt, key="m_away")
    m_day = c3.date_input("Game date", value=nbalib.nba_today(), key="m_date")
    if m_home == m_away:
        st.warning("Pick two different teams.")
    else:
        done_row = results[(results["game_date"] == pd.Timestamp(m_day))
                           & (results["home"] == m_home) & (results["away"] == m_away)]
        if len(done_row):
            show_finished(m_home, m_away, m_day, done_row.iloc[0])
        else:
            p = show_prediction(m_home, m_away, m_day)
            if m_day < nbalib.nba_today():
                st.caption("This date is in the past, so it can't be saved to the track record.")
            elif st.button("Save this prediction to my track record", key="save_match"):
                nbalib.save_predictions([p])
                st.success("Saved.")

# ---------------- Track record tab ----------------
with tab_record:
    log = nbalib.load_log()
    if log.empty:
        st.info("Nothing saved yet. On the Games tab, click 'Save these predictions' before tip-off, "
                "then come back after the games (and a data refresh) to see how the model did.")
    else:
        graded = nbalib.score_log(log)
        done = graded[graded["played"]]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Graded games", len(done))
        if len(done):
            c2.metric("Winner accuracy", f"{100 * done['correct'].mean():.1f}%")
            c3.metric("Avg margin error", f"{done['margin_err'].mean():.1f} pts")
            c4.metric("Avg score error (per team)", f"{done['score_err'].mean():.1f} pts")
            daily = (done.groupby("game_date")
                     .agg(right=("correct", "sum"), games=("correct", "count"))
                     .reset_index().sort_values("game_date", ascending=False))
            daily["Date"] = daily["game_date"].dt.strftime("%m/%d")
            daily["Record"] = daily.apply(lambda r: f"{int(r['right'])}/{int(r['games'])}", axis=1)
            daily["Win %"] = (100 * daily["right"] / daily["games"]).round(0).astype(int).astype(str) + "%"
            st.subheader("Daily record (your saved predictions)")
            st.dataframe(daily[["Date", "Record", "Win %"]], hide_index=True)
        st.caption(f"{int((~graded['played']).sum())} saved predictions are still waiting for results. "
                   "Use 'Refresh data and retrain' after games finish.")
        show = graded.copy()
        show["game_date"] = show["game_date"].dt.strftime("%Y-%m-%d")
        show["Predicted"] = show.apply(
            lambda r: f"{r['away']} {r['pred_away']:.0f} - {r['home']} {r['pred_home']:.0f}", axis=1)
        show["Actual"] = show.apply(
            lambda r: f"{r['away']} {int(r['away_pts'])} - {r['home']} {int(r['home_pts'])}"
            if r["played"] else "pending", axis=1)
        show["Prediction"] = show["correct"].map({1.0: "Correct", 0.0: "Incorrect"}).fillna("")
        show["Home win %"] = (show["p_home"] * 100).round(0)
        table = show[["game_date", "Prediction", "Actual", "Predicted", "Home win %"]].rename(
            columns={"game_date": "Date", "Actual": "Final score"})

        def color_verdict(v):
            if v == "Correct":
                return "color: green; font-weight: bold"
            if v == "Incorrect":
                return "color: red; font-weight: bold"
            return ""

        try:
            styler = table.style
            paint = getattr(styler, "map", None) or styler.applymap
            st.dataframe(paint(color_verdict, subset=["Prediction"]), hide_index=True)
        except Exception:
            st.dataframe(table, hide_index=True)

# ---------------- Team ratings tab ----------------
with tab_teams:
    rows = []
    for abbr, rec in state["recent"].items():
        rows.append({
            "Team": team_name(abbr),
            "Elo": round(state["elo"].get(abbr, 1500)),
            "Avg margin, last 5": round(sum(rec["margins"][-5:]) / max(len(rec["margins"][-5:]), 1), 1),
            "Pts scored, last 10": round(sum(rec["pf"]) / max(len(rec["pf"]), 1), 1),
            "Pts allowed, last 10": round(sum(rec["pa"]) / max(len(rec["pa"]), 1), 1),
        })
    table = pd.DataFrame(rows).sort_values("Elo", ascending=False)
    st.dataframe(table, hide_index=True)
