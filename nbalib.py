"""Shared code for the NBA predictor: data, features, models, predictions, track record."""
import json
import math
import os
import pickle
import time
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Files live next to this script, so it doesn't matter which folder you run from
BASE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE, "games_all.csv")
STATE_FILE = os.path.join(BASE, "model_state.pkl")
LOG_FILE = os.path.join(BASE, "predictions_log.csv")
SCHEDULE_FILE = os.path.join(BASE, "schedule.json")

# ---------------- Settings you can play with ----------------
MARGIN_CAP = 25          # in Elo updates, a blowout counts as at most this many points
BLOWOUT_DROP = 40        # games decided by more than this are left out of TRAINING only
TOTAL_OUTLIER_STD = 3    # games with a total this far from normal are left out of total-points training
WARMUP_SEASON = "2021-22"   # Elo is still learning here, so we don't train or score on it
TUNE_SEASON = "2022-23"     # K and home edge are tuned on this season only
# ------------------------------------------------------------

MARGIN_FEATURES = ["ELO_DIFF", "REST_DIFF", "B2B_H", "B2B_A", "FORM5_DIFF", "FORM10_DIFF"]
TOTAL_FEATURES = ["PF10_H", "PA10_H", "PF10_A", "PA10_A", "B2B_H", "B2B_A"]
LOG_COLS = ["logged_at", "game_date", "home", "away",
            "pred_home", "pred_away", "pred_margin", "pred_total", "p_home"]


# =====================================================================
# Data
# =====================================================================
def season_label(d):
    """The NBA season a date belongs to, e.g. Dec 2026 -> '2026-27'."""
    y = d.year if d.month >= 10 else d.year - 1
    return f"{y}-{str(y + 1)[-2:]}"


def is_hosted():
    """True when running on Streamlit Community Cloud (it mounts your repo under /mount/src)."""
    return BASE.replace("\\", "/").startswith("/mount/src")


def nba_today():
    """Today's date on the NBA's clock (US Eastern). Web servers run on UTC, which is a day ahead
    of the US every evening, so we can't just use date.today() there."""
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("America/New_York")).date()
    except Exception:
        return date.today()


def update_data():
    """Pull the current season from NBA.com and merge it into games_all.csv."""
    from nba_api.stats.endpoints import leaguegamefinder

    season = season_label(date.today())
    df = leaguegamefinder.LeagueGameFinder(
        season_nullable=season,
        league_id_nullable="00",
        season_type_nullable="Regular Season",
        timeout=60,
    ).get_data_frames()[0]
    if len(df) == 0:
        return 0
    df["SEASON"] = season
    old = pd.read_csv(DATA_FILE)
    old = old[old["SEASON"] != season]          # replace that season with the fresh pull
    pd.concat([old, df], ignore_index=True).to_csv(DATA_FILE, index=False)
    return len(df)


def load_raw():
    g = pd.read_csv(DATA_FILE)
    g = g.dropna(subset=["PTS", "WL", "PLUS_MINUS"]).copy()   # drop unfinished / broken rows
    g["GAME_ID"] = g["GAME_ID"].astype(str)
    g["GAME_DATE"] = pd.to_datetime(g["GAME_DATE"])
    return g.sort_values(["TEAM_ID", "GAME_DATE"]).reset_index(drop=True)


def add_team_features(g):
    """Rest, back-to-back, recent form and recent scoring for every team-game.
    Everything uses shift(1), so a game never sees its own result."""
    g["REST"] = g.groupby("TEAM_ID")["GAME_DATE"].diff().dt.days.fillna(4).clip(upper=4)
    g["B2B"] = (g["REST"] == 1).astype(int)
    g["PA"] = g["PTS"] - g["PLUS_MINUS"]          # points the team allowed

    by_season = g.groupby(["TEAM_ID", "SEASON"])["PLUS_MINUS"]
    g["FORM5"] = by_season.transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    g["FORM10"] = by_season.transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
    g[["FORM5", "FORM10"]] = g[["FORM5", "FORM10"]].fillna(0)

    league_pf = float(g["PTS"].mean())
    by_team = g.groupby("TEAM_ID")
    g["PF10"] = by_team["PTS"].transform(lambda s: s.shift(1).rolling(10, min_periods=3).mean())
    g["PA10"] = by_team["PA"].transform(lambda s: s.shift(1).rolling(10, min_periods=3).mean())
    g[["PF10", "PA10"]] = g[["PF10", "PA10"]].fillna(league_pf)
    return g, league_pf


def build_games(g):
    """One row per game (home team on the left, away team on the right)."""
    home = g[g["MATCHUP"].str.contains("vs.", regex=False)]
    away = g[g["MATCHUP"].str.contains("@", regex=False)]
    cols = ["GAME_ID", "GAME_DATE", "SEASON", "TEAM_ABBREVIATION", "PTS",
            "REST", "B2B", "FORM5", "FORM10", "PF10", "PA10"]
    games = home[cols].merge(away[cols], on="GAME_ID", suffixes=("_H", "_A"))
    games = games.sort_values(["GAME_DATE_H", "GAME_ID"]).reset_index(drop=True)
    games["MARGIN"] = games["PTS_H"] - games["PTS_A"]
    games["TOTAL"] = games["PTS_H"] + games["PTS_A"]
    games["HOME_WON"] = (games["MARGIN"] > 0).astype(int)
    return games


# =====================================================================
# Elo
# =====================================================================
def run_elo(games, K, home_edge):
    """Elo with margin-of-victory. Returns ratings BEFORE every game, plus the final ratings."""
    H = games["TEAM_ABBREVIATION_H"].values
    A = games["TEAM_ABBREVIATION_A"].values
    S = games["SEASON_H"].values
    M = games["MARGIN"].values
    elo, last = {}, None
    pre_h = np.zeros(len(games))
    pre_a = np.zeros(len(games))
    for i in range(len(games)):
        if S[i] != last:  # new season: pull ratings 25% back toward average
            for t in elo:
                elo[t] = 0.75 * elo[t] + 0.25 * 1500
            last = S[i]
        eh, ea = elo.get(H[i], 1500), elo.get(A[i], 1500)
        pre_h[i], pre_a[i] = eh, ea
        diff = eh + home_edge - ea
        p_home = 1 / (1 + 10 ** (-diff / 400))
        won = 1 if M[i] > 0 else 0
        capped = min(abs(M[i]), MARGIN_CAP)                       # outlier handling
        winner_diff = diff if won else -diff
        mult = ((capped + 3) ** 0.8) / (7.5 + 0.006 * winner_diff)  # bigger wins move ratings more
        change = K * mult * (won - p_home)
        elo[H[i]] = eh + change
        elo[A[i]] = ea - change
    return pre_h, pre_a, elo


def tune_elo(games):
    """Pick K and home edge using ONE season only (never the seasons we grade on)."""
    mask = (games["SEASON_H"] == TUNE_SEASON).values
    if not mask.any():
        return 20, 75
    M = games["MARGIN"].values
    best = None
    for K in [10, 15, 20, 25, 30]:
        for edge in [50, 75, 100, 125]:
            ph, pa, _ = run_elo(games, K, edge)
            mae = np.abs((ph + edge - pa) / 28 - M)[mask].mean()
            if best is None or mae < best[0]:
                best = (mae, K, edge)
    return best[1], best[2]


def add_model_features(games, K, edge):
    ph, pa, elo = run_elo(games, K, edge)
    games["ELO_DIFF"] = ph + edge - pa
    games["REST_DIFF"] = games["REST_H"] - games["REST_A"]
    games["FORM5_DIFF"] = games["FORM5_H"] - games["FORM5_A"]
    games["FORM10_DIFF"] = games["FORM10_H"] - games["FORM10_A"]
    return games, elo


def prepare():
    g, league_pf = add_team_features(load_raw())
    games = build_games(g)
    K, edge = tune_elo(games)
    games, elo = add_model_features(games, K, edge)
    return g, games, elo, K, edge, league_pf


# =====================================================================
# Models
# =====================================================================
def fit_models(train):
    """One model for the point margin, one for the total points. Outliers are dropped from training."""
    train = train[train["MARGIN"].abs() <= BLOWOUT_DROP]
    mu, sd = train["TOTAL"].mean(), train["TOTAL"].std()
    train_t = train[(train["TOTAL"] - mu).abs() <= TOTAL_OUTLIER_STD * sd]

    margin_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    margin_model.fit(train[MARGIN_FEATURES], train["MARGIN"])
    total_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    total_model.fit(train_t[TOTAL_FEATURES], train_t["TOTAL"])

    resid = train["MARGIN"] - margin_model.predict(train[MARGIN_FEATURES])
    sigma = float(resid.std())     # typical miss on the margin; turns a margin into a win probability
    return margin_model, total_model, sigma


def evaluate():
    """Walk-forward test: train on earlier seasons, predict the next one."""
    g, games, elo, K, edge, league_pf = prepare()
    print(f"Games loaded: {len(games)}   (Elo settings: K={K}, home edge={edge})")
    seasons = sorted(games["SEASON_H"].unique())
    parts = []
    for ts in [s for s in seasons if s > TUNE_SEASON]:
        test = games[games["SEASON_H"] == ts]
        train = games[(games["SEASON_H"] < ts) & (games["SEASON_H"] != WARMUP_SEASON)]
        if len(train) < 500 or len(test) == 0:
            continue
        margin_model, total_model, sigma = fit_models(train)
        part = test.copy()
        part["PRED_MARGIN"] = margin_model.predict(test[MARGIN_FEATURES])
        part["PRED_TOTAL"] = total_model.predict(test[TOTAL_FEATURES])
        part["NAIVE_TOTAL"] = train["TOTAL"].mean()
        part["P_HOME"] = ndtr(part["PRED_MARGIN"] / sigma)
        parts.append(part)
    if not parts:
        print("Not enough seasons to run the test.")
        return
    res = pd.concat(parts)
    won = res["MARGIN"] > 0

    print("\nWinner accuracy by season (full model):")
    for ts, p in res.groupby("SEASON_H"):
        acc = ((p["PRED_MARGIN"] > 0) == (p["MARGIN"] > 0)).mean()
        print(f"  {ts}: {100 * acc:.1f}%  ({len(p)} games)")

    ph = (res["PRED_TOTAL"] + res["PRED_MARGIN"]) / 2
    pa = (res["PRED_TOTAL"] - res["PRED_MARGIN"]) / 2
    print(f"\n{'':<28}{'Winner acc.':>13}{'Margin error':>15}")
    print(f"{'Plain Elo (baseline)':<28}{100 * ((res['ELO_DIFF'] > 0) == won).mean():>12.1f}%"
          f"{(res['ELO_DIFF'] / 28 - res['MARGIN']).abs().mean():>11.2f} pts")
    print(f"{'Full model':<28}{100 * ((res['PRED_MARGIN'] > 0) == won).mean():>12.1f}%"
          f"{(res['PRED_MARGIN'] - res['MARGIN']).abs().mean():>11.2f} pts")
    print(f"\nTotal points:  guessing the league average is off by "
          f"{(res['NAIVE_TOTAL'] - res['TOTAL']).abs().mean():.2f}, "
          f"the model is off by {(res['PRED_TOTAL'] - res['TOTAL']).abs().mean():.2f}")
    score_err = ((ph - res["PTS_H"]).abs().mean() + (pa - res["PTS_A"]).abs().mean()) / 2
    print(f"Each team's score: off by {score_err:.2f} points on average")

    print("\nCalibration (when the model likes a team this much, how often are they right?):")
    fav_p = np.maximum(res["P_HOME"], 1 - res["P_HOME"])
    fav_right = ((res["P_HOME"] > 0.5) == won)
    bins = pd.cut(fav_p, [0.5, 0.6, 0.7, 0.8, 1.0], labels=["50-60%", "60-70%", "70-80%", "80%+"],
                  include_lowest=True)
    for label in ["50-60%", "60-70%", "70-80%", "80%+"]:
        m = (bins == label)
        if m.sum():
            print(f"  {label:<8} {int(m.sum()):>5} games   model said {100 * fav_p[m].mean():.0f}%   "
                  f"actually won {100 * fav_right[m].mean():.0f}%")
    print(f"\nGames scored: {len(res)}")


def train_final():
    """Train on every game we have and save everything the app needs to predict."""
    g, games, elo, K, edge, league_pf = prepare()
    train = games[games["SEASON_H"] != WARMUP_SEASON]
    margin_model, total_model, sigma = fit_models(train)

    latest = g["SEASON"].max()
    teams, last_date, recent = {}, {}, {}
    for abbr in g[g["SEASON"] == latest]["TEAM_ABBREVIATION"].unique():
        tg = g[g["TEAM_ABBREVIATION"] == abbr].sort_values("GAME_DATE")
        last = tg.iloc[-1]
        teams[abbr] = {"id": int(last["TEAM_ID"]),
                       "name": str(last["TEAM_NAME"]) if "TEAM_NAME" in tg.columns else abbr}
        last_date[abbr] = last["GAME_DATE"]
        cur = tg[tg["SEASON"] == last["SEASON"]]
        recent[abbr] = {"margins": cur["PLUS_MINUS"].tail(10).tolist(),
                        "pf": tg["PTS"].tail(10).tolist(),
                        "pa": tg["PA"].tail(10).tolist()}

    # "Would the model have called it?" for finished games. Each season is predicted by a model
    # trained only on EARLIER seasons, with pre-game features, so it can't have seen the result.
    retro_parts = []
    for s in sorted(games["SEASON_H"].unique()):
        hist = games[(games["SEASON_H"] < s) & (games["SEASON_H"] != WARMUP_SEASON)]
        if s <= TUNE_SEASON or len(hist) < 500:
            continue
        mm, tm, sg = fit_models(hist)
        part = games[games["SEASON_H"] == s]
        mar = mm.predict(part[MARGIN_FEATURES])
        tot = tm.predict(part[TOTAL_FEATURES])
        retro_parts.append(pd.DataFrame({
            "game_date": part["GAME_DATE_H"].dt.normalize().values,
            "home": part["TEAM_ABBREVIATION_H"].values, "away": part["TEAM_ABBREVIATION_A"].values,
            "pred_margin": mar, "pred_total": tot,
            "pred_home": (tot + mar) / 2, "pred_away": (tot - mar) / 2,
            "p_home": ndtr(mar / sg)}))
    retro = pd.concat(retro_parts, ignore_index=True) if retro_parts else None

    state = {
        "retro": retro,
        "margin_model": margin_model, "total_model": total_model, "sigma": sigma,
        "elo": elo, "K": K, "edge": edge, "league_pf": league_pf,
        "teams": teams, "last_date": last_date, "recent": recent,
        "trained_through": games["GAME_DATE_H"].max(), "n_games": len(games),
    }
    with open(STATE_FILE, "wb") as f:
        pickle.dump(state, f)
    print(f"Saved model_state.pkl  (trained on {len(games)} games through "
          f"{state['trained_through']:%b %d, %Y})")
    return state


def load_state():
    with open(STATE_FILE, "rb") as f:
        return pickle.load(f)


# =====================================================================
# Predicting a game
# =====================================================================
def _mean(xs, default=0.0):
    return float(np.mean(xs)) if len(xs) else default


def _rest_days(state, team, gd):
    last = state["last_date"].get(team)
    if last is None:
        return 4
    r = (gd - last).days
    if r < 1:      # date is on/before their last game: no rest information, assume normal
        r = 2
    return min(r, 4)


def predict_game(state, home, away, game_date):
    gd = pd.Timestamp(game_date)
    rec_h = state["recent"].get(home, {"margins": [], "pf": [], "pa": []})
    rec_a = state["recent"].get(away, {"margins": [], "pf": [], "pa": []})
    lg = state["league_pf"]
    rest_h, rest_a = _rest_days(state, home, gd), _rest_days(state, away, gd)

    def pf_pa(rec):
        if len(rec["pf"]) >= 3:
            return _mean(rec["pf"][-10:], lg), _mean(rec["pa"][-10:], lg)
        return lg, lg

    pf_h, pa_h = pf_pa(rec_h)
    pf_a, pa_a = pf_pa(rec_a)
    feats = {
        "ELO_DIFF": state["elo"].get(home, 1500) + state["edge"] - state["elo"].get(away, 1500),
        "REST_DIFF": rest_h - rest_a,
        "B2B_H": int(rest_h == 1), "B2B_A": int(rest_a == 1),
        "FORM5_DIFF": _mean(rec_h["margins"][-5:]) - _mean(rec_a["margins"][-5:]),
        "FORM10_DIFF": _mean(rec_h["margins"][-10:]) - _mean(rec_a["margins"][-10:]),
        "PF10_H": pf_h, "PA10_H": pa_h, "PF10_A": pf_a, "PA10_A": pa_a,
    }
    margin = float(state["margin_model"].predict(pd.DataFrame([feats])[MARGIN_FEATURES])[0])
    total = float(state["total_model"].predict(pd.DataFrame([feats])[TOTAL_FEATURES])[0])
    return {
        "game_date": gd.date().isoformat(), "home": home, "away": away,
        "pred_home": (total + margin) / 2, "pred_away": (total - margin) / 2,
        "pred_margin": margin, "pred_total": total,
        "p_home": float(ndtr(margin / state["sigma"])),
        "rest_home": rest_h, "rest_away": rest_a,
    }


# =====================================================================
# Schedule
# =====================================================================
def fetch_schedule(d, id_to_abbr, timeout=30):
    """Games on a date as (home_abbr, away_abbr, status_text). Raises if the service can't be reached."""
    games, err = [], None
    try:
        from nba_api.stats.endpoints import scoreboardv2
        hdr = scoreboardv2.ScoreboardV2(game_date=d.strftime("%m/%d/%Y"), timeout=timeout).get_data_frames()[0]
        for _, r in hdr.iterrows():
            h = id_to_abbr.get(int(r["HOME_TEAM_ID"]))
            a = id_to_abbr.get(int(r["VISITOR_TEAM_ID"]))
            if h and a:
                games.append((h, a, str(r.get("GAME_STATUS_TEXT", "")).strip()))
    except Exception as e:
        err = str(e)
    if games:
        return games

    if d == nba_today():           # backup source: the live scoreboard (today only)
        try:
            from nba_api.live.nba.endpoints import scoreboard
            sb = scoreboard.ScoreBoard()
            sb_date = getattr(sb, "score_board_date", None)
            if sb_date is None or sb_date == d.isoformat():
                for gm in sb.games.get_dict():
                    games.append((gm["homeTeam"]["teamTricode"], gm["awayTeam"]["teamTricode"],
                                  str(gm.get("gameStatusText", "")).strip()))
            err = None
        except Exception as e:
            err = err or str(e)
    if not games and err:
        raise RuntimeError(err)
    return games


def save_schedule(days=10):
    """Run this on YOUR computer (NBA.com answers there). Saves the next few days of games to
    schedule.json so the online app can show them without calling NBA.com itself."""
    raw = load_raw()
    latest = raw[raw["SEASON"] == raw["SEASON"].max()]
    id_to_abbr = dict(zip(latest["TEAM_ID"].astype(int), latest["TEAM_ABBREVIATION"]))
    start = nba_today()
    out, last_err = {}, None
    for i in range(days):
        d = start + timedelta(days=i)
        try:
            out[d.isoformat()] = [list(x) for x in fetch_schedule(d, id_to_abbr, timeout=20)]
        except Exception as e:
            last_err = str(e)
        time.sleep(1)
    n_days = sum(1 for v in out.values() if v)
    if n_days == 0:       # don't overwrite a good file with an empty one
        raise RuntimeError(last_err or f"no games found in the next {days} days")
    with open(SCHEDULE_FILE, "w") as f:
        json.dump({"saved_at": datetime.now().strftime("%Y-%m-%d %H:%M"), "games": out}, f)
    return n_days


def load_saved_schedule(d):
    """(games, saved_at) from schedule.json, or (None, None) if that date isn't in the file."""
    try:
        with open(SCHEDULE_FILE) as f:
            data = json.load(f)
    except Exception:
        return None, None
    games = data.get("games", {}).get(d.isoformat())
    if games is None:
        return None, None
    return [tuple(x) for x in games], data.get("saved_at")


# =====================================================================
# Track record
# =====================================================================
def results_table():
    g = load_raw()
    home = g[g["MATCHUP"].str.contains("vs.", regex=False)]
    away = g[g["MATCHUP"].str.contains("@", regex=False)]
    r = home[["GAME_ID", "GAME_DATE", "TEAM_ABBREVIATION", "PTS"]].merge(
        away[["GAME_ID", "TEAM_ABBREVIATION", "PTS"]], on="GAME_ID", suffixes=("_H", "_A"))
    r = r.rename(columns={"GAME_DATE": "game_date", "TEAM_ABBREVIATION_H": "home",
                          "TEAM_ABBREVIATION_A": "away", "PTS_H": "home_pts", "PTS_A": "away_pts"})
    r["game_date"] = r["game_date"].dt.normalize()
    return r[["game_date", "home", "away", "home_pts", "away_pts"]]


def is_played(results, d, home, away):
    m = (results["game_date"] == pd.Timestamp(d)) & (results["home"] == home) & (results["away"] == away)
    return bool(m.any())


def past_prediction(state, home, away, d):
    """The prediction for a finished game: your saved one if there is one, otherwise the model's
    pre-game estimate. Returns a dict (with a 'source' of 'saved' or 'estimate') or None."""
    d = pd.Timestamp(d).normalize()
    log = load_log()
    if len(log):
        dates = pd.to_datetime(log["game_date"]).dt.normalize()
        m = log[(dates == d) & (log["home"] == home) & (log["away"] == away)]
        if len(m):
            r = m.iloc[-1]
            return {"pred_home": float(r["pred_home"]), "pred_away": float(r["pred_away"]),
                    "pred_margin": float(r["pred_margin"]), "p_home": float(r["p_home"]),
                    "source": "saved"}
    retro = state.get("retro")
    if retro is not None:
        m = retro[(retro["game_date"] == d) & (retro["home"] == home) & (retro["away"] == away)]
        if len(m):
            r = m.iloc[0]
            return {"pred_home": float(r["pred_home"]), "pred_away": float(r["pred_away"]),
                    "pred_margin": float(r["pred_margin"]), "p_home": float(r["p_home"]),
                    "source": "estimate"}
    return None


def day_record(state, results, d):
    """How the model did on one day's finished games: (right, total, how_many_were_estimates).
    Uses your saved prediction for a game if there is one, otherwise the pre-game estimate."""
    right = total = estimated = 0
    for _, r in results[results["game_date"] == pd.Timestamp(d).normalize()].iterrows():
        p = past_prediction(state, r["home"], r["away"], d)
        if p is None:
            continue
        total += 1
        right += int((p["pred_margin"] > 0) == (r["home_pts"] > r["away_pts"]))
        estimated += int(p["source"] == "estimate")
    return right, total, estimated


def save_predictions(preds):
    new = pd.DataFrame(preds)
    new["logged_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    new = new[LOG_COLS]
    if os.path.exists(LOG_FILE):
        new = pd.concat([pd.read_csv(LOG_FILE), new], ignore_index=True)
    new = new.drop_duplicates(subset=["game_date", "home", "away"], keep="last")
    new.to_csv(LOG_FILE, index=False)
    return len(preds)


def load_log():
    if not os.path.exists(LOG_FILE):
        return pd.DataFrame(columns=LOG_COLS)
    return pd.read_csv(LOG_FILE)


def score_log(log):
    """Match saved predictions to real results once the games have been played."""
    res = results_table()
    log = log.copy()
    log["game_date"] = pd.to_datetime(log["game_date"]).dt.normalize()
    m = log.merge(res, on=["game_date", "home", "away"], how="left")
    m["played"] = m["home_pts"].notna()
    m["actual_margin"] = m["home_pts"] - m["away_pts"]
    m["actual_total"] = m["home_pts"] + m["away_pts"]
    m["correct"] = ((m["pred_margin"] > 0) == (m["actual_margin"] > 0)).astype(float).where(m["played"])
    m["margin_err"] = (m["pred_margin"] - m["actual_margin"]).abs()
    m["total_err"] = (m["pred_total"] - m["actual_total"]).abs()
    m["score_err"] = ((m["pred_home"] - m["home_pts"]).abs() + (m["pred_away"] - m["away_pts"]).abs()) / 2
    return m.sort_values("game_date", ascending=False)
