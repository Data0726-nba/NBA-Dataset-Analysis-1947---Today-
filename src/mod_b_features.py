"""Mod B (player next game) features for the app.

Same calculations as features_mod_b.ipynb, but for ONE season, so the app can
also build the features of a game that has not been played yet.
Every feature only uses games played before the row's game.
"""
import numpy as np
import pandas as pd

STATS = [("points", "pts"), ("reboundsTotal", "reb"), ("assists", "ast")]
ROTATION_MIN = 15       # teammates with 15+ min (last 5 games) count as rotation players
OPP_COLS = ["opp_pts_allowed_last10", "opp_reb_allowed_last10", "opp_ast_allowed_last10",
            "opp_fga_allowed_last10", "opp_margin_last10"]

RAW_COLS = ["personId", "gameId", "season", "gameDateTimeEst", "gameType", "home",
            "numMinutes", "points", "reboundsTotal", "assists", "fieldGoalsAttempted",
            "freeThrowsAttempted", "threePointersAttempted", "reboundsOffensive", "turnovers",
            "plusMinusPoints", "startingPosition", "age",
            "playerteamId", "opponentteamId", "teamScore", "opponentScore"]


def past(g, col, window=None, kind="mean"):
    """Statistic of the previous games in the group (current game excluded)."""
    if kind == "expanding":
        return g[col].transform(lambda s: s.shift(1).expanding().mean())
    if kind == "ewm":
        return g[col].transform(lambda s: s.shift(1).ewm(span=window, ignore_na=True).mean())
    if kind == "std":
        return g[col].transform(lambda s: s.shift(1).rolling(window, min_periods=2).std())
    return g[col].transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())


def season_features(players, season):
    """Features of every player-game in `season`. players: clean_players rows (RAW_COLS)."""
    order = ["personId", "gameDateTimeEst", "gameId"]
    df = players[players["season"] == season].sort_values(order).reset_index(drop=True)
    df["numMinutes"] = df["numMinutes"].astype("float64")

    # Player form this season
    g = df.groupby("personId")
    for w in [3, 5, 10]:
        df[f"pts_last{w}"] = past(g, "points", w)
    df["min_last1"] = g["numMinutes"].shift(1)
    for name, col, w in [("reb_last5", "reboundsTotal", 5), ("ast_last5", "assists", 5),
                         ("min_last5", "numMinutes", 5), ("min_last10", "numMinutes", 10),
                         ("fga_last5", "fieldGoalsAttempted", 5), ("fta_last5", "freeThrowsAttempted", 5),
                         ("fg3a_last5", "threePointersAttempted", 5), ("oreb_last10", "reboundsOffensive", 10),
                         ("tov_last10", "turnovers", 10), ("pm_last10", "plusMinusPoints", 10),
                         ("reb_last10", "reboundsTotal", 10), ("ast_last10", "assists", 10)]:
        df[name] = past(g, col, w)
    for col, s in STATS:
        df[f"{s}_season"] = past(g, col, kind="expanding")
        df[f"{s}_ewm"] = past(g, col, 5, kind="ewm")
    df["pts_std10"] = past(g, "points", 10, kind="std").fillna(0)
    df["pts_share"] = df["points"] / df["teamScore"].replace(0, np.nan)
    df["pts_share_last10"] = past(g, "pts_share", 10)

    # Game context
    df["is_home"] = df["home"].astype(int)
    df["days_rest"] = g["gameDateTimeEst"].diff().dt.days.clip(upper=7)
    df["is_b2b"] = (df["days_rest"] <= 1).astype(int)
    df["games_in_season"] = g.cumcount()
    df["is_playoff"] = (df["gameType"] == "Playoffs").astype(int)

    # Previous season averages
    prev = players[players["season"] == season - 1].groupby("personId")[[c for c, _ in STATS]].mean()
    for col, s in STATS:
        df[f"prev_season_{s}"] = df["personId"].map(prev[col]).fillna(df[f"{s}_season"])

    # Career level: needs the full history of this season's players
    hist = players[players["personId"].isin(df["personId"]) & (players["season"] <= season)]
    hist = hist.sort_values(order).reset_index(drop=True)
    hist["numMinutes"] = hist["numMinutes"].astype("float64")
    hg = hist.groupby("personId")
    for col, s in STATS + [("numMinutes", "min")]:
        hist[f"{s}_car_ewm"] = past(hg, col, 15, kind="ewm")
    car = [f"{s}_car_ewm" for s in ["pts", "reb", "ast", "min"]]
    df = df.merge(hist.loc[hist["season"] == season, ["personId", "gameId"] + car],
                  on=["personId", "gameId"], validate="one_to_one")

    # Line-up
    key = [df["playerteamId"], df["gameId"]]
    marked = df["startingPosition"].notna()
    n_marked = marked.groupby(key).transform("sum")
    rank = df["min_last5"].fillna(0).groupby(key).rank(ascending=False, method="first")
    df["starter_now"] = np.where(n_marked == 5, marked, rank <= 5).astype(int)
    df["starter_last5"] = past(df.groupby("personId"), "starter_now", 5)

    rotation = df["min_last5"].fillna(0) >= ROTATION_MIN
    for _, s in STATS:
        df[f"rot_{s}"] = df[f"{s}_season"].where(rotation, 0).fillna(0)
    avail = (df.groupby(["playerteamId", "gameId"], as_index=False)
               .agg(date=("gameDateTimeEst", "first"), **{f"{s}_sum": (f"rot_{s}", "sum") for _, s in STATS})
               .sort_values(["playerteamId", "date", "gameId"]))
    for _, s in STATS:
        avail[f"{s}_usual"] = past(avail.groupby("playerteamId"), f"{s}_sum", 10)
    df = df.merge(avail.drop(columns="date"), on=["playerteamId", "gameId"], validate="many_to_one")
    for _, s in STATS:
        df[f"team_{s}_avail"] = df[f"{s}_sum"] - df[f"rot_{s}"]
        df[f"team_{s}_missing"] = df[f"{s}_usual"] - df[f"{s}_sum"]

    # Own team and opponent
    team = (df.groupby(["playerteamId", "gameId"], as_index=False)
              .agg(date=("gameDateTimeEst", "first"), fga=("fieldGoalsAttempted", "sum"),
                   scored=("teamScore", "first"), allowed=("opponentScore", "first"))
              .sort_values(["playerteamId", "date", "gameId"]))
    team["margin"] = team["scored"] - team["allowed"]
    tg = team.groupby("playerteamId")
    team["team_fga_last10"] = past(tg, "fga", 10)
    team["team_margin_last10"] = past(tg, "margin", 10)
    team["opp_pts_allowed_last10"] = past(tg, "allowed", 10)
    df = df.merge(team[["playerteamId", "gameId", "team_fga_last10", "team_margin_last10"]],
                  on=["playerteamId", "gameId"], validate="many_to_one")
    opp = team[["playerteamId", "gameId", "opp_pts_allowed_last10", "team_margin_last10"]].rename(
        columns={"playerteamId": "opponentteamId", "team_margin_last10": "opp_margin_last10"})
    df = df.merge(opp, on=["opponentteamId", "gameId"], how="left", validate="many_to_one")

    defence = (df.groupby(["opponentteamId", "gameId"], as_index=False)
                 .agg(date=("gameDateTimeEst", "first"), reb=("reboundsTotal", "sum"),
                      ast=("assists", "sum"), fga=("fieldGoalsAttempted", "sum"))
                 .sort_values(["opponentteamId", "date", "gameId"]))
    for c in ["reb", "ast", "fga"]:
        defence[f"opp_{c}_allowed_last10"] = past(defence.groupby("opponentteamId"), c, 10)
    return df.merge(defence.drop(columns=["date", "reb", "ast", "fga"]),
                    on=["opponentteamId", "gameId"], how="left", validate="many_to_one")


def next_game_state(players):
    """State of every current player and team right after the last game in `players`.

    A placeholder game (no stats) is added after the last day for every team, so
    the features come from the same code as the training data.
    Returns (player_state, team_state). Rest, home, opponent and availability are
    filled in later, when the user picks a game (see predict_rows).
    """
    season = int(players["season"].max())
    now = players[players["season"] == season].sort_values("gameDateTimeEst")
    last = now.groupby("personId").tail(1)
    teams = sorted(now["playerteamId"].unique())
    pair = {t: teams[i ^ 1] for i, t in enumerate(teams)}            # any opponent, replaced later
    future = pd.DataFrame({
        "personId": last["personId"], "season": season, "playerteamId": last["playerteamId"],
        "opponentteamId": last["playerteamId"].map(pair), "home": 0.0, "gameType": "Regular Season",
        "gameId": [-(teams.index(t) // 2 + 1) for t in last["playerteamId"]],
        "gameDateTimeEst": now["gameDateTimeEst"].max() + pd.Timedelta(days=1), "age": last["age"]})
    f = season_features(pd.concat([players, future], ignore_index=True), season)

    real = f[f["gameId"] > 0].sort_values("gameDateTimeEst")
    state = f[f["gameId"] < 0].drop(columns=["points", "reboundsTotal", "assists", "opponentteamId"])
    lastgame = real.groupby("personId").tail(1).set_index("personId")
    state["last_game"] = state["personId"].map(lastgame["gameDateTimeEst"])
    state["starter_now"] = state["personId"].map(lastgame["starter_now"])
    # team games since the player last played
    tdates = real.groupby("playerteamId")["gameDateTimeEst"].unique()
    state["games_missed"] = [int((pd.DatetimeIndex(tdates[t]) > d).sum())
                             for t, d in zip(state["playerteamId"], state["last_game"])]
    team_state = (f[f["gameId"] < 0].drop_duplicates("opponentteamId")
                  .set_index("opponentteamId")[OPP_COLS])
    return state.reset_index(drop=True), team_state


def predict_rows(state, team_state, team, opp, is_home, date, out=(), starters=None):
    """Feature rows of `team`'s players for one chosen game. out: personIds not playing."""
    rows = state[(state["playerteamId"] == team) & ~state["personId"].isin(list(out))].copy()
    tip_off = pd.Timestamp(date)
    if tip_off == tip_off.normalize():                 # only a date: assume a usual start time
        tip_off += pd.Timedelta(hours=19, minutes=30)
    rows["is_home"] = int(is_home)
    rows["days_rest"] = (tip_off - rows["last_game"]).dt.days.clip(0, 7)
    rows["is_b2b"] = (rows["days_rest"] <= 1).astype(int)
    if starters is not None:
        rows["starter_now"] = rows["personId"].isin(list(starters)).astype(int)
    for c in OPP_COLS:
        rows[c] = team_state.loc[opp, c]
    for _, s in STATS:
        total = rows[f"rot_{s}"].sum()
        rows[f"team_{s}_avail"] = total - rows[f"rot_{s}"]
        rows[f"team_{s}_missing"] = rows[f"{s}_usual"] - total
    return rows
