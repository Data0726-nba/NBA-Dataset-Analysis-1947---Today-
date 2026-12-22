"""Builds the small tables the Streamlit app reads (data/app_ready/).

Run again whenever the data or a model changes:   python src/build_app_data.py
Only the season simulation (about a minute):      python src/build_app_data.py season
"""
import json
import pickle
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import mod_a_features as maf
import mod_b_features as mbf
import season_sim as ss

DATA, OUT = ROOT / "data", ROOT / "data" / "app_ready"
BUBBLE = (pd.Timestamp("2020-07-30"), pd.Timestamp("2020-10-11"))


def save(df, name, **kw):
    df.to_parquet(OUT / f"{name}.parquet", index=False, **kw)
    print(f"  {name:<18}{len(df):>9,} rows  {(OUT / f'{name}.parquet').stat().st_size / 1e6:6.2f} MB")


def mod_a_state(tg, elo):
    """Pre-game features of every current team for a game after its last one."""
    now = tg[tg["season_start"] == tg["season_start"].max()]
    teams = sorted(now["teamId"].unique())
    base = {"gameDay": now["gameDay"].max() + pd.Timedelta(days=1), "season": now["season"].iloc[0],
            "season_start": now["season_start"].iloc[0], "win": np.nan}
    rows = [{**base, "gameId": -(i // 2 + 1), "teamId": t, "opponentTeamId": teams[i ^ 1], "home": i % 2}
            for i, t in enumerate(teams)]
    f = maf.team_features(pd.concat([tg, pd.DataFrame(rows)], ignore_index=True), **elo)
    f = f[f["gameId"] < 0].drop(columns=["days_rest", "b2b"])
    f["last_game"] = f["teamId"].map(now.groupby("teamId")["gameDay"].max())
    return f[["teamId", "last_game"] + [c for c in maf.TEAM_FEATURES if c not in ("days_rest", "b2b")]]


def eras():
    """League averages per season, 1946-47 -> today (Games.csv + TeamStatistics.csv)."""
    g = pd.read_csv(DATA / "Games.csv", low_memory=False,
                    usecols=["gameId", "gameDateTimeEst", "homeScore", "awayScore", "gameType"])
    g = g[g["gameType"].isin(["Regular Season", "Playoffs", "Play-in Tournament", "Emirates NBA Cup",
                              "In-Season Tournament"]) | g["gameType"].isna()]
    g = g[(g["homeScore"] > 0) & (g["awayScore"] > 0)].copy()
    d = pd.to_datetime(g["gameDateTimeEst"], errors="coerce")
    g["season_start"] = d.dt.year - (d.dt.month < 8)
    g.loc[d.between("2020-07-01", "2020-10-31"), "season_start"] = 2019       # bubble
    t = pd.read_csv(DATA / "TeamStatistics.csv", low_memory=False,
                    usecols=["gameId", "fieldGoalsAttempted", "threePointersAttempted",
                             "freeThrowsAttempted", "reboundsOffensive", "turnovers"])
    t = t.merge(g[["gameId", "season_start"]], on="gameId")
    t = t[t["fieldGoalsAttempted"] > 40]                                     # box score really exists
    t["pace"] = (t["fieldGoalsAttempted"] + 0.44 * t["freeThrowsAttempted"]
                 - t["reboundsOffensive"] + t["turnovers"]).where(t["turnovers"] > 0)
    ts = t.groupby("season_start").agg(n=("gameId", "size"), fga=("fieldGoalsAttempted", "sum"),
                                       tpa=("threePointersAttempted", "sum"), pace=("pace", "mean"))
    g["home_win"] = g["homeScore"] > g["awayScore"]
    g["pts"] = (g["homeScore"] + g["awayScore"]) / 2
    e = g.groupby("season_start").agg(games=("gameId", "size"), pts=("pts", "mean"),
                                      home_win=("home_win", "mean"))
    enough = ts["n"] > e["games"].reindex(ts.index)                          # most games have a box score
    e["three_rate"] = (ts["tpa"] / ts["fga"]).where(enough & (ts.index >= 1979))
    e["pace"] = ts["pace"].where(enough & (ts.index >= 1984))
    return e.reset_index()


def rest_table(joined):
    """Results by rest days, per season and home/away (first game of a season left out)."""
    d = joined[["teamId", "gameId", "season", "gameDate", "home", "win", "teamScore", "opponentScore"]].copy()
    d["day"] = pd.to_datetime(d["gameDate"]).dt.normalize()
    d = d.sort_values(["teamId", "day", "gameId"])
    d["rest"] = d.groupby(["teamId", "season"])["day"].diff().dt.days
    d = d[d["rest"].notna()]
    d["rest"] = d["rest"].clip(1, 4).astype(int)
    d["margin"] = d["teamScore"] - d["opponentScore"]
    d["season_start"] = d["season"].str[:4].astype(int)
    return d.groupby(["season_start", "home", "rest"], as_index=False).agg(
        games=("win", "size"), wins=("win", "sum"), pts=("teamScore", "sum"), margin=("margin", "sum"))


def bubble_table(joined):
    h = joined[(joined["home"] == 1) & (joined["season"] == "2019-20")].copy()
    day = pd.to_datetime(h["gameDate"])
    h["period"] = np.where(day.between(*BUBBLE), "bubble", "before")
    h["pts"] = (h["teamScore"] + h["opponentScore"]) / 2
    return h.groupby("period", as_index=False).agg(games=("win", "size"), home_win=("win", "mean"),
                                                   pts=("pts", "mean"), ft=("freeThrowsPercentage", "mean"))


def clusters(joined):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    c = pd.read_parquet(DATA / "mod_c_clusters.parquet")
    cols = [x for x in c.select_dtypes("number").columns if x not in ("teamId", "win_rate", "cluster_id")]
    xy = PCA(2, random_state=42).fit_transform(StandardScaler().fit_transform(c[cols]))
    c["x"], c["y"] = xy[:, 0], xy[:, 1]
    c["season_start"] = c["season"].str[:4].astype(int)
    per = c.groupby("season")
    for col in ["pace_proxy", "3PAr"]:
        c[f"{col}_rel"] = c[col] - per[col].transform("mean")
    names = joined.drop_duplicates(["season", "teamId"])[["season", "teamId", "teamCity", "teamName"]]
    return c.merge(names, on=["season", "teamId"], how="left")


def player_space():
    k = ["personId", "season"]
    a = pd.read_parquet(DATA / "player_season_archetypes.parquet")
    a = a.merge(pd.read_parquet(DATA / "player_season_pca.parquet"), on=k, validate="one_to_one")
    a = a.merge(pd.read_parquet(DATA / "player_season_ae_bottleneck.parquet"), on=k, validate="one_to_one")
    for c in ["PTS_36", "REB_36", "AST_36", "STL_36", "BLK_36", "3PAr", "TS_pct"]:
        a[f"{c}_pct"] = (a[c].rank(pct=True) * 100).round(1)
    return a


def season_forecast(n=10_000):
    """Rest of the season, play-in and playoffs, n times with Mod A."""
    tb, sch = pd.read_parquet(OUT / "team_box.parquet"), pd.read_parquet(OUT / "schedule.parquet")
    bundle = pickle.load(open(ROOT / "models" / "mod_a_winner.pkl", "rb"))
    tg = maf.load_team_games(DATA / "Games_join_TeamStatistics.parquet")
    played, schedule = ss.season_games(tb, sch)
    wins, seed, stage, _, before = ss.rest_of_season(ss.Season(tg, bundle, n, 42), played, schedule)
    now = ss.head_to_head(played)
    t = pd.DataFrame({"teamId": ss.TEAMS, "conf": ["Doğu"] * 15 + ["Batı"] * 15,
                      "wins_now": now.sum(1).astype(int), "losses_now": now.sum(0).astype(int), "wins": wins.mean(0),
                      "wins_lo": np.percentile(wins, 10, axis=0), "wins_hi": np.percentile(wins, 90, axis=0),
                      "top6": (seed <= 6).mean(0), "playin": ((seed >= 7) & (seed <= 10)).mean(0)})
    for k, name in enumerate(["playoff", "semis", "conf_final", "final", "champion"], start=2):
        t[name] = (stage >= k).mean(0)
    t["seed"], log = ss.likely_bracket(before, wins.mean(0), schedule[-1][0])
    save(t.sort_values(["conf", "seed"]), "season_table")
    save(ss.bracket_table(log, t["seed"].to_numpy()), "season_bracket")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("Building", OUT)
    joined = pd.read_parquet(DATA / "Games_join_TeamStatistics.parquet")
    players = pd.read_parquet(DATA / "clean_players.parquet")
    players["name"] = (players["firstName"].fillna("") + " " + players["lastName"].fillna("")).str.strip()

    # Mod A
    bundle = pickle.load(open(ROOT / "models" / "mod_a_winner.pkl", "rb"))
    save(mod_a_state(maf.load_team_games(DATA / "Games_join_TeamStatistics.parquet"), bundle["elo"]), "team_state_a")

    # Mod B
    state, team_state = mbf.next_game_state(players[mbf.RAW_COLS])
    last = players.sort_values("gameDateTimeEst").groupby("personId").tail(1).set_index("personId")
    state["name"] = state["personId"].map(last["name"])
    save(state, "player_state_b")
    save(team_state.reset_index().rename(columns={"opponentteamId": "teamId"}), "team_state_b")
    mb = joblib.load(ROOT / "models" / "mod_b_player.pkl")
    f = pd.read_parquet(DATA / "features_mod_b.parquet")
    f = f[f["season"] > mb["train_until_season"]]
    X = f[mb["features"]].fillna(mb["fill"])
    cover = {}                       # MAE by prediction level: stars are much harder than bench players
    for t, m in mb["models"].items():
        p = m.predict(X).clip(0)
        err = (f[t] - p).abs()
        edges = np.quantile(p, [.2, .4, .6, .8, .9, .97, .995])
        level = np.digitize(p, edges)
        mae = err.groupby(level).mean()
        cover[t] = {"edges": edges.round(3).tolist(), "mae": mae.round(2).tolist(),
                    "within": round(float((err.to_numpy() <= mae.to_numpy()[level]).mean()), 3)}
    json.dump(cover, open(OUT / "mod_b_band.json", "w"))
    print("  Mod B test:", cover)

    # Match centre
    team_cols = ["gameId", "gameDate", "season", "gameType", "teamId", "teamCity", "teamName", "opponentTeamId", "home",
                 "win", "teamScore", "opponentScore", "fieldGoalsAttempted", "fieldGoalsMade",
                 "threePointersAttempted", "threePointersMade", "freeThrowsAttempted", "freeThrowsMade",
                 "reboundsTotal", "reboundsOffensive", "reboundsDefensive", "assists", "steals", "blocks",
                 "turnovers", "foulsPersonal", "benchPoints", "biggestLead", "leadChanges", "pointsFastBreak",
                 "pointsInThePaint", "pointsSecondChance", "pointsFromTurnovers",
                 "q1Points", "q2Points", "q3Points", "q4Points", "otAllPoints"]
    tb = joined[team_cols].copy()
    tb["gameDate"] = pd.to_datetime(tb["gameDate"])
    save(tb.sort_values(["gameDate", "gameId", "home"], ascending=[False, False, False]), "team_box")
    ints = ["points", "reboundsTotal", "assists", "fieldGoalsMade", "fieldGoalsAttempted", "threePointersMade",
            "threePointersAttempted", "freeThrowsMade", "freeThrowsAttempted", "steals", "blocks", "turnovers",
            "foulsPersonal", "plusMinusPoints"]
    pb = players[["gameId", "personId", "name", "playerteamId", "playerteamName", "opponentteamId",
                  "opponentteamName", "gameDateTimeEst", "season", "home", "win", "numMinutes"] + ints].copy()
    pb[ints] = pb[ints].astype("float32").round().astype("Int16")
    pb["numMinutes"] = pb["numMinutes"].astype("float32")
    save(pb.sort_values(["gameId", "playerteamId", "points"], ascending=[True, True, False]),
         "player_box", row_group_size=20_000)
    save(pb[pb["season"] >= pb["season"].max() - 1].sort_values(["personId", "gameDateTimeEst"]), "player_recent")

    # Mod C / D
    save(eras(), "eras")
    save(rest_table(joined), "rest")
    save(bubble_table(joined), "bubble")
    save(clusters(joined), "clusters")
    save(player_space(), "player_space")

    s = pd.read_csv(DATA / "LeagueSchedule26_27.csv")
    s["date"] = pd.to_datetime(s["gameDateTimeEst"])
    save(s.loc[s["date"] > tb["gameDate"].max(), ["gameId", "date", "homeTeamId", "awayTeamId"]]
          .sort_values("date"), "schedule")
    season_forecast()


if __name__ == "__main__":
    season_forecast() if "season" in sys.argv[1:] else main()
