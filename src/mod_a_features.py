#Mod A (match winner) feature pipeline.
import json
import pickle

import numpy as np
import pandas as pd
from scipy.optimize import brentq

ELO_START = 1500
REST_CAP = 5          # 5+ days of rest are treated the same
PRIOR_GAMES = 10      # season-to-date stats are blended with last season until ~10 games
HOME_WINDOW = 2600    # games (about two seasons) used to measure today's home-court advantage

RAW_COLS = ["gameId", "gameDate", "season", "teamId", "opponentTeamId", "teamCity", "teamName",
            "home", "win", "teamScore", "opponentScore",
            "fieldGoalsAttempted", "freeThrowsAttempted", "reboundsOffensive", "turnovers"]

TEAM_FEATURES = ["elo", "win_rate_last5", "avg_points_last5", "avg_points_allowed",
                 "off_rtg", "def_rtg", "net_rtg", "win_pct", "days_rest", "b2b"]

FEATURES = ["elo_diff", "net_rtg_diff", "off_rtg_diff", "def_rtg_diff", "win_pct_diff",
            "win_rate_last5_diff", "avg_points_last5_diff", "avg_points_allowed_diff",
            "rest_diff", "home_b2b", "away_b2b"]


def load_team_games(path):
    """One row per team per game, sorted by team and date."""
    df = pd.read_parquet(path, columns=RAW_COLS)
    df["gameDay"] = pd.to_datetime(df["gameDate"], errors="coerce").dt.normalize()
    df["season_start"] = df["season"].str[:4].astype(int)
    return df


# ---------------------------------------------------------------- Elo
def elo_table(team_games, k=20, home_adv=100, carry=0.75):

    games = (team_games[team_games["home"] == 1]
             [["gameId", "gameDay", "season_start", "teamId", "opponentTeamId", "win"]]
             .sort_values(["gameDay", "gameId"]))
    elo, rows, last_season = {}, [], None
    for gid, _, season, h, a, home_win in games.itertuples(index=False):
        if last_season is not None and season != last_season:
            for t in elo:
                elo[t] = carry * elo[t] + (1 - carry) * ELO_START
        last_season = season
        rh, ra = elo.get(h, ELO_START), elo.get(a, ELO_START)
        p_home = 1 / (1 + 10 ** (-(rh + home_adv - ra) / 400))
        rows.append((gid, rh, ra, p_home))
        if not np.isnan(home_win):                       # unplayed game: no update
            delta = k * (home_win - p_home)
            elo[h], elo[a] = rh + delta, ra - delta
    return pd.DataFrame(rows, columns=["gameId", "elo_home", "elo_away", "elo_prob"])


def elo_log_loss(team_games, max_season_start, **params):

    e = elo_table(team_games, **params)
    home = team_games[team_games["home"] == 1][["gameId", "season_start", "win"]]
    e = e.merge(home, on="gameId")
    first = team_games["season_start"].min()
    e = e[(e["season_start"] > first) & (e["season_start"] < max_season_start)]
    p = e["elo_prob"].clip(1e-6, 1 - 1e-6)
    return -np.mean(e["win"] * np.log(p) + (1 - e["win"]) * np.log(1 - p))


# ---------------------------------------------------------------- team level
def team_features(team_games, k=20, home_adv=100, carry=0.75):

    df = team_games.sort_values(["teamId", "gameDay", "gameId"]).reset_index(drop=True)

    # Possessions: average of both teams' estimate for the game
    poss = (df["fieldGoalsAttempted"] + 0.44 * df["freeThrowsAttempted"]
            - df["reboundsOffensive"] + df["turnovers"])
    df["poss"] = poss.groupby(df["gameId"]).transform("mean")

    # Recent form (last 5 games, across seasons)
    g = df.groupby("teamId")
    for col, name in [("win", "win_rate_last5"), ("teamScore", "avg_points_last5"),
                      ("opponentScore", "avg_points_allowed")]:
        df[name] = g[col].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())

    df["days_rest"] = g["gameDay"].diff().dt.days.clip(upper=REST_CAP)
    df["days_rest"] = df["days_rest"].fillna(REST_CAP)
    df["b2b"] = (df["days_rest"] <= 1).astype(int)

    # Season-to-date ratings (games before this one in the same season)
    played = df["win"].notna().astype(int)
    stats = pd.DataFrame({"pts": df["teamScore"], "opp": df["opponentScore"],
                          "poss": df["poss"], "win": df["win"], "n": played}).fillna(0)
    cum = stats.groupby([df["teamId"], df["season_start"]]).cumsum() - stats
    n = cum["n"]
    std_off = 100 * cum["pts"] / cum["poss"].replace(0, np.nan)
    std_def = 100 * cum["opp"] / cum["poss"].replace(0, np.nan)
    std_win = cum["win"] / n.replace(0, np.nan)

    # Last season's full-season values, used as a prior early in the season
    season_tot = stats.groupby([df["teamId"], df["season_start"]]).sum()
    prev = pd.DataFrame({
        "prev_off": 100 * season_tot["pts"] / season_tot["poss"],
        "prev_def": 100 * season_tot["opp"] / season_tot["poss"],
        "prev_win": season_tot["win"] / season_tot["n"],
    }).reset_index()
    prev["season_start"] += 1                                  # becomes next season's prior
    df = df.merge(prev, on=["teamId", "season_start"], how="left")

    w = n / (n + PRIOR_GAMES)
    for name, cur, prior in [("off_rtg", std_off, df["prev_off"]),
                             ("def_rtg", std_def, df["prev_def"]),
                             ("win_pct", std_win, df["prev_win"])]:
        blended = w * cur + (1 - w) * prior
        df[name] = blended.fillna(cur).fillna(prior)           # one side missing -> use the other
    df["net_rtg"] = df["off_rtg"] - df["def_rtg"]

    # Elo
    e = elo_table(team_games, k=k, home_adv=home_adv, carry=carry)
    home_ids = team_games[team_games["home"] == 1][["gameId", "teamId", "opponentTeamId"]]
    e = e.merge(home_ids, on="gameId")
    elo_long = pd.concat([
        e[["gameId", "teamId"]].assign(elo=e["elo_home"]),
        e[["gameId", "opponentTeamId"]].rename(columns={"opponentTeamId": "teamId"})
                                       .assign(elo=e["elo_away"]),
    ])
    df = df.merge(elo_long, on=["gameId", "teamId"], how="left")
    return df.drop(columns=["prev_off", "prev_def", "prev_win"])


# ---------------------------------------------------------------- game level
def game_features(team_df, home_adv=100):

    home = team_df[team_df["home"] == 1][["gameId", "gameDay", "season", "season_start",
                                          "teamId", "opponentTeamId", "win"] + TEAM_FEATURES]
    home = home.rename(columns={"teamId": "home_id", "opponentTeamId": "away_id",
                                "win": "home_win", **{f: f"home_{f}" for f in TEAM_FEATURES}})
    away = team_df[team_df["home"] == 0][["gameId"] + TEAM_FEATURES]
    away = away.rename(columns={f: f"away_{f}" for f in TEAM_FEATURES})
    games = home.merge(away, on="gameId", validate="one_to_one")

    for f in ["elo", "net_rtg", "off_rtg", "def_rtg", "win_pct",
              "win_rate_last5", "avg_points_last5", "avg_points_allowed"]:
        games[f"{f}_diff"] = games[f"home_{f}"] - games[f"away_{f}"]
    games["rest_diff"] = games["home_days_rest"] - games["away_days_rest"]
    games["elo_prob"] = 1 / (1 + 10 ** (-(games["elo_diff"] + home_adv) / 400))
    return games.sort_values(["gameDay", "gameId"]).reset_index(drop=True)


# ---------------------------------------------------------------- home court
# The model was trained on 1999-2023, when home teams won more often than they do now.
# home_shift moves its log-odds so that the last HOME_WINDOW games come out right on average.
def shifted(p, shift):
    """Probability p with its log-odds moved by shift."""
    return 1 / (1 + (1 - p) / p * np.exp(-shift))


def home_shift(bundle, team_games, n=HOME_WINDOW):
    """Log-odds shift that makes the mean prediction of the last n games equal their home win rate."""
    elo = bundle["elo"]
    g = game_features(team_features(team_games, **elo), home_adv=elo["home_adv"])
    g = g[g["home_win"].notna()].tail(n)
    p = bundle["model"].predict_proba(g[bundle["features"]].astype(float))[:, 1]
    return float(brentq(lambda s: shifted(p, s).mean() - g["home_win"].mean(), -3, 3))


def load_model(root):
    """Trained Mod A plus the current home_shift (written by build_app_data.py)."""
    with open(root / "models" / "mod_a_winner.pkl", "rb") as f:
        bundle = pickle.load(f)
    bundle["home_shift"] = json.loads((root / "data" / "app_ready" / "mod_a_home.json").read_text())["home_shift"]
    return bundle


def win_prob(bundle, X):
    """Home win probability at today's home-court advantage."""
    return shifted(bundle["model"].predict_proba(X)[:, 1], bundle["home_shift"])
