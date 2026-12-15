from pathlib import Path

import numpy as np
import pandas as pd

INPUT_PATH = Path("data/PlayerStatistics.parquet")
OUTPUT_PATH = Path("data/player_stats_clean.parquet")
MIN_SEASON = 2000   # 2000-01 sezonu ve sonrasını tut
MAX_MINUTES = 65    # 4 uzatmalı maçta bile ~68 dk'yı geçmez; üstü veri hatasıdır

GAME_TYPES = {
    "Regular Season": "Regular Season",
    "Playoffs": "Playoffs",
    "Play-in Tournament": "Play-in",
    # Aynı turnuva, yıllar içinde adı değişmiş
    "NBA Emirates Cup": "NBA Cup",
    "Emirates NBA Cup": "NBA Cup",
    "NBA Cup": "NBA Cup",
    "in-season-knockout": "NBA Cup",
}

STAT_COLUMNS = ["points", "reboundsTotal", "assists", "steals", "blocks",
                "fieldGoalsAttempted", "freeThrowsAttempted", "turnovers", "foulsPersonal"]

DROP_COLUMNS = ["gameDate", "comment", "gameLabel", "gameSubLabel", "seriesGameNumber"]

# 1. Veriyi oku
df = pd.read_parquet(INPUT_PATH)
print("Initial rows:", len(df))

# 2. numMinutes'ı sayıya çevir
minutes_str = df["numMinutes"].astype("string").str.strip()

# a) Normal sayılar: "34.5" -> 34.5  ("16:22" gibi olanlar şimdilik NaN olur)
minutes = pd.to_numeric(minutes_str, errors="coerce")

# b) "MM:SS" formatındakiler: "16:22" -> 16 + 22/60
is_mmss = minutes_str.str.contains(":", na=False)
parts = minutes_str[is_mmss].str.split(":", expand=True).astype(float)
minutes[is_mmss] = parts[0] + parts[1] / 60

df["numMinutes"] = minutes
print("Converted MM:SS values:", is_mmss.sum())

# 3. Tarih, sezon ve maç türü
df["gameDateTimeEst"] = pd.to_datetime(df["gameDateTimeEst"], errors="coerce")
df = df[df["gameDateTimeEst"].notna()]
print("Rows with a valid date:", len(df))

# NBA sezonu ekimde başlar: Mart 2025'teki bir maç 2024-25 sezonuna aittir
month = df["gameDateTimeEst"].dt.month
year = df["gameDateTimeEst"].dt.year
df["season"] = year.where(month >= 8, year - 1)

df = df[df["season"] >= MIN_SEASON]
print(f"{MIN_SEASON}-{str(MIN_SEASON + 1)[-2:]} season and later:", len(df))

# Sadece resmi maçları tut (Preseason, All-Star ve türü bilinmeyenler atılır)
df["gameType"] = df["gameType"].map(GAME_TYPES)
df = df[df["gameType"].notna()]
print("Official games:", len(df))

# 4. Hatalı dakikalar ve oynamamış oyuncular
df.loc[df["numMinutes"] > MAX_MINUTES, "numMinutes"] = np.nan

# Bazı satırlarda dakika boş ama gerçek istatistikler var (kaynakta eksik).
# Gerçekten oynanmış maçları silmek yerine bunları tut ve işaretle.
has_stats = (df[STAT_COLUMNS].fillna(0) > 0).any(axis=1)
df["minutesMissing"] = (df["numMinutes"].isna() & has_stats).astype(int)
played = (df["numMinutes"] > 0) | (df["minutesMissing"] == 1)

df = df[played]
print("Players who played:", len(df))
print("Missing minutes but played:", df["minutesMissing"].sum())

# 5. Sonraki maç hedefleri (aynı sezon içinde)
df = df.sort_values(["personId", "gameDateTimeEst"]).reset_index(drop=True)

group = df.groupby(["personId", "season"])
df["target_points"] = group["points"].shift(-1)
df["target_rebounds"] = group["reboundsTotal"].shift(-1)
df["target_assists"] = group["assists"].shift(-1)

print("Rows without a target (last game of season):", df["target_points"].isna().sum())

# 6. Gereksiz sütunları at ve kaydet
df = df.drop(columns=DROP_COLUMNS)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(OUTPUT_PATH, index=False)
print(f"Saved: {OUTPUT_PATH}  ->  {df.shape[0]:,} rows, {df.shape[1]} columns")
