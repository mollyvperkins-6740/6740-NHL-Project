from pathlib import Path

VERBOSE = False

PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROC_DIR = PROJECT_DIR / "data" / "processed"
FIG_DIR = PROJECT_DIR / "figures"

TEAM = "BOS"
SEASON = "20252026"
FORWARD_POS = {"C", "L", "R"}
SEED = 6740

SHIFT_TYPE = 517           # shift rows; goal rows in the shift chart use 505
FIVE_ON_FIVE = "1551"      # situationCode: away goalie, away skaters, home skaters, home goalie
SHOT_EVENTS = {"shot-on-goal", "goal"}

MIN_FWD_TOI = 150          # season 5v5 minutes for a forward to be in the line analysis
MIN_GAME_TOI = 180         # 5v5 seconds in a game for a forward-game to be a GMM data point
N_LINES = 6                # k for the GMM (the proposal's choice); eigengap and BIC are printed to check it
MAX_K = 8                  # largest k tried for the eigengap and BIC
