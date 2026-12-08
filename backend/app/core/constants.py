from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
ROOT = BASE_DIR.parent
DATA_DIR = BASE_DIR / "data"
FRONTEND_DIR = ROOT / "frontend"

DEMO = ROOT / "packages/realtime_features/examples/pc2_20261107_100734.csv"
