"""Paths to third-party model assets."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CF2_DIR = REPO_ROOT / "third_party" / "mujoco_menagerie" / "bitcraze_crazyflie_2"
CF2_SCENE = CF2_DIR / "scene.xml"


def require(path: Path) -> Path:
  if not path.exists():
    raise FileNotFoundError(f"{path} not found. Run scripts/fetch_assets.sh first.")
  return path
