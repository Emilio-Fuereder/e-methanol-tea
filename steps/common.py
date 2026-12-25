"""Folders used by every step."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))            # so that "import emethanol" works from anywhere
OUT = ROOT / "output"
EQUILIBRIUM, FLOWSHEET, CAPITAL, ECONOMICS, GAS_LINK, FIGURES = (
    OUT / n for n in ("1_equilibrium", "2_flowsheet", "3_capital_cost", "4_economics", "5_gas_link", "figures"))
for folder in (EQUILIBRIUM, FLOWSHEET, CAPITAL, ECONOMICS, GAS_LINK, FIGURES):
    folder.mkdir(parents=True, exist_ok=True)
