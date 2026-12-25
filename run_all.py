"""Reproduce every number, table, figure and the Excel model.

    python run_all.py           everything except the power optimisation, whose results are saved (about 2 minutes)
    python run_all.py --power   also solves the 18 power cases again (about 20 minutes more on two cores)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "steps"))

import common  # noqa: F401  (sets the import path)
import step1_equilibrium
import step2_flowsheet
import step3_capital_cost
import step4_power_supply
import step5_economics
import step6_gas_link
import step7_figures
import step8_workbook

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--power", action="store_true")
    solve_power = ap.parse_args().power
    for step in (step1_equilibrium, step2_flowsheet, step3_capital_cost, step4_power_supply, step5_economics, step6_gas_link, step7_figures, step8_workbook):
        if step is step4_power_supply and not solve_power:
            print("step 4: using the saved power cases (run with --power to solve them again)")
            continue
        step.main()
    print("done: output/, model/e-methanol_TEA.xlsx")
