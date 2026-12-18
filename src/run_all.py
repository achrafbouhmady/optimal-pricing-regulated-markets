"""Reproduce every result in the order of the paper. Takes about 3 minutes (add
--direct to also run every direct-method check, about 25 minutes)."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
direct = "--direct" in sys.argv
steps = [["prepare_data.py"], ["estimate_bass.py"], ["plot_fit.py"], ["check_closed_form.py"],
         ["base_case.py"] + ([] if direct else ["--no-direct"]),
         ["counterfactual.py"] + ([] if direct else ["--no-direct"]),
         ["sensitivity.py"] + (["--direct"] if direct else []),
         ["ceiling.py"]]
for s in steps:
    print(f"\n=== {' '.join(s)}", flush=True)
    subprocess.run([sys.executable, str(HERE / s[0]), *s[1:]], check=True, cwd=HERE)
