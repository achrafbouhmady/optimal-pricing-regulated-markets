"""Reproduce every result in the order of the paper. Takes about 6 minutes (add
--direct to also run the direct-method checks of Section 7.2, about 15 more minutes)."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
direct = "--direct" in sys.argv
steps = [["prepare_data.py"], ["estimate_bass.py"], ["plot_fit.py"], ["check_closed_form.py"],
         ["base_case.py"] + ([] if direct else ["--no-direct"]),
         ["target_eta.py"], ["gamma_sensitivity.py"], ["sensitivity.py"], ["ceiling.py"], ["feedback_checks.py"]]
if direct:
    steps.append(["direct_checks.py"])
for s in steps:
    print(f"\n=== {' '.join(s)}", flush=True)
    subprocess.run([sys.executable, str(HERE / s[0]), *s[1:]], check=True, cwd=HERE)
