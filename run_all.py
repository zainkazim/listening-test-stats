"""Run the whole analysis in the documented order.

    python make_synthetic_data.py   # or put the real 00_data/*.csv in place
    python run_all.py               # Python steps; R steps run too if Rscript is on PATH
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FOLDERS = ["01_descriptive", "02_shapiro", "03_signal_drums", "04_friedman_wilcoxon", "05_kruskal", "06_fisher",
           "07_tost", "08_spearman", "09_experience", "10_gender", "11_age_height", "12_exploratory_change",
           "13_room_vs_source", "14_global_holm", "15_leave_one_out", "16_ordinal_interaction",
           "17_binary_po_check", "18_model_vs_change_diagnostic", "19_secondary_signal_distractor"]
ORDER = ["s02_signal_drums.py", "s01_descriptive.py", "s03_within_headphone.py", "s04_between_headphone.py",
         "s05_tolerance.py", "s06_robustness.py", "s06b_female_descriptive.py", "s07_room_vs_source.py",
         "s08_global_holm.py", "s09_leave_one_out.py", "s10_stacked_raw.py", "s11_shapiro_figure.py",
         "s12_ordinal_interaction.R", "s13_ordinal_figures.py", "s14_binary_po_check.R",
         "s15_model_vs_change_diagnostic.R", "s17_secondary_signal_distractor.R"]

for f in FOLDERS:
    (ROOT / f).mkdir(exist_ok=True)
have_r = shutil.which("Rscript") is not None
failed = []
for step in ORDER:
    if step.endswith(".R"):
        if not have_r:
            print(f"skip  {step} (Rscript not found)")
            continue
        cmd = ["Rscript", step]
    else:
        if step == "s13_ordinal_figures.py" and not have_r:
            print(f"skip  {step} (needs the output of s12)")
            continue
        cmd = [sys.executable, "-E", "-s", step]
    r = subprocess.run(cmd, cwd=ROOT / "scripts", capture_output=True, text=True)
    print(("ok    " if r.returncode == 0 else "FAIL  ") + step)
    if r.returncode:
        failed.append(step)
        print("\n".join(r.stderr.strip().splitlines()[-5:]))
sys.exit(1 if failed else 0)
