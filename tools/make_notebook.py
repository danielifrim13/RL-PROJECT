"""Regenerate Rating_Queries_Study.ipynb (run from the project root)."""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Task-aware active matrix completion with REINFORCE\n\n"
       "Does the best set of rating queries depend on whether we want accurate predictions "
       "(RMSE on protected cells) or reliable user groups (ARI)?\n\n"
       "This notebook (1) runs the **smoke profile**, a pipeline check whose numbers are *not* "
       "study results, and (2) **loads** saved full-study results if they are present. It never "
       "retrains the full study automatically: the full profile is run from a terminal with "
       "`python study.py --config configs/full.json --out runs/full`.\n\n"
       "**Colab:** upload a zip of the project folder when prompted (or set the environment "
       "variable `RLQ_PROJECT_DIR` to an already-unpacked copy, e.g. on a mounted Drive)."),
    code("import os, sys, pathlib, subprocess, zipfile\n"
         "PROJECT_DIR = pathlib.Path(os.environ.get('RLQ_PROJECT_DIR', '.')).resolve()\n"
         "IN_COLAB = 'google.colab' in sys.modules\n"
         "if not (PROJECT_DIR / 'experiment.py').exists() and IN_COLAB:\n"
         "    from google.colab import files\n"
         "    uploaded = files.upload()  # choose the zipped project folder\n"
         "    for name in uploaded:\n"
         "        zipfile.ZipFile(name).extractall('/content/project')\n"
         "    hits = list(pathlib.Path('/content/project').rglob('experiment.py'))\n"
         "    PROJECT_DIR = hits[0].parent\n"
         "if not (PROJECT_DIR / 'experiment.py').exists():\n"
         "    raise FileNotFoundError('Run the notebook from the project folder or set RLQ_PROJECT_DIR.')\n"
         "os.chdir(PROJECT_DIR)\n"
         "sys.path.insert(0, str(PROJECT_DIR))\n"
         "if IN_COLAB:\n"
         "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'], check=True)\n"
         "import numpy as np, matplotlib\n"
         "print('project:', PROJECT_DIR.name, '| numpy', np.__version__, '| matplotlib', matplotlib.__version__)"),
    md("## 1. Unit tests (optional, ~10 s)"),
    code("RUN_TESTS = True\n"
         "if RUN_TESTS:\n"
         "    r = subprocess.run([sys.executable, '-m', 'unittest', 'discover'], capture_output=True, text=True)\n"
         "    print(r.stderr.strip().splitlines()[-1])"),
    md("## 2. Smoke profile (pipeline check only)\n\n"
       "Trains tiny policies at B = 6 and writes a complete run directory. A finished smoke run "
       "in the same directory is reused (`--resume`)."),
    code("SMOKE_DIR = pathlib.Path('runs') / 'smoke_notebook'\n"
         "cmd = [sys.executable, 'study.py', '--config', 'configs/smoke.json', '--out', str(SMOKE_DIR)]\n"
         "if (SMOKE_DIR / 'manifest.json').exists():\n"
         "    cmd.append('--resume')\n"
         "r = subprocess.run(cmd, capture_output=True, text=True)\n"
         "print(r.stdout.strip().splitlines()[-1] if r.stdout else r.stderr[-2000:])"),
    code("import json\n"
         "from IPython.display import Image, Markdown, display\n"
         "man = json.loads((SMOKE_DIR / 'manifest.json').read_text())\n"
         "print(man['label'], '| status:', man['status'], '| study result:', man['is_study_result'])\n"
         "display(Image(filename=str(SMOKE_DIR / 'figures' / 'query_maps_B6_matrix0_rep0.png'), width=600))"),
    md("## 3. Full-study results (loaded from saved arrays, never retrained here)"),
    code("FULL_DIR = pathlib.Path(os.environ.get('RLQ_FULL_RUN', 'runs/full'))\n"
         "HAVE_FULL = (FULL_DIR / 'manifest.json').exists() and (FULL_DIR / 'scores.npz').exists()\n"
         "if not HAVE_FULL:\n"
         "    print(f'No full results at {FULL_DIR}. Produce them with:\\n'\n"
         "          '  python study.py --config configs/full.json --out runs/full')\n"
         "else:\n"
         "    man = json.loads((FULL_DIR / 'manifest.json').read_text())\n"
         "    print(man['label'], '| status:', man['status'], '| config hash:', man['config_hash'])"),
    code("import analyze as A\n"
         "if HAVE_FULL:\n"
         "    rows = A.read_csv(FULL_DIR / 'contrasts.csv')\n"
         "    lines = ['| contrast | estimate | CI | level | seeds > 0 |', '|---|---|---|---|---|']\n"
         "    for r in rows:\n"
         "        if r['family'] == 'primary' or (r['family'] == 'ablation' and r['name'] in ('H1', 'H2')):\n"
         "            lines.append(f\"| {r['name']} ({r['variant']}) | {float(r['estimate']):+.4f} | \"\n"
         "                         f\"[{float(r['ci_lo']):+.4f}, {float(r['ci_hi']):+.4f}] | {r['ci_level']} | \"\n"
         "                         f\"{r['seeds_positive']}/{r['n_seeds']} |\")\n"
         "    display(Markdown('\\n'.join(lines)))"),
    code("if HAVE_FULL:\n"
         "    P = man['config']['primary_budget']\n"
         "    summ = A.read_csv(FULL_DIR / 'summary.csv')\n"
         "    lines = ['| policy | sigma | RMSE | ARI |', '|---|---|---|---|']\n"
         "    for r in summ:\n"
         "        if r['variant'] == 'main' and int(r['budget']) == P and r['scenario'].startswith('sigma') and r['metric'] == 'rmse':\n"
         "            ari = next(x for x in summ if (x['scenario'], x['variant'], x['budget'], x['policy'], x['metric'])\n"
         "                       == (r['scenario'], 'main', r['budget'], r['policy'], 'ari'))\n"
         "            lines.append(f\"| {r['policy']} | {r['sigma']} | {float(r['mean_end']):.4f} | {float(ari['mean_end']):.4f} |\")\n"
         "    display(Markdown('\\n'.join(lines)))"),
    code("if HAVE_FULL:\n"
         "    for f in sorted((FULL_DIR / 'figures').glob('*.png')):\n"
         "        print(f.name)\n"
         "        display(Image(filename=str(f), width=820))"),
    md("## 4. Regenerate analysis from saved arrays (optional, no retraining)"),
    code("REGENERATE = False\n"
         "if HAVE_FULL and REGENERATE:\n"
         "    for script in ('analyze.py', 'figures.py'):\n"
         "        subprocess.run([sys.executable, script, str(FULL_DIR)], check=True)"),
    md("## 5. Exploratory follow-up: audit and longer training (loaded, never retrained here)\n\n"
       "`runs/audit_v1` holds a read-only audit of the full run; `runs/convergence_v1` re-trains the "
       "same seeds to 500 updates with checkpoints at 150, 300 and 500. Both are **exploratory** and "
       "do not replace the primary results above. Produce them with `python audit.py runs/full --out "
       "runs/audit_v1` and `python convergence.py --config configs/convergence_v1.json --out "
       "runs/convergence_v1` (see `docs/update_report.md`)."),
    code("AUDIT_DIR = pathlib.Path('runs') / 'audit_v1'\n"
         "CONV_DIR = pathlib.Path(os.environ.get('RLQ_CONV_RUN', 'runs/convergence_v1'))\n"
         "if (AUDIT_DIR / 'audit.md').exists():\n"
         "    display(Markdown((AUDIT_DIR / 'audit.md').read_text(encoding='utf-8')))\n"
         "else:\n"
         "    print('No audit found at', AUDIT_DIR)"),
    code("if (CONV_DIR / 'contrasts_by_checkpoint.csv').exists():\n"
         "    rows = A.read_csv(CONV_DIR / 'contrasts_by_checkpoint.csv')\n"
         "    lines = ['| B | contrast | checkpoint | estimate [95% CI] | seeds > 0 |', '|---|---|---|---|---|']\n"
         "    for r in rows:\n"
         "        if r['contrast'] in ('H1', 'H2'):\n"
         "            lines.append(f\"| {r['budget']} | {r['contrast']} | {r['checkpoint']} | {float(r['estimate']):+.4f} \"\n"
         "                         f\"[{float(r['ci_lo']):+.4f}, {float(r['ci_hi']):+.4f}] | {r['seeds_positive']}/{r['n_seeds']} |\")\n"
         "    display(Markdown('\\n'.join(lines)))\n"
         "    for f in sorted((CONV_DIR / 'figures').glob('*.png')):\n"
         "        print(f.name)\n"
         "        display(Image(filename=str(f), width=820))\n"
         "else:\n"
         "    print('No follow-up results at', CONV_DIR)"),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"}, "colab": {"provenance": []}})
out = Path("Rating_Queries_Study.ipynb")
nbf.write(nb, out)
print("wrote", out)
