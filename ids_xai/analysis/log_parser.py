"""Parse a run log of the benchmark into a results table.

Reads the timestamped log (results_R1/run_log_*.txt), extracts one record per
"Model: <name> - (<dataset>)" block together with the metric lines
"<key> : <value>" printed after it, and writes log_results.csv.

Usage:
    python parse_log.py results_R1/run_log_YYYYMMDD_HHMMSS.txt
"""
import re
import sys

import pandas as pd

MODEL_RE = re.compile(r'Model: (.+?) - \((.+)\)')        # "Model: MAML (5-shot) - (UNSW-NB15)"
SHOT_RE = re.compile(r'(.+?) \((\d+)-shot\)')
METRIC_RE = re.compile(r'\s+([A-Za-z0-9_]+)\s*:\s*([-0-9.eE+]+)$')   # "\t f1_score   : 0.97"


def parse_log(path):
    """Return a DataFrame with one row per model block of the log."""
    lines = open(path, encoding='utf-8', errors='replace').read().split('\n')
    rows = []
    cur = None
    for line in lines:
        m = MODEL_RE.match(line)
        if m:
            name, ds = m.groups()
            sm = SHOT_RE.match(name)
            cur = {'dataset': ds,
                   'model': sm.group(1).strip() if sm else name.strip(),
                   'shot': sm.group(2) if sm else '-'}
            rows.append(cur)
            continue
        m = METRIC_RE.match(line)
        if m and cur is not None:
            cur[m.group(1)] = float(m.group(2))
    return pd.DataFrame(rows)


def main(argv=None):
    argv = sys.argv if argv is None else argv
    d = parse_log(argv[1])
    d.to_csv('log_results.csv', index=False)
    print(d.groupby('dataset').size())
    print(d.columns.tolist()[:8])


if __name__ == '__main__':
    main()
