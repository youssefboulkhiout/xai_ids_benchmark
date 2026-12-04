"""Convert a benchmark run log into log_results.csv.

    python parse_log.py results_R1/run_log_YYYYMMDD_HHMMSS.txt
"""
from ids_xai.analysis.log_parser import main

if __name__ == "__main__":
    main()
