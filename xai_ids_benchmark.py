"""Run the leakage-free IoT IDS benchmark (all models, SHAP/LIME evaluation).

    python xai_ids_benchmark.py                       # seeds 0 1 2 3 42, all datasets
    python xai_ids_benchmark.py --seeds 42 --datasets UNSW-NB15
    python xai_ids_benchmark.py --loafo | --hpo | --no-xai | --meta-only

The implementation lives in the ``ids_xai`` package; see README.md.
"""
from ids_xai.cli import main

if __name__ == "__main__":
    main()
