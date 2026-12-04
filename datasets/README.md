# Datasets

The datasets are public and are **not** redistributed in this repository.
Download each one from its original source and save it here as a single CSV file
with the exact name below (the loader reads `datasets/<name>.csv`).

| Key (`--datasets`) | File expected here | Label column | Source |
|---|---|---|---|
| `RT-IoT2022` | `RT-IoT2022.csv` | `Attack_type` | UCI Machine Learning Repository — https://archive.ics.uci.edu/dataset/942/rt-iot2022 |
| `CIC-IDS2017` | `CIC-IDS2017.csv` | `Label` | Canadian Institute for Cybersecurity — https://www.unb.ca/cic/datasets/ids-2017.html |
| `UNSW-NB15` | `UNSW-NB15.csv` | `Label` | UNSW Canberra — https://research.unsw.edu.au/projects/unsw-nb15-dataset |
| `NSL-KDD` | `NSL-KDD.csv` | `class` | Canadian Institute for Cybersecurity — https://www.unb.ca/cic/datasets/nsl.html |
| `EdgeIIoT` | `ML-EdgeIIoT.csv` | `Attack_type` | Edge-IIoTset, IEEE DataPort (DOI 10.21227/mbc1-1h68) — https://ieee-dataport.org/documents/edge-iiotset-new-comprehensive-realistic-cyber-security-dataset-iot-and-iiot-applications (file `ML-EdgeIIoT-dataset.csv`) |

## Preparing the CSV files

<!-- TODO (authors): describe exactly how each single CSV was built, e.g.
- CIC-IDS2017: concatenation of the 8 MachineLearningCVE daily CSV files.
- UNSW-NB15: concatenation of UNSW_NB15_training-set.csv and UNSW_NB15_testing-set.csv.
- NSL-KDD: KDDTrain+ (and/or KDDTest+) with a header row and the label column named `class`.
- Edge-IIoTset: ML-EdgeIIoT-dataset.csv renamed to ML-EdgeIIoT.csv.
-->

All cleaning (identifier and label-derived column removal, leakage guard, encoding,
de-duplication, class filtering) is done by `xai_ids_benchmark.py`; no manual
pre-processing is required beyond the step above.
