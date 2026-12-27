# VMR-CRS — reproducible experiment archive

Code, configurations, recorded experiment outputs and verification scripts for the Neurocomputing author-review manuscript on VMR-CRS multi-view multi-label feature selection. The public files derive from the validated S1 archive. The unpublished manuscript, author declarations, personal details, raw third-party data and original authors' external implementation are not redistributed here.

## Setup and check archived results

Python 3.12.16; dependencies are pinned in `code/requirements.txt`. Three large feature-selection/fold-assignment JSON files are losslessly gzip-compressed for transport. The restoration script verifies their original SHA-256 hashes and byte counts.

```sh
python -m pip install -r code/requirements.txt
sha256sum -c PUBLIC_SHA256SUMS.txt
python code/restore_selections.py
python code/check_outputs.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python code/proof_audit.py
python code/summarize_external_confirmation.py
```

The checks and summary routines operate on archived experiment outputs, not newly fitted models. The last command regenerates aggregate tables.

## Re-run the numerical experiments

Run from the repository root. The download scripts verify the exact input hashes; the raw datasets and BSHG code remain with their providers. Save a copy of the archival results if rerunning because the drivers overwrite generated files.

```sh
python code/fetch_development.py data
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python code/audit_published.py
python code/confirm.py EMOTIONS
python code/confirm.py YEAST
python code/geometry_check.py
python code/proof_audit.py
python code/summarize.py
python code/editorial_figures.py
python code/fetch_external_confirmation.py data
python code/confirm_corel_external.py data/corel5k_six_view.mat
python code/confirm_bshg.py data/BSHG.py EMOTIONS data/emotions.arff 1
python code/confirm_bshg.py data/BSHG.py YEAST data/Yeast.arff 1
python code/confirm_bshg.py data/BSHG.py EMOTIONS data/emotions.arff 5
python code/confirm_bshg.py data/BSHG.py YEAST data/Yeast.arff 5
python code/summarize_external_confirmation.py
```

## Evidence and dataset provenance

- The historical printed SEHFS comparison reports 26/32 favorable cells. Its original descriptor matrices and folds are unavailable; it is not an independently reproduced, matched-protocol comparison.
- The repeated EMOTIONS/YEAST evaluation records matched folds and feature budgets. The newer BSHG comparison has 100 fold-level baseline records and eight favorable mean differences, none significant in the VMR direction after Holm correction. Corel5K-3 results include stronger competing controls and are retained in full.
- Source data: [Mulan](https://mulan.sourceforge.net/datasets-mlc.html), the [TSIEN public repository](https://github.com/KevinTan10/TSIEN), and the [BSHG implementation](https://github.com/MLFSGC/BSHG-for-multi-label-feature-selection). See source manifests and fetchers for versions and SHA-256 checks. The YEAST view grouping follows the declared dimensions, not independently confirmed original view identities.
- `paper/` contains numerical table fragments only, not the unpublished manuscript. `code/build_paper.sh` is retained from S1 for use with the separately supplied author manuscript.

Code and raw ledgers are preserved from the validated package, except the explicitly documented lossless compression and the restore helper. No universal SOTA or acceptance claim follows from these results.
