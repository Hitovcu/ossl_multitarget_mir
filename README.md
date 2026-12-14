# Paper G reproducibility materials

Companion archive for *Joint multi-view learning, not per-property view selection or privileged mid-infrared supervision, improves multi-property handheld NIR soil models across scanners: an exploratory analysis*.

The archive contains the analysis source, locked protocol, published-result tables for manuscript v6, figure outputs, supporting information and audit hashes. The original research inputs are the four OSSL v1.3 NeoSpectra files listed in DATA_CONTRACT.md. Obtain those files from the original data source. For the data citation, see Safanelli et al., *PLOS ONE*, DOI 10.1371/journal.pone.0296545.

The local build used Python 3.9.6. Versions available in the verification environment follow.

- numpy 1.26.4
- pandas 2.3.3
- scipy 1.13.1
- scikit-learn 1.6.1
- torch 2.8.0
- matplotlib 3.9.4
- python-docx 1.2.0
- openpyxl 3.1.5

## Recreate the analysis in a fresh extraction

1. Use the four original inputs in a single directory.
2. Run `python -m unittest paper_g.test_paper_g`.
3. Run `python -m paper_g.prepare_cohorts --data-dir /path/to/Neospectra`.
4. Run `python -m paper_g.run_paper_g` and then `python -m paper_g.score_paper_g`.
5. Run `python docs/run_paper_g_v2_postaudit.py` and then `python docs/run_paper_g_gr09_20k.py`. The archived outputs reflect the final reviewed analysis. Compare regenerated output with the archived results in a separate extraction.
6. For supporting tables, see manuscript/SUPPORTING_INFORMATION_MAP.md.

The archive excludes raw spectra, per-soil predictions and trained model checkpoints. A full replay regenerates those intermediates and requires the original dataset. The fit and scoring code generates a fresh pre-scoring lock for the replay. The archived pre-scoring lock documents the original run. SHA256SUMS lists checksums for the files in this package.
