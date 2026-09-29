# Rouskin Benchmark: Spearman Correlation Verification Report

## Scope and outcome

This audit recalculated signed Spearman correlations using the Rouskin labels and per-sequence model scores recovered from the server.  **All 15 recalculated correlations matched the reported values within an absolute tolerance of 1 × 10⁻¹⁰**.


GitHub revision of the reported benchmark results: `f3447eb4f0e0ac061c283d2ea1e00076ddef7ed7`.

[Reported benchmark results](https://github.com/GENTEL-lab/EVA/blob/f3447eb4f0e0ac061c283d2ea1e00076ddef7ed7/examples/notebooks/prediction/data/mRNA_5datasets_spearman.csv) 

## Verification procedure

Each calculation used 1,456 finite score–label pairs. Sequence identifiers, sequence contents and ordering were checked across the GitHub FASTA and the corresponding server FASTA files.

Spearman correlations were calculated with SciPy using average ranks for ties, without changing score direction, truncating score vectors or imputing missing values. An independent Python standard-library implementation reproduced all 15 calculated correlations within 1 × 10⁻¹².

## Results

All models have N = 1,456. Values below are rounded to nine decimal places.

| Model | GitHub-reported Spearman | Recalculated Spearman | Status |
|---|---:|---:|---|
| AIDO | 0.014220148 | 0.014220148 | Matched |
| CodonFM 1B | 0.199915519 | 0.199915519 | Matched |
| CodonFM 600M | -0.003724593 | -0.003724593 | Matched |
| CodonGPT | -0.257586366 | -0.257586366 | Matched |
| ERNIE-RNA | 0.000578430 | 0.000578430 | Matched |
| EVA 1.4B | 0.509552137 | 0.509552137 | Matched |
| EVA 21M | -0.297293815 | -0.297293815 | Matched |
| Evo2 1B | -0.122664967 | -0.122664967 | Matched |
| Evo2 40B | 0.322970600 | 0.322970600 | Matched |
| Evo2 7B | -0.048752563 | -0.048752563 | Matched |
| GENA | 0.147673607 | 0.147673607 | Matched |
| GenerRNA | 0.045736316 | 0.045736316 | Matched |
| RNABERT | 0.053910955 | 0.053910955 | Matched |
| RNA-FM | 0.126063179 | 0.126063179 | Matched |
| RNA-MSM | 0.118290881 | 0.118290881 | Matched |

## Conclusions

The EVA 1.4B correlation of 0.5095521374804417 was reproduced from saved log-likelihood scores generated with the mRNA condition, sequence-only scoring and no length normalization.

