# Twelve-cell experiment

Three business cells (RU0–RU2) and nine residential cells (RU3–RU11) share one sleep scheduler. Each cell uses an hourly Milan traffic trace. Its neighbors follow a simulated hexagonal layout.

## Data and selection

- Grid IDs in RU order are `2366, 7153, 7251, 148, 2531, 3138, 3237, 5418, 7346, 8644, 9037, 9299`.
- Common capacity C is 1932.460938 activity units. The largest pairwise training correlation is 0.932741.
- Each cell contributes 408 training, 120 validation and 240 test targets.
- The run uses seeds `[0, 1, 2, 3, 4]`.
- The common policy fixes θ at 0.24 and ρmax at 0.90.
- Separate policies maximize mean validation saving subject to `extra_unserved <= 0.01` on every seed. Ties favor lower θ and then lower ρmax.

## Checkpoints

Local keeps the best validation epoch for each cell and seed. The table shows its epoch limit. Each federated method minimizes validation MAE across cells and seeds. Ties favor an earlier round and then a smaller candidate index. Both cell groups use the same selected round. The fine-tuning candidates are `[0, 1, 3, 5]` epochs.

| Method | Round or limit | FT epochs | Tuned parameter | Own θ | Own ρmax | Common policy feasible |
|---|---:|---:|---|---:|---:|:---:|
| Local | 100 | — | — | 0.3 | 0.9 | Yes |
| FedAvg | 99 | — | — | 0.3 | 0.9 | Yes |
| FedAvg + FT | 99 | 5 | — | 0.3 | 0.9 | Yes |
| Grouped FedAvg | 100 | — | — | 0.3 | 0.9 | Yes |
| Grouped FedAvg + FT | 100 | 5 | — | 0.3 | 0.9 | Yes |
| Grouped APFL | 99 | — | alpha0 = 0.25 | 0.3 | 0.9 | Yes |
| Grouped Ditto | 98 | — | lam = 1.0 | 0.3 | 0.9 | Yes |
| Grouped FedRep | 100 | — | head_epochs = 3 | 0.3 | 0.9 | Yes |
| Grouped pFedMe | 98 | — | lam = 0.1 | 0.3 | 0.9 | Yes |

## Common thresholds

Values show the mean and sample standard deviation across seeds. Errors are in percentage points of C. Unserved traffic includes all demand that exceeds available capacity.

| Method | MAE (pp) ↓ | RMSE (pp) ↓ | Saving (%) ↑ | Unserved (%) ↓ | Efficiency (C·h/kWh) ↑ |
|---|---:|---:|---:|---:|---:|
| Always-on | — | — | 0.00000 ± 0.00000 | 0.01526 ± 0.00000 | 0.21127 ± 0.00000 |
| Local | 2.10436 ± 0.03012 | 3.32650 ± 0.06746 | 24.11916 ± 0.15849 | 0.07584 ± 0.00664 | 0.27825 ± 0.00058 |
| FedAvg | 2.10390 ± 0.04670 | 3.23018 ± 0.06552 | 24.43493 ± 0.22753 | 0.07622 ± 0.01711 | 0.27942 ± 0.00080 |
| FedAvg + FT | 2.00961 ± 0.01535 | 3.13638 ± 0.02333 | 24.13899 ± 0.05413 | 0.06856 ± 0.00000 | 0.27835 ± 0.00020 |
| Grouped FedAvg | 2.06837 ± 0.05747 | 3.24986 ± 0.09458 | 24.16702 ± 0.10544 | 0.06484 ± 0.00832 | 0.27846 ± 0.00038 |
| Grouped FedAvg + FT | 2.01667 ± 0.03107 | 3.17907 ± 0.06238 | 24.06394 ± 0.02315 | 0.06856 ± 0.00000 | 0.27807 ± 0.00008 |
| Grouped APFL | 2.07325 ± 0.04848 | 3.25943 ± 0.08741 | 24.37554 ± 0.30812 | 0.07735 ± 0.00860 | 0.27920 ± 0.00112 |
| Grouped Ditto | 2.06492 ± 0.05263 | 3.23362 ± 0.08757 | 24.16487 ± 0.22856 | 0.06856 ± 0.00000 | 0.27844 ± 0.00084 |
| Grouped FedRep | 2.00834 ± 0.03662 | 3.16822 ± 0.05170 | 24.17005 ± 0.17850 | 0.06856 ± 0.00000 | 0.27846 ± 0.00066 |
| Grouped pFedMe | 2.68202 ± 0.08143 | 4.01229 ± 0.08149 | 24.43776 ± 0.37831 | 0.09998 ± 0.02451 | 0.27936 ± 0.00134 |

## Thresholds selected per method

Values show the mean and sample standard deviation across seeds. Errors are in percentage points of C. Unserved traffic includes all demand that exceeds available capacity.

| Method | MAE (pp) ↓ | RMSE (pp) ↓ | Saving (%) ↑ | Unserved (%) ↓ | Efficiency (C·h/kWh) ↑ |
|---|---:|---:|---:|---:|---:|
| Always-on | — | — | 0.00000 ± 0.00000 | 0.01526 ± 0.00000 | 0.21127 ± 0.00000 |
| Local | 2.10436 ± 0.03012 | 3.32650 ± 0.06746 | 25.78270 ± 0.02673 | 0.13668 ± 0.01308 | 0.28432 ± 0.00011 |
| FedAvg | 2.10390 ± 0.04670 | 3.23018 ± 0.06552 | 26.09071 ± 0.13105 | 0.09367 ± 0.03878 | 0.28563 ± 0.00041 |
| FedAvg + FT | 2.00961 ± 0.01535 | 3.13638 ± 0.02333 | 25.85853 ± 0.05401 | 0.12153 ± 0.00181 | 0.28465 ± 0.00020 |
| Grouped FedAvg | 2.06837 ± 0.05747 | 3.24986 ± 0.09458 | 25.82638 ± 0.13879 | 0.11238 ± 0.02885 | 0.28455 ± 0.00051 |
| Grouped FedAvg + FT | 2.01667 ± 0.03107 | 3.17907 ± 0.06238 | 25.79318 ± 0.01452 | 0.09439 ± 0.00613 | 0.28448 ± 0.00006 |
| Grouped APFL | 2.07325 ± 0.04848 | 3.25943 ± 0.08741 | 25.91243 ± 0.24301 | 0.11776 ± 0.03325 | 0.28487 ± 0.00086 |
| Grouped Ditto | 2.06492 ± 0.05263 | 3.23362 ± 0.08757 | 25.81825 ± 0.20162 | 0.10930 ± 0.03362 | 0.28453 ± 0.00070 |
| Grouped FedRep | 2.00834 ± 0.03662 | 3.16822 ± 0.05170 | 25.80309 ± 0.17073 | 0.13408 ± 0.01059 | 0.28440 ± 0.00065 |
| Grouped pFedMe | 2.68202 ± 0.08143 | 4.01229 ± 0.08149 | 26.04925 ± 0.28541 | 0.15836 ± 0.03212 | 0.28528 ± 0.00104 |

## Paired comparisons with Local

Each entry lists seed IDs at the common thresholds. The second column requires a strict improvement in all five metrics. The third also accepts ties in the unserved fraction when the other four metrics improve.

| Method | All five improve | Four improve and unserved traffic does not increase |
|---|---|---|
| FedAvg | 0 | 0 |
| FedAvg + FT | 0, 2 | 0, 2, 4 |
| Grouped FedAvg | 0 | 0, 4 |
| Grouped FedAvg + FT | 0, 2 | 0, 2, 4 |
| Grouped APFL | — | 2, 3 |
| Grouped Ditto | 0, 2 | 0, 2, 3 |
| Grouped FedRep | 0, 2 | 0, 2, 4 |
| Grouped pFedMe | — | — |

## Interpretation

These comparisons are exploratory. The personalized updates use Adam and differ in work per round. Compare gradient batches in `validation/training_jobs.csv` before interpreting run time.

The files `test/dominance_vs_local.csv` and `test/debug_cell_errors.csv` contain paired changes and per-cell errors, respectively.
