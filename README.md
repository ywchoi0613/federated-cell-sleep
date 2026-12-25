# Federated Traffic Forecasting for Cellular Energy Saving

[Repository map](#repository-map) · [Results](#results) · [Run the simulator](#run-the-simulator) · [Data](#data) · [Training](#training) · [Sleep decisions](#sleep-decisions) · [Metrics](#metrics) · [Reproducibility](#reproducibility)

A base station can save energy by sleeping during quiet hours, but its neighbors must then carry its traffic. Can cells with similar daily traffic patterns improve their forecasts by training together? If so, how much energy does that save?

The simulator replays hourly Internet activity from Milan on a network of **12 cells**. Under grouped federated averaging (Grouped FedAvg), three business cells train one forecasting model and nine residential cells train another. Every hour, a single scheduler uses all twelve forecasts to decide which cells can sleep. A single CPU host simulates both the clients and the server. Aggregation uses model weights. The scheduler receives load forecasts separately.

![Simulated cell layout and hourly group means. Business traffic peaks at 11:00 at 58.3% of capacity. Residential traffic peaks at 21:00 at 25.2%.](figures/cells-and-traffic.svg)

Business traffic peaks at 11:00 and residential traffic at 21:00. The curves show group means over 20 training weekdays, scaled by the highest training load across all 12 cells (C). The hexagons define logical neighbors. The original Milan grid squares can be far apart.

## Results

**Grouped FedAvg saved 24.167% of the energy used by an always-on network.** Training each cell independently (Local) saved 24.119%. The additional saving over Local was **0.048 percentage points**. The share of traffic the network could not serve fell from 0.07584% to 0.06484%, a **14.5% relative reduction**.

The table shows the mean over seeds 0–4 from the original server run. All nine forecasting methods used the same sleep threshold (0.24) and receiving limit (0.90) over the same 240 test hours. Forecast errors are in percentage points (pp) of the common capacity C. FT means local fine-tuning.

| Method | MAE ↓ (pp) | RMSE ↓ (pp) | Saving ↑ (%) | Unserved ↓ (%) | Efficiency ↑ (C·h/kWh) |
|---|---:|---:|---:|---:|---:|
| Always-on | — | — | 0.000 | 0.01526 | 0.21127 |
| Local | 2.1044 | 3.3265 | 24.119 | 0.07584 | 0.27825 |
| FedAvg | 2.1039 | 3.2302 | 24.435 | 0.07622 | 0.27942 |
| Grouped FedAvg | 2.0684 | 3.2499 | 24.167 | 0.06484 | 0.27846 |
| FedAvg + FT | 2.0096 | 3.1364 | 24.139 | 0.06856 | 0.27835 |
| Grouped FedAvg + FT | 2.0167 | 3.1791 | 24.064 | 0.06856 | 0.27807 |
| Grouped APFL | 2.0733 | 3.2594 | 24.376 | 0.07735 | 0.27920 |
| Grouped Ditto | 2.0649 | 3.2336 | 24.165 | 0.06856 | 0.27844 |
| Grouped FedRep | 2.0083 | 3.1682 | 24.170 | 0.06856 | 0.27846 |
| Grouped pFedMe | 2.6820 | 4.0123 | 24.438 | 0.09998 | 0.27936 |

The choice of model depends on the operating goal. Grouped FedAvg had the lowest mean unserved fraction among the forecasting methods. Grouped FedRep had the lowest MAE. Grouped pFedMe saved the most energy and left the most traffic unserved. A forecast that understates demand can put more cells to sleep and increase both numbers.

Grouped FedAvg improved all five means over Local. Only seed 0 improved all five metrics strictly. Seed 4 improved four and tied on unserved traffic. The other seeds showed trade-offs. These results cover one network layout and ten test weekdays.

[Full results with sample standard deviations](reference/report.md) · [Per-seed values](reference/test/test_common_by_seed.csv) · [Paired differences](reference/test/dominance_vs_local.csv)

## Repository map

Start with [run_grouped12.sh](run_grouped12.sh) to run the study or [reference/report.md](reference/report.md) to read its results. Generated outputs stay outside the archived results.

| Folder or task | Where to start |
|---|---|
| [config/](config/) | [Experiment settings](config/grouped12.yaml) for data selection, training and sleep decisions. |
| [flsim12/](flsim12/) | [Experiment runner](flsim12/run.py), [Milan data reader](flsim12/milan.py) and [cell selection](flsim12/data12.py). |
| Forecasting | [LSTM and prediction](flsim12/model.py), [group training](flsim12/training.py) and [personalized client updates](flsim12/pfl.py). |
| Scheduling | [Traffic transfers and energy use](flsim12/topology.py), [evaluation](flsim12/evaluation.py) and [self-tests](flsim12/selftest.py). |
| [reference/protocol/](reference/protocol/) | [Grid IDs](reference/protocol/selection.json), [neighbors](reference/protocol/topology.json) and [choices fixed before testing](reference/protocol/selection_locked_before_test.json). |
| [reference/validation/](reference/validation/) | [Model candidates](reference/validation/tuning_candidates.csv), [threshold sweep](reference/validation/validation_grid_by_seed.csv) and [training cost](reference/validation/training_jobs.csv). |
| [reference/test/](reference/test/) | [Summary statistics](reference/test/test_summary.csv), [all test rows](reference/test/test_metrics_by_seed.csv) and [errors by cell](reference/test/debug_cell_errors.csv). |
| [figures/](figures/) | The network diagram and training profiles used above. |

<details>
<summary><strong>Files written by a new run</strong></summary>

Inside `results_grouped12/`, `data/` holds the selected cells and forecast samples. Each job writes its tuning or fine-tuning results to `jobs/`. The runner saves chosen checkpoints to `models/`. It writes `selection_locked_before_test.json` before computing any test forecasts.

Use `test_predictions.npz` to inspect hourly forecasts and `test_decisions.npz` to trace on/off decisions. The report and CSV files summarize these arrays. `COMPLETE.json` marks a finished run. Input data, weights, predictions and run markers are excluded from Git.

</details>

## Run the simulator

### 1. Set up Python

Use Linux and Bash. Run the commands from the folder containing `run_grouped12.sh`. The example uses Python 3.12 on x86-64 Linux. No GPU or cloud account is required.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt numpy==2.3.5 pandas==2.2.3 PyYAML==6.0.3
bash run_grouped12.sh --selftest
```

The self-test uses synthetic inputs, including the RU4 traffic transfer described [below](#sleep-decisions). Look for `[selftest] PASS`. It checks the topology, scalar and vectorized decisions, energy accounting, client updates, group isolation and job reuse.

### 2. Prepare the Milan data

**With the original cache**, copy `hourly_all.npz` to `data/cache/`. If the file is in your Downloads folder, run the following commands.

```bash
mkdir -p data/cache
cp "$HOME/Downloads/hourly_all.npz" data/cache/
echo 'df7ef5a9067b33845cec65b5b5987063d0ab0191682fa0d7db6aabdcd741a53a  data/cache/hourly_all.npz' | sha256sum -c -
```

<details>
<summary><strong>Starting from the public dataset instead</strong></summary>

Download the Milan files from [Telecom Italia on Harvard Dataverse](https://doi.org/10.7910/DVN/EGZHFV). Place the 48 dated daily files from November 3 through December 20, 2013 in `data/raw/`. Keep a date such as `2013-11-03` in each filename. The extra day covers the UTC start of November 4 in Milan.

With the daily files in place, continue to step 3. On the first run, the simulator checks that all required dates are present, aggregates the records and saves the hourly cache. Later runs read the cache directly.

A rebuilt cache may have a different file hash. Check the selected grid IDs, capacity and split sizes against [the recorded inputs](reference/protocol/).

</details>

### 3. Check the inputs and run training

```bash
bash run_grouped12.sh --prepare-only
bash run_grouped12.sh --smoke --workers 2
bash run_grouped12.sh --workers 4
```

| Command | What it does | Where to look |
|---|---|---|
| `--prepare-only` | Selects the cells and builds 408 training, 120 validation and 240 test samples per cell | `results_grouped12_prepare_only/data_info.json` |
| `--smoke` | Runs every method on seed 0 with two rounds and a small LSTM | `results_grouped12_smoke/report.md` |
| Full run | Tunes and evaluates the nine forecasting methods and computes the always-on baseline | `results_grouped12/report.md` |

The full experiment also prepares its own inputs, so you can run the last command on its own. The smoke test checks the pipeline. Its scores should stay separate from the five-seed results.

Rerunning the same command reuses completed jobs if the inputs, code, configuration and environment match. A completed experiment returns its existing report. To rerun from scratch, use `bash run_grouped12.sh --workers 4 --out results_grouped12_v2`. Preparation always needs a fresh destination. To use an existing Python environment, prefix the command with `PYTHON=/path/to/python`.

## Data

The source is Telecom Italia's [Telecommunications – SMS, Call, Internet – MI](https://doi.org/10.7910/DVN/EGZHFV) on Harvard Dataverse (ODbL). The code sums Internet activity across country codes and six ten-minute intervals for each of Milan's 10,000 grid squares. All dates and hours use Milan local time.

Selection uses training data only. Business areas peak during working hours and quiet down on weekends. Residential areas peak in the evening and retain more daytime activity on weekends. These labels describe traffic patterns. The simulation assigns each selected trace to a logical radio unit (RU) on the hexagonal layout.

| Group | Weekday peak hour | Day and evening activity | Weekend / weekday daytime | Candidates | Selected |
|---|---|---|---:|---:|---|
| Business | 09–17 | Day / evening ≥ 1.5 | ≤ 0.7 | 840 | RU0–RU2 |
| Residential | 18–23 | Evening / day ≥ 1.1 | ≥ 0.9 | 1,469 | RU3–RU11 |

The ratios compare mean hourly activity from 10:00 to 17:00 and from 20:00 to 23:00, excluding the end hours. The peak-hour ranges include both endpoints. Candidates must reach the median positive weekday mean. The selector looks for nine residential cells with similar peaks among the 200 strongest evening profiles. Business peaks must lie between 1.5 and 3 times the median selected residential peak. All selected pairs must have training correlations below 0.95. The highest observed correlation was 0.933.

| Split | Weekdays in 2013 | Days | Targets per cell |
|---|---|---:|---:|
| Training | Nov 4–29 | 20 | 408 |
| Validation | Dec 2–6 | 5 | 120 |
| Test | Dec 9–20 | 10 | 240 |

The forecast series skips weekends. To predict an hour, each cell uses its loads 72, 48, 24, 3, 2 and 1 positions earlier. The 24-step lag for Monday at 10:00 therefore points to Friday at 10:00. The first 72 training hours supply history, leaving 408 targets. At test time, a cell can use earlier observations that have already arrived.

## Training

Each client fits a two-layer long short-term memory network (LSTM) with 64 hidden units per layer and a linear output. It minimizes mean squared error with Adam, a learning rate of 0.001 and batches of 20. Each cell scales its inputs and targets to the range [0, 1] using its own training minimum and maximum. Later values can fall outside this range. The simulator converts predictions back to fractions of C and clips negative forecasts to zero.

**One round of Grouped FedAvg.** Both groups start round 1 with identical weights. In each round, every cell trains its current group model for one epoch with a fresh optimizer. The server averages updated weights in proportion to the number of training targets within that group. With 408 targets per cell, each business client contributes one third to its model and each residential client one ninth to the other. The server sends each model back to the corresponding group for the next round.

| Method | What is shared or kept locally |
|---|---|
| Always-on | No forecast. Every cell stays active. |
| Local | Each cell trains a separate model and keeps its own best validation epoch. |
| FedAvg | All 12 cells share one model. |
| Grouped FedAvg | Cells share a model only with others in the same traffic group. |
| FedAvg + FT and Grouped FedAvg + FT | Each cell fine-tunes its selected shared model at a learning rate of 0.0001. |
| Grouped APFL | Each cell learns a mixture of group and private weights. |
| Grouped Ditto | A penalty keeps each private model close to its group model. |
| Grouped FedRep | Cells share the LSTM layers and keep private output layers. |
| Grouped pFedMe | Each cell takes five inner optimization steps per minibatch toward a personal model. |

The training budget is 100 communication rounds or 100 local epochs. Federated methods select the round and candidate with the lowest mean validation absolute error across all cells and seeds. Each cell receives equal weight. Both groups use the same selected round. The recorded Grouped FedAvg run selected round 100, the last round evaluated.

Fine-tuning compares 0, 1, 3 and 5 additional epochs. APFL varies its initial mixing weight (0.25, 0.5, 0.75), FedRep varies local head epochs (1, 3, 5), and Ditto and pFedMe vary their penalty (0.01, 0.1, 1 for Ditto and 0.1, 1, 10 for pFedMe). The personalized methods use this project's Adam implementations. Computation per round varies across methods.

## Sleep decisions

The scheduler considers up to 4,096 on/off combinations every hour. Traffic can cross training groups as long as the sender and receiver are neighbors.

1. A cell can sleep only if its forecast is at most θ = 0.24.
2. Every sleeping cell needs at least one active neighbor. It divides its load equally among its active neighbors.
3. A receiver can accept at most the remaining capacity below ρmax = 0.90. A cell already above 0.90 can stay on but accepts no extra load.
4. Among feasible states, the scheduler maximizes the number of sleeping cells. Ties favor a lower maximum predicted load, then the lexicographically first list of active RU indices.

Suppose **RU4** forecasts 0.12 and all its neighbors are active. RU0, RU3 and RU5 each receive 0.04. If RU5 expects 0.85 and receives traffic only from RU4, its new load is 0.89. If it expects 0.88, the transfer would push it to 0.92, so the scheduler rejects that combination. RU0 belongs to the business group and can still take traffic from residential RU4.

After the hour ends, the simulator applies the chosen state to the **actual** loads. An active cell serves up to 1.0 of capacity. Demand above that level counts as unserved. Even always-on can leave traffic unserved because some test loads exceed the training maximum.

### How the thresholds were chosen

The primary comparison uses the same fixed pair (0.24, 0.90) for every method. A separate analysis searches 16 sleep thresholds from 0.02 to 0.32 in increments of 0.02 and three receiving limits (0.70, 0.80, 0.90). It selects a sleep threshold of at most 0.30 and a receiving limit to maximize mean validation saving while keeping every seed's **increase** in unserved traffic over always-on at or below one percentage point. For example, an always-on unserved share of 0.1% would allow up to 1.1% for that seed.

In this run, all nine methods selected (0.30, 0.90). Grouped FedAvg then saved 25.826% with 0.11238% unserved traffic. The [per-seed results](reference/test/test_own_validation_by_seed.csv) show the cost of allowing more cells to sleep.

## Metrics

The common capacity **C = 1,932.4609375** is the highest hourly Internet activity among the twelve cells on training weekdays. For example, an absolute error of 0.02 after dividing by C is 2 percentage points of capacity.

| Metric | Calculation over the test period |
|---|---|
| MAE and RMSE | Mean absolute and root mean squared forecast errors across 12 × 240 cell-hours, expressed in percentage points of C. |
| Energy saving | 1 − (total energy / always-on energy) over the same hours. |
| Unserved traffic | Total unmet demand divided by total demand, including traffic that exceeds capacity under always-on. |
| Extra unserved traffic | Unserved fraction minus the always-on unserved fraction. |
| Energy efficiency | Total served demand in C·h divided by energy in kWh. The source records activity units, so efficiency cannot be read as bits per joule. |

An active cell draws **(780 + 564 × load) W**, where load is its actual post-transfer load clipped to [0, 1]. A sleeping cell draws **450 W**. Putting one idle cell to sleep saves 330 W. When neighbors serve all the transferred traffic, the load-dependent power moves with it. This explains why the extra 3.8 sleeping cell-hours for Grouped FedAvg over Local made only a small difference to total energy.

In the CSV files, `saving`, `unserved_ratio` and `extra_unserved` are fractions. Multiply by 100 for display. The `mae` and `rmse` fields are already in percentage points.

## Reproducibility

The [server manifest](reference/protocol/run_manifest.json) records Python 3.8.10, NumPy 1.24.4 and PyTorch 2.4.1+cpu. The archived CSVs come from that run. The [configuration](config/grouped12.yaml) contains the settings used for this experiment. The archived source paths and hashes refer to the server layout at run time. Each new run records its own source and configuration hashes.

A separate check with Python 3.12, NumPy 2.3.5 and the same PyTorch version recovered the same 12 traces. Refitting the selected Local and Grouped FedAvg models across five seeds gave mean savings of 24.122% and 24.164%. These small differences matter when interpreting the last decimal places. The original server measurements remain the reporting baseline.
