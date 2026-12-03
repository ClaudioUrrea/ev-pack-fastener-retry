# Robotic Disassembly of End-of-Life Electric Vehicle Battery Packs: Bayes-Optimal Fastener Retry and Escalation — code and data

Bayes-optimal retry and escalation rule for robotic fastener removal in EV battery packs: closed-form thresholds, pack cycle-time moments, Sobol and value-of-information analysis, and a re-analysis of published attempt-level unfastening data.

Code and data of the article: C. Urrea, "Robotic Disassembly of End-of-Life Electric Vehicle Battery Packs: Bayes-Optimal Fastener Retry and Escalation", submitted to *Batteries* (MDPI), 2026.
Release v1.0.0 is archived at Figshare: https://doi.org/10.6084/m9.figshare.34028541.v3

Author: Claudio Urrea (ORCID [0000-0001-7197-8928](https://orcid.org/0000-0001-7197-8928)), Department of Electrical Engineering, Faculty of Engineering, University of Santiago of Chile, Las Sophoras 165, Estación Central, Santiago 9170020, Chile; claudio.urrea@usach.cl.

## Contents

| Folder | Content |
|---|---|
| `code/` | `params.py` (parameters, ranges and sources; Table 2), `model.py` (joint model, belief, policies, exact lattice evaluator, dynamic program), `pack.py` (closed-form pack moments, damage probability by Gauss–Jacobi quadrature, FFT quantiles, EVPI), `des.py` (discrete-event simulation, used only for verification and for the copula robustness case), the campaign scripts, the re-analysis of Qu et al. (2024), the verifications of Appendix B, `audit_results.py` (recomputes the reported figures from `results/` and checks the value ladder in every parameter set), `ladder_statistics.py` (statistics of Table 5), `figure_data.py` (data of Figures 2a and 6) and `cell_thresholds.py` (Table 4 for any cell) |
| `data/` | `parameters_ranges_sources.csv` (parameter ranges with their sources) and `qu2024_fig12_counts.csv` (attempt-level counts digitized from Figure 12 of Qu et al. (2024), with their source) |
| `results/` | `E4_results.csv`, the single results file underlying all tables and figures of the article, the campaign tables it collects, the verification outputs and the logs of every step |
| `figures/` | Figures 1–9 of the article (vector PDF; `FigureN_*.pdf` is Figure N) |
| `matlab/` | Independent MATLAB/Octave implementation and the Python–MATLAB agreement check (relative tolerance 1e-10; MATLAB R2026b and Octave 8.4) |
| `robodk/` | RoboDK 5.9.2 station with a UR10e (`ev_pack_ur10e_kinematic_check.rdk`, `UR10e.robot`), `kinematic_check.py` and its output `robodk_travel_times.csv` (representative layout; the source of each coordinate is stated in the file) |
| `hardware_protocol/` | Test protocol to measure on hardware the escalation overhead, the informed-strategy parameters and the failure signature |

## Thresholds for your own cell

The escalation thresholds depend on the times only through their ratios to the attempt time (Corollary 2). `code/cell_thresholds.py` recomputes Table 4 for any cell from its own rates with the exact dynamic program (Algorithm 1); every option that is not given keeps the value of the article (`python cell_thresholds.py --help` lists them, with the calibrated ranges):

```
cd code
python cell_thresholds.py --t_oh 120 --eta none 0.9 --ca 15 --mu_theta 0.25 --class cover_screw 5 5 --class module_bolt 12 12 --out my_cell.csv
python cell_thresholds.py --check     # recomputes Table 4 and compares it with results/thresholds_T3.csv
```

For each escalation overhead, signature scenario, joint class and inspection outcome, the output gives the removal strategy and the number of failures (without a signature) or of torque stalls and engagement failures (with one) after which the joint is escalated; `*` marks no escalation before the attempt cap. `--class NAME TMAN_LO TMAN_HI` defines the joint classes of the cell (give the same value twice for a measured manual removal time).

## Reproduce

Python 3.13.18 with the versions in `requirements.txt` (Python 3.10 or later and NumPy 2.0 or later also work):

```
pip install -r requirements.txt
bash run_all.sh
```

`run_all.sh` runs the steps below from `code/` and writes their logs to `results/log_*.txt`. All paths are relative and every random draw has a fixed seed.

| Step | Command (from `code/`) | Output | Time (2 CPUs) |
|---|---|---|---|
| 1 Verification of the evaluator (65 checks) | `python verify.py` | `results/verification.csv`, `results/hypotheses_T2.csv` | ~1 min |
| 2 Re-analysis of Qu et al. (2024), Fig. 12, and check against Clark and Jouaneh (2025) | `python qu_reanalysis.py` | `data/qu2024_fig12_counts.csv`, `results/qu_*.csv`, `results/clark_check.csv` | ~3 s |
| 3 Policy comparison (value ladder), Pareto fronts, break-even overheads, robustness, design sweep | `python camp_policies.py all` | `results/C4_*.csv`, `pareto_*.csv`, `breakeven_*.csv`, `robustness_C2.csv`, `design_sweep.csv` | ~19 min |
| 4 Thresholds, value of information, Sobol indices | `python camp_sensitivity.py all` (or the parts `voi`, `thr`, `sobol`) | `results/thresholds_T3.csv`, `threshold_map_F3.csv`, `C5_voi_long.csv`, `sobol.csv` | ~16 min |
| 5 Single results file, value ladder and inspection window | `python collect_results.py` | `results/E4_results.csv`, `ladder.csv`, `inspection_window.csv` | ~10 s |
| 6 Statistics of Table 5 (bootstrap intervals, Wilcoxon tests with Holm correction, rank-biserial correlation) | `python ladder_statistics.py` | `results/ladder_statistics.csv` | ~10 s |
| 7 Data of Figures 2a and 6 | `python figure_data.py` | `results/figure2a_belief_paths.csv`, `figure6_pack_time.csv`, `figure6_pack_time_density.csv` | ~1 min |
| 8 Table 4 recomputed by the cell tool | `python cell_thresholds.py --check` | PASS line in `results/log_cell_thresholds.txt` | ~10 s |
| 9 Checks of the results of Section 3 (127 checks; Appendix B) | `python e5_checks.py` (`run_all.sh` then joins the parts into `e5_checks.csv`) | `results/e5_checks_A.csv` … `e5_checks_J.csv`, `e5_checks.csv` | ~5 min |
| 10 Recomputation of the reported figures and value-ladder check | `python audit_results.py` | `results/ad_figures.csv`, `results/ad_ladder.csv` | ~10 s |
| 11 MATLAB/Octave agreement | `python make_test_vectors.py`, then in `matlab/`: `run_matlab_check` | `matlab/matlab_results.csv` | ~1 min |
| 12 RoboDK kinematic check | open the station in RoboDK 5.9.2 and run `robodk/kinematic_check.py` | `robodk/robodk_travel_times.csv` | ~1 min |

With the versions of `requirements.txt`, `run_all.sh` reproduces every file that the Python steps write in `results/`, `data/` and `matlab/` byte for byte, except the run times printed in the logs and in four notes of `results/e5_checks_F.csv` (and of the combined `results/e5_checks.csv`). Steps 11 and 12 run in MATLAB/Octave and RoboDK; their outputs in `matlab/` and `robodk/` are those reported in Appendix B of the article.

## Article elements and files

| Article | Data (in `results/` unless stated) | Script (in `code/`) |
|---|---|---|
| Table 1 | — (qualitative comparison; the evidence for every cell is Supplementary Table S1 of the article) | — |
| Table 2 | `data/parameters_ranges_sources.csv` | `params.py` |
| Table 3 | `hypotheses_T2.csv`; gaps of the one-step and closed rules and certified shares in `e5_checks.csv` (parts G and H) | `verify.py`, `e5_checks.py` |
| Table 4 | `thresholds_T3.csv` | `camp_sensitivity.py thr`, `cell_thresholds.py` |
| Table 5 | `ladder_statistics.csv`, from `C4_policies_long.csv`, `ladder.csv` and `C4_policies_summary.csv` | `camp_policies.py`, `collect_results.py`, `ladder_statistics.py` |
| Table 6 | `qu_reanalysis.csv`, `qu_lojo.csv`, `clark_check.csv` | `qu_reanalysis.py` |
| Table 7 | values of Tables 4 and 5 and Figures 7–9 | — |
| Table A1 | `e5_checks.csv`, `log_e5_checks.txt` | `e5_checks.py` |
| Table A2 | `data/qu2024_fig12_counts.csv` | `qu_reanalysis.py` |
| Figure 1 | — (diagram of the model) | — |
| Figure 2 | (a) `figure2a_belief_paths.csv`; (b) `qu_reanalysis.csv` (conditional success, constant and latent fits) | `figure_data.py`, `qu_reanalysis.py` |
| Figure 3 | `threshold_map_F3.csv`, `thresholds_T3.csv` | `camp_sensitivity.py thr` |
| Figure 4 | (a) `ladder_statistics.csv`; (b) `robustness_C2.csv` | `ladder_statistics.py`, `camp_policies.py` |
| Figure 5 | `design_sweep.csv` | `camp_policies.py` |
| Figure 6 | `figure6_pack_time.csv`, `figure6_pack_time_density.csv` | `figure_data.py` |
| Figure 7 | (a) `pareto_nominal.csv`; (b) `breakeven_summary.csv`, `inspection_window.csv` | `camp_policies.py`, `collect_results.py` |
| Figure 8 | `sobol.csv` | `camp_sensitivity.py sobol` |
| Figure 9 | `C5_voi_long.csv` | `camp_sensitivity.py voi` |

Every campaign table is also a block of `E4_results.csv` (column `table`). File names keep internal labels: `hypotheses_T2` is Table 3, `thresholds_T3` is Table 4 and `threshold_map_F3` is Figure 3 of the article; C2, C4 and C5 name the robustness, policy and sensitivity campaigns.

## Notation

| Code (`params.py`) | Article | Code | Article |
|---|---|---|---|
| `mu_theta` | mean prevalence θ̄ | `sigma`, `psi` | inspection sensitivity σ, specificity ψ |
| `nu` | Beta concentration ν | `t_insp` | inspection time t_insp |
| `fS` | share of seized joints f_S | `kappa`, `rho` | informed-strategy overhead κ, gain ρ |
| `pN`, `uD`, `uS` | p_N, u_D, u_S | `lam` | damage weight λ |
| `e` | engagement-failure probability e | `t_oh` | escalation overhead t_oh |
| `dN`, `mD`, `mS` | d_N, m_D, m_S | `eta` | signature discriminability η (`None`: no signature) |
| `ca` | mean attempt duration c_a | `K_CAP` | attempt cap K |
| `tman_q`, `mh` | q_man, m_h | `CLASSES` | joint classes, counts and t_man ranges |

Reference policies (value ladder): `k1`, `k3` (published practice); `k_tuned` (best k for the whole population, seeds 1–100); `k_oracle_U` (best k per parameter set, uninformed strategy); `k_oracle` (best (strategy, k) per set, no inspection); `k_oracle_io` (best (strategy, k) per inspection outcome and set: the same information as the Bayes rule); `bayes` (exact dynamic program, one strategy per inspection outcome); `bayes_switch` (dynamic program with strategy switching). Every policy uses the same attempt cap K = 30, so no rung of the ladder that adds an option can increase the expected cost J in any parameter set; `collect_results.py` checks this (STRUCTURAL CHECK in `results/log_collect.txt`).

## Data sources

- Qu, M.; Pham, D.T.; Altumi, F.; Gbadebo, A.; Hartono, N.; Jiang, K.; Kerin, M.; Lan, F.; Micheli, M.; Xu, S.; Wang, Y. Robotic Disassembly Platform for Disassembly of a Plug-In Hybrid Electric Vehicle Battery: A Case Study. *Automation* **2024**, 5, 50–67. https://doi.org/10.3390/automation5020005
- Clark, A.; Jouaneh, M.K. A System for Robotic Extraction of Fasteners. *Appl. Sci.* **2025**, 15, 618. https://doi.org/10.3390/app15020618
- The sources of every other parameter range are listed in `data/parameters_ranges_sources.csv` and in Table 2 of the article.

## License

Code: MIT License (`LICENSE`). Data, RoboDK station and figures: CC BY 4.0 (`LICENSE-DATA`).

## Citation

Please cite the article and this release (`CITATION.cff`): Urrea, C. Robotic Disassembly of End-of-Life Electric Vehicle Battery Packs: Bayes-Optimal Fastener Retry and Escalation — code and data, v1.0.0. Figshare, 2026. https://doi.org/10.6084/m9.figshare.34028541.v3
