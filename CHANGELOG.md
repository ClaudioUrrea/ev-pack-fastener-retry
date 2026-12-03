# Changelog

## v1.0.0 (December 2026)
Release that accompanies the article "Robotic Disassembly of End-of-Life Electric Vehicle Battery Packs:
Bayes-Optimal Fastener Retry and Escalation" (C. Urrea), submitted to Batteries (MDPI).
Archived as version 3 of the Figshare item https://doi.org/10.6084/m9.figshare.34028541
(version DOI 10.6084/m9.figshare.34028541.v3).

- Joint model with a Bayesian belief over three hidden condition states, two failure signatures and imperfect
  inspection; exact dynamic program and closed-form one-step-look-ahead rule; closed-form pack cycle-time moments.
- Policy campaigns (value ladder, Pareto fronts, break-even overheads, robustness, design sweep), Sobol indices,
  value of information, and the checks of the theory against the code (Appendix B).
- Scripts for the statistics of Table 5 (ladder_statistics.py), the data of Figures 2a and 6 (figure_data.py) and the
  thresholds of Table 4 for any cell (cell_thresholds.py).
- Re-analysis of the attempt-level unfastening counts of Qu et al. (2024, Fig. 12) and check against Clark and Jouaneh (2025).
- Independent MATLAB/Octave implementation and RoboDK 5.9.2 kinematic check.
- Hardware test protocol.

Version 2 of the same Figshare item holds the code and data of an earlier study by the author with a different
model (stochastic model of end-of-life uncertainty in human-robot disassembly cells); that study is described as
related work in Section 2 of the article.
