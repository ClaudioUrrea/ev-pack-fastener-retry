# Hardware test protocol

This protocol measures on hardware the quantities that set the size of the gain of the Bayes rule and that have no
published measurement: the escalation overhead t_oh, the informed-strategy gain rho and time overhead kappa, and the
failure-signature discriminability eta (Table 2 of the article).

## Specimens
- M5 x 12 and M6 x 16 screws in aluminium plates.
- Three condition states, built on purpose: nominal; accelerated corrosion (neutral salt-spray test, ISO 9227);
  accelerated corrosion plus anaerobic threadlocker.

## Design
- Two unfastening strategies: uninformed and informed.
- Up to 5 attempts per joint.
- 40 joints per cell (condition state x strategy), that is, 240 joints in total.

## Records
- One CSV row per attempt: outcome; failure signature (no engagement / torque stall / co-rotation); peak torque and
  peak angle; attempt time.
- One photograph per joint, to estimate the ROC curve of a simple visual inspection.
- Escalation time by component, with a stopwatch and the robot controller log: stop; entry and safe access; manual
  removal (sound joint and seized joint); exit and resumption; both in collaborative mode and under protective stop.

## Hypotheses to test
1. Attempts are geometric within each condition state.
2. The hazard of success decreases with the attempt number in the mixed population.
3. Engagement does not depend on the condition state (hypothesis H4 of the article).
4. The informed strategy has an effect on the attempts (gain rho, at the time overhead kappa).
5. Damage increases with the severity of the condition state.

## Analysis
The attempt-level records allow the analysis of Appendix C of the article (test of a constant success probability
across attempts and latent-state fit; code/qu_reanalysis.py) on joints of known condition state.
