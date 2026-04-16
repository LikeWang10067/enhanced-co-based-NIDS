# TS-RF Reproduction Notes

## Setup

- Dataset split: official UNSW-NB15 temporal split (`[175341, 44]` train / `[82332, 44]` test).
- Input features available in this release: `42`.
- Target for classification: `attack_cat` (10 classes including `Normal`).
- False positive rate is computed by collapsing predictions into `Normal` vs `Attack`.

## Results

- Full feature Random Forest: accuracy `75.37%`, FPR `24.49%`, cost `30.34`.
- Paper 16-feature subset: accuracy `76.90%`, FPR `24.16%`, cost `21.07`.
- Tabu search best subset: accuracy `77.88%`, FPR `21.24%`, cost `21.76`, features `22`.

## Notes

- The paper states 43 input features, while the official temporal split used here exposes 42 input features after excluding `attack_cat` and `label`.
- The paper does not fully specify preprocessing, categorical encoding, or random forest hyperparameters, so this is an approximate reproduction rather than an exact byte-for-byte replication.
- The search itself can optionally run on a stratified subset to keep runtime practical; final metrics are always recomputed on the full official split.
- Table 2 uses `xServ`, `xState`, and `xProt`; this reproduction maps them back to `service`, `state`, and `proto`.
