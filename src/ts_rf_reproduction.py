from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder


RAW_DATA_DIR = ROOT / "raw_data"
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"

TRAIN_PATH = RAW_DATA_DIR / "unsw_train.parquet"
TEST_PATH = RAW_DATA_DIR / "unsw_test.parquet"

CATEGORICAL_FEATURES = ["proto", "service", "state"]
TARGET_COLUMN = "attack_cat"
BINARY_TARGET_COLUMN = "label"
NORMAL_CLASS = "Normal"

# Table 2 in the paper uses xServ/xState/xProt after encoding. Only xServ
# is part of the published 16-feature TS-RF subset, which maps to `service`.
PAPER_SELECTED_FEATURES = [
    "ct_dst_sport_ltm",
    "ct_dst_src_ltm",
    "ct_src_dport_ltm",
    "sttl",
    "ct_srv_dst",
    "ct_srv_src",
    "ct_dst_ltm",
    "service",
    "is_sm_ips_ports",
    "smean",
    "dloss",
    "ct_flw_http_mthd",
    "dbytes",
    "sbytes",
    "sloss",
    "response_body_len",
]


@dataclass
class EvalResult:
    name: str
    features: List[str]
    accuracy: float
    error: float
    fpr: float
    cost: float
    fit_seconds: float
    predictions: List[str] = field(repr=False, default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "num_features": len(self.features),
            "features": self.features,
            "accuracy": round(self.accuracy, 4),
            "error": round(self.error, 4),
            "fpr": round(self.fpr, 4),
            "cost": round(self.cost, 4),
            "fit_seconds": round(self.fit_seconds, 4),
        }


def load_unsw_nb15() -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_parquet(TRAIN_PATH)
    test_df = pd.read_parquet(TEST_PATH)
    return train_df, test_df


def get_feature_columns(train_df: pd.DataFrame) -> List[str]:
    return [c for c in train_df.columns if c not in {TARGET_COLUMN, BINARY_TARGET_COLUMN}]


def build_pipeline(feature_names: Sequence[str], random_state: int, n_estimators: int) -> Pipeline:
    categorical = [col for col in feature_names if col in CATEGORICAL_FEATURES]
    numeric = [col for col in feature_names if col not in categorical]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                categorical,
            ),
            ("numeric", "passthrough", numeric),
        ],
    )

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=1,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def false_positive_rate_percent(y_true: pd.Series, y_pred: Sequence[str]) -> float:
    y_true_binary = y_true != NORMAL_CLASS
    y_pred_binary = pd.Series(y_pred, index=y_true.index) != NORMAL_CLASS
    normal_mask = ~y_true_binary
    fp = int((normal_mask & y_pred_binary).sum())
    tn = int((normal_mask & ~y_pred_binary).sum())
    return 100.0 * fp / max(fp + tn, 1)


def cost_from_metrics(accuracy: float, n_features: int, fpr: float) -> float:
    # The paper uses Eq. (3) with equal weights w1 = w2 = w3 = 0.333.
    error = 100.0 - accuracy
    return 0.333 * error + 0.333 * n_features + 0.333 * fpr


def evaluate_feature_subset(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_names: Sequence[str],
    result_name: str,
    random_state: int,
    n_estimators: int,
) -> EvalResult:
    start = time.perf_counter()
    pipeline = build_pipeline(feature_names, random_state=random_state, n_estimators=n_estimators)
    pipeline.fit(train_df[list(feature_names)], train_df[TARGET_COLUMN])
    predictions = pipeline.predict(test_df[list(feature_names)])
    fit_seconds = time.perf_counter() - start

    accuracy = accuracy_score(test_df[TARGET_COLUMN], predictions) * 100.0
    error = 100.0 - accuracy
    fpr = false_positive_rate_percent(test_df[TARGET_COLUMN], predictions)
    cost = cost_from_metrics(accuracy, len(feature_names), fpr)

    return EvalResult(
        name=result_name,
        features=list(feature_names),
        accuracy=accuracy,
        error=error,
        fpr=fpr,
        cost=cost,
        fit_seconds=fit_seconds,
        predictions=list(predictions),
    )


class TabuSearchRF:
    def __init__(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        feature_names: Sequence[str],
        *,
        iterations: int = 100,
        neighbors: int = 6,
        tabu_size: int = 7,
        aspiration_level: float = 0.05,
        random_state: int = 42,
        n_estimators: int = 100,
        search_train_rows: int | None = None,
        search_test_rows: int | None = None,
    ) -> None:
        self.train_df = train_df
        self.test_df = test_df
        self.feature_names = list(feature_names)
        self.iterations = iterations
        self.neighbors = neighbors
        self.tabu_size = tabu_size
        self.aspiration_level = aspiration_level
        self.random = random.Random(random_state)
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.search_train_rows = search_train_rows
        self.search_test_rows = search_test_rows

        self.eval_cache: Dict[Tuple[int, ...], EvalResult] = {}
        self.history: List[Dict[str, object]] = []

        self.search_train_df = self._maybe_subsample(
            train_df,
            rows=search_train_rows,
            stratify_col=TARGET_COLUMN,
            seed=random_state,
        )
        self.search_test_df = self._maybe_subsample(
            test_df,
            rows=search_test_rows,
            stratify_col=TARGET_COLUMN,
            seed=random_state + 1,
        )

    @staticmethod
    def _maybe_subsample(
        df: pd.DataFrame, rows: int | None, stratify_col: str, seed: int
    ) -> pd.DataFrame:
        if rows is None or rows >= len(df):
            return df
        frac = rows / len(df)
        sampled = []
        for _, group in df.groupby(stratify_col):
            sampled.append(group.sample(max(1, int(round(len(group) * frac))), random_state=seed))
        return pd.concat(sampled, axis=0).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    def _mask_to_features(self, mask: Sequence[int]) -> List[str]:
        return [name for name, bit in zip(self.feature_names, mask) if bit]

    def _evaluate_mask(self, mask: Sequence[int], name: str) -> EvalResult:
        key = tuple(mask)
        if key not in self.eval_cache:
            features = self._mask_to_features(mask)
            self.eval_cache[key] = evaluate_feature_subset(
                self.search_train_df,
                self.search_test_df,
                features,
                name,
                random_state=self.random_state,
                n_estimators=self.n_estimators,
            )
        cached = self.eval_cache[key]
        return EvalResult(
            name=name,
            features=cached.features,
            accuracy=cached.accuracy,
            error=cached.error,
            fpr=cached.fpr,
            cost=cached.cost,
            fit_seconds=cached.fit_seconds,
            predictions=cached.predictions,
        )

    def _generate_neighbors(self, current_mask: List[int]) -> List[Tuple[List[int], Tuple[str, int]]]:
        neighbors: List[Tuple[List[int], Tuple[str, int]]] = []
        seen: set[Tuple[int, ...]] = set()

        while len(neighbors) < self.neighbors:
            idx = self.random.randrange(len(current_mask))
            candidate = current_mask.copy()
            action = "remove" if candidate[idx] == 1 else "add"
            candidate[idx] = 1 - candidate[idx]

            if sum(candidate) == 0:
                continue

            key = tuple(candidate)
            if key in seen:
                continue
            seen.add(key)
            neighbors.append((candidate, (action, idx)))

        return neighbors

    def run(self) -> Tuple[List[str], List[Dict[str, object]], EvalResult]:
        current_mask = [1] * len(self.feature_names)
        current_eval = self._evaluate_mask(current_mask, "initial_full_set")
        best_mask = current_mask.copy()
        best_eval = current_eval
        tabu_moves: deque[Tuple[str, int]] = deque(maxlen=self.tabu_size)

        for iteration in range(1, self.iterations + 1):
            candidate_pool = []
            for neighbor_mask, move in self._generate_neighbors(current_mask):
                neighbor_eval = self._evaluate_mask(neighbor_mask, f"iter_{iteration}_{move[0]}_{move[1]}")
                candidate_pool.append((neighbor_eval.cost, neighbor_eval, neighbor_mask, move))

            candidate_pool.sort(key=lambda item: item[0])

            chosen_eval = None
            chosen_mask = None
            chosen_move = None

            for _, neighbor_eval, neighbor_mask, move in candidate_pool:
                if move not in tabu_moves:
                    chosen_eval = neighbor_eval
                    chosen_mask = neighbor_mask
                    chosen_move = move
                    break
                if neighbor_eval.cost < (best_eval.cost - self.aspiration_level):
                    chosen_eval = neighbor_eval
                    chosen_mask = neighbor_mask
                    chosen_move = move
                    break

            if chosen_eval is None or chosen_mask is None or chosen_move is None:
                # Fall back to the best available neighbor if every move is tabu.
                _, chosen_eval, chosen_mask, chosen_move = candidate_pool[0]

            current_mask = chosen_mask
            current_eval = chosen_eval
            tabu_moves.append(chosen_move)

            if current_eval.cost < best_eval.cost:
                best_eval = current_eval
                best_mask = current_mask.copy()

            self.history.append(
                {
                    "iteration": iteration,
                    "selected_features": sum(current_mask),
                    "current_cost": round(current_eval.cost, 6),
                    "current_accuracy": round(current_eval.accuracy, 6),
                    "current_fpr": round(current_eval.fpr, 6),
                    "best_cost": round(best_eval.cost, 6),
                    "best_accuracy": round(best_eval.accuracy, 6),
                    "best_fpr": round(best_eval.fpr, 6),
                    "move": f"{chosen_move[0]}:{self.feature_names[chosen_move[1]]}",
                }
            )

        return self._mask_to_features(best_mask), self.history, best_eval


def save_confusion_matrix(
    y_true: pd.Series,
    y_pred: Sequence[str],
    path: Path,
    title: str,
) -> None:
    labels = sorted(y_true.unique().tolist())
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(11, 9))
    sns.heatmap(cm, cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def write_summary_report(report_path: Path, payload: Dict[str, object]) -> None:
    paper_subset = payload["paper_subset_eval"]
    full_eval = payload["full_feature_eval"]
    best_search = payload.get("search_best_eval")
    notes = payload["notes"]

    lines = [
        "# TS-RF Reproduction Notes",
        "",
        "## Setup",
        "",
        f"- Dataset split: official UNSW-NB15 temporal split (`{payload['train_shape']}` train / `{payload['test_shape']}` test).",
        f"- Input features available in this release: `{payload['num_input_features']}`.",
        "- Target for classification: `attack_cat` (10 classes including `Normal`).",
        "- False positive rate is computed by collapsing predictions into `Normal` vs `Attack`.",
        "",
        "## Results",
        "",
        f"- Full feature Random Forest: accuracy `{full_eval['accuracy']:.2f}%`, FPR `{full_eval['fpr']:.2f}%`, cost `{full_eval['cost']:.2f}`.",
        f"- Paper 16-feature subset: accuracy `{paper_subset['accuracy']:.2f}%`, FPR `{paper_subset['fpr']:.2f}%`, cost `{paper_subset['cost']:.2f}`.",
    ]

    if best_search:
        lines.append(
            f"- Tabu search best subset: accuracy `{best_search['accuracy']:.2f}%`, FPR `{best_search['fpr']:.2f}%`, cost `{best_search['cost']:.2f}`, features `{best_search['num_features']}`."
        )

    lines.extend(
        [
            "",
            "## Notes",
            "",
        ]
    )
    lines.extend([f"- {note}" for note in notes])
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce TS-RF on UNSW-NB15.")
    parser.add_argument("--iterations", type=int, default=30, help="Tabu search iterations.")
    parser.add_argument("--neighbors", type=int, default=6, help="Neighbors per iteration.")
    parser.add_argument("--tabu-size", type=int, default=7, help="Tabu list size.")
    parser.add_argument("--aspiration", type=float, default=0.05, help="Aspiration improvement margin.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=100,
        help="Random forest trees for both search evaluation and final evaluation.",
    )
    parser.add_argument(
        "--search-train-rows",
        type=int,
        default=40000,
        help="Optional stratified train subset size for tabu search. Use 0 for full train set.",
    )
    parser.add_argument(
        "--search-test-rows",
        type=int,
        default=20000,
        help="Optional stratified test subset size for tabu search. Use 0 for full test set.",
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df, test_df = load_unsw_nb15()
    feature_names = get_feature_columns(train_df)
    (ROOT / ".cache" / "matplotlib").mkdir(parents=True, exist_ok=True)

    print("Evaluating full-feature Random Forest...", flush=True)
    full_feature_eval = evaluate_feature_subset(
        train_df,
        test_df,
        feature_names,
        "full_features_rf",
        random_state=args.random_state,
        n_estimators=args.n_estimators,
    )

    print("Evaluating paper-reported 16-feature subset...", flush=True)
    paper_subset_eval = evaluate_feature_subset(
        train_df,
        test_df,
        PAPER_SELECTED_FEATURES,
        "paper_reported_16_feature_subset",
        random_state=args.random_state,
        n_estimators=args.n_estimators,
    )

    search_rows_train = None if args.search_train_rows == 0 else args.search_train_rows
    search_rows_test = None if args.search_test_rows == 0 else args.search_test_rows

    search = TabuSearchRF(
        train_df=train_df,
        test_df=test_df,
        feature_names=feature_names,
        iterations=args.iterations,
        neighbors=args.neighbors,
        tabu_size=args.tabu_size,
        aspiration_level=args.aspiration,
        random_state=args.random_state,
        n_estimators=args.n_estimators,
        search_train_rows=search_rows_train,
        search_test_rows=search_rows_test,
    )
    print("Running tabu search...", flush=True)
    best_features, history, search_eval = search.run()

    print("Re-evaluating best tabu-search subset on full split...", flush=True)
    final_best_eval = evaluate_feature_subset(
        train_df,
        test_df,
        best_features,
        "tabu_search_best_subset_full_eval",
        random_state=args.random_state,
        n_estimators=args.n_estimators,
    )

    confusion_path = RESULTS_DIR / "paper_subset_confusion_matrix.png"
    print("Saving confusion matrix and reports...", flush=True)
    save_confusion_matrix(
        test_df[TARGET_COLUMN],
        paper_subset_eval.predictions,
        confusion_path,
        "UNSW-NB15: Paper 16-feature subset confusion matrix",
    )

    history_path = RESULTS_DIR / "tabu_search_history.csv"
    pd.DataFrame(history).to_csv(history_path, index=False)

    output = {
        "train_shape": list(train_df.shape),
        "test_shape": list(test_df.shape),
        "num_input_features": len(feature_names),
        "all_features": feature_names,
        "paper_selected_features": PAPER_SELECTED_FEATURES,
        "full_feature_eval": full_feature_eval.to_dict(),
        "paper_subset_eval": paper_subset_eval.to_dict(),
        "search_best_eval": final_best_eval.to_dict(),
        "search_best_features": best_features,
        "search_config": {
            "iterations": args.iterations,
            "neighbors": args.neighbors,
            "tabu_size": args.tabu_size,
            "aspiration": args.aspiration,
            "random_state": args.random_state,
            "n_estimators": args.n_estimators,
            "search_train_rows": search_rows_train,
            "search_test_rows": search_rows_test,
        },
        "notes": [
            "The paper states 43 input features, while the official temporal split used here exposes 42 input features after excluding `attack_cat` and `label`.",
            "The paper does not fully specify preprocessing, categorical encoding, or random forest hyperparameters, so this is an approximate reproduction rather than an exact byte-for-byte replication.",
            "The search itself can optionally run on a stratified subset to keep runtime practical; final metrics are always recomputed on the full official split.",
            "Table 2 uses `xServ`, `xState`, and `xProt`; this reproduction maps them back to `service`, `state`, and `proto`.",
        ],
    }

    output_path = RESULTS_DIR / "ts_rf_reproduction_results.json"
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    report_path = REPORTS_DIR / "ts_rf_reproduction.md"
    write_summary_report(report_path, output)

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
