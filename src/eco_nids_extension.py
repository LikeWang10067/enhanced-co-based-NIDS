from __future__ import annotations

import argparse
import json
import math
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
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import FancyBboxPatch
from imblearn.over_sampling import SMOTE, SMOTENC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight


RAW_DATA_DIR = ROOT / "raw_data"
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"
REPORT_FIGURES_DIR = REPORTS_DIR / "figures"
REPORT_DIR = ROOT / "report"
REPORT_DIR_FIGURES = REPORT_DIR / "figures"

TRAIN_PATH = RAW_DATA_DIR / "unsw_train.parquet"
TEST_PATH = RAW_DATA_DIR / "unsw_test.parquet"

CATEGORICAL_FEATURES = ["proto", "service", "state"]
TARGET_COLUMN = "attack_cat"
BINARY_TARGET_COLUMN = "label"
NORMAL_CLASS = "Normal"
MINORITY_THRESHOLD = 2500


@dataclass
class SchemeConfig:
    name: str
    use_smote: bool
    use_cost_sensitive: bool
    selection_cost: str
    search_estimators: int
    final_estimators: int
    random_state: int = 42
    minority_boost: float = 1.75


@dataclass
class EvalResult:
    scheme_name: str
    features: List[str]
    accuracy: float
    error: float
    fpr: float
    macro_f1: float
    weighted_f1: float
    macro_recall: float
    minority_macro_recall: float
    minority_macro_f1: float
    paper_cost: float
    eco_cost: float
    fit_seconds: float
    class_recall: Dict[str, float]
    class_f1: Dict[str, float]
    predictions: List[str] = field(repr=False, default_factory=list)

    def selection_cost_value(self, mode: str) -> float:
        if mode == "paper":
            return self.paper_cost
        if mode == "eco":
            return self.eco_cost
        raise ValueError(f"Unsupported selection cost mode: {mode}")

    def to_dict(self) -> Dict[str, object]:
        return {
            "scheme_name": self.scheme_name,
            "num_features": len(self.features),
            "features": self.features,
            "accuracy": round(self.accuracy, 4),
            "error": round(self.error, 4),
            "fpr": round(self.fpr, 4),
            "macro_f1": round(self.macro_f1, 4),
            "weighted_f1": round(self.weighted_f1, 4),
            "macro_recall": round(self.macro_recall, 4),
            "minority_macro_recall": round(self.minority_macro_recall, 4),
            "minority_macro_f1": round(self.minority_macro_f1, 4),
            "paper_cost": round(self.paper_cost, 4),
            "eco_cost": round(self.eco_cost, 4),
            "fit_seconds": round(self.fit_seconds, 4),
            "class_recall": {k: round(v, 4) for k, v in self.class_recall.items()},
            "class_f1": {k: round(v, 4) for k, v in self.class_f1.items()},
        }


def load_unsw_nb15() -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_parquet(TRAIN_PATH)
    test_df = pd.read_parquet(TEST_PATH)
    return train_df, test_df


def encode_categorical_features(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_encoded = train_df.copy()
    test_encoded = test_df.copy()
    for column in CATEGORICAL_FEATURES:
        categories = pd.Index(
            pd.unique(pd.concat([train_df[column].astype(str), test_df[column].astype(str)], axis=0))
        )
        train_encoded[column] = pd.Categorical(train_df[column].astype(str), categories=categories).codes.astype(np.int64)
        test_encoded[column] = pd.Categorical(test_df[column].astype(str), categories=categories).codes.astype(np.int64)
    return train_encoded, test_encoded


def get_feature_columns(train_df: pd.DataFrame) -> List[str]:
    return [c for c in train_df.columns if c not in {TARGET_COLUMN, BINARY_TARGET_COLUMN}]


def false_positive_rate_percent(y_true: pd.Series, y_pred: Sequence[str]) -> float:
    y_true_binary = y_true != NORMAL_CLASS
    y_pred_binary = pd.Series(y_pred, index=y_true.index) != NORMAL_CLASS
    normal_mask = ~y_true_binary
    fp = int((normal_mask & y_pred_binary).sum())
    tn = int((normal_mask & ~y_pred_binary).sum())
    return 100.0 * fp / max(fp + tn, 1)


def paper_cost(accuracy: float, n_features: int, fpr: float) -> float:
    error = 100.0 - accuracy
    return 0.333 * error + 0.333 * n_features + 0.333 * fpr


def eco_cost(accuracy: float, n_features: int, fpr: float, minority_macro_recall: float) -> float:
    error = 100.0 - accuracy
    minority_error = 100.0 - minority_macro_recall
    return 0.25 * error + 0.15 * n_features + 0.20 * fpr + 0.40 * minority_error


def compute_minority_classes(train_df: pd.DataFrame, threshold: int = MINORITY_THRESHOLD) -> List[str]:
    counts = train_df[TARGET_COLUMN].value_counts()
    minority = counts[counts < threshold].index.tolist()
    return [label for label in minority if label != NORMAL_CLASS]


def compute_class_weight_map(y_train: pd.Series, minority_classes: Sequence[str], boost: float) -> Dict[str, float]:
    classes = np.array(sorted(y_train.unique().tolist()))
    base_weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train.to_numpy())
    weight_map = {cls: float(weight) for cls, weight in zip(classes, base_weights)}
    for cls in minority_classes:
        if cls in weight_map:
            weight_map[cls] *= boost
    return weight_map


def build_sampler(feature_names: Sequence[str], y_train: pd.Series) -> SMOTE | SMOTENC | None:
    class_counts = y_train.value_counts()
    min_count = int(class_counts.min())
    if min_count < 2:
        return None
    k_neighbors = max(1, min(3, min_count - 1))
    categorical_indices = [idx for idx, feature in enumerate(feature_names) if feature in CATEGORICAL_FEATURES]
    if categorical_indices:
        return SMOTENC(categorical_features=categorical_indices, random_state=42, k_neighbors=k_neighbors)
    return SMOTE(random_state=42, k_neighbors=k_neighbors)


def evaluate_feature_subset(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_names: Sequence[str],
    scheme: SchemeConfig,
    minority_classes: Sequence[str],
    class_labels: Sequence[str],
    n_estimators: int,
) -> EvalResult:
    start = time.perf_counter()

    X_train = train_df[list(feature_names)].to_numpy()
    y_train = train_df[TARGET_COLUMN].copy()
    X_test = test_df[list(feature_names)].to_numpy()
    y_test = test_df[TARGET_COLUMN].copy()

    class_weight = None
    if scheme.use_cost_sensitive:
        class_weight = compute_class_weight_map(y_train, minority_classes, scheme.minority_boost)

    if scheme.use_smote:
        sampler = build_sampler(feature_names, y_train)
        if sampler is not None:
            X_train, y_train = sampler.fit_resample(X_train, y_train)

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=scheme.random_state,
        n_jobs=1,
        class_weight=class_weight,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    fit_seconds = time.perf_counter() - start

    accuracy = accuracy_score(y_test, predictions) * 100.0
    error = 100.0 - accuracy
    fpr = false_positive_rate_percent(y_test, predictions)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        predictions,
        labels=list(class_labels),
        zero_division=0,
    )
    class_recall = {label: float(value * 100.0) for label, value in zip(class_labels, recall)}
    class_f1 = {label: float(value * 100.0) for label, value in zip(class_labels, f1)}

    macro_recall = float(np.mean(recall) * 100.0)
    macro_f1 = float(np.mean(f1) * 100.0)
    _, _, weighted_f1_raw, _ = precision_recall_fscore_support(
        y_test, predictions, average="weighted", zero_division=0
    )
    weighted_f1 = float(weighted_f1_raw * 100.0)

    minority_recalls = [class_recall[label] for label in minority_classes]
    minority_f1 = [class_f1[label] for label in minority_classes]
    minority_macro_recall = float(np.mean(minority_recalls)) if minority_recalls else 0.0
    minority_macro_f1 = float(np.mean(minority_f1)) if minority_f1 else 0.0

    return EvalResult(
        scheme_name=scheme.name,
        features=list(feature_names),
        accuracy=accuracy,
        error=error,
        fpr=fpr,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        macro_recall=macro_recall,
        minority_macro_recall=minority_macro_recall,
        minority_macro_f1=minority_macro_f1,
        paper_cost=paper_cost(accuracy, len(feature_names), fpr),
        eco_cost=eco_cost(accuracy, len(feature_names), fpr, minority_macro_recall),
        fit_seconds=fit_seconds,
        class_recall=class_recall,
        class_f1=class_f1,
        predictions=list(predictions),
    )


class EcoTabuSearchRF:
    def __init__(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        feature_names: Sequence[str],
        scheme: SchemeConfig,
        minority_classes: Sequence[str],
        class_labels: Sequence[str],
        *,
        iterations: int,
        neighbors: int,
        tabu_size: int,
        aspiration_level: float,
        search_train_rows: int | None,
        search_test_rows: int | None,
    ) -> None:
        self.feature_names = list(feature_names)
        self.scheme = scheme
        self.minority_classes = list(minority_classes)
        self.class_labels = list(class_labels)
        self.iterations = iterations
        self.neighbors = neighbors
        self.tabu_size = tabu_size
        self.aspiration_level = aspiration_level
        self.random = random.Random(scheme.random_state)

        self.search_train_df = self._maybe_subsample(
            train_df,
            rows=search_train_rows,
            stratify_col=TARGET_COLUMN,
            seed=scheme.random_state,
        )
        self.search_test_df = self._maybe_subsample(
            test_df,
            rows=search_test_rows,
            stratify_col=TARGET_COLUMN,
            seed=scheme.random_state + 1,
        )
        self.eval_cache: Dict[Tuple[int, ...], EvalResult] = {}
        self.history: List[Dict[str, object]] = []

    @staticmethod
    def _maybe_subsample(df: pd.DataFrame, rows: int | None, stratify_col: str, seed: int) -> pd.DataFrame:
        if rows is None or rows >= len(df):
            return df
        frac = rows / len(df)
        sampled = []
        for _, group in df.groupby(stratify_col):
            sampled.append(group.sample(max(1, int(round(len(group) * frac))), random_state=seed))
        return pd.concat(sampled, axis=0).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    def _mask_to_features(self, mask: Sequence[int]) -> List[str]:
        return [name for name, bit in zip(self.feature_names, mask) if bit]

    def _evaluate_mask(self, mask: Sequence[int]) -> EvalResult:
        key = tuple(mask)
        if key not in self.eval_cache:
            features = self._mask_to_features(mask)
            self.eval_cache[key] = evaluate_feature_subset(
                self.search_train_df,
                self.search_test_df,
                features,
                scheme=self.scheme,
                minority_classes=self.minority_classes,
                class_labels=self.class_labels,
                n_estimators=self.scheme.search_estimators,
            )
        cached = self.eval_cache[key]
        return EvalResult(
            scheme_name=cached.scheme_name,
            features=cached.features,
            accuracy=cached.accuracy,
            error=cached.error,
            fpr=cached.fpr,
            macro_f1=cached.macro_f1,
            weighted_f1=cached.weighted_f1,
            macro_recall=cached.macro_recall,
            minority_macro_recall=cached.minority_macro_recall,
            minority_macro_f1=cached.minority_macro_f1,
            paper_cost=cached.paper_cost,
            eco_cost=cached.eco_cost,
            fit_seconds=cached.fit_seconds,
            class_recall=cached.class_recall,
            class_f1=cached.class_f1,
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
        current_eval = self._evaluate_mask(current_mask)
        best_mask = current_mask.copy()
        best_eval = current_eval
        tabu_moves: deque[Tuple[str, int]] = deque(maxlen=self.tabu_size)

        for iteration in range(1, self.iterations + 1):
            candidate_pool = []
            for neighbor_mask, move in self._generate_neighbors(current_mask):
                neighbor_eval = self._evaluate_mask(neighbor_mask)
                candidate_pool.append(
                    (
                        neighbor_eval.selection_cost_value(self.scheme.selection_cost),
                        neighbor_eval,
                        neighbor_mask,
                        move,
                    )
                )

            candidate_pool.sort(key=lambda item: item[0])
            chosen_eval = None
            chosen_mask = None
            chosen_move = None

            best_eval_cost = best_eval.selection_cost_value(self.scheme.selection_cost)
            for neighbor_cost, neighbor_eval, neighbor_mask, move in candidate_pool:
                if move not in tabu_moves:
                    chosen_eval = neighbor_eval
                    chosen_mask = neighbor_mask
                    chosen_move = move
                    break
                if neighbor_cost < (best_eval_cost - self.aspiration_level):
                    chosen_eval = neighbor_eval
                    chosen_mask = neighbor_mask
                    chosen_move = move
                    break

            if chosen_eval is None or chosen_mask is None or chosen_move is None:
                _, chosen_eval, chosen_mask, chosen_move = candidate_pool[0]

            current_mask = chosen_mask
            current_eval = chosen_eval
            tabu_moves.append(chosen_move)

            if current_eval.selection_cost_value(self.scheme.selection_cost) < best_eval_cost:
                best_eval = current_eval
                best_mask = current_mask.copy()

            self.history.append(
                {
                    "scheme": self.scheme.name,
                    "iteration": iteration,
                    "selected_features": sum(current_mask),
                    "current_selection_cost": round(
                        current_eval.selection_cost_value(self.scheme.selection_cost), 6
                    ),
                    "current_accuracy": round(current_eval.accuracy, 6),
                    "current_macro_f1": round(current_eval.macro_f1, 6),
                    "current_minority_recall": round(current_eval.minority_macro_recall, 6),
                    "best_selection_cost": round(best_eval.selection_cost_value(self.scheme.selection_cost), 6),
                    "best_accuracy": round(best_eval.accuracy, 6),
                    "best_macro_f1": round(best_eval.macro_f1, 6),
                    "best_minority_recall": round(best_eval.minority_macro_recall, 6),
                    "move": f"{chosen_move[0]}:{self.feature_names[chosen_move[1]]}",
                }
            )

        return self._mask_to_features(best_mask), self.history, best_eval


def save_confusion_matrix(y_true: pd.Series, y_pred: Sequence[str], path: Path, title: str) -> None:
    labels = sorted(y_true.unique().tolist())
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(11, 9))
    sns.heatmap(cm, cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def plot_class_distribution(train_df: pd.DataFrame, path: Path) -> None:
    counts = train_df[TARGET_COLUMN].value_counts()
    plt.figure(figsize=(10, 4.5))
    sns.barplot(x=counts.index.tolist(), y=counts.values.tolist(), color="#4c78a8")
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("Training samples")
    plt.title("UNSW-NB15 class distribution")
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def plot_overall_metrics(results: Dict[str, Dict[str, object]], path: Path) -> None:
    schemes = list(results.keys())
    accuracy = [results[s]["final_eval"]["accuracy"] for s in schemes]
    macro_f1 = [results[s]["final_eval"]["macro_f1"] for s in schemes]
    minority_recall = [results[s]["final_eval"]["minority_macro_recall"] for s in schemes]
    fpr = [results[s]["final_eval"]["fpr"] for s in schemes]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    metrics = [
        ("Accuracy (%)", accuracy),
        ("Macro-F1 (%)", macro_f1),
        ("Minority Recall (%)", minority_recall),
        ("FPR (%)", fpr),
    ]
    colors = ["#4c78a8", "#f58518", "#54a24b", "#e45756"]
    for ax, (title, values) in zip(axes.flat, metrics):
        df = pd.DataFrame({"scheme": schemes, "value": values})
        sns.barplot(data=df, x="scheme", y="value", hue="scheme", legend=False, ax=ax, palette=colors[: len(schemes)])
        ax.set_title(title)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_minority_recall_by_class(
    results: Dict[str, Dict[str, object]], minority_classes: Sequence[str], path: Path
) -> None:
    rows = []
    for scheme_name, payload in results.items():
        recalls = payload["final_eval"]["class_recall"]
        for label in minority_classes:
            rows.append(
                {
                    "scheme": scheme_name,
                    "class": label,
                    "recall": recalls[label],
                }
            )
    df = pd.DataFrame(rows)
    plt.figure(figsize=(11, 5))
    sns.barplot(data=df, x="class", y="recall", hue="scheme")
    plt.ylabel("Recall (%)")
    plt.xlabel("")
    plt.title("Minority-class recall by scheme")
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def plot_search_history(history_df: pd.DataFrame, path: Path) -> None:
    plt.figure(figsize=(10.5, 5))
    for scheme_name, group in history_df.groupby("scheme"):
        plt.plot(group["iteration"], group["best_selection_cost"], marker="o", label=scheme_name)
    plt.xlabel("Iteration")
    plt.ylabel("Best selection cost")
    plt.title("Tabu search convergence across schemes")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def plot_feature_count_comparison(results: Dict[str, Dict[str, object]], path: Path) -> None:
    schemes = list(results.keys())
    feature_counts = [results[s]["final_eval"]["num_features"] for s in schemes]
    plt.figure(figsize=(8, 4.5))
    df = pd.DataFrame({"scheme": schemes, "feature_count": feature_counts})
    sns.barplot(data=df, x="scheme", y="feature_count", hue="scheme", legend=False, palette="muted")
    plt.ylabel("Selected features")
    plt.xlabel("")
    plt.title("Feature subset size by scheme")
    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close()


def draw_flowchart(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 8.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(-1, 12)
    ax.axis("off")

    def add_box(
        x: float,
        y: float,
        w: float,
        h: float,
        text: str,
        *,
        facecolor: str = "#eef4fb",
        edgecolor: str = "#4c78a8",
        fontsize: int = 9,
        boxstyle: str = "round,pad=0.04,rounding_size=0.08",
    ) -> None:
        patch = FancyBboxPatch(
            (x - w / 2.0, y - h / 2.0),
            w,
            h,
            boxstyle=boxstyle,
            linewidth=1.6,
            facecolor=facecolor,
            edgecolor=edgecolor,
        )
        ax.add_patch(patch)
        ax.text(x, y, text, ha="center", va="center", fontsize=fontsize)

    def arrow(start: tuple[float, float], end: tuple[float, float], text: str | None = None) -> None:
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", lw=1.6, color="#333333"))
        if text:
            ax.text(
                (start[0] + end[0]) / 2.0,
                (start[1] + end[1]) / 2.0 + 0.18,
                text,
                ha="center",
                va="bottom",
                fontsize=8,
                color="#333333",
            )

    add_box(5.0, 11.0, 4.2, 0.9, "Load official UNSW-NB15\ntrain / test split")
    add_box(5.0, 9.8, 5.0, 1.0, "Encode categorical features\n(proto, service, state)\nand detect minority classes")
    add_box(5.0, 8.4, 5.0, 1.0, "Initialize full feature mask,\ntabu list, cache, and search budget")
    add_box(5.0, 7.0, 4.8, 0.95, "Generate neighbor subsets\nby toggling one feature")
    add_box(5.0, 5.8, 4.8, 0.95, "Evaluate candidate subset")
    add_box(2.6, 4.6, 2.5, 0.8, "Use SMOTE /\nSMOTENC?", facecolor="#fff3e6", edgecolor="#dd8452")
    add_box(7.4, 4.6, 2.5, 0.8, "Use cost-sensitive\nRF?", facecolor="#fff3e6", edgecolor="#dd8452")
    add_box(2.6, 3.4, 2.7, 0.85, "Oversample training\nsubset if enabled", facecolor="#f7f7f7", edgecolor="#888888")
    add_box(7.4, 3.4, 2.7, 0.85, "Apply boosted class\nweights if enabled", facecolor="#f7f7f7", edgecolor="#888888")
    add_box(5.0, 2.1, 5.3, 1.05, "Train RF, compute Accuracy / FPR /\nMacro-F1 / minority recall,\nthen score with J_paper or J_eco")
    add_box(5.0, 0.9, 5.2, 0.95, "Select best admissible move,\nupdate tabu list and best subset,\nrepeat until iteration budget ends")
    add_box(5.0, -0.3, 5.2, 0.95, "Re-evaluate best subset on full split\nand export JSON results, plots,\nconfusion matrix, and report assets")

    arrow((5.0, 10.55), (5.0, 10.25))
    arrow((5.0, 9.3), (5.0, 8.9))
    arrow((5.0, 7.9), (5.0, 7.45))
    arrow((5.0, 6.55), (5.0, 6.25))
    arrow((4.2, 5.35), (2.95, 4.95), "scheme branch")
    arrow((5.8, 5.35), (7.05, 4.95), "scheme branch")
    arrow((2.6, 4.2), (2.6, 3.85), "yes / no")
    arrow((7.4, 4.2), (7.4, 3.85), "yes / no")
    arrow((3.35, 3.0), (4.4, 2.45))
    arrow((6.65, 3.0), (5.6, 2.45))
    arrow((5.0, 1.55), (5.0, 1.25))
    arrow((5.0, 0.42), (5.0, 0.08))

    plt.tight_layout()
    plt.savefig(path, dpi=220)
    plt.close(fig)


def ensure_output_dirs() -> None:
    for directory in [RESULTS_DIR, REPORTS_DIR, REPORT_FIGURES_DIR, REPORT_DIR, REPORT_DIR_FIGURES]:
        directory.mkdir(parents=True, exist_ok=True)


def sync_report_assets() -> None:
    for figure_path in REPORT_FIGURES_DIR.glob("*.png"):
        destination = REPORT_DIR_FIGURES / figure_path.name
        destination.write_bytes(figure_path.read_bytes())


def run_all_experiments(args: argparse.Namespace) -> Dict[str, object]:
    ensure_output_dirs()

    raw_train_df, raw_test_df = load_unsw_nb15()
    train_df, test_df = encode_categorical_features(raw_train_df, raw_test_df)
    feature_names = get_feature_columns(train_df)
    class_labels = sorted(raw_train_df[TARGET_COLUMN].unique().tolist())
    minority_classes = compute_minority_classes(raw_train_df)

    schemes = [
        SchemeConfig(
            name="TS-RF",
            use_smote=False,
            use_cost_sensitive=False,
            selection_cost="paper",
            search_estimators=args.search_estimators,
            final_estimators=args.final_estimators,
            random_state=args.random_state,
        ),
        SchemeConfig(
            name="ECO-TS-RF-CS",
            use_smote=False,
            use_cost_sensitive=True,
            selection_cost="eco",
            search_estimators=args.search_estimators,
            final_estimators=args.final_estimators,
            random_state=args.random_state,
        ),
        SchemeConfig(
            name="ECO-TS-RF-SMOTE",
            use_smote=True,
            use_cost_sensitive=False,
            selection_cost="eco",
            search_estimators=args.search_estimators,
            final_estimators=args.final_estimators,
            random_state=args.random_state,
        ),
        SchemeConfig(
            name="ECO-TS-RF-Hybrid",
            use_smote=True,
            use_cost_sensitive=True,
            selection_cost="eco",
            search_estimators=args.search_estimators,
            final_estimators=args.final_estimators,
            random_state=args.random_state,
        ),
    ]

    experiment_results: Dict[str, Dict[str, object]] = {}
    combined_history: List[Dict[str, object]] = []

    for scheme in schemes:
        print(f"Running {scheme.name}...", flush=True)
        search = EcoTabuSearchRF(
            train_df=train_df,
            test_df=test_df,
            feature_names=feature_names,
            scheme=scheme,
            minority_classes=minority_classes,
            class_labels=class_labels,
            iterations=args.iterations,
            neighbors=args.neighbors,
            tabu_size=args.tabu_size,
            aspiration_level=args.aspiration,
            search_train_rows=None if args.search_train_rows == 0 else args.search_train_rows,
            search_test_rows=None if args.search_test_rows == 0 else args.search_test_rows,
        )
        best_features, history, search_eval = search.run()
        combined_history.extend(history)

        final_eval = evaluate_feature_subset(
            train_df=train_df,
            test_df=test_df,
            feature_names=best_features,
            scheme=scheme,
            minority_classes=minority_classes,
            class_labels=class_labels,
            n_estimators=scheme.final_estimators,
        )

        experiment_results[scheme.name] = {
            "config": {
                "use_smote": scheme.use_smote,
                "use_cost_sensitive": scheme.use_cost_sensitive,
                "selection_cost": scheme.selection_cost,
                "search_estimators": scheme.search_estimators,
                "final_estimators": scheme.final_estimators,
            },
            "best_features": best_features,
            "search_eval": search_eval.to_dict(),
            "final_eval": final_eval.to_dict(),
        }

    history_df = pd.DataFrame(combined_history)
    history_df.to_csv(RESULTS_DIR / "eco_ts_rf_search_history.csv", index=False)

    plot_class_distribution(raw_train_df, REPORT_FIGURES_DIR / "class_distribution.png")
    plot_overall_metrics(experiment_results, REPORT_FIGURES_DIR / "overall_metrics.png")
    plot_minority_recall_by_class(
        experiment_results, minority_classes, REPORT_FIGURES_DIR / "minority_recall_by_class.png"
    )
    plot_search_history(history_df, REPORT_FIGURES_DIR / "search_history.png")
    plot_feature_count_comparison(experiment_results, REPORT_FIGURES_DIR / "feature_count_comparison.png")
    draw_flowchart(REPORT_FIGURES_DIR / "eco_ts_rf_flowchart.png")

    best_scheme_name = max(
        experiment_results.keys(),
        key=lambda name: experiment_results[name]["final_eval"]["minority_macro_recall"],
    )
    best_scheme_payload = experiment_results[best_scheme_name]
    best_predictions = evaluate_feature_subset(
        train_df=train_df,
        test_df=test_df,
        feature_names=best_scheme_payload["best_features"],
        scheme=next(s for s in schemes if s.name == best_scheme_name),
        minority_classes=minority_classes,
        class_labels=class_labels,
        n_estimators=next(s for s in schemes if s.name == best_scheme_name).final_estimators,
    )
    save_confusion_matrix(
        raw_test_df[TARGET_COLUMN],
        best_predictions.predictions,
        REPORT_FIGURES_DIR / "best_scheme_confusion_matrix.png",
        f"{best_scheme_name} confusion matrix",
    )

    sync_report_assets()

    summary = {
        "dataset": {
            "train_shape": list(raw_train_df.shape),
            "test_shape": list(raw_test_df.shape),
            "num_input_features": len(feature_names),
            "minority_classes": minority_classes,
            "class_distribution": raw_train_df[TARGET_COLUMN].value_counts().to_dict(),
        },
        "search_config": {
            "iterations": args.iterations,
            "neighbors": args.neighbors,
            "tabu_size": args.tabu_size,
            "aspiration": args.aspiration,
            "search_train_rows": None if args.search_train_rows == 0 else args.search_train_rows,
            "search_test_rows": None if args.search_test_rows == 0 else args.search_test_rows,
            "random_state": args.random_state,
        },
        "schemes": experiment_results,
        "best_scheme_by_minority_recall": best_scheme_name,
        "best_scheme_confusion_matrix": "figures/best_scheme_confusion_matrix.png",
        "figures": {
            "class_distribution": "figures/class_distribution.png",
            "overall_metrics": "figures/overall_metrics.png",
            "minority_recall_by_class": "figures/minority_recall_by_class.png",
            "search_history": "figures/search_history.png",
            "feature_count_comparison": "figures/feature_count_comparison.png",
            "flowchart": "figures/eco_ts_rf_flowchart.png",
        },
    }
    (RESULTS_DIR / "eco_ts_rf_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ECO-TS-RF extensions on UNSW-NB15.")
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--neighbors", type=int, default=5)
    parser.add_argument("--tabu-size", type=int, default=7)
    parser.add_argument("--aspiration", type=float, default=0.05)
    parser.add_argument("--search-train-rows", type=int, default=15000)
    parser.add_argument("--search-test-rows", type=int, default=6000)
    parser.add_argument("--search-estimators", type=int, default=60)
    parser.add_argument("--final-estimators", type=int, default=150)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    summary = run_all_experiments(args)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
