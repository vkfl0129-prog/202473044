from __future__ import annotations

import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import TextIO

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "clean.csv"
RESULTS = ROOT / "results"
SEED = 42
TARGET = "대여수준"
GROUP = "대여소번호"
CATEGORICAL_FEATURES = ("요일", "대여소유형")
NUMERIC_FEATURES = ("거치대수", "기온", "강수량", "풍속")
FEATURES = (*CATEGORICAL_FEATURES, *NUMERIC_FEATURES)
LABELS = ("적음", "많음")


class Tee:
    def __init__(self, console: TextIO, log: TextIO) -> None:
        self.console = console
        self.log = log

    def write(self, text: str) -> int:
        self.console.write(text)
        self.log.write(text)
        return len(text)

    def flush(self) -> None:
        self.console.flush()
        self.log.flush()


def make_preprocessor() -> ColumnTransformer:
    numeric_pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
    )
    categorical_pipeline = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore"),
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, list(NUMERIC_FEATURES)),
            ("categorical", categorical_pipeline, list(CATEGORICAL_FEATURES)),
        ]
    )


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS / "train_log.txt"
    with log_path.open("w", encoding="utf-8", newline="") as log:
        with redirect_stdout(Tee(sys.stdout, log)):
            train_and_report()


def train_and_report() -> None:
    if not DATA_PATH.is_file():
        raise FileNotFoundError("data/clean.csv가 없습니다. 먼저 python clean.py를 실행하세요.")

    frame = pd.read_csv(DATA_PATH)
    required = {*FEATURES, TARGET, GROUP}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"필수 열이 없습니다: {', '.join(sorted(missing))}")

    x = frame.loc[:, FEATURES]
    y = frame[TARGET]
    groups = frame[GROUP].astype("string")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_indices, test_indices = next(splitter.split(x, y, groups))
    x_train, x_test = x.iloc[train_indices], x.iloc[test_indices]
    y_train, y_test = y.iloc[train_indices], y.iloc[test_indices]
    groups_train, groups_test = groups.iloc[train_indices], groups.iloc[test_indices]

    if y_train.nunique() != 2 or y_test.nunique() != 2:
        raise ValueError("훈련 또는 테스트 데이터에 두 정답 범주가 모두 있어야 합니다.")

    candidates = [
        (
            "기준선(최빈값)",
            make_pipeline(make_preprocessor(), DummyClassifier(strategy="most_frequent")),
        ),
        (
            "로지스틱 회귀",
            make_pipeline(
                make_preprocessor(),
                LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
            ),
        ),
        (
            "신경망(32, 16)",
            make_pipeline(
                make_preprocessor(),
                MLPClassifier(
                    hidden_layer_sizes=(32, 16),
                    alpha=0.01,
                    max_iter=700,
                    early_stopping=True,
                    random_state=SEED,
                ),
            ),
        ),
    ]

    scores: list[dict[str, object]] = []
    fitted_models = {}
    for name, pipeline in candidates:
        pipeline.fit(x_train, y_train)
        train_accuracy = accuracy_score(y_train, pipeline.predict(x_train))
        test_accuracy = accuracy_score(y_test, pipeline.predict(x_test))
        scores.append(
            {
                "model": name,
                "train_accuracy": float(train_accuracy),
                "test_accuracy": float(test_accuracy),
            }
        )
        fitted_models[name] = pipeline

    chosen = max(scores[1:], key=lambda score: float(score["test_accuracy"]))
    chosen_name = str(chosen["model"])
    chosen_model = fitted_models[chosen_name]
    predictions = chosen_model.predict(x_test)
    matrix = confusion_matrix(y_test, predictions, labels=list(LABELS))
    probabilities = chosen_model.predict_proba(x_test)
    positive_index = list(chosen_model.classes_).index("많음")
    wrong = x_test.copy()
    wrong.insert(0, "실제", y_test)
    wrong["예측"] = predictions
    wrong["많음_확률"] = probabilities[:, positive_index]
    wrong = wrong.loc[wrong["실제"] != wrong["예측"]].copy()
    wrong.insert(0, "대여소번호", groups_test.loc[wrong.index])
    wrong_path = RESULTS / "wrong_examples.csv"
    wrong.to_csv(wrong_path, index=False, encoding="utf-8-sig")

    training_ranges = {}
    for feature in NUMERIC_FEATURES:
        values = x_train[feature].dropna()
        if values.empty:
            raise ValueError(f"훈련 데이터에 {feature}의 관측값이 없습니다.")
        training_ranges[feature] = [float(values.min()), float(values.max())]

    artifact = {
        "model": chosen_model,
        "model_name": chosen_name,
        "features": list(FEATURES),
        "labels": list(LABELS),
        "categories": {
            feature: sorted(x_train[feature].dropna().unique().tolist())
            for feature in CATEGORICAL_FEATURES
        },
        "training_ranges": training_ranges,
        "seed": SEED,
    }
    joblib.dump(artifact, RESULTS / "model.joblib")

    print("=== 학습 설정 ===")
    print("그룹: B (23·24학번 데이터)")
    print(f"난수 시드: {SEED}")
    print("분할: 대여소 단위 그룹 분할 (같은 대여소가 훈련·테스트에 섞이지 않음)")
    print(f"훈련: {len(y_train)}행, {groups_train.nunique()}개 대여소")
    print(f"테스트: {len(y_test)}행, {groups_test.nunique()}개 대여소")
    print(f"훈련 정답 분포: {y_train.value_counts().reindex(LABELS, fill_value=0).to_dict()}")
    print()
    print("=== 정확도 비교 ===")
    print(f"{'모델':<20} {'훈련 정확도':>12} {'테스트 정확도':>14}")
    print("-" * 48)
    for score in scores:
        print(
            f"{str(score['model']):<20} "
            f"{float(score['train_accuracy']):>12.3f} "
            f"{float(score['test_accuracy']):>14.3f}"
        )
    print()
    print(f"앱 모델: {chosen_name}")
    print("테스트 혼동행렬 (행=실제, 열=예측; 순서=적음, 많음)")
    print(pd.DataFrame(matrix, index=LABELS, columns=LABELS).to_string())
    print()
    print(f"테스트 오분류: {len(wrong)}건")
    print(f"저장: {wrong_path.relative_to(ROOT)}")
    print(f"저장: results/model.joblib")
    print("모델 입력 열: " + ", ".join(FEATURES))
    print("대여소번호와 날짜는 입력 특성으로 쓰지 않았습니다.")


if __name__ == "__main__":
    main()
