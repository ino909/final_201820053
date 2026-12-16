from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "clean.csv"
RESULTS_DIR = BASE_DIR / "results"
LOG_PATH = RESULTS_DIR / "train_log.txt"
WRONG_PATH = RESULTS_DIR / "wrong_examples.csv"
MODEL_PATH = RESULTS_DIR / "model.joblib"

RANDOM_STATE = 42
CAT_COLS = ["요일", "대여소유형"]
NUM_COLS = ["거치대수", "기온", "강수량", "풍속"]
TARGET_COL = "대여수준"


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore"),
                ),
                CAT_COLS,
            ),
            (
                "num",
                make_pipeline(
                    SimpleImputer(strategy="median"),
                    StandardScaler(),
                ),
                NUM_COLS,
            ),
        ]
    )


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"정제 데이터 파일이 없습니다: {DATA_PATH}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    X = df[CAT_COLS + NUM_COLS]
    y = df[TARGET_COL]

    # 훈련·테스트 분할 후 전처리는 make_pipeline으로 훈련 데이터에만 적합
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    models = {
        "기준선(최빈값 Dummy)": DummyClassifier(strategy="most_frequent"),
        "로지스틱 회귀(LogisticRegression)": make_pipeline(
            build_preprocessor(),
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        ),
        "은닉층 신경망(MLPClassifier)": make_pipeline(
            build_preprocessor(),
            MLPClassifier(
                hidden_layer_sizes=(32, 16),
                alpha=0.05,
                max_iter=1500,
                random_state=RANDOM_STATE,
            ),
        ),
    }

    lines = []
    lines.append("=== 1. 데이터 분할 ===")
    lines.append(f"전체 데이터: {len(df)}행 (훈련 {len(X_train)}행, 테스트 {len(X_test)}행)")
    lines.append(f"클래스 분포(전체): {y.value_counts().to_dict()}")
    lines.append("")

    lines.append("=== 2. 모델별 정확도 비교 (random_state=42) ===")
    lines.append(f"{'모델':<34} | {'훈련 정확도':>10} | {'테스트 정확도':>12} | {'차이(훈련-테스트)':>16}")
    lines.append("-" * 82)

    fitted = {}
    scores = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        train_acc = accuracy_score(y_train, model.predict(X_train))
        test_acc = accuracy_score(y_test, model.predict(X_test))
        diff = train_acc - test_acc
        fitted[name] = model
        scores[name] = (train_acc, test_acc, diff)
        lines.append(f"{name:<34} | {train_acc:>10.3f} | {test_acc:>12.3f} | {diff:>+16.3f}")

    best_name = max(
        [k for k in models if k != "기준선(최빈값 Dummy)"],
        key=lambda k: (scores[k][1], -abs(scores[k][2])),
    )
    best_model = fitted[best_name]
    y_pred = best_model.predict(X_test)
    labels = ["적음", "많음"]
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    lines.append("")
    lines.append(f"=== 3. 앱 탑재 모델 선택: {best_name} ===")
    lines.append(
        f"선택 근거: 테스트 정확도 {scores[best_name][1]:.3f}, "
        f"훈련-테스트 차이 {scores[best_name][2]:+.3f}"
    )
    lines.append("")
    lines.append("=== 4. 혼동행렬 (행: 실제, 열: 예측) ===")
    lines.append("          예측_적음  예측_많음")
    lines.append(f"실제_적음  {cm[0, 0]:>8d}  {cm[0, 1]:>8d}")
    lines.append(f"실제_많음  {cm[1, 0]:>8d}  {cm[1, 1]:>8d}")

    wrong_mask = y_test != y_pred
    wrong_df = X_test.loc[wrong_mask].copy()
    wrong_df["실제_대여수준"] = y_test.loc[wrong_mask].values
    wrong_df["예측_대여수준"] = y_pred[wrong_mask]
    if hasattr(best_model, "predict_proba"):
        probs = best_model.predict_proba(X_test.loc[wrong_mask])
        class_idx = list(best_model.classes_).index("많음")
        wrong_df["많음_예측확률"] = np.round(probs[:, class_idx], 3)
    wrong_df.to_csv(WRONG_PATH, index=False, encoding="utf-8-sig")

    lines.append("")
    lines.append(f"=== 5. 테스트 오분류 사례: 총 {len(wrong_df)}건 ===")
    lines.append(f"저장 경로: {WRONG_PATH.name}")

    train_ranges = {
        col: {"min": float(X_train[col].min()), "max": float(X_train[col].max())}
        for col in NUM_COLS
    }
    bundle = {
        "model": best_model,
        "model_name": best_name,
        "train_ranges": train_ranges,
        "categories": {col: sorted(X_train[col].unique().tolist()) for col in CAT_COLS},
        "test_accuracy": float(scores[best_name][1]),
        "train_count": int(len(X_train)),
    }
    joblib.dump(bundle, MODEL_PATH)

    lines.append("")
    lines.append("=== 6. 훈련 데이터 수치 범위 (앱 범위 밖 경고 기준) ===")
    for col, r in train_ranges.items():
        lines.append(f"- {col}: {r['min']} ~ {r['max']}")

    output_text = "\n".join(lines) + "\n"
    LOG_PATH.write_text(output_text, encoding="utf-8")
    print(output_text)


if __name__ == "__main__":
    main()
