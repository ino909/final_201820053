from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "results" / "model.joblib"

MODEL_LIMITS = [
    "이 앱은 실제 서울시 따릉이 기록이 아니라 수업용으로 생성된 가상 데이터(정제 후 566건)로 학습했으므로 실제 현장 대여량과 다를 수 있습니다.",
    "요일·대여소 유형·거치대 수·기온·강수량·풍속 6개 조건만 사용하며, 공휴일·지역 행사·미세먼지·주변 상권 변화는 반영하지 못합니다.",
    "학습 데이터에서 '대학가' 유형은 전체의 약 2.5% 수준으로 표본이 매우 적어 대학가 대여소 예측은 다른 유형보다 불확실합니다.",
    "모델이 학습한 수치 범위(기온 -5.4도에서 35.6도, 거치대 수 8개에서 30개, 강수량 0mm에서 41.5mm, 풍속 0.2m/s에서 14.0m/s)를 벗어난 입력은 검증되지 않았으므로 예측 결과를 그대로 믿으면 안 됩니다.",
]

st.set_page_config(page_title="따릉이 대여 수준 예측 앱", page_icon="🚲")
st.title("🚲 따릉이 대여 수준 예측 앱")
st.write("대여소의 하루 조건(요일, 대여소 유형, 거치대 수, 기온, 강수량, 풍속)을 넣으면 그날 대여가 **많음**인지 **적음**인지 예측합니다.")

if not MODEL_PATH.exists():
    st.error("학습된 모델 파일(results/model.joblib)을 찾을 수 없습니다. train.py를 먼저 실행해 주세요.")
    st.stop()


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


bundle = load_bundle()
model = bundle["model"]
train_ranges = bundle["train_ranges"]

st.subheader("1. 하루 조건 입력")
col1, col2 = st.columns(2)
with col1:
    weekday = st.selectbox("요일", ["월", "화", "수", "목", "금", "토", "일"])
    station_type = st.selectbox("대여소 유형", ["역세권", "주거지", "공원", "대학가"])
    rack_count = st.number_input("거치대 수 (개)", value=20, step=1, help="1 이상의 정수를 입력하세요.")
with col2:
    temp = st.number_input("기온 (°C)", value=20.0, step=0.5, format="%.1f")
    rain = st.number_input("강수량 (mm)", value=0.0, step=0.5, format="%.1f")
    wind = st.number_input("풍속 (m/s)", value=2.5, step=0.1, format="%.1f")

if st.button("대여 수준 예측하기", type="primary"):
    # 1) 있을 수 없는 값 거절
    errors = []
    if rack_count <= 0:
        errors.append(f"거치대 수({rack_count})는 1개 이상이어야 합니다.")
    if rain < 0:
        errors.append(f"강수량({rain}mm)은 0 이상이어야 합니다.")
    if wind < 0:
        errors.append(f"풍속({wind}m/s)은 0 이상이어야 합니다.")
    if temp < -50 or temp > 60:
        errors.append(f"기온({temp}°C)은 현실적인 범위(-50°C ~ 60°C) 밖의 값입니다.")

    if errors:
        st.error("입력값을 처리할 수 없습니다. 아래 항목을 수정해 주세요.")
        for err in errors:
            st.write(f"- {err}")
    else:
        # 2) 모델이 배운 범위 밖 값 경고
        warnings_list = []
        check_vals = {
            "거치대수": (rack_count, "개"),
            "기온": (temp, "°C"),
            "강수량": (rain, "mm"),
            "풍속": (wind, "m/s"),
        }
        for col, (val, unit) in check_vals.items():
            r_min = train_ranges[col]["min"]
            r_max = train_ranges[col]["max"]
            if val < r_min or val > r_max:
                warnings_list.append(
                    f"{col}({val}{unit})가 모델이 학습한 범위({r_min} ~ {r_max}{unit})를 벗어났습니다."
                )

        if station_type == "대학가":
            warnings_list.append("대여소 유형 '대학가'는 훈련 데이터 표본이 매우 적어 예측이 불안정할 수 있습니다.")

        if warnings_list:
            st.warning("범위 밖 또는 주의가 필요한 입력이 포함되어 예측 신뢰도가 낮을 수 있습니다.")
            for w in warnings_list:
                st.write(f"- {w}")

        input_df = pd.DataFrame(
            [
                {
                    "요일": weekday,
                    "대여소유형": station_type,
                    "거치대수": float(rack_count),
                    "기온": float(temp),
                    "강수량": float(rain),
                    "풍속": float(wind),
                }
            ]
        )

        pred = model.predict(input_df)[0]
        probs = model.predict_proba(input_df)[0]
        classes = list(model.classes_)
        prob_high = probs[classes.index("많음")]
        prob_low = probs[classes.index("적음")]

        st.subheader("2. 예측 결과")
        if pred == "많음":
            st.success(f"예측 결과: **대여 많음** (많음 확률 {prob_high:.1%}, 적음 확률 {prob_low:.1%})")
        else:
            st.info(f"예측 결과: **대여 적음** (적음 확률 {prob_low:.1%}, 많음 확률 {prob_high:.1%})")

        st.caption(f"사용 모델: {bundle['model_name']} | 테스트 정확도: {bundle['test_accuracy']:.3f}")
        st.write("판단에 사용한 입력값:")
        st.write(f"요일: {weekday} / 대여소 유형: {station_type} / 거치대 수: {rack_count}개 / 기온: {temp}°C / 강수량: {rain}mm / 풍속: {wind}m/s")

st.divider()
st.subheader("3. 모델 한계 안내")
for limit in MODEL_LIMITS:
    st.write(f"- {limit}")
