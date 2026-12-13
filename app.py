from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "results" / "model.joblib"
LIMITATIONS = (
    "입력한 요일·대여소 유형·거치대 수·날씨 조건만 사용하며, 행사·휴일·대여소 운영상태·실시간 수요는 반영하지 않는다.",
    "학습 데이터는 2026년 가상 데이터이며 서울시 실측자료가 아니므로 실제 대여량 예측이나 운영 판단에 쓰면 안 된다.",
)
PLAUSIBLE_RANGES = {
    "거치대수": (0.0, 80.0),
    "기온": (-50.0, 60.0),
    "강수량": (0.0, 500.0),
    "풍속": (0.0, 100.0),
}
UNITS = {"거치대수": "대", "기온": "°C", "강수량": "mm", "풍속": "m/s"}

st.set_page_config(page_title="따릉이 대여 수준 예측", page_icon="🚲")
st.title("따릉이 대여 수준 예측")
st.caption("B 그룹 가상 데이터로 학습한 분류 모델입니다. 실제 대여량을 보장하지 않습니다.")

if not MODEL_PATH.is_file():
    st.error("모델 파일이 없습니다. 먼저 `python train.py`를 실행하세요.")
    st.stop()

artifact = joblib.load(MODEL_PATH)
model = artifact["model"]
categories = artifact["categories"]
training_ranges = artifact["training_ranges"]

input_column, result_column = st.columns([1.25, 1])

with input_column:
    with st.form("prediction_form"):
        first_row, second_row = st.columns(2)
        with first_row:
            weekday = st.selectbox("요일", categories["요일"])
            racks = st.number_input(
                "거치대 수 (대)", min_value=0, max_value=80, value=20, step=1
            )
            rainfall = st.number_input(
                "강수량 (mm)", min_value=0.0, max_value=500.0, value=0.0, step=0.5
            )
        with second_row:
            station_type = st.selectbox("대여소 유형", categories["대여소유형"])
            temperature = st.number_input(
                "기온 (°C)", min_value=-50.0, max_value=60.0, value=15.0, step=0.5
            )
            wind = st.number_input(
                "풍속 (m/s)", min_value=0.0, max_value=100.0, value=2.0, step=0.5
            )
        submitted = st.form_submit_button("예측하기")

with result_column:
    if submitted:
        values = {
            "요일": weekday,
            "대여소유형": station_type,
            "거치대수": float(racks),
            "기온": float(temperature),
            "강수량": float(rainfall),
            "풍속": float(wind),
        }
        outside_physical_range = [
            name
            for name, value in values.items()
            if name in PLAUSIBLE_RANGES
            and not PLAUSIBLE_RANGES[name][0] <= float(value) <= PLAUSIBLE_RANGES[name][1]
        ]
        if outside_physical_range:
            st.error("입력 범위를 확인하세요: " + ", ".join(outside_physical_range))
        else:
            row = pd.DataFrame([values], columns=artifact["features"])
            prediction = model.predict(row)[0]
            probabilities = model.predict_proba(row)[0]
            class_index = list(model.classes_).index(prediction)
            st.subheader(f"예측: {prediction}")
            st.metric("예측 범주 확률", f"{probabilities[class_index]:.1%}")

            outside_learned_range = []
            for feature, (low, high) in training_ranges.items():
                value = float(values[feature])
                if value < low or value > high:
                    outside_learned_range.append(
                        f"{feature} {value:g}{UNITS[feature]} "
                        f"(학습 범위 {low:g}~{high:g}{UNITS[feature]})"
                    )
            if outside_learned_range:
                st.warning(
                    "학습 데이터 범위 밖 입력이 있습니다. 예측을 신뢰하기 어렵습니다: "
                    + "; ".join(outside_learned_range)
                )
            st.dataframe(
                pd.DataFrame(
                    {
                        "입력": list(values.keys()),
                        "값": list(values.values()),
                    }
                ),
                hide_index=True,
                use_container_width=True,
            )
    else:
        st.info("입력값을 선택한 뒤 예측하기를 누르세요.")

    st.subheader("모델의 한계")
    for limitation in LIMITATIONS:
        st.write(f"- {limitation}")
