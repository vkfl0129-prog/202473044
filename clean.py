from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "raw" / "따릉이_B.csv"
OUTPUT = ROOT / "data" / "clean.csv"

WEEKDAY_ALIASES = {
    "월": "월",
    "월요일": "월",
    "mon": "월",
    "monday": "월",
    "화": "화",
    "화요일": "화",
    "tue": "화",
    "tuesday": "화",
    "수": "수",
    "수요일": "수",
    "wed": "수",
    "wednesday": "수",
    "목": "목",
    "목요일": "목",
    "thu": "목",
    "thursday": "목",
    "금": "금",
    "금요일": "금",
    "fri": "금",
    "friday": "금",
    "토": "토",
    "토요일": "토",
    "sat": "토",
    "saturday": "토",
    "일": "일",
    "일요일": "일",
    "sun": "일",
    "sunday": "일",
}

REQUIRED_COLUMNS = {
    "날짜",
    "요일",
    "대여소번호",
    "대여소유형",
    "거치대수",
    "기온",
    "강수량",
    "풍속",
    "담당자연락처",
    "대여건수",
    "대여수준",
}


def main() -> None:
    if not SOURCE.is_file():
        raise FileNotFoundError(
            f"원본 파일이 없습니다: {SOURCE}\n"
            "자기 그룹 파일을 raw/따릉이_B.csv 위치에 넣으세요."
        )

    frame = pd.read_csv(SOURCE, dtype={"대여소번호": "string"})
    missing_columns = REQUIRED_COLUMNS - set(frame.columns)
    if missing_columns:
        raise ValueError(f"필수 열이 없습니다: {', '.join(sorted(missing_columns))}")

    original_rows = len(frame)

    raw_weekdays = frame["요일"].astype("string").str.strip()
    normalized_weekdays = raw_weekdays.str.lower().map(WEEKDAY_ALIASES)
    unknown_weekdays = normalized_weekdays.isna()
    if unknown_weekdays.any():
        values = sorted(raw_weekdays[unknown_weekdays].dropna().unique().tolist())
        raise ValueError(f"알 수 없는 요일 표기: {values}")
    weekday_normalized = int((raw_weekdays != normalized_weekdays).sum())
    frame["요일"] = normalized_weekdays

    raw_temperature = frame["기온"].astype("string").str.strip()
    temperature_with_unit = int(raw_temperature.str.contains("도", na=False).sum())
    cleaned_temperature = raw_temperature.str.replace(r"\s*도\s*$", "", regex=True)
    frame["기온"] = pd.to_numeric(cleaned_temperature, errors="coerce")
    temperature_sentinels = int(frame["기온"].eq(-99).sum())
    frame.loc[frame["기온"].eq(-99), "기온"] = pd.NA

    for column in ("거치대수", "강수량", "풍속"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    missing_rainfall = int(frame["강수량"].isna().sum())
    negative_racks = int(frame["거치대수"].lt(0).sum())
    frame.loc[frame["거치대수"].lt(0), "거치대수"] = pd.NA
    frame.loc[frame["강수량"].lt(0), "강수량"] = pd.NA
    frame.loc[frame["풍속"].lt(0), "풍속"] = pd.NA

    numeric_features = ("거치대수", "기온", "강수량", "풍속")
    if frame[list(numeric_features)].isna().all(axis=1).any():
        raise ValueError("수치 특성이 모두 비어 있는 행이 있습니다.")

    invalid_labels = ~frame["대여수준"].isin(("많음", "적음"))
    if invalid_labels.any():
        values = sorted(frame.loc[invalid_labels, "대여수준"].dropna().unique().tolist())
        raise ValueError(f"허용하지 않는 정답 값: {values}")
    if frame["대여수준"].isna().any():
        raise ValueError("정답 열 대여수준에 결측값이 있습니다.")

    rows_before_deduplication = len(frame)
    duplicate_key = [
        "날짜",
        "대여소번호",
        "요일",
        "대여소유형",
        "거치대수",
        "기온",
        "강수량",
        "풍속",
        "대여수준",
    ]
    frame = frame.drop_duplicates(subset=duplicate_key).copy()
    duplicate_rows_removed = rows_before_deduplication - len(frame)

    frame = frame.drop(columns=["담당자연락처", "대여건수"])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

    print("=== B 그룹 데이터 정제 ===")
    print(f"입력 행: {original_rows}")
    print(f"요일 표기를 한글 한 글자 형식으로 통일: {weekday_normalized}행")
    print(f"기온에서 도 단위 문자를 제거: {temperature_with_unit}행")
    print(f"-99 기온 센티널을 결측으로 변경: {temperature_sentinels}행")
    print(f"강수량 결측: {missing_rainfall}행 (학습 파이프라인에서 훈련 데이터 중앙값으로 대체)")
    print(f"음수 거치대 수를 결측으로 변경: {negative_racks}행")
    print(f"예측 입력이 같은 중복 행 제거: {duplicate_rows_removed}행")
    print("담당자연락처 제거: 개인정보 최소화")
    print("대여건수 제거: 정답 대여수준을 직접 드러낼 수 있는 누출 열")
    print(f"정제 행: {len(frame)}")
    print(f"저장: {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
