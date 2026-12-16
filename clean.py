from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RAW_PATH = BASE_DIR / "raw" / "따릉이_C.csv"
OUT_PATH = BASE_DIR / "data" / "clean.csv"

WEEKDAY_MAP = {
    "월": "월", "월요일": "월", "Mon": "월",
    "화": "화", "화요일": "화", "Tue": "화",
    "수": "수", "수요일": "수", "Wed": "수",
    "목": "목", "목요일": "목", "Thu": "목",
    "금": "금", "금요일": "금", "Fri": "금",
    "토": "토", "토요일": "토", "Sat": "토",
    "일": "일", "일요일": "일", "Sun": "일",
}


def main() -> None:
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"원본 파일이 없습니다: {RAW_PATH}")

    df = pd.read_csv(RAW_PATH)
    print(f"원본 행 수: {len(df)}, 열 수: {len(df.columns)}")

    # 1. 완전 중복 행 제거
    before = len(df)
    df = df.drop_duplicates().copy()
    print(f"[1] 완전 중복 행 제거: {before - len(df)}줄 제거 -> {len(df)}줄")

    # 2. 개인정보 열(담당자연락처) 삭제
    if "담당자연락처" in df.columns:
        df = df.drop(columns=["담당자연락처"])
        print(f"[2] 개인정보 열 삭제: '담당자연락처' ({len(df)}줄 전체에서 제거)")

    # 3. 데이터 누수 열(대여건수) 삭제
    if "대여건수" in df.columns:
        df = df.drop(columns=["대여건수"])
        print(f"[3] 데이터 누수 열 삭제: '대여건수' ({len(df)}줄 전체에서 제거)")

    # 4. 요일 표기 통일 ('월'~'일')
    non_std_weekday = int((~df["요일"].astype(str).str.strip().isin(["월", "화", "수", "목", "금", "토", "일"])).sum())
    df["요일"] = df["요일"].astype(str).str.strip().map(WEEKDAY_MAP)
    print(f"[4] 요일 표기 통일: {non_std_weekday}줄을 '월'~'일' 형식으로 표준화")

    # 5. 기온 문자열 단위('도') 제거 및 숫자형 변환
    has_unit = int(df["기온"].astype(str).str.contains("도", na=False).sum())
    df["기온"] = pd.to_numeric(
        df["기온"].astype(str).str.replace("도", "", regex=False).str.strip(),
        errors="coerce",
    )
    print(f"[5] 기온 단위('도') 제거 및 float 변환: {has_unit}줄 수정")

    # 6. 기온 이상치(-99.0 등 현실 범위 밖 값) 제거
    temp_outlier_mask = (df["기온"] < -30) | (df["기온"] > 50) | df["기온"].isna()
    temp_outlier_cnt = int(temp_outlier_mask.sum())
    df = df.loc[~temp_outlier_mask].copy()
    print(f"[6] 기온 이상치(-99.0) 제거: {temp_outlier_cnt}줄 제거 -> {len(df)}줄")

    # 7. 거치대수 음수 이상치 보정 (동일 대여소 정상값과 부호만 반대임을 확인하여 절댓값 적용)
    neg_rack_mask = df["거치대수"] <= 0
    neg_rack_cnt = int(neg_rack_mask.sum())
    df.loc[neg_rack_mask, "거치대수"] = df.loc[neg_rack_mask, "거치대수"].abs()
    print(f"[7] 거치대수 음수 이상치 보정(절댓값): {neg_rack_cnt}줄 수정")

    # 8. 강수량 결측치 제거 (0으로 임의 대체 시 비 온 날 왜곡 우려)
    rain_na_cnt = int(df["강수량"].isna().sum())
    df = df.dropna(subset=["강수량"]).copy()
    print(f"[8] 강수량 결측치 행 제거: {rain_na_cnt}줄 제거 -> {len(df)}줄")

    # 모델 입력과 무관한 식별자 열(날짜, 대여소번호) 제외 후 필요한 7개 열만 저장
    keep_cols = ["요일", "대여소유형", "거치대수", "기온", "강수량", "풍속", "대여수준"]
    df = df[keep_cols].reset_index(drop=True)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
    print(f"정제 완료: {OUT_PATH.name} ({len(df)}줄, {len(df.columns)}열)")


if __name__ == "__main__":
    main()
