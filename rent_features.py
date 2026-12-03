"""
공통 모듈: 데이터 읽기 · 정제 · 특성 공학

rent_model.py(모델 생성)와 rent_app.py(응용 SW)가 함께 사용한다.
joblib으로 저장한 파이프라인 안에 RentPerAreaEncoder가 들어 있으므로,
앱에서 모델을 불러올 때도 이 모듈이 import 가능해야 한다.
"""
import glob
import os

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# 원본 CSV에서 실제로 사용하는 열만 읽어 메모리를 아낀다.
RAW_COLUMNS = {
    "자치구명": "gu",
    "층": "floor",
    "계약일": "contract_date",
    "전월세구분": "lease_kind",
    "임대면적": "area_m2",
    "보증금(만원)": "deposit",
    "임대료(만원)": "rent",
    "건축년도": "built_year",
    "건물용도": "house_type",
    "신규계약구분": "contract_kind",
}

SEOUL_GU = [
    "강남구", "강동구", "강북구", "강서구", "관악구", "광진구", "구로구", "금천구",
    "노원구", "도봉구", "동대문구", "동작구", "마포구", "서대문구", "서초구", "성동구",
    "성북구", "송파구", "양천구", "영등포구", "용산구", "은평구", "종로구", "중구", "중랑구",
]
HOUSE_TYPES = ["아파트", "오피스텔", "연립다세대", "단독다가구"]

# 모델에 들어가는 입력 열 (사용자가 앱에서 직접 입력하는 값 + 계약 시점)
INPUT_COLUMNS = ["gu", "house_type", "area_m2", "deposit", "floor", "building_age",
                 "contract_year", "contract_month"]
TARGET = "rent"


def _read_one_csv(path):
    """연도별 파일마다 인코딩이 달라서(UTF-8 BOM / CP949) 차례로 시도한다."""
    for enc in ("utf-8-sig", "cp949", "euc-kr"):
        try:
            return pd.read_csv(path, encoding=enc, dtype=str,
                               usecols=list(RAW_COLUMNS), low_memory=False)
        except (UnicodeDecodeError, ValueError):
            continue
    raise ValueError(f"인코딩을 알 수 없는 파일: {path}")


def load_raw(data_dir="data"):
    paths = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not paths:
        raise FileNotFoundError(
            f"'{data_dir}' 폴더에 CSV가 없습니다. README의 데이터 받기 절차를 따라 주세요.")
    frames = []
    for p in paths:
        part = _read_one_csv(p)
        print(f"  읽음: {os.path.basename(p)} → {len(part):,}행")
        frames.append(part)
    return pd.concat(frames, ignore_index=True).rename(columns=RAW_COLUMNS)


def _to_number(s):
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.strip(), errors="coerce")


def clean(raw):
    """월세 계약만 남기고 이상치·결측을 정리한다. 단계별 행 수를 함께 돌려준다."""
    log = [("전체 계약", len(raw))]
    df = raw[raw["lease_kind"] == "월세"].copy()
    log.append(("월세 계약만", len(df)))

    # 갱신 계약은 5% 상한 등으로 시세와 다르게 묶여 있어 신규 시세 예측에서 제외
    df = df[df["contract_kind"] != "갱신"]
    log.append(("갱신 계약 제외", len(df)))

    for c in ["floor", "area_m2", "deposit", "rent", "built_year", "contract_date"]:
        df[c] = _to_number(df[c])
    df["contract_year"] = (df["contract_date"] // 10000).astype("Int64")
    df["contract_month"] = (df["contract_date"] // 100 % 100).astype("Int64")
    df["building_age"] = df["contract_year"] - df["built_year"]

    df = df.dropna(subset=["gu", "house_type", "area_m2", "deposit", "rent",
                           "building_age", "contract_year"])
    log.append(("필수 값 결측 제거", len(df)))

    df = df[df["gu"].isin(SEOUL_GU) & df["house_type"].isin(HOUSE_TYPES)]
    df = df[df["rent"].between(5, 1000)]            # 월 5만~1,000만원
    df = df[df["area_m2"].between(8, 200)]           # 8~200㎡
    df = df[df["deposit"].between(0, 100_000)]      # 보증금 10억 이하
    df = df[df["building_age"].between(0, 70)]       # 건축년도 오기(998년, 8404년 등) 제거
    log.append(("범위 밖 이상치 제거", len(df)))

    # 단독다가구는 층 정보가 대부분 비어 있음 → 결측 표시 후 1층으로 채움
    df["floor"] = df["floor"].clip(-3, 70)

    df = df[INPUT_COLUMNS + [TARGET]].reset_index(drop=True)
    df["contract_year"] = df["contract_year"].astype(int)
    df["contract_month"] = df["contract_month"].astype(int)
    return df, log


def add_basic_features(X):
    """목표값(rent)을 쓰지 않는 특성. 학습·예측 모두 같은 방식으로 만든다."""
    X = X.copy()
    X["floor_missing"] = X["floor"].isna().astype(int)
    X["floor"] = X["floor"].fillna(1)
    X["is_basement"] = (X["floor"] < 1).astype(int)
    X["log_deposit"] = np.log1p(X["deposit"])
    X["deposit_per_m2"] = X["deposit"] / X["area_m2"]
    X["months_since_2022"] = (X["contract_year"] - 2022) * 12 + X["contract_month"]
    X["age_bin"] = pd.cut(X["building_age"], bins=[-1, 5, 15, 30, 100],
                          labels=["신축(0-5)", "준신축(6-15)", "구축(16-30)", "노후(31+)"]
                          ).astype(str)
    return X


class RentPerAreaEncoder(BaseEstimator, TransformerMixin):
    """
    자치구별 · (자치구×주택유형)별 ㎡당 월세 중앙값을 특성으로 붙인다.
    학습 데이터의 y로만 계산하므로 교차검증 안에서도 누수가 없다.
    """

    def fit(self, X, y):
        tmp = pd.DataFrame({"gu": X["gu"].values, "house_type": X["house_type"].values,
                            "rpm": np.asarray(y) / X["area_m2"].values})
        self.global_ = float(tmp["rpm"].median())
        self.gu_ = tmp.groupby("gu")["rpm"].median().to_dict()
        self.gu_type_ = tmp.groupby(["gu", "house_type"])["rpm"].median().to_dict()
        return self

    def transform(self, X):
        X = X.copy()
        X["gu_rent_per_m2"] = X["gu"].map(self.gu_).fillna(self.global_)
        keys = list(zip(X["gu"], X["house_type"]))
        X["gu_type_rent_per_m2"] = [self.gu_type_.get(k, self.gu_.get(k[0], self.global_))
                                    for k in keys]
        X["expected_rent_by_area"] = X["gu_type_rent_per_m2"] * X["area_m2"]
        return X


CATEGORICAL = ["gu", "house_type", "age_bin"]
NUMERIC = ["area_m2", "deposit", "log_deposit", "deposit_per_m2", "floor", "floor_missing",
           "is_basement", "building_age", "contract_year", "contract_month",
           "months_since_2022", "gu_rent_per_m2", "gu_type_rent_per_m2",
           "expected_rent_by_area"]
