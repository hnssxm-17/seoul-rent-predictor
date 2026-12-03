"""
응용 SW: 대학생을 위한 서울 월세 예측기 (CLI)

먼저 python rent_model.py 로 모델을 만든 뒤 실행한다.
실행:  python rent_app.py
"""
import os
import sys

import joblib
import pandas as pd

import rent_features  # noqa: F401  (저장된 파이프라인이 이 모듈의 클래스를 참조함)
from rent_features import INPUT_COLUMNS

MODEL_PATH = os.path.join("models", "rent_model.joblib")


# ───────────────────────── 공통: 모델 불러오기 · 입력 · 예측 ─────────────────────────
def load_bundle():
    if not os.path.exists(MODEL_PATH):
        sys.exit("모델 파일이 없습니다. 먼저 'python rent_model.py'를 실행하세요.")
    return joblib.load(MODEL_PATH)


def ask_number(prompt, low, high, default=None, allow_blank=False):
    hint = f" [기본 {default}]" if default is not None else (" [모르면 Enter]" if allow_blank else "")
    while True:
        text = input(f"{prompt}{hint}: ").strip().replace(",", "")
        if text == "":
            if default is not None:
                return default
            if allow_blank:
                return None
        try:
            value = float(text)
            if low <= value <= high:
                return value
        except ValueError:
            pass
        print(f"  {low}~{high} 사이의 숫자를 입력하세요.")


def ask_choice(prompt, options):
    for i, opt in enumerate(options, 1):
        end = "\n" if i % 5 == 0 or i == len(options) else "  "
        print(f"  {i:>2}. {opt:<6}", end=end)
    while True:
        text = input(f"{prompt} (번호 또는 이름): ").strip()
        if text in options:
            return text
        if text.isdigit() and 1 <= int(text) <= len(options):
            return options[int(text) - 1]
        print("  목록에 있는 번호나 이름을 입력하세요.")


def ask_listing(bundle, ask_deposit=True):
    """매물 조건을 입력받아 dict로 돌려준다."""
    print("\n[자치구]")
    gu = ask_choice("자치구", bundle["gu_list"])
    print("[주택 유형]")
    house_type = ask_choice("주택 유형", bundle["house_types"])
    area = ask_number("전용면적(㎡, 원룸은 보통 16~33)", 8, 200)
    deposit = ask_number("보증금(만원)", 0, 100_000) if ask_deposit else None
    floor = ask_number("층 (반지하는 0, 지하 1층은 -1)", -3, 70, allow_blank=True)
    age = ask_number("건물 연식(년)", 0, 70, allow_blank=True)
    return {"gu": gu, "house_type": house_type, "area_m2": area, "deposit": deposit,
            "floor": floor, "building_age": 15 if age is None else age}


def predict_rent(bundle, listing, deposits=None):
    """listing 하나에 대해 (여러 보증금 수준의) 월세를 예측한다."""
    deposits = deposits if deposits is not None else [listing["deposit"]]
    rows = [{**listing, "deposit": d,
             "contract_year": bundle["default_year"],
             "contract_month": bundle["default_month"]} for d in deposits]
    X = pd.DataFrame(rows)[INPUT_COLUMNS]
    X["floor"] = pd.to_numeric(X["floor"])  # None → NaN (단독다가구처럼 층 정보가 없는 경우)
    return [max(5.0, float(p)) for p in bundle["pipeline"].predict(X)]


def money(manwon):
    manwon = round(manwon)
    if manwon >= 10000:
        eok, rest = divmod(manwon, 10000)
        return f"{eok}억" + (f" {rest:,}만원" if rest else "")
    return f"{manwon:,}만원"


# ───────────────────────── 기능 1: 월세 예측 ─────────────────────────
def feature_rent_estimate(bundle):
    print("\n=== 기능 1. 월세 예측 ===")
    listing = ask_listing(bundle)
    rent = predict_rent(bundle, listing)[0]
    mae = bundle["test_mae"]
    gu_info = bundle["gu_stats_last_full_year"].get(listing["gu"], {})
    print(f"\n▶ 예상 월세: 약 {money(rent)}  (보증금 {money(listing['deposit'])})")
    print(f"  모델 평균 오차 ±{mae:.0f}만원 → 대략 {money(max(5, rent - mae))} ~ {money(rent + mae)}")
    if gu_info:
        print(f"  참고: {bundle['stats_year']}년 {listing['gu']} 월세 중앙값 {money(gu_info['median_rent'])}, "
              f"㎡당 {gu_info['median_rent_per_m2']:.2f}만원")
    yearly = rent * 12
    print(f"  1년 주거비(월세만): {money(yearly)}")


# ───────────────────────── 메인 메뉴 ─────────────────────────
MENU = [
    ("월세 예측", feature_rent_estimate),
]


def main():
    bundle = load_bundle()
    print("=" * 52)
    print("  대학생을 위한 서울 월세 예측기")
    print(f"  모델: {bundle['model_name']}  |  테스트 R² {bundle['test_r2']:.3f}  |  "
          f"기준 시점 {bundle['default_year']}.{bundle['default_month']:02d}")
    print("=" * 52)
    while True:
        print()
        for i, (name, _) in enumerate(MENU, 1):
            print(f"  {i}. {name}")
        print("  0. 종료")
        choice = input("메뉴 선택: ").strip()
        if choice == "0":
            print("이용해 주셔서 감사합니다.")
            break
        if choice.isdigit() and 1 <= int(choice) <= len(MENU):
            try:
                MENU[int(choice) - 1][1](bundle)
            except (KeyboardInterrupt, EOFError):
                print("\n(메뉴로 돌아갑니다)")
        else:
            print("0~%d 중에서 고르세요." % len(MENU))


if __name__ == "__main__":
    main()
