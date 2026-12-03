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


# ───────────────────────── 기능 2: 보증금-월세 트레이드오프 ─────────────────────────
DEPOSIT_LEVELS = [500, 1000, 3000, 5000, 10000, 15000, 20000]


def feature_deposit_tradeoff(bundle):
    print("\n=== 기능 2. 보증금을 올리면 월세가 얼마나 줄까? ===")
    listing = ask_listing(bundle, ask_deposit=False)
    rents = predict_rent(bundle, listing, DEPOSIT_LEVELS)

    # 트리 모델은 보증금 구간 사이에서 계단처럼 움직일 수 있어,
    # 보증금이 늘수록 월세가 늘지 않도록 단조 감소로 보정한다.
    for i in range(1, len(rents)):
        rents[i] = min(rents[i], rents[i - 1])

    base_dep, base_rent = DEPOSIT_LEVELS[0], rents[0]
    print("  (실거래 데이터에서는 보증금 수천만원까지는 월세 차이가 작고, 1억 이상 '반전세'부터 크게 줄어듭니다)")
    print(f"\n{'보증금':>10} | {'예상 월세':>10} | {'월 절약':>8} | {'전환율(연)':>9}")
    print("-" * 50)
    for dep, rent in zip(DEPOSIT_LEVELS, rents):
        saved = base_rent - rent
        extra = dep - base_dep
        # 전월세 전환율 = (줄어든 월세 × 12) ÷ (늘어난 보증금) × 100
        rate = f"{saved * 12 / extra * 100:>8.1f}%" if extra > 0 else f"{'-':>9}"
        print(f"{money(dep):>10} | {money(rent):>10} | {money(saved):>8} | {rate}")

    savings_rate = ask_number("\n지금 예금·적금 연이율(%)", 0, 20, default=3.0)
    best = None
    for dep, rent in zip(DEPOSIT_LEVELS[1:], rents[1:]):
        rate = (base_rent - rent) * 12 / (dep - base_dep) * 100
        if rate > savings_rate:
            best = dep
    if best:
        print(f"▶ 보증금 {money(best)}까지는 은행 이자({savings_rate}%)보다 월세 절약이 큽니다. "
              "여유 자금이 있다면 보증금을 올리는 편이 유리해요.")
    else:
        print(f"▶ 보증금을 올려도 절약 효과가 이자율({savings_rate}%)보다 작습니다. "
              "보증금은 낮게, 남는 돈은 예금에 두는 편이 낫습니다.")
    print("  ※ 보증금은 돌려받지 못할 위험도 있으니 전세보증보험 가입 여부를 꼭 확인하세요.")


# ───────────────────────── 기능 3: 적정 가격 판정 ─────────────────────────
def judge_price(actual, predicted, band):
    gap = (actual - predicted) / predicted * 100
    if gap > band:
        return gap, "비싼 편 (overpriced)"
    if gap < -band:
        return gap, "저렴한 편 (good deal)"
    return gap, "적정 (fair)"


def feature_fair_price(bundle):
    print("\n=== 기능 3. 이 매물, 적정 가격일까? ===")
    listing = ask_listing(bundle)
    actual = ask_number("매물의 실제 월세(만원)", 1, 1000)
    predicted = predict_rent(bundle, listing)[0]
    band = bundle["fair_band_pct"]
    gap, verdict = judge_price(actual, predicted, band)
    print(f"\n  실제 월세 {money(actual)} vs 모델 예측 {money(predicted)}  → 차이 {gap:+.1f}%")
    print(f"▶ 판정: {verdict}")
    print(f"  (기준: 예측 대비 ±{band:.0f}% 이내면 적정. 이 폭은 모델의 일반적인 오차율에서 정했습니다)")
    if gap > band:
        print("  협상 팁: 같은 조건 예측값을 근거로 월세 인하나 관리비 포함을 요청해 보세요.")
    elif gap < -band:
        print("  주의: 시세보다 많이 싸면 반지하·누수·근저당 등 숨은 이유가 없는지 확인하세요.")


# ───────────────────────── 추가: 학생 예산 맞춤 자치구 찾기 ─────────────────────────
def feature_student_budget(bundle):
    print("\n=== 추가 기능. 내 예산으로 살 수 있는 자치구 찾기 ===")
    budget = ask_number("월세 예산(만원)", 5, 500, default=50)
    deposit = ask_number("가진 보증금(만원)", 0, 100_000, default=1000)
    area = ask_number("최소 면적(㎡)", 8, 200, default=20)
    print("[주택 유형]")
    house_type = ask_choice("주택 유형", bundle["house_types"])

    rows = [{"gu": gu, "house_type": house_type, "area_m2": area, "deposit": deposit,
             "floor": 3 if house_type != "단독다가구" else None, "building_age": 15}
            for gu in bundle["gu_list"]]
    preds = [predict_rent(bundle, r)[0] for r in rows]
    table = sorted(zip(bundle["gu_list"], preds), key=lambda t: t[1])

    ok = [(gu, p) for gu, p in table if p <= budget]
    print(f"\n{house_type} {area:.0f}㎡, 보증금 {money(deposit)}, 15년 차 건물 기준 예상 월세")
    for gu, p in table:
        mark = "✔" if p <= budget else " "
        print(f"  {mark} {gu:<5} {money(p):>8}")
    if ok:
        print(f"▶ 예산 {money(budget)} 안에 드는 자치구 {len(ok)}곳: " + ", ".join(g for g, _ in ok))
    else:
        cheapest = table[0]
        print(f"▶ 예산 안에 드는 자치구가 없습니다. 가장 저렴한 곳은 {cheapest[0]} "
              f"({money(cheapest[1])}). 면적을 줄이거나 보증금을 늘려 보세요.")


# ───────────────────────── 메인 메뉴 ─────────────────────────
MENU = [
    ("월세 예측", feature_rent_estimate),
    ("보증금-월세 트레이드오프", feature_deposit_tradeoff),
    ("적정 가격 판정", feature_fair_price),
    ("학생 예산 맞춤 자치구 찾기", feature_student_budget),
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
