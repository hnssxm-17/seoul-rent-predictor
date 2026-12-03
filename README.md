# 대학생을 위한 서울 월세 예측기

서울시 실거래 전월세 신고 자료(2022~2025년 접수분, 월세 약 119만 건)로 학습한 회귀 모델로
월세를 예측하고, 자취방을 구하는 대학생에게 필요한 3가지 기능을 터미널(CLI)에서 제공합니다.

| 기능 | 내용 |
|---|---|
| 1. 월세 예측 | 자치구·주택유형·면적·보증금·층·연식을 입력하면 예상 월세와 오차 범위, 구 평균을 보여줌 |
| 2. 보증금-월세 트레이드오프 | 보증금 500만원~2억 구간별 예상 월세, 월 절약액, 전월세 전환율을 계산하고 예금 이자와 비교 |
| 3. 적정 가격 판정 | 매물의 실제 월세를 예측값과 비교해 비싼 편 / 적정 / 저렴한 편으로 판정 |
| 추가. 예산 맞춤 자치구 | 월세 예산·보증금·최소 면적으로 25개 자치구를 예상 월세 순으로 정렬하고 예산 안의 구를 표시 |

## 모델 성능

| 알고리즘 (60,000행, 3-fold CV) | R² | MAE(만원) |
|---|---|---|
| LinearRegression | 0.476 | 28.9 |
| Ridge | 0.476 | 28.9 |
| RandomForest | 0.746 | 18.0 |
| GradientBoosting | 0.755 | 18.4 |
| **HistGradientBoosting** | **0.761** | **18.1** |

GridSearchCV(12조합 × 3-fold)로 튜닝한 HistGradientBoosting을 학습 데이터 전체(950,496행)로 다시 학습한 결과,
**테스트 데이터(237,624행)에서 R² = 0.851, MAE = 14.9만원**입니다. (과제 기준: 정확도 80% → R² 0.80 이상)

## 실행 방법

```bash
pip install -r requirements.txt

# 1) 데이터 받기: 서울 열린데이터광장 '서울시 부동산 전월세가 정보'(OA-21276)
#    https://data.seoul.go.kr/dataList/OA-21276/S/1/datasetView.do
#    FILE 탭에서 2022~2025년 zip을 받아 압축을 풀고 CSV를 data/ 폴더에 넣는다. (파일 이름은 상관없음)

# 2) 모델 생성 (약 7분) → models/rent_model.joblib, models/metrics.json
python rent_model.py

# 3) 응용 SW 실행
python rent_app.py
```

저장소에는 학습된 모델(`models/rent_model.joblib`)이 포함되어 있어 데이터 없이도 `rent_app.py`를 바로 실행할 수 있습니다.
scikit-learn 버전이 다르면 경고가 나올 수 있으니, 그때는 2)를 다시 실행하세요.

## 파일 구성

- `rent_features.py` — 데이터 읽기(인코딩 자동 판별), 정제, 특성 공학 (모델·앱 공용)
- `rent_model.py` — 5개 알고리즘 비교, GridSearchCV 튜닝, 최종 모델 joblib 저장
- `rent_app.py` — 저장된 모델을 불러와 4개 메뉴를 제공하는 CLI 앱
- `models/metrics.json` — 정제 단계별 행 수, 비교표, 튜닝 결과, 주택유형별 성능

## 데이터 출처

서울특별시, 「서울시 부동산 전월세가 정보」, 서울 열린데이터광장 (OA-21276),
https://data.seoul.go.kr/dataList/OA-21276/S/1/datasetView.do
