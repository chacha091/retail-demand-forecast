# Retail Demand Forecast AIOps

소매점 판매 CSV를 업로드하면 LSTM 기반 수요예측과 운영 모니터링 지표를 함께 제공하는 FastAPI 대시보드입니다. 단순 예측값 출력에 그치지 않고 최근 오차율, 드리프트, 재학습 필요 여부까지 한 화면에서 확인할 수 있도록 구성했습니다.

## 핵심 기능

- 매장·상품 단위 일별 판매 수요 예측
- 예측 성능 지표 계산
  - `RMSE`, `MAE`, `MAPE`
- 운영 관점 모니터링
  - `drift_score`, `stockout_risk`, `overstock_risk`, `weekly_success_rate`
- 규칙 기반 재학습 판단
- 업로드 결과 스냅샷 저장 및 조회 API 제공

## 기술 스택

- Backend: FastAPI, Pandas
- Model: TensorFlow/Keras LSTM
- Frontend: HTML, CSS, JavaScript

## 프로젝트 구조

```text
.
├── server_model
│   ├── main.py
│   ├── model.py
│   ├── weight_used_model.py
│   └── config.py
├── public
│   ├── index.html
│   ├── css/
│   └── js/
├── server
│   ├── uploaded_files/
│   ├── model/
│   └── view-model-architecture/
├── config.py
└── README.md
```

## 입력 데이터 형식

필수 컬럼:

- `date`
- `store`
- `item`
- `sales`

선택 컬럼:

- `discount_rate`
- `event_flag`

선택 컬럼이 없으면 기본값 `0`으로 보정해 예측을 수행합니다.

## 모델 구성

- 입력 시퀀스 길이: `LOOKBACK = 42`
- 검증 구간: `VALIDATION_DAYS = 90`
- 주요 피처
  - `sales_scaled`
  - `day_sin`, `day_cos`
  - `month_sin`, `month_cos`
  - `store_norm`, `item_norm`
  - `discount_rate`, `event_flag`
- 모델 구조
  - `LSTM(64, return_sequences=True)`
  - `Dropout(0.15)`
  - `LSTM(32)`
  - `Dropout(0.1)`
  - `Dense(1)`

## 재학습 판단 규칙

아래 조건 중 하나라도 만족하면 재학습 필요 상태로 분류합니다.

- `MAPE > 18`
- `drift_score > 0.35`
- `recent_rmse > baseline_rmse * 1.15`
- `weekly_success_rate < 60`

## API

- `GET /`
  - 대시보드 페이지 반환
- `GET /health`
  - 서버 상태 확인
- `POST /upload`
  - 판매 CSV 업로드 후 예측 및 모니터링 결과 생성
- `GET /monitoring/current`
  - 마지막 업로드 스냅샷 조회
- `GET /download`
  - 예측 차트 다운로드
- `GET /download_monitor`
  - 모니터링 차트 다운로드

## 실행 방법

```bash
python -m uvicorn server_model.main:app --port 8001 --reload
```

브라우저:

```text
http://127.0.0.1:8001
```
