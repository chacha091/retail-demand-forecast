import math
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

try:
    from config import MODEL_SHAPES_PLOT_PATH
except ModuleNotFoundError:
    from ..config import MODEL_SHAPES_PLOT_PATH

from . import model as demand_model

WEEKLY_SUCCESS_THRESHOLD_PCT = 15.0


def _build_weekly_summary(daily: pd.DataFrame) -> tuple[list[dict], float]:
    weekly_source = daily.copy()
    weekly_source["week_start"] = weekly_source["date"] - pd.to_timedelta(weekly_source["date"].dt.dayofweek, unit="D")
    weekly = (
        weekly_source.groupby("week_start", as_index=False)
        .agg(
            actual=("actual", "sum"),
            predicted=("predicted", "sum"),
            avg_actual=("actual", "mean"),
            avg_predicted=("predicted", "mean"),
            days=("date", "count"),
        )
        .sort_values("week_start")
    )
    weekly["week_end"] = weekly["week_start"] + pd.Timedelta(days=6)
    weekly["signed_error"] = weekly["predicted"] - weekly["actual"]
    weekly["abs_error"] = weekly["signed_error"].abs()
    weekly["error_pct"] = np.where(
        weekly["actual"].abs() > 0,
        (weekly["signed_error"] / weekly["actual"]) * 100,
        0.0,
    )
    weekly["abs_error_pct"] = weekly["error_pct"].abs()
    weekly["forecast_accuracy_pct"] = 100.0 - weekly["abs_error_pct"]
    weekly["is_success"] = weekly["abs_error_pct"] <= WEEKLY_SUCCESS_THRESHOLD_PCT
    weekly["status"] = np.where(weekly["is_success"], "success", "attention")
    weekly["week_over_week_sales_pct"] = weekly["actual"].pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0) * 100

    rmse_list = []
    mape_list = []
    drift_list = []
    for row in weekly.itertuples(index=False):
        week_frame = weekly_source.loc[weekly_source["week_start"] == row.week_start].copy()
        week_rmse = math.sqrt(mean_squared_error(week_frame["actual"], week_frame["predicted"]))
        safe_actual = np.where(week_frame["actual"].values == 0, 1, week_frame["actual"].values)
        week_mape = float(np.mean(np.abs((week_frame["actual"].values - week_frame["predicted"].values) / safe_actual)) * 100)
        week_actual_std = float(week_frame["actual"].std() or 1.0)
        week_drift = abs(float(week_frame["actual"].mean()) - float(week_frame["predicted"].mean())) / week_actual_std
        rmse_list.append(week_rmse)
        mape_list.append(week_mape)
        drift_list.append(week_drift)

    weekly["rmse"] = rmse_list
    weekly["mape"] = mape_list
    weekly["drift_score"] = drift_list

    recent_weeks = weekly.tail(8).copy()

    summary = []
    for row in recent_weeks.itertuples(index=False):
        summary.append(
            {
                "week_start": row.week_start.strftime("%Y-%m-%d"),
                "week_end": row.week_end.strftime("%Y-%m-%d"),
                "label": f"{row.week_start.strftime('%m/%d')} - {row.week_end.strftime('%m/%d')}",
                "actual": round(float(row.actual), 2),
                "predicted": round(float(row.predicted), 2),
                "avg_actual": round(float(row.avg_actual), 2),
                "avg_predicted": round(float(row.avg_predicted), 2),
                "signed_error": round(float(row.signed_error), 2),
                "abs_error": round(float(row.abs_error), 2),
                "error_pct": round(float(row.error_pct), 2),
                "abs_error_pct": round(float(row.abs_error_pct), 2),
                "forecast_accuracy_pct": round(float(row.forecast_accuracy_pct), 2),
                "week_over_week_sales_pct": round(float(row.week_over_week_sales_pct), 2),
                "rmse": round(float(row.rmse), 4),
                "mape": round(float(row.mape), 4),
                "drift_score": round(float(row.drift_score), 4),
                "is_success": bool(row.is_success),
                "status": row.status,
            }
        )

    success_rate = float(recent_weeks["is_success"].mean() * 100) if len(recent_weeks) else 0.0
    return summary, round(success_rate, 2)


def _build_business_summary(weekly_summary: list[dict]) -> dict:
    if not weekly_summary:
        return {
            "current_week_sales": 0.0,
            "previous_week_sales": 0.0,
            "week_over_week_sales_pct": 0.0,
            "current_week_forecast": 0.0,
            "forecast_gap": 0.0,
            "forecast_accuracy_pct": 0.0,
            "topline_message": "업로드 후 최근 매출 흐름을 계산합니다.",
        }

    latest_week = weekly_summary[-1]
    previous_week = weekly_summary[-2] if len(weekly_summary) > 1 else None

    current_week_sales = float(latest_week["actual"])
    previous_week_sales = float(previous_week["actual"]) if previous_week else 0.0
    current_week_forecast = float(latest_week["predicted"])
    forecast_gap = float(latest_week["signed_error"])
    forecast_accuracy_pct = max(0.0, 100.0 - float(latest_week["abs_error_pct"]))

    if previous_week and abs(previous_week_sales) > 0:
        wow_pct = ((current_week_sales - previous_week_sales) / previous_week_sales) * 100.0
    else:
        wow_pct = 0.0

    if wow_pct >= 5:
        topline_message = "전주 대비 매출이 상승했습니다. 판촉 유지와 재고 확보 전략이 유효합니다."
    elif wow_pct <= -5:
        topline_message = "전주 대비 매출이 하락했습니다. 발주와 프로모션 전략 재조정이 필요합니다."
    else:
        topline_message = "전주 대비 매출 변동이 안정적입니다. 현재 운영 전략을 유지해도 됩니다."

    return {
        "current_week_sales": round(current_week_sales, 2),
        "previous_week_sales": round(previous_week_sales, 2),
        "week_over_week_sales_pct": round(wow_pct, 2),
        "current_week_forecast": round(current_week_forecast, 2),
        "forecast_gap": round(forecast_gap, 2),
        "forecast_accuracy_pct": round(forecast_accuracy_pct, 2),
        "topline_message": topline_message,
    }


def _build_chart_insights(
    daily: pd.DataFrame,
    weekly_summary: list[dict],
    business_summary: dict,
    drift_score: float,
    stockout_risk: float,
    overstock_risk: float,
) -> dict:
    if daily.empty:
        return {
            "forecast_plot": "업로드 후 실제 매출과 예측 매출 흐름 해석이 표시됩니다.",
            "monitor_plot": "업로드 후 오차 추이와 주간 운영 신호 해석이 표시됩니다.",
        }

    latest_daily = daily.iloc[-1]
    daily_gap = float(latest_daily["predicted"] - latest_daily["actual"])
    gap_direction = "높게" if daily_gap >= 0 else "낮게"
    latest_error_pct = float(latest_daily["error_pct"])

    if len(daily) >= 7:
        recent_avg_error = float(daily["abs_error_pct"].tail(7).mean())
        previous_avg_error = float(daily["abs_error_pct"].iloc[-14:-7].mean()) if len(daily) >= 14 else recent_avg_error
    else:
        recent_avg_error = float(daily["abs_error_pct"].mean())
        previous_avg_error = recent_avg_error

    error_trend = "안정적" if recent_avg_error <= previous_avg_error else "확대"
    wow_pct = float(business_summary.get("week_over_week_sales_pct", 0.0))
    accuracy_pct = float(business_summary.get("forecast_accuracy_pct", 0.0))
    latest_week = weekly_summary[-1] if weekly_summary else None

    if latest_week:
        weekly_direction = "과대 예측" if latest_week["signed_error"] >= 0 else "과소 예측"
        weekly_status = "안정" if latest_week["is_success"] else "주의"
        latest_week_label = latest_week["label"]
        latest_week_error = float(latest_week["abs_error_pct"])
    else:
        weekly_direction = "판단 보류"
        weekly_status = "대기"
        latest_week_label = "최근 주"
        latest_week_error = 0.0

    sales_trend = "상승" if wow_pct >= 0 else "하락"
    dominant_risk = "품절" if stockout_risk >= overstock_risk else "과잉재고"

    forecast_plot_text = (
        f"최근 주 매출은 전주 대비 {abs(wow_pct):.1f}% {sales_trend}했고, "
        f"예측 적중률은 {accuracy_pct:.1f}%입니다. "
        f"가장 최근 일자에는 예측이 실제보다 {gap_direction} 잡혔고 "
        f"일별 오차는 {latest_error_pct:+.1f}%였습니다."
    )

    monitor_plot_text = (
        f"{latest_week_label} 기준 주간 상태는 {weekly_status}이며 "
        f"{weekly_direction} 흐름이 나타났습니다. "
        f"최근 7일 평균 오차는 {recent_avg_error:.1f}%로 이전 구간 대비 {error_trend}이고, "
        f"드리프트 점수는 {drift_score:.3f}, 우세 리스크는 {dominant_risk}입니다."
    )

    return {
        "forecast_plot": forecast_plot_text,
        "monitor_plot": monitor_plot_text,
        "latest_daily_error_pct": round(latest_error_pct, 2),
        "latest_week_error_pct": round(latest_week_error, 2),
    }


def _build_monitoring_summary(prediction_frame: pd.DataFrame, metrics: dict, metadata: dict) -> dict:
    daily = prediction_frame.groupby("date", as_index=False)[["actual", "predicted"]].sum().sort_values("date")
    daily["abs_error"] = np.abs(daily["actual"] - daily["predicted"])
    daily["error_pct"] = np.where(
        daily["actual"].abs() > 0,
        ((daily["predicted"] - daily["actual"]) / daily["actual"]) * 100,
        0.0,
    )
    daily["abs_error_pct"] = daily["error_pct"].abs()

    recent_start = prediction_frame["date"].max() - pd.Timedelta(days=13)
    recent_frame = prediction_frame.loc[prediction_frame["date"] >= recent_start]
    recent_rmse = math.sqrt(mean_squared_error(recent_frame["actual"], recent_frame["predicted"]))
    baseline_rmse = float(metadata.get("baseline_rmse", metrics["rmse"]))

    actual_mean = float(daily["actual"].mean())
    predicted_mean = float(daily["predicted"].mean())
    actual_std = float(daily["actual"].std() or 1.0)
    drift_score = abs(actual_mean - predicted_mean) / actual_std

    stockout_risk = float((prediction_frame["predicted"] < prediction_frame["actual"]).mean() * 100)
    overstock_risk = float((prediction_frame["predicted"] > prediction_frame["actual"]).mean() * 100)
    weekly_summary, weekly_success_rate = _build_weekly_summary(daily)
    business_summary = _build_business_summary(weekly_summary)
    chart_insights = _build_chart_insights(
        daily,
        weekly_summary,
        business_summary,
        drift_score,
        stockout_risk,
        overstock_risk,
    )
    latest_week = weekly_summary[-1] if weekly_summary else None

    retraining_required = bool(
        metrics["mape"] > 18
        or drift_score > 0.35
        or recent_rmse > baseline_rmse * 1.15
        or weekly_success_rate < 60
    )

    if retraining_required:
        status = "retrain_required"
        message = "주간 예측 성공률이 낮거나 오차가 커서 재학습 및 운영 조정이 필요합니다."
    elif metrics["mape"] > 14 or drift_score > 0.2 or recent_rmse > baseline_rmse:
        status = "warning"
        message = "일부 주차에서 오차가 커졌습니다. 발주량과 프로모션 계획을 점검하세요."
    else:
        status = "normal"
        message = "최근 주간 오차가 안정 범위에 있어 점포 운영 기준으로 안정적입니다."

    if weekly_success_rate >= 85:
        action_recommendation = "현재 발주 정책을 유지하고 매출 추세만 주간 점검하세요."
    elif weekly_success_rate >= 60:
        action_recommendation = "실패 주차의 발주 편차를 확인하고 행사 상품 수량만 보정하세요."
    else:
        action_recommendation = "최근 주간 실패 비중이 높습니다. 모델 재학습과 발주 기준 재설정이 필요합니다."

    return {
        "status": status,
        "message": message,
        "drift_score": round(drift_score, 4),
        "recent_rmse": round(recent_rmse, 4),
        "stockout_risk": round(stockout_risk, 2),
        "overstock_risk": round(overstock_risk, 2),
        "retraining_required": retraining_required,
        "weekly_success_threshold_pct": WEEKLY_SUCCESS_THRESHOLD_PCT,
        "weekly_success_rate": weekly_success_rate,
        "weekly_summary": weekly_summary,
        "latest_week": latest_week,
        "business_summary": business_summary,
        "chart_insights": chart_insights,
        "action_recommendation": action_recommendation,
        "optimization_needed": bool(status != "normal"),
    }


def _plot_monitoring(prediction_frame: pd.DataFrame, summary: dict) -> str:
    output_path = Path(MODEL_SHAPES_PLOT_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    daily = (
        prediction_frame.groupby("date", as_index=False)[["actual", "predicted"]]
        .sum()
        .sort_values("date")
    )
    daily["error_pct"] = np.where(
        daily["actual"].abs() > 0,
        ((daily["predicted"] - daily["actual"]) / daily["actual"]) * 100,
        0.0,
    )
    daily["abs_error_pct"] = daily["error_pct"].abs()
    daily["week_start"] = daily["date"] - pd.to_timedelta(daily["date"].dt.dayofweek, unit="D")
    rolling_error_pct = daily["abs_error_pct"].rolling(7, min_periods=1).mean()
    weekly = (
        daily.groupby("week_start", as_index=False)
        .agg(
            actual=("actual", "sum"),
            predicted=("predicted", "sum"),
            error_pct=("error_pct", "mean"),
            abs_error_pct=("abs_error_pct", "mean"),
        )
        .sort_values("week_start")
    )
    weekly["status"] = np.where(weekly["abs_error_pct"] <= WEEKLY_SUCCESS_THRESHOLD_PCT, "성공", "주의")

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), gridspec_kw={"height_ratios": [1.8, 1.3]})

    axes[0].plot(daily["date"], daily["abs_error_pct"], color="#0f62fe", linewidth=2, label="Daily Error %")
    axes[0].plot(daily["date"], rolling_error_pct, color="#f59e0b", linewidth=2.4, label="7-Day Avg Error %")
    axes[0].axhline(WEEKLY_SUCCESS_THRESHOLD_PCT, color="#ef4444", linestyle="--", linewidth=1.8, label="Internal Threshold")
    axes[0].fill_between(
        daily["date"],
        0,
        daily["abs_error_pct"],
        where=daily["abs_error_pct"] > WEEKLY_SUCCESS_THRESHOLD_PCT,
        color="#ef4444",
        alpha=0.12,
    )
    axes[0].set_title("Error Rate Trend", fontsize=15)
    axes[0].set_ylabel("Error (%)")
    axes[0].grid(alpha=0.18)
    axes[0].legend(loc="upper left")

    under_mask = weekly["predicted"] < weekly["actual"]
    over_mask = weekly["predicted"] >= weekly["actual"]
    axes[1].bar(weekly.loc[under_mask, "week_start"], weekly.loc[under_mask, "error_pct"], width=5, color="#ef4444", alpha=0.7, label="Under Forecast")
    axes[1].bar(weekly.loc[over_mask, "week_start"], weekly.loc[over_mask, "error_pct"], width=5, color="#14b8a6", alpha=0.7, label="Over Forecast")
    axes[1].axhline(0, color="#475569", linewidth=1)
    for row in weekly.itertuples(index=False):
        axes[1].text(
            row.week_start,
            row.error_pct + (1.2 if row.error_pct >= 0 else -1.2),
            "OK" if row.status == "성공" else "CHECK",
            ha="center",
            va="bottom" if row.error_pct >= 0 else "top",
            fontsize=9,
            color="#0f172a",
        )
    axes[1].set_title("Weekly Forecast Direction", fontsize=14)
    axes[1].set_ylabel("Avg Error (%)")
    axes[1].grid(alpha=0.16)
    axes[1].legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return str(output_path)


def process_from_prediction_frame(prediction_frame: pd.DataFrame, metrics: dict, metadata: dict):
    summary = _build_monitoring_summary(prediction_frame, metrics, metadata)
    plot_path = _plot_monitoring(prediction_frame, summary)
    return plot_path, summary


def process(dataset: pd.DataFrame, retrain: bool = False):
    prediction_frame, metrics, metadata = demand_model.forecast_validation(dataset, retrain=retrain)
    return process_from_prediction_frame(prediction_frame, metrics, metadata)


def get_monitor_png() -> str:
    return str(Path(MODEL_SHAPES_PLOT_PATH))


def get_forecast_png() -> str:
    return str(Path(demand_model.MODEL_PLOT_PATH))
