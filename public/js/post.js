const uploadForm = document.getElementById('uploadForm');
const fileInput = document.getElementById('fileUpload');
const selectedFileText = document.getElementById('selectedFileText');
const statusBadge = document.getElementById('statusBadge');
const statusMessage = document.getElementById('statusMessage');

const metricRmse = document.getElementById('metricRmse');
const metricMape = document.getElementById('metricMape');
const metricDrift = document.getElementById('metricDrift');
const metricWeeklySuccess = document.getElementById('metricWeeklySuccess');
const metricWowSales = document.getElementById('metricWowSales');
const metricForecastAccuracy = document.getElementById('metricForecastAccuracy');

const forecastImage = document.getElementById('forecastImage');
const forecastPlaceholder = document.getElementById('forecastPlaceholder');
const monitorImage = document.getElementById('monitorImage');
const monitorPlaceholder = document.getElementById('monitorPlaceholder');

const savedFileValue = document.getElementById('savedFileValue');
const stockoutRiskValue = document.getElementById('stockoutRiskValue');
const overstockRiskValue = document.getElementById('overstockRiskValue');
const latestWeekStatusValue = document.getElementById('latestWeekStatusValue');
const latestWeekErrorValue = document.getElementById('latestWeekErrorValue');
const actionRecommendationValue = document.getElementById('actionRecommendationValue');
const actionRecommendationPanelValue = document.getElementById('actionRecommendationPanelValue');
const toplineMessageValue = document.getElementById('toplineMessageValue');
const lastRefreshedAtValue = document.getElementById('lastRefreshedAtValue');
const weeklyBoard = document.getElementById('weeklyBoard');

const heroCurrentWeekSales = document.getElementById('heroCurrentWeekSales');
const heroWowSales = document.getElementById('heroWowSales');
const heroForecastAccuracy = document.getElementById('heroForecastAccuracy');
const heroForecastGap = document.getElementById('heroForecastGap');
const forecastInsightValue = document.getElementById('forecastInsightValue');
const monitorInsightValue = document.getElementById('monitorInsightValue');
const topCharts = document.getElementById('topCharts');
const workspaceTabs = Array.from(document.querySelectorAll('[data-panel-target]'));
const workspacePanels = Array.from(document.querySelectorAll('.workspace-panel'));
const trendBadges = {
    heroCurrentWeekSales: document.getElementById('heroCurrentWeekSalesTrend'),
    heroWowSales: document.getElementById('heroWowSalesTrend'),
    heroForecastAccuracy: document.getElementById('heroForecastAccuracyTrend'),
    heroForecastGap: document.getElementById('heroForecastGapTrend'),
    metricWowSales: document.getElementById('metricWowSalesTrend'),
    metricForecastAccuracy: document.getElementById('metricForecastAccuracyTrend'),
};
const sparklineSvgs = {
    heroCurrentWeekSales: document.getElementById('heroCurrentWeekSalesSpark'),
    heroWowSales: document.getElementById('heroWowSalesSpark'),
    heroForecastAccuracy: document.getElementById('heroForecastAccuracySpark'),
    heroForecastGap: document.getElementById('heroForecastGapSpark'),
    metricWowSales: document.getElementById('metricWowSalesSpark'),
    metricForecastAccuracy: document.getElementById('metricForecastAccuracySpark'),
};

const POLL_INTERVAL_MS = 15000;
let pollingHandle = null;

function setText(element, value) {
    if (element) {
        element.textContent = value;
    }
}

function openWorkspacePanel(panelId) {
    workspaceTabs.forEach((tab) => {
        tab.classList.toggle('active', tab.dataset.panelTarget === panelId);
    });
    workspacePanels.forEach((panel) => {
        panel.classList.toggle('active', panel.id === panelId);
    });
}

function setStatusBadge(status, message) {
    const normalized = (status || 'ready').toLowerCase();
    statusBadge.className = 'status-badge';

    if (normalized.includes('warn')) {
        statusBadge.classList.add('warning');
    } else if (normalized.includes('risk') || normalized.includes('retrain') || normalized.includes('error')) {
        statusBadge.classList.add('risk');
    }

    statusBadge.innerHTML = `<i class="fas fa-circle"></i> ${normalized.toUpperCase()}`;
    statusMessage.textContent = message || '상태 메시지가 여기에 표시됩니다.';
}

function formatNumber(value, digits = 2) {
    if (value === undefined || value === null || value === '') {
        return '-';
    }
    const numericValue = typeof value === 'number' ? value : Number(value);
    if (Number.isNaN(numericValue)) {
        return String(value);
    }
    return numericValue.toLocaleString('en-US', {
        minimumFractionDigits: 0,
        maximumFractionDigits: digits,
    });
}

function formatDateTime(value) {
    if (!value) {
        return '-';
    }
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) {
        return value;
    }
    return date.toLocaleString('ko-KR', {
        year: 'numeric',
        month: '2-digit',
        day: '2-digit',
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit'
    });
}

function renderImage(imgElement, placeholderElement, src) {
    if (!src) {
        imgElement.style.display = 'none';
        imgElement.removeAttribute('src');
        placeholderElement.style.display = 'block';
        return;
    }

    imgElement.src = src;
    imgElement.style.display = 'block';
    placeholderElement.style.display = 'none';
}

function renderWeeklyBoard(weeklySummary = []) {
    if (!weeklySummary.length) {
        weeklyBoard.innerHTML = `
            <div class="weekly-row">
                <div><strong>주차</strong><span>주간 데이터가 아직 없습니다.</span></div>
                <div><strong>오차율</strong><span>대기중</span></div>
                <div class="weekly-state">standby</div>
            </div>
        `;
        return;
    }

    weeklyBoard.innerHTML = weeklySummary.map((week) => `
        <div class="weekly-row">
            <div>
                <strong>${week.label}</strong>
                <span>실매출 ${formatNumber(week.actual, 0)} / 예측 ${formatNumber(week.predicted, 0)}</span>
            </div>
            <div>
                <strong>오차율</strong>
                <span>${formatNumber(week.abs_error_pct)}%</span>
            </div>
            <div class="weekly-state ${week.status}">${week.is_success ? 'success' : 'attention'}</div>
        </div>
    `).join('');
}

function renderSparkline(svgElement, values, isHigherBetter = true) {
    if (!svgElement) {
        return;
    }
    if (!values.length) {
        svgElement.innerHTML = '';
        return;
    }

    const width = 112;
    const height = 32;
    const padding = 3;
    const min = Math.min(...values);
    const max = Math.max(...values);
    const range = max - min || 1;
    const step = values.length > 1 ? (width - padding * 2) / (values.length - 1) : 0;
    const points = values.map((value, index) => {
        const x = padding + (step * index);
        const y = height - padding - (((value - min) / range) * (height - padding * 2));
        return [x, y];
    });

    const lineColor = isHigherBetter ? '#15803d' : '#b91c1c';
    const areaColor = isHigherBetter ? '#15803d' : '#b91c1c';
    const linePath = points.map(([x, y], index) => `${index === 0 ? 'M' : 'L'} ${x} ${y}`).join(' ');
    const areaPath = `${linePath} L ${points[points.length - 1][0]} ${height - padding} L ${points[0][0]} ${height - padding} Z`;
    const [lastX, lastY] = points[points.length - 1];

    svgElement.innerHTML = `
        <path class="area" d="${areaPath}" fill="${areaColor}"></path>
        <path class="line" d="${linePath}" stroke="${lineColor}"></path>
        <circle cx="${lastX}" cy="${lastY}" fill="${lineColor}"></circle>
    `;
}

function renderTrendBadge(element, values, { suffix = '', isHigherBetter = true, mode = 'delta' } = {}) {
    if (!element) {
        return;
    }
    if (!values.length) {
        element.className = 'trend-badge flat';
        element.textContent = '최근 8주 추이 대기';
        return;
    }
    if (values.length === 1) {
        element.className = 'trend-badge flat';
        element.textContent = '첫 주 데이터';
        return;
    }

    const current = values[values.length - 1];
    const previous = values[values.length - 2];
    const delta = mode === 'current' ? current : current - previous;
    const precision = suffix === '%' ? 2 : 1;
    const roundedDelta = formatNumber(Math.abs(delta), precision);

    if (Math.abs(delta) < 1e-12) {
        element.className = 'trend-badge flat';
        element.textContent = '변화 없음';
        return;
    }

    const improved = isHigherBetter ? delta > 0 : delta < 0;
    const numericDirection = delta > 0 ? '▲' : '▼';
    element.className = `trend-badge ${improved ? 'up' : 'down'}`;
    element.textContent = mode === 'current'
        ? `${numericDirection} ${roundedDelta}${suffix}`
        : `직전 주 대비 ${numericDirection} ${roundedDelta}${suffix}`;
}

function renderTrendVisuals(weeklySummary = []) {
    const sortedWeeks = [...weeklySummary].sort((a, b) => a.week_start.localeCompare(b.week_start));
    const wowSeries = sortedWeeks.map((week) => week.week_over_week_sales_pct ?? 0);
    const accuracySeries = sortedWeeks.map((week) => week.forecast_accuracy_pct ?? 0);
    const errorSeries = sortedWeeks.map((week) => week.abs_error_pct ?? 0);
    const salesSeries = sortedWeeks.map((week) => week.actual);
    const trendConfig = {
        heroCurrentWeekSales: { values: salesSeries, suffix: '', isHigherBetter: true },
        heroWowSales: { values: wowSeries, suffix: '%', isHigherBetter: true, mode: 'current' },
        heroForecastAccuracy: { values: accuracySeries, suffix: '%', isHigherBetter: true },
        heroForecastGap: { values: errorSeries, suffix: '%', isHigherBetter: false },
        metricWowSales: { values: wowSeries, suffix: '%', isHigherBetter: true, mode: 'current' },
        metricForecastAccuracy: { values: accuracySeries, suffix: '%', isHigherBetter: true },
    };

    Object.entries(trendConfig).forEach(([key, config]) => {
        renderTrendBadge(trendBadges[key], config.values, config);
        renderSparkline(sparklineSvgs[key], config.values, config.isHigherBetter);
    });
}

function renderResults(data) {
    const metrics = data.metrics || {};
    const monitoring = data.monitoring || {};
    const business = monitoring.business_summary || {};
    const chartInsights = monitoring.chart_insights || {};
    const latestWeek = monitoring.latest_week || null;

    setText(metricRmse, formatNumber(metrics.rmse, 2));
    setText(metricMape, `${formatNumber(metrics.mape, 2)}%`);
    setText(metricDrift, formatNumber(monitoring.drift_score, 3));
    setText(metricWeeklySuccess, `${formatNumber(monitoring.weekly_success_rate, 2)}%`);
    setText(metricWowSales, `${formatNumber(business.week_over_week_sales_pct, 2)}%`);
    setText(metricForecastAccuracy, `${formatNumber(business.forecast_accuracy_pct, 2)}%`);

    setText(heroCurrentWeekSales, formatNumber(business.current_week_sales, 0));
    setText(heroWowSales, `${formatNumber(business.week_over_week_sales_pct, 2)}%`);
    setText(heroForecastAccuracy, `${formatNumber(business.forecast_accuracy_pct, 2)}%`);
    setText(heroForecastGap, `${formatNumber(latestWeek ? latestWeek.abs_error_pct : null, 2)}%`);

    setText(savedFileValue, data.saved_filename || '아직 업로드된 파일이 없습니다.');
    setText(stockoutRiskValue, `${formatNumber(monitoring.stockout_risk, 2)}%`);
    setText(overstockRiskValue, `${formatNumber(monitoring.overstock_risk, 2)}%`);
    setText(latestWeekStatusValue, latestWeek ? `${latestWeek.label} ${latestWeek.is_success ? '성공' : '주의'}` : '주간 실적 대기중');
    setText(
        latestWeekErrorValue,
        latestWeek ? `${formatNumber(latestWeek.abs_error_pct, 2)}%` : 'pending'
    );
    setText(actionRecommendationValue, monitoring.action_recommendation || '권고 액션이 없습니다.');
    setText(actionRecommendationPanelValue, monitoring.action_recommendation || '권고 액션이 없습니다.');
    setText(toplineMessageValue, business.topline_message || '업로드 후 전주 대비 매출 해석이 표시됩니다.');
    setText(lastRefreshedAtValue, formatDateTime(data.evaluation_timestamp || data.realtime?.last_refreshed_at));
    setText(forecastInsightValue, chartInsights.forecast_plot || '업로드 후 최근 매출과 예측 흐름 해석이 표시됩니다.');
    setText(monitorInsightValue, chartInsights.monitor_plot || '업로드 후 오차 추이와 운영 리스크 해석이 표시됩니다.');

    renderWeeklyBoard(monitoring.weekly_summary || []);
    renderTrendVisuals(monitoring.weekly_summary || []);
    renderImage(forecastImage, forecastPlaceholder, data.forecast_plot);
    renderImage(monitorImage, monitorPlaceholder, data.monitor_plot);
    setStatusBadge(data.status, data.message);
}

async function fetchLatestMonitoring() {
    const response = await fetch('monitoring/current', { cache: 'no-store' });
    if (!response.ok) {
        return;
    }
    renderResults(await response.json());
}

function startRealtimePolling() {
    if (pollingHandle) {
        window.clearInterval(pollingHandle);
    }
    pollingHandle = window.setInterval(() => {
        fetchLatestMonitoring().catch((error) => console.error('polling error:', error));
    }, POLL_INTERVAL_MS);
}

fileInput.addEventListener('change', () => {
    const file = fileInput.files[0];
    selectedFileText.textContent = file ? `선택된 파일: ${file.name}` : '선택된 파일이 없습니다.';
});

uploadForm.addEventListener('submit', (event) => {
    event.preventDefault();

    const file = fileInput.files[0];
    if (!file) {
        alert('업로드할 CSV 파일을 선택해주세요.');
        return;
    }

    const formData = new FormData();
    formData.append('file', file);
    setStatusBadge('running', '주간 매출과 예측 오차를 계산 중입니다.');

    fetch('upload', {
        method: 'POST',
        body: formData
    })
        .then((response) => {
            if (!response.ok) {
                throw new Error(`업로드 실패: ${response.status}`);
            }
            return response.json();
        })
        .then((data) => {
            renderResults(data);
            startRealtimePolling();
            if (topCharts) {
                topCharts.scrollIntoView({ behavior: 'smooth', block: 'start' });
            }
        })
        .catch((error) => {
            console.error('upload error:', error);
            setStatusBadge('error', `업로드 중 오류가 발생했습니다: ${error.message}`);
            alert('업로드 중 오류가 발생했습니다.');
        });
});

fetchLatestMonitoring()
    .then(() => startRealtimePolling())
    .catch(() => {
        // first upload before snapshot exists
    });

workspaceTabs.forEach((tab) => {
    tab.addEventListener('click', () => {
        openWorkspacePanel(tab.dataset.panelTarget);
    });
});
