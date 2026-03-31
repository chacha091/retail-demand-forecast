document.getElementById('downloadImage').addEventListener('click', function () {
    const forecastImage = document.getElementById('forecastImage');
    const monitorImage = document.getElementById('monitorImage');
    const topCharts = document.getElementById('topCharts');

    if (forecastImage && forecastImage.src) {
        if (topCharts) {
            topCharts.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
        return;
    }

    if (monitorImage && monitorImage.src) {
        if (topCharts) {
            topCharts.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
        return;
    }

    alert('먼저 CSV를 업로드해 결과를 생성해주세요.');
});
