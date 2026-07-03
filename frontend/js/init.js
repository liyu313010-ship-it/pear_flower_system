// ==================== 窗口大小变化处理 ====================
window.addEventListener('resize', () => {
    if (currentTab !== 'annotation') return;
    // 重新初始化标注 Canvas
    if (annotationState.currentImageObj && annotationState.currentImageId) {
        initAnnotationCanvas();
        renderAnnotationCanvas();
    }
});

// ==================== 初始化 ====================
document.addEventListener('DOMContentLoaded', () => {
    // 初始化识别 Canvas
    const detectCanvas = document.getElementById('detectCanvas');
    const detectCtx = detectCanvas.getContext('2d');
    detectCtx.fillStyle = '#f3f4f6';
    detectCtx.fillRect(0, 0, detectCanvas.width, detectCanvas.height);

    // 检查模型状态
    checkModelStatus();
    loadAIProviders();

    const requestedTab = window.location.hash.slice(1);
    if (['detect', 'annotation', 'training', 'experiments'].includes(requestedTab)) {
        switchTab(requestedTab, false);
    }
});

window.addEventListener('hashchange', () => {
    const requestedTab = window.location.hash.slice(1);
    if (['detect', 'annotation', 'training', 'experiments'].includes(requestedTab)) {
        switchTab(requestedTab, false);
    }
});
