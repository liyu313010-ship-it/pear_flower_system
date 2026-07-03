/* ================================================================
 *  梨花授粉状态智能识别与标注系统 - 前端 JavaScript
 * ================================================================ */

// ==================== 常量定义 ====================
const API_BASE = localStorage.getItem('pearApiBaseUrl')
    || (window.location.protocol.startsWith('http') ? window.location.origin : 'http://127.0.0.1:8000');

// 类别配置（按优先级排序：未授粉 > 花蕾 > 已授粉）
// 0: 未授粉(unpollinated), 1: 已授粉(pollinated), 2: 花蕾(bud)
const CLASS_CONFIG = {
    0: { name: 'unpollinated', label: '未授粉', color: '#ff0000', priority: 1 },
    1: { name: 'pollinated', label: '已授粉', color: '#0064ff', priority: 3 },
    2: { name: 'bud', label: '花蕾', color: '#ffa500', priority: 2 }
};

// 按优先级排序的类别ID列表
const CLASS_ORDER = [0, 2, 1];

// 模型状态
let modelInfo = { is_custom_model: false, can_detect_pear: false };

// 检查模型状态
async function checkModelStatus() {
    try {
        const info = await request(`${API_BASE}/api/detection/model-info`);
        modelInfo = info;
        updateModelStatusUI(info);
    } catch (e) {
        // 后端未启动时忽略
    }
}

// 更新模型状态UI
function updateModelStatusUI(info) {
    const banner = document.getElementById('modelStatusBanner');
    if (!banner) return;

    if (info.is_custom_model) {
        const quality = info.model_quality || 'unknown';
        const detail = info.quality_detail || '';
        if (quality === 'good') {
            banner.className = 'model-banner model-ready';
            banner.innerHTML = '&#9989; 已加载梨花专用模型（质量良好），重点检测：未授粉 > 花蕾 > 已授粉';
        } else if (quality === 'fair') {
            banner.className = 'model-banner model-warning';
            banner.innerHTML = '&#9888;&#65039; 梨花模型已加载但精度一般。<br>' + detail + '<br>建议：在「数据标注」页面标注更多梨花图片，然后在「训练流水线」重新训练。';
        } else if (quality === 'poor') {
            banner.className = 'model-banner model-warning';
            banner.innerHTML = '&#9888;&#65039; 梨花模型精度极低，检测结果不可靠！<br>' + detail + '<br><b>请先在「数据标注」页面标注更多梨花图片（至少50张），然后在「训练流水线」重新训练。</b>';
        } else {
            banner.className = 'model-banner model-ready';
            banner.innerHTML = '&#9989; 已加载梨花专用模型，重点检测：未授粉 > 花蕾 > 已授粉';
        }
    } else {
        banner.className = 'model-banner model-warning';
        banner.innerHTML = '&#9888;&#65039; 当前为通用预训练模型，<b>不能识别梨花</b>。请先使用「数据标注」功能标注梨花图片，然后运行 <code>python train.py</code> 训练专用模型。';
    }

    const detectBtn = document.getElementById('detectBtn');
    if (detectionEngine === 'yolo') {
        if (detectBtn && detectFile) {
            detectBtn.disabled = false;
        }
    }
}

// 生成 UUID
function generateUUID() {
    return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, function(c) {
        const r = Math.random() * 16 | 0;
        const v = c === 'x' ? r : (r & 0x3 | 0x8);
        return v.toString(16);
    });
}

// ==================== Toast 消息提示 ====================
function showToast(message, type = 'info') {
    const container = document.getElementById('toastContainer');
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    const icons = { success: '\u2714', error: '\u2718', info: '\u2139' };
    toast.innerHTML = `<span>${icons[type] || ''}</span> ${message}`;
    container.appendChild(toast);
    // 3秒后自动消失
    setTimeout(() => {
        toast.classList.add('fade-out');
        setTimeout(() => toast.remove(), 300);
    }, 3000);
}

// ==================== Tab 切换 ====================
// ==================== API 调用封装 ====================

/**
 * 通用请求方法
 */
async function request(url, options = {}) {
    if (!window.PearApi) throw new Error('API 客户端尚未初始化');
    return window.PearApi.request(url, options);
}

/**
 * 上传图片
 */
async function uploadImages(files) {
    const formData = new FormData();
    for (const file of files) {
        formData.append('files', file);
    }
    const response = await fetch(`${API_BASE}/api/images/upload`, {
        method: 'POST',
        body: formData
    });
    if (!response.ok) {
        const errorText = await response.text();
        throw new Error(`上传失败 (${response.status}): ${errorText}`);
    }
    return await response.json();
}

/**
 * 获取图片列表
 */
async function getImageList(page = 1, pageSize = 50) {
    return request(`${API_BASE}/api/images?page=${page}&page_size=${pageSize}`);
}

/**
 * 自动检测（已存在图片）
 */
async function detectImageById(imageId) {
    return request(`${API_BASE}/api/detection/detect/${imageId}`, {
        method: 'POST'
    });
}

async function aiDetectImageById(imageId) {
    return request(`${API_BASE}/api/ai-detection/detect/${imageId}`, {
        method: 'POST'
    });
}

/**
 * 批量检测
 */
async function batchDetect(imageIds) {
    return request(`${API_BASE}/api/detection/batch-detect`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image_ids: imageIds })
    });
}

/**
 * 获取标注
 */
async function getAnnotations(imageId) {
    return request(`${API_BASE}/api/annotations/${imageId}`);
}

/**
 * 保存标注
 */
async function saveAnnotations(imageId, annotations) {
    return request(`${API_BASE}/api/annotations/${imageId}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ annotations: annotations })
    });
}

/**
 * 删除标注
 */
/**
 * 导出标注
 */
async function _exportAnnotationsApi(imageIds) {
    const response = await fetch(`${API_BASE}/api/annotations/export`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image_ids: imageIds })
    });
    if (!response.ok) {
        const errorText = await response.text();
        throw new Error(`导出失败 (${response.status}): ${errorText}`);
    }
    const contentType = response.headers.get('content-type') || '';
    if (contentType.includes('application/zip') || contentType.includes('octet-stream')) {
        return await response.blob();
    }
    return await response.json();
}

/**
 * 导入标注
 */
async function _importAnnotationsApi(file) {
    const formData = new FormData();
    formData.append('file', file);
    const response = await fetch(`${API_BASE}/api/annotations/import`, {
        method: 'POST',
        body: formData
    });
    if (!response.ok) {
        const errorText = await response.text();
        throw new Error(`导入失败 (${response.status}): ${errorText}`);
    }
    return await response.json();
}

/**
 * 获取图片文件 URL
 */
function getImageUrl(imageId) {
    return `${API_BASE}/api/images/${imageId}/file`;
}

// ================================================================
//  Tab1: 智能识别功能
// ================================================================

let detectFile = null;          // 当前上传的文件
let detectImageObj = null;      // Image 对象
let detectResults = [];         // 识别结果
let detectCurrentImageId = null; // 当前检测图片的ID
let detectionEngine = 'yolo';   // 当前检测引擎: 'yolo' | 'ai'
let currentTab = 'detect';      // 当前激活的标签页
let aiConfig = {
    configured: false,
    current_provider: null,
    providers: [],
};

// 拖拽上传处理
const detectUploadArea = document.getElementById('detectUploadArea');

detectUploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    detectUploadArea.classList.add('drag-over');
});

detectUploadArea.addEventListener('dragleave', () => {
    detectUploadArea.classList.remove('drag-over');
});

detectUploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    detectUploadArea.classList.remove('drag-over');
    const files = e.dataTransfer.files;
    if (files.length > 0 && files[0].type.startsWith('image/')) {
        loadDetectImage(files[0]);
    }
});

/**
 * 处理文件选择
 */
function handleDetectFileSelect(event) {
    const file = event.target.files[0];
    if (file) loadDetectImage(file);
}

/**
 * 加载识别图片
 */
function loadDetectImage(file) {
    detectFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
        const img = document.getElementById('detectPreviewImg');
        img.src = e.target.result;
        img.style.display = 'block';
        document.querySelector('#detectUploadArea .icon').style.display = 'none';
        document.querySelector('#detectUploadArea .text').style.display = 'none';
        document.querySelector('#detectUploadArea .hint').style.display = 'none';
    };
    reader.readAsDataURL(file);
    document.getElementById('detectBtn').disabled = false;
    showToast('图片已加载，可以开始识别', 'success');
}

/**
 * 开始识别
 */
async function startDetect() {
    if (!detectFile) return;

    const loading = document.getElementById('detectLoading');
    const empty = document.getElementById('detectEmpty');
    loading.style.display = 'flex';
    empty.style.display = 'none';
    document.getElementById('detectBtn').disabled = true;

    try {
        // 先上传图片到系统获取 image_id
        const uploadFormData = new FormData();
        uploadFormData.append('files', detectFile);
        const uploadResponse = await fetch(`${API_BASE}/api/images/upload`, {
            method: 'POST',
            body: uploadFormData,
        });
        if (!uploadResponse.ok) {
            const errorText = await uploadResponse.text();
            throw new Error(`上传失败 (${uploadResponse.status}): ${errorText}`);
        }
        const uploadResult = await uploadResponse.json();
        // uploadResult 是列表 [{image_id, ...}]，取第一个
        detectCurrentImageId = uploadResult[0]?.image_id;
        if (!detectCurrentImageId) {
            throw new Error('上传成功但未获取到图片ID');
        }

        let result;
        if (detectionEngine === 'ai') {
            result = await aiDetectImageById(detectCurrentImageId);
        } else {
            result = await detectImageById(detectCurrentImageId);
        }
        detectResults = result.detections || result.results || result || [];

        // 加载图片到 Canvas
        if (detectImageObj) {
            if (detectImageObj._blobUrl) URL.revokeObjectURL(detectImageObj._blobUrl);
            detectImageObj.onload = null;
            detectImageObj.src = '';
        }
        detectImageObj = new Image();
        const blobUrl = URL.createObjectURL(detectFile);
        detectImageObj._blobUrl = blobUrl;
        detectImageObj.onload = () => {
            URL.revokeObjectURL(blobUrl);
            detectImageObj._blobUrl = null;
            drawDetectResults();
            loading.style.display = 'none';
            document.getElementById('detectResultCard').style.display = 'block';
            if (detectResults.length > 0) {
                document.getElementById('saveToTrainingBtn').style.display = '';
                document.getElementById('editAnnotationBtn').style.display = '';
            }
            renderDetectResultTable();
            renderDetectStats();
            const engineLabel = detectionEngine === 'ai' ? 'AI云端' : 'YOLO';
            const modeInfo = result.detection_info ? ` (${result.detection_info})` : '';
            showToast(`${engineLabel}识别完成${modeInfo}，共检测到 ${detectResults.length} 个目标`, 'success');
        };
        detectImageObj.src = blobUrl;
    } catch (error) {
        loading.style.display = 'none';
        showToast('识别失败: ' + error.message, 'error');
        document.getElementById('detectBtn').disabled = false;
    }
}

/**
 * 在 Canvas 上绘制识别结果
 */
function drawDetectResults() {
    const canvas = document.getElementById('detectCanvas');
    const ctx = canvas.getContext('2d');
    const img = detectImageObj;

    // 设置 Canvas 尺寸
    const container = document.getElementById('detectCanvasContainer');
    const maxW = container.clientWidth - 20;
    const maxH = 500;
    const scale = Math.min(maxW / img.width, maxH / img.height, 1);
    canvas.width = img.width * scale;
    canvas.height = img.height * scale;

    // 绘制图片
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

    // 绘制检测框
    detectResults.forEach((det, index) => {
        const bbox = det.bbox || det.box || [0, 0, 0, 0];
        const classId = det.class_id !== undefined ? det.class_id : (det.category_id || 0);
        const confidence = det.confidence || det.score || 0;
        const config = CLASS_CONFIG[classId] || CLASS_CONFIG[0];

        // 转换坐标
        const x = bbox[0] * scale;
        const y = bbox[1] * scale;
        const w = bbox[2] * scale;
        const h = bbox[3] * scale;

        // 绘制边框
        ctx.strokeStyle = config.color;
        ctx.lineWidth = 2;
        ctx.strokeRect(x, y, w, h);

        // 绘制标签背景
        const label = `${config.label} ${(confidence * 100).toFixed(1)}%`;
        ctx.font = '12px sans-serif';
        const textW = ctx.measureText(label).width + 8;
        ctx.fillStyle = config.color;
        ctx.fillRect(x, y - 20, textW, 20);

        // 绘制标签文字
        ctx.fillStyle = '#fff';
        ctx.fillText(label, x + 4, y - 6);
    });
}

/**
 * 渲染识别统计
 */
function renderDetectStats() {
    const statsEl = document.getElementById('detectStats');
    const counts = { 0: 0, 1: 0, 2: 0 };

    detectResults.forEach(det => {
        const classId = det.class_id !== undefined ? det.class_id : (det.category_id || 0);
        counts[classId] = (counts[classId] || 0) + 1;
    });

    // 按优先级排序显示：未授粉 → 花蕾 → 已授粉
    statsEl.innerHTML = CLASS_ORDER.map(id => {
        const cfg = CLASS_CONFIG[id];
        return `<div class="stat-item">
            <span class="stat-dot" style="background:${cfg.color};"></span>
            ${cfg.label}: ${counts[id]}
        </div>`;
    }).join('') + `<div class="stat-item">总计: ${detectResults.length}</div>`;

    statsEl.style.display = 'flex';
}

/**
 * 渲染识别结果表格
 */
function renderDetectResultTable() {
    const tbody = document.getElementById('detectResultBody');
    tbody.innerHTML = detectResults.map((det, i) => {
        const bbox = det.bbox || det.box || [0, 0, 0, 0];
        const classId = det.class_id !== undefined ? det.class_id : (det.category_id || 0);
        const confidence = det.confidence || det.score || 0;
        const config = CLASS_CONFIG[classId] || CLASS_CONFIG[0];
        return `<tr>
            <td>${i + 1}</td>
            <td><span class="class-badge" style="background:${config.color};">${config.label}</span></td>
            <td>${(confidence * 100).toFixed(1)}%</td>
            <td>(${bbox[0].toFixed(0)}, ${bbox[1].toFixed(0)}, ${bbox[2].toFixed(0)}, ${bbox[3].toFixed(0)})</td>
        </tr>`;
    }).join('');
}

/**
 * 清除识别结果
 */
function clearDetect() {
    detectFile = null;
    detectImageObj = null;
    detectResults = [];
    detectCurrentImageId = null;
    const canvas = document.getElementById('detectCanvas');
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    document.getElementById('detectPreviewImg').style.display = 'none';
    document.querySelector('#detectUploadArea .icon').style.display = '';
    document.querySelector('#detectUploadArea .text').style.display = '';
    document.querySelector('#detectUploadArea .hint').style.display = '';
    document.getElementById('detectBtn').disabled = true;
    document.getElementById('saveToTrainingBtn').style.display = 'none';
    document.getElementById('editAnnotationBtn').style.display = 'none';
    document.getElementById('detectResultCard').style.display = 'none';
    document.getElementById('detectStats').style.display = 'none';
    document.getElementById('detectEmpty').style.display = 'flex';
    document.getElementById('detectFileInput').value = '';
}

/**
 * 保存检测结果到训练集
 */
async function saveDetectionToTraining() {
    if (!detectResults || detectResults.length === 0) {
        showToast('没有检测结果可保存', 'error');
        return;
    }

    if (!detectCurrentImageId) {
        showToast('请先上传图片进行检测', 'error');
        return;
    }

    try {
        const annotations = detectResults.map(det => ({
            class_id: det.class_id !== undefined ? det.class_id : (det.category_id || 0),
            bbox: det.bbox,
        }));

        const res = await request(`${API_BASE}/api/training/save-to-training`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                image_id: detectCurrentImageId,
                annotations: annotations,
                source: detectionEngine === 'ai' ? 'ai' : 'detection',
            }),
        });

        showToast(res.message || '已保存到训练集', 'success');
        loadTrainingCount();
        const pipelineStats = document.getElementById('pipelineStats');
        if (pipelineStats) {
            try { loadPipelineInfo(); } catch (_) {}
        }
    } catch (error) {
        showToast('保存失败: ' + error.message, 'error');
    }
}

/**
 * 跳转到标注页面修改检测结果
 */
async function goToEditAnnotation() {
    if (!detectResults || detectResults.length === 0) {
        showToast('没有检测结果可修改', 'error');
        return;
    }

    if (!detectCurrentImageId) {
        showToast('请先上传图片进行检测', 'error');
        return;
    }

    try {
        const imgW = detectImageObj ? detectImageObj.naturalWidth : 640;
        const imgH = detectImageObj ? detectImageObj.naturalHeight : 480;

        const yoloAnnotations = detectResults.map(det => {
            const classId = det.class_id !== undefined ? det.class_id : (det.category_id || 0);
            const config = CLASS_CONFIG[classId] || CLASS_CONFIG[0];
            const bbox = det.bbox || [0, 0, 0, 0];
            const [px, py, pw, ph] = bbox;

            const x_center = (px + pw / 2) / imgW;
            const y_center = (py + ph / 2) / imgH;
            const norm_w = pw / imgW;
            const norm_h = ph / imgH;

            return {
                id: generateUUID(),
                class_id: classId,
                class_name: config.name,
                bbox: [x_center, y_center, norm_w, norm_h],
            };
        });

        await saveAnnotations(detectCurrentImageId, yoloAnnotations);

        switchTab('annotation');

        setTimeout(async () => {
            await loadImageList();
            const thumbEl = document.querySelector(`.image-thumb[onclick*="${detectCurrentImageId}"]`);
            await selectImage(detectCurrentImageId, thumbEl);
            showToast('已加载检测结果，可在此修改标注', 'success');
        }, 300);

    } catch (error) {
        showToast('跳转标注页面失败: ' + error.message, 'error');
    }
}

// ========== AI 检测引擎相关函数 ==========

/**
 * 切换检测引擎
 */
function switchDetectionEngine(engine) {
    detectionEngine = engine;
    document.querySelectorAll('.detect-engine-btn').forEach(btn => btn.classList.remove('active'));
    const btns = document.querySelectorAll('.detect-engine-btn');
    if (engine === 'yolo') {
        btns[0].classList.add('active');
    } else {
        btns[1].classList.add('active');
    }
    const aiRow = document.getElementById('aiConfigRow');
    aiRow.style.display = engine === 'ai' ? 'flex' : 'none';
    if (engine === 'ai' && aiConfig.providers.length === 0) {
        loadAIProviders();
    }
    updateDetectBtnText();
    updateDetectBtnState();
}

function updateDetectBtnState() {
    const detectBtn = document.getElementById('detectBtn');
    if (!detectBtn) return;
    if (detectionEngine === 'ai') {
        const selectEl = document.getElementById('aiProviderSelect');
        const selectedProvider = selectEl ? selectEl.value : '';
        const currentProviderInfo = (aiConfig.providers || []).find(p => p.id === (selectedProvider || aiConfig.current_provider));
        const canDetect = aiConfig.configured && (currentProviderInfo ? currentProviderInfo.supports_vision : aiConfig.supports_vision);
        detectBtn.disabled = !canDetect || !detectFile;
    } else {
        detectBtn.disabled = !detectFile;
    }
}

/**
 * 更新检测按钮文字
 */
function updateDetectBtnText() {
    const btn = document.getElementById('detectBtn');
    if (detectionEngine === 'ai') {
        btn.innerHTML = '&#9729; AI 云端识别';
    } else {
        btn.innerHTML = '&#128270; 开始识别';
    }
}

/**
 * 加载 AI 提供商列表
 */
async function loadAIProviders() {
    try {
        const config = await request(`${API_BASE}/api/ai-detection/providers`);
        aiConfig = config;
        updateAIProviderSelect();
        updateAIStatusUI();
    } catch (e) {
        console.error('加载 AI 配置失败:', e);
    }
}

/**
 * 更新提供商下拉框
 */
function updateAIProviderSelect() {
    const select = document.getElementById('aiProviderSelect');
    select.innerHTML = '<option value="">-- 选择提供商 --</option>';
    (aiConfig.providers || []).forEach(p => {
        const selected = p.id === aiConfig.current_provider ? ' selected' : '';
        select.innerHTML += `<option value="${p.id}"${selected}>${p.name}</option>`;
    });
}

/**
 * 提供商选择变化
 */
function onAIProviderChange() {
    updateAIStatusUI();
    updateDetectBtnState();
}

/**
 * 更新 AI 状态指示器
 */
function updateAIStatusUI() {
    const indicator = document.getElementById('aiStatusIndicator');
    if (!indicator) return;
    const dot = indicator.querySelector('.ai-status-dot');
    const text = indicator.querySelector('.ai-status-text');
    const selectEl = document.getElementById('aiProviderSelect');
    const selectedProvider = selectEl ? selectEl.value : '';

    const currentProviderInfo = (aiConfig.providers || []).find(p => p.id === (selectedProvider || aiConfig.current_provider));

    if (aiConfig.configured && currentProviderInfo && currentProviderInfo.supports_vision) {
        dot.className = 'ai-status-dot connected';
        text.className = 'ai-status-text connected';
        text.textContent = '已连接 · 支持图片识别';
    } else if (aiConfig.configured && currentProviderInfo && !currentProviderInfo.supports_vision) {
        dot.className = 'ai-status-dot disconnected';
        text.className = 'ai-status-text disconnected';
        text.textContent = '不支持图片识别，请切换提供商';
    } else if (aiConfig.configured && !aiConfig.supports_vision) {
        dot.className = 'ai-status-dot disconnected';
        text.className = 'ai-status-text disconnected';
        text.textContent = '不支持图片识别';
    } else {
        dot.className = 'ai-status-dot disconnected';
        text.className = 'ai-status-text disconnected';
        text.textContent = '未配置';
    }

    const detectBtn = document.getElementById('detectBtn');
    if (detectionEngine === 'ai') {
        const canDetect = aiConfig.configured && (currentProviderInfo ? currentProviderInfo.supports_vision : aiConfig.supports_vision);
        if (detectBtn) {
            detectBtn.disabled = !canDetect || !detectFile;
        }
    }
}

/**
 * 打开 AI 配置弹窗
 */
function configureAI() {
    const select = document.getElementById('aiProviderSelect');
    const modalProvider = document.getElementById('aiConfigProvider');
    if (select.value) {
        modalProvider.value = select.value;
    }
    document.getElementById('aiConfigModal').classList.add('show');
}

/**
 * 关闭 AI 配置弹窗
 */
function closeAIConfig() {
    document.getElementById('aiConfigModal').classList.remove('show');
}

/**
 * 保存 AI 配置
 */
async function saveAIConfig() {
    const provider = document.getElementById('aiConfigProvider').value;
    const apiKey = document.getElementById('aiConfigApiKey').value.trim();
    const apiBaseUrl = document.getElementById('aiConfigBaseUrl').value.trim() || null;
    const modelName = document.getElementById('aiConfigModel').value.trim() || null;

    if (!provider || !apiKey) {
        showToast('请选择提供商并输入 API Key', 'error');
        return;
    }

    try {
        await request(`${API_BASE}/api/ai-detection/configure`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                provider: provider,
                api_key: apiKey,
                api_base_url: apiBaseUrl,
                model_name: modelName,
            })
        });
        showToast('AI 配置已保存', 'success');
        closeAIConfig();
        await loadAIProviders();
        updateAIStatusUI();
    } catch (error) {
        showToast('配置失败: ' + error.message, 'error');
    }
}

/**
 * 测试 AI 连接
 */
async function testAIConnection() {
    const provider = document.getElementById('aiConfigProvider').value;
    const apiKey = document.getElementById('aiConfigApiKey').value.trim();
    const apiBaseUrl = document.getElementById('aiConfigBaseUrl').value.trim() || null;
    const modelName = document.getElementById('aiConfigModel').value.trim() || null;

    if (!provider || !apiKey) {
        showToast('请先输入 API Key', 'error');
        return;
    }

    showToast('正在测试连接...', 'info');

    try {
        const body = { provider: provider, api_key: apiKey };
        if (apiBaseUrl) body.api_base_url = apiBaseUrl;
        if (modelName) body.model_name = modelName;

        const result = await request(`${API_BASE}/api/ai-detection/test`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
        });

        if (result.success) {
            showToast('连接成功！' + (result.message || ''), 'success');
        } else {
            showToast('连接失败: ' + (result.message || '未知错误'), 'error');
        }
    } catch (error) {
        showToast('测试失败: ' + error.message, 'error');
    }
}

/**
 * AI 云端检测
 */
