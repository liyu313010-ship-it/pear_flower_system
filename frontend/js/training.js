// ==================== 训练流水线 ====================

let pipelinePollInterval = null;

function switchTab(tabName, updateLocation = true) {
    if (!['detect', 'annotation', 'training', 'experiments'].includes(tabName)) return;
    // 防止重复切换到同一个标签
    if (currentTab === tabName) {
        if (updateLocation && window.location.hash !== `#${tabName}`) {
            window.history.replaceState(null, '', `#${tabName}`);
        }
        return;
    }
    currentTab = tabName;
    document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));
    document.querySelectorAll('.tab-page').forEach(page => page.classList.remove('active'));
    const activeBtn = document.querySelector(`.tab-btn[onclick*="'${tabName}'"]`);
    if (activeBtn) activeBtn.classList.add('active');
    const tabPage = document.getElementById(`tab-${tabName}`);
    if (tabPage) tabPage.classList.add('active');
    if (tabName === 'annotation') {
        loadImageList();
        loadTrainingCount();
        loadFolderStats();
    }
    if (tabName === 'training') {
        loadPipelineStatus();
        loadPipelineInfo();
        startPipelinePolling();
    } else {
        stopPipelinePolling();
    }
    if (tabName === 'experiments') loadExperimentSummary();
    if (updateLocation) window.history.replaceState(null, '', `#${tabName}`);
}

async function startPipelineStep(stepName) {
    const endpoints = {
        'train_initial': '/api/training/train-initial',
        'auto_label': '/api/training/auto-label',
        'split_dataset': '/api/training/split-dataset',
        'train_final': '/api/training/train-final',
    };
    const stepIds = {
        'train_initial': 1,
        'auto_label': 2,
        'split_dataset': 3,
        'train_final': 4,
    };

    const stepId = stepIds[stepName];
    const btn = document.getElementById(`step${stepId}Btn`);
    const badge = document.getElementById(`step${stepId}Badge`);
    const msgEl = document.getElementById(`step${stepId}Message`);
    const progress = document.getElementById(`step${stepId}Progress`);
    const progressFill = document.getElementById(`step${stepId}ProgressFill`);
    const progressText = document.getElementById(`step${stepId}ProgressText`);

    if (stepName === 'train_final') {
        try {
            const report = await fetch(`${API_BASE}/api/experiments/summary`).then(response => response.json());
            const notices = [];
            if (report.runtime.resolved_device === 'cpu') notices.push('当前没有检测到 CUDA，将使用 CPU，200 轮训练可能耗时很长。');
            if (!report.dataset.explicit_group_count) notices.push('当前尚未设置真实采集分组。');
            if (report.dataset.images < 300) notices.push(`当前仅有 ${report.dataset.images} 张图片。`);
            if (notices.length && !window.confirm(`${notices.join('\n')}\n\n仍要开始正式训练吗？`)) return;
        } catch (_error) {
            if (!window.confirm('无法读取实验检查报告，仍要开始正式训练吗？')) return;
        }
    }

    btn.disabled = true;
    badge.textContent = '运行中';
    badge.className = 'step-badge step-running';
    msgEl.textContent = '正在启动...';
    progress.style.display = 'flex';
    progressFill.style.width = '0%';
    progressText.textContent = '0%';

    try {
        const res = await fetch(`${API_BASE}${endpoints[stepName]}`, { method: 'POST' });
        if (!res.ok) {
            const errData = await res.json();
            throw new Error(errData.detail || '启动失败');
        }
        showToast('任务已启动，请等待完成', 'success');
        // 立即刷新状态，不用等轮询
        await loadPipelineStatus();
        await loadPipelineInfo();
    } catch (err) {
        badge.textContent = '失败';
        badge.className = 'step-badge step-failed';
        msgEl.textContent = '启动失败: ' + err.message;
        btn.disabled = false;
        showToast('启动失败: ' + err.message, 'error');
    }
}

function startPipelinePolling() {
    if (pipelinePollInterval) return;
    loadPipelineInfo();
    pipelinePollInterval = setInterval(() => {
        loadPipelineStatus();
        loadPipelineInfo();
    }, 3000);
}

function stopPipelinePolling() {
    if (pipelinePollInterval) {
        clearInterval(pipelinePollInterval);
        pipelinePollInterval = null;
    }
}

async function loadPipelineInfo() {
    try {
        const res = await fetch(`${API_BASE}/api/training/pipeline-info`);
        const info = await res.json();
        let html = `<div class="pipeline-info-grid">`;
        html += `<div><strong>类别数:</strong> ${info.num_classes}</div>`;
        html += `<div><strong>类别:</strong> ${Object.values(info.classes).join(', ')}</div>`;
        html += `<div><strong>配置:</strong> 训练集 ${Math.round(info.pipeline_config.train_ratio*100)}% / 验证集 ${Math.round(info.pipeline_config.val_ratio*100)}% / 测试集 ${Math.round((1-info.pipeline_config.train_ratio-info.pipeline_config.val_ratio)*100)}%</div>`;
        html += `<div><strong>信度阈值:</strong> ${info.pipeline_config.auto_label_confidence}</div>`;
        html += `</div>`;
        html += `<hr class="pipeline-divider">`;
        html += `<div class="pipeline-stats-grid">`;
        html += `<div class="pipeline-stat-card"><div class="pipeline-stat-value">${info.data_overview.manual_annotated}</div><div class="pipeline-stat-label">手动标注</div></div>`;
        html += `<div class="pipeline-stat-card"><div class="pipeline-stat-value">${info.data_overview.raw_unlabeled}</div><div class="pipeline-stat-label">待标注原始</div></div>`;
        html += `<div class="pipeline-stat-card"><div class="pipeline-stat-value">${info.data_overview.reserve_images ?? 0}</div><div class="pipeline-stat-label">备用图片</div></div>`;
        if (info.models.final_model_exists) {
            html += `<div class="pipeline-stat-card stat-success"><div class="pipeline-stat-value">&#10003;</div><div class="pipeline-stat-label">最终模型就绪</div></div>`;
        } else if (info.models.initial_model_exists) {
            html += `<div class="pipeline-stat-card stat-info"><div class="pipeline-stat-value">&#9679;</div><div class="pipeline-stat-label">初版模型就绪</div></div>`;
        } else {
            html += `<div class="pipeline-stat-card stat-error"><div class="pipeline-stat-value">-</div><div class="pipeline-stat-label">无模型</div></div>`;
        }
        if (info.models.quality_detail && info.models.quality_status !== 'unknown') {
            html += `<div class="pipeline-stat-card stat-info" style="grid-column: 1 / -1; margin-top: 10px;">
                <div class="pipeline-stat-label" style="font-size: 0.9em; text-align: left; padding: 5px;">
                    <strong>模型精度报告:</strong> ${info.models.quality_detail}
                </div>
            </div>`;
        }
        html += `</div>`;
        document.getElementById('pipelineStats').innerHTML = html;
    } catch (err) {
        document.getElementById('pipelineStats').innerHTML = `<span class="msg-error">加载失败: ${err.message}</span>`;
    }
}

async function loadPipelineStatus() {
    try {
        const res = await fetch(`${API_BASE}/api/training/status`);
        const data = await res.json();

        const stepKeys = ['initial_train', 'auto_label', 'split_dataset', 'final_train'];
        const stepIds = [1, 2, 3, 4];

        let anyRunning = false;
        for (let i = 0; i < stepKeys.length; i++) {
            const key = stepKeys[i];
            const sid = stepIds[i];
            const status = data.pipeline[key];
            const badge = document.getElementById(`step${sid}Badge`);
            const btn = document.getElementById(`step${sid}Btn`);
            const msgEl = document.getElementById(`step${sid}Message`);
            const progress = document.getElementById(`step${sid}Progress`);
            const progressFill = document.getElementById(`step${sid}ProgressFill`);
            const progressText = document.getElementById(`step${sid}ProgressText`);

            if (status.state === 'running' || status.state === 'queued') {
                anyRunning = true;
                badge.textContent = status.state === 'queued' ? '启动中' : '运行中';
                badge.className = 'step-badge step-running';
                progress.style.display = 'flex';
                progressFill.style.width = `${status.progress}%`;
                progressText.textContent = `${status.progress}%`;
                msgEl.textContent = status.message || '运行中...';
                btn.disabled = true;
            } else if (status.state === 'completed') {
                badge.textContent = '已完成';
                badge.className = 'step-badge step-completed';
                progress.style.display = 'flex';
                progressFill.style.width = '100%';
                progressText.textContent = '100%';
                msgEl.textContent = status.message || '完成';
                btn.disabled = false;
            } else if (status.state === 'failed' || status.state === 'cancelled') {
                badge.textContent = status.state === 'cancelled' ? '已取消' : '失败';
                badge.className = 'step-badge step-failed';
                progress.style.display = 'flex';
                progressFill.style.width = '100%';
                progressFill.style.background = '#ef4444';
                progressText.textContent = status.state === 'cancelled' ? '取消' : '失败';
                msgEl.textContent = status.message || badge.textContent;
                msgEl.style.color = '#dc2626';
                btn.disabled = false;
            } else {
                badge.textContent = '待执行';
                badge.className = 'step-badge step-pending';
                progress.style.display = 'none';
                msgEl.textContent = '';
                btn.disabled = false;
            }
        }

        if (!anyRunning) {
            loadPipelineInfo();
        }
    } catch (err) {
        // Ignore polling errors silently
    }
}

async function uploadRawImages() {
    const input = document.getElementById('rawImageInput');
    const resultEl = document.getElementById('rawUploadResult');

    if (!input.files || input.files.length === 0) {
        resultEl.innerHTML = '<span class="msg-error">请选择图片</span>';
        return;
    }

    const formData = new FormData();
    for (const file of input.files) {
        formData.append('files', file);
    }

    resultEl.innerHTML = '<span class="msg-muted">上传中...</span>';
    try {
        const res = await fetch(`${API_BASE}/api/training/upload-raw`, { method: 'POST', body: formData });
        const data = await res.json();
        resultEl.innerHTML = `<span class="msg-success">${data.message}</span>`;
        input.value = '';
        loadPipelineInfo();
    } catch (err) {
        resultEl.innerHTML = `<span class="msg-error">上传失败: ${err.message}</span>`;
    }
}

/**
 * 一键打开 LabelImg（通过后端启动）
 */
async function openLabelImg() {
    const statusEl = document.getElementById('labelImgStatus');
    if (!statusEl) {
        console.error('[LabelImg] labelImgStatus element not found');
        alert('系统错误：找不到状态元素');
        return;
    }
    statusEl.textContent = '正在启动 LabelImg...';
    statusEl.style.color = '#6b7280';
    try {
        const data = await request(`${API_BASE}/api/training/open-labelimg`, { method: 'POST' });
        if (data.success) {
            statusEl.textContent = '✓ LabelImg 已启动，请在弹出的 LabelImg 窗口中进行标注';
            statusEl.style.color = '#059669';
            showToast('LabelImg 已启动，请在弹出的窗口中标注', 'success');
        } else {
            statusEl.textContent = '✗ ' + (data.message || '启动失败');
            statusEl.style.color = '#dc2626';
            showToast(data.message || 'LabelImg 启动失败', 'error');
        }
    } catch (err) {
        console.error('[LabelImg] Error:', err);
        statusEl.textContent = '✗ 启动失败: ' + err.message;
        statusEl.style.color = '#dc2626';
        showToast('LabelImg 启动失败: ' + err.message, 'error');
    }
}

/**
 * 同步 LabelImg 标注数据到系统
 */
async function syncLabelImgAnnotations() {
    const statusEl = document.getElementById('labelImgStatus');
    statusEl.textContent = '正在同步 LabelImg 标注...';
    statusEl.style.color = '#6b7280';
    try {
        const res = await fetch(`${API_BASE}/api/training/sync-labelimg`, { method: 'POST' });
        const data = await res.json();
        if (data.success) {
            statusEl.textContent = `✓ 同步完成: ${data.synced_count} 张标注已导入`;
            statusEl.style.color = '#059669';
            showToast(`成功同步 ${data.synced_count} 张标注`, 'success');
            // 刷新图片列表和标注
            await loadImageList();
            if (annotationState.currentImageId) {
                await loadAnnotationsForImage(annotationState.currentImageId);
            }
        } else {
            statusEl.textContent = '✗ ' + (data.message || '同步失败');
            statusEl.style.color = '#dc2626';
            showToast('同步失败: ' + (data.message || '未知错误'), 'error');
        }
    } catch (err) {
        statusEl.textContent = '✗ 同步失败: ' + err.message;
        statusEl.style.color = '#dc2626';
        showToast('同步失败: ' + err.message, 'error');
    }
}

/**
 * 上传图片到 LabelImg 目录
 */
async function uploadToLabelImg() {
    const input = document.createElement('input');
    input.type = 'file';
    input.accept = 'image/*';
    input.multiple = true;
    input.onchange = async (event) => {
        const files = event.target.files;
        if (!files || files.length === 0) return;

        const statusEl = document.getElementById('labelImgStatus');
        statusEl.textContent = `正在上传 ${files.length} 张图片到 LabelImg...`;
        statusEl.style.color = '#6b7280';

        const formData = new FormData();
        for (let i = 0; i < files.length; i++) {
            formData.append('files', files[i]);
        }

        try {
            const res = await fetch(`${API_BASE}/api/training/upload-to-labelimg`, {
                method: 'POST',
                body: formData,
            });
            const data = await res.json();
            if (data.success) {
                statusEl.textContent = `✓ 上传完成: ${data.uploaded_count} 张图片`;
                statusEl.style.color = '#059669';
                showToast(`成功上传 ${data.uploaded_count} 张图片到 LabelImg`, 'success');
            } else {
                statusEl.textContent = '✗ ' + (data.message || '上传失败');
                statusEl.style.color = '#dc2626';
                showToast('上传失败: ' + (data.message || '未知错误'), 'error');
            }
        } catch (err) {
            statusEl.textContent = '✗ 上传失败: ' + err.message;
            statusEl.style.color = '#dc2626';
            showToast('上传失败: ' + err.message, 'error');
        }
    };
    input.click();
}
