let experimentLoaded = false;

function experimentEscape(value) {
    return String(value ?? '')
        .replaceAll('&', '&amp;')
        .replaceAll('<', '&lt;')
        .replaceAll('>', '&gt;')
        .replaceAll('"', '&quot;')
        .replaceAll("'", '&#039;');
}

function metricText(metric) {
    return metric && Number.isFinite(metric.value)
        ? `${(metric.value * 100).toFixed(1)}% <small>第 ${metric.epoch} 轮</small>`
        : '—';
}

function renderExperimentSummary(summary) {
    const dataset = summary.dataset;
    const initial = summary.runs.find(run => run.id === 'initial_model');
    const finalRun = summary.runs.find(run => run.id === 'pear_final');
    const bestRun = finalRun?.status === 'completed' ? finalRun : initial;
    const statusLabels = { completed: '已完成', incomplete: '未完成', missing: '无结果' };

    const recommendations = summary.recommendations.map(item => `
        <div class="experiment-alert experiment-alert-${experimentEscape(item.level)}">
            <strong>${experimentEscape(item.title)}</strong>
            <span>${experimentEscape(item.detail)}</span>
        </div>`).join('');

    const classRows = dataset.classes.map(item => `
        <div class="class-distribution-row">
            <div class="class-distribution-meta">
                <strong>${experimentEscape(item.name)}</strong>
                <span>${item.count} 个 · ${item.percentage}%</span>
            </div>
            <div class="distribution-track"><span class="class-bar-${item.id}" style="width:${item.percentage}%"></span></div>
            <div class="class-split-detail">训练 ${item.splits.train ?? 0} / 验证 ${item.splits.val ?? 0} / 测试 ${item.splits.test ?? 0}</div>
        </div>`).join('');

    const runRows = summary.runs.map(run => `
        <tr>
            <td><strong>${experimentEscape(run.label)}</strong><small>${experimentEscape(statusLabels[run.status] || run.status)}</small></td>
            <td>${run.completed_epochs} / ${run.target_epochs}</td>
            <td>${metricText(run.best.precision)}</td>
            <td>${metricText(run.best.recall)}</td>
            <td>${metricText(run.best.map50)}</td>
            <td>${metricText(run.best.map50_95)}</td>
            <td>${run.best_weight_mb ? `${run.best_weight_mb} MB` : '—'}</td>
        </tr>`).join('');

    const artifacts = summary.runs.flatMap(run => run.artifacts.map(artifact => ({ ...artifact, runLabel: run.label })));
    const artifactCards = artifacts.length ? artifacts.map(artifact => `
        <a class="artifact-card" href="${experimentEscape(artifact.url)}" target="_blank" rel="noopener">
            <img src="${experimentEscape(artifact.url)}" alt="${experimentEscape(artifact.label)}" loading="lazy">
            <span><strong>${experimentEscape(artifact.label)}</strong><small>${experimentEscape(artifact.runLabel)}</small></span>
        </a>`).join('') : '<div class="experiment-empty">完成训练后将在这里显示曲线图。</div>';

    const runtime = summary.runtime;
    document.getElementById('experimentContent').innerHTML = `
        <div class="experiment-kpi-grid">
            <div class="experiment-kpi"><span>数据图片</span><strong>${dataset.images}</strong><small>训练 / 验证 / 测试</small></div>
            <div class="experiment-kpi"><span>标注目标</span><strong>${dataset.objects}</strong><small>共 ${dataset.classes.length} 个类别</small></div>
            <div class="experiment-kpi"><span>最佳 mAP50</span><strong>${bestRun?.best.map50 ? (bestRun.best.map50.value * 100).toFixed(1) + '%' : '—'}</strong><small>${experimentEscape(bestRun?.label || '暂无模型')}</small></div>
            <div class="experiment-kpi"><span>训练环境</span><strong class="runtime-value">${experimentEscape(runtime.device_label)}</strong><small>${experimentEscape(runtime.gpu_name || `自动批次 ${runtime.final_batch}`)}</small></div>
        </div>

        <section class="card experiment-section">
            <div class="experiment-section-head"><div><span>QUALITY CHECK</span><h2>论文数据检查</h2></div><small>生成于 ${experimentEscape(summary.generated_at.replace('T', ' '))}</small></div>
            <div class="experiment-alert-grid">${recommendations || '<div class="experiment-alert experiment-alert-success"><strong>检查通过</strong><span>暂未发现明显问题。</span></div>'}</div>
        </section>

        <div class="experiment-two-column">
            <section class="card experiment-section">
                <div class="experiment-section-head"><div><span>DATASET</span><h2>类别分布</h2></div><small>${dataset.explicit_group_count} 个生效采集组${dataset.configured_group_mappings ? ` · ${dataset.configured_group_mappings} 条映射` : ''}</small></div>
                <div class="class-distribution">${classRows}</div>
            </section>
            <section class="card experiment-section">
                <div class="experiment-section-head"><div><span>SPLITS</span><h2>数据集划分</h2></div><small>70% / 20% / 10%</small></div>
                <div class="split-summary">
                    ${['train', 'val', 'test'].map(name => `<div><span>${name.toUpperCase()}</span><strong>${dataset.splits[name]?.images ?? 0}</strong><small>${dataset.splits[name]?.objects ?? 0} 个目标</small></div>`).join('')}
                </div>
                <p class="group-note">内容重复 ${dataset.audit?.duplicate_count ?? 0} 张，标注冲突 ${dataset.audit?.conflict_count ?? 0} 组，跨集合采集组 ${dataset.group_leakage.length} 个。</p>
                <div class="group-tools">
                    <a class="btn btn-secondary btn-sm" href="/api/experiments/group-template.csv">下载分组模板</a>
                    <label class="btn btn-secondary btn-sm group-import-btn">导入分组文件<input type="file" accept=".csv,.json" onchange="importDatasetGroups(this)"></label>
                </div>
            </section>
        </div>

        <section class="card experiment-section">
            <div class="experiment-section-head"><div><span>MODEL BENCHMARK</span><h2>模型指标对比</h2></div><small>取各指标最佳 epoch</small></div>
            <div class="experiment-table-wrap"><table class="experiment-table">
                <thead><tr><th>模型</th><th>训练轮次</th><th>Precision</th><th>Recall</th><th>mAP50</th><th>mAP50-95</th><th>权重大小</th></tr></thead>
                <tbody>${runRows}</tbody>
            </table></div>
            ${finalRun?.status === 'incomplete' ? `<div class="incomplete-note">正式模型仅完成 ${finalRun.completed_epochs}/${finalRun.target_epochs} 轮，页面不会把它作为最终论文指标。</div>` : ''}
        </section>

        <section class="card experiment-section">
            <div class="experiment-section-head"><div><span>VISUAL EVIDENCE</span><h2>训练曲线与混淆矩阵</h2></div><small>点击图片查看原图</small></div>
            <div class="artifact-grid">${artifactCards}</div>
        </section>`;
}

async function loadExperimentSummary(force = false) {
    if (experimentLoaded && !force) return;
    const content = document.getElementById('experimentContent');
    if (!content) return;
    content.innerHTML = '<div class="card experiment-loading">正在汇总实验数据...</div>';
    try {
        const response = await fetch(`${API_BASE}/api/experiments/summary`);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        renderExperimentSummary(await response.json());
        experimentLoaded = true;
    } catch (error) {
        content.innerHTML = `<div class="card experiment-loading experiment-load-error">实验报告加载失败：${experimentEscape(error.message)}</div>`;
    }
}

async function importDatasetGroups(input) {
    const file = input.files?.[0];
    if (!file) return;
    try {
        const text = await file.text();
        let groups = {};
        if (file.name.toLowerCase().endsWith('.json')) {
            const parsed = JSON.parse(text);
            groups = parsed.groups || parsed;
        } else {
            const lines = text.replace(/^\uFEFF/, '').split(/\r?\n/).filter(line => line.trim());
            for (const line of lines.slice(1)) {
                const cells = line.split(',').map(cell => cell.trim().replace(/^"|"$/g, ''));
                if (cells[0] && cells[1]) groups[cells[0]] = cells[1];
            }
        }
        if (!groups || Object.keys(groups).length === 0) throw new Error('文件中没有填写 group_id');
        const response = await fetch(`${API_BASE}/api/training/dataset-groups`, {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ groups }),
        });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const result = await response.json();
        showToast(`已导入 ${result.group_mapping_count} 条采集分组，请重新执行数据集划分`, 'success');
        experimentLoaded = false;
        await loadExperimentSummary(true);
    } catch (error) {
        showToast(`分组导入失败：${error.message}`, 'error');
    } finally {
        input.value = '';
    }
}
