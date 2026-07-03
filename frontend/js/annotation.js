// ================================================================
//  Tab2: 数据标注功能
// ================================================================

// 标注系统状态
const annotationState = {
    imageList: [],               // 图片列表
    currentImageId: null,        // 当前选中的图片ID
    currentImageIndex: 0,        // 当前图片在列表中的索引
    currentImageObj: null,       // 当前图片的 Image 对象
    currentImageInfo: null,      // 当前图片信息
    annotations: [],             // 当前图片的标注列表
    selectedAnnotationId: null,  // 选中的标注ID
    undoStack: [],               // 撤销栈
    // 筛选
    filterMode: 'unannotated',   // all | unannotated | annotated | training | rejected
    sourceFilter: 'all',         // all | reserve | raw | upload | history
    filteredIndices: null,       // 筛选后的索引列表（null=全部）
    // Canvas 交互状态
    interactionMode: 'idle',     // idle | drawing | moving | resizing
    drawStart: null,             // 画框起始点
    tempBox: null,               // 临时画框
    pendingBox: null,            // 等待选择类别的框
    dragOffset: null,            // 拖拽偏移
    resizeHandle: null,          // 调整手柄索引
    // Canvas 缩放信息
    canvasScale: 1,
    canvasBaseScale: 1,
    canvasZoom: 1,
    canvasPanX: 0,
    canvasPanY: 0,
    canvasOffsetX: 0,
    canvasOffsetY: 0,
    // 平移拖拽
    isPanning: false,
    panStartX: 0,
    panStartY: 0,
    panOrigX: 0,
    panOrigY: 0,
};

const HANDLE_SIZE = 8;  // 调整手柄大小

let currentImagePage = 1;
let totalImagePages = 1;
let currentPageSize = 300;  // 单张模式下加载更多
let totalImageCount = 0;

async function loadImageList() {
    try {
        const previousImageId = annotationState.currentImageId;
        // 后端限制 page_size ≤ 100，大图片集需要分页加载
        annotationState.imageList = [];  // 先清空避免重复叠加
        let allImages = [];
        let page = 1;
        while (true) {
            const result = await getImageList(page, 100);
            const items = result.images || result.items || result || [];
            allImages = allImages.concat(items);
            const total = result.total || 0;
            if (allImages.length >= total || items.length < 100) break;
            page++;
        }
        // 按 image_id 去重
        const seen = new Set();
        allImages = allImages.filter(img => {
            const id = img.image_id || img.id;
            if (seen.has(id)) return false;
            seen.add(id);
            return true;
        });
        annotationState.imageList = allImages;
        totalImageCount = allImages.length;
        updateQueueStats();
        rebuildAnnotationFilters(previousImageId);
        renderImageViewer();
    } catch (error) {
        console.error('加载图片列表失败:', error);
        annotationState.imageList = [];
        renderImageViewer();
    }
}

function isImageAnnotated(image) {
    return image.annotation_count > 0 || image.annotated;
}

function matchesWorkflowFilter(image) {
    const rejected = image.review_decision === 'rejected';
    if (annotationState.filterMode === 'unannotated') return !rejected && !isImageAnnotated(image) && !image.in_training_set;
    if (annotationState.filterMode === 'annotated') return isImageAnnotated(image) && !image.in_training_set;
    if (annotationState.filterMode === 'training') return image.in_training_set;
    if (annotationState.filterMode === 'rejected') return rejected && !image.in_training_set;
    return true;
}

function rebuildAnnotationFilters(preferredImageId = null) {
    annotationState.filteredIndices = [];
    annotationState.imageList.forEach((image, index) => {
        const sourceMatches = annotationState.sourceFilter === 'all' || image.source === annotationState.sourceFilter;
        if (sourceMatches && matchesWorkflowFilter(image)) annotationState.filteredIndices.push(index);
    });

    const preferredIndex = preferredImageId
        ? annotationState.imageList.findIndex(image => image.image_id === preferredImageId)
        : -1;
    annotationState.currentImageIndex = annotationState.filteredIndices.includes(preferredIndex)
        ? preferredIndex
        : (annotationState.filteredIndices[0] ?? 0);

    document.querySelectorAll('#annotationFilterTabs button').forEach(button => {
        button.classList.toggle('active', button.dataset.filter === annotationState.filterMode);
    });
}

function updateQueueStats() {
    const pending = annotationState.imageList.filter(image => image.review_decision !== 'rejected' && !isImageAnnotated(image) && !image.in_training_set).length;
    const annotated = annotationState.imageList.filter(image => image.review_decision !== 'rejected' && isImageAnnotated(image) && !image.in_training_set).length;
    const training = annotationState.imageList.filter(image => image.in_training_set).length;
    const rejected = annotationState.imageList.filter(image => image.review_decision === 'rejected' && !image.in_training_set).length;
    const values = {
        queuePendingCount: pending,
        queueAnnotatedCount: annotated,
        queueTrainingCount: training,
        queueRejectedCount: rejected,
    };
    Object.entries(values).forEach(([id, value]) => {
        const element = document.getElementById(id);
        if (element) element.textContent = value;
    });
}

function sourceLabel(source) {
    return {
        reserve: '网络候选',
        raw: '本地原图',
        upload: '手动上传',
        history: '历史图片',
    }[source] || '其他来源';
}

function renderViewerMetadata(image) {
    const filename = document.getElementById('viewerFilename');
    const tags = document.getElementById('viewerWorkflowTags');
    if (filename) filename.textContent = image?.filename || '未选择图片';
    if (!tags) return;
    tags.replaceChildren();
    if (!image) return;
    const entries = [
        [sourceLabel(image.source), `source-${image.source || 'history'}`],
        [image.in_training_set ? '已入人工训练库' : (image.review_decision === 'rejected' ? '已淘汰' : (isImageAnnotated(image) ? '已标注未入库' : '待标注')), image.in_training_set ? 'status-training' : (image.review_decision === 'rejected' ? 'status-rejected' : (isImageAnnotated(image) ? 'status-annotated' : 'status-pending'))],
    ];
    if (image.dataset_split) entries.push([image.dataset_split.toUpperCase(), `split-${image.dataset_split}`]);
    if (image.source_license) entries.push([image.source_license, 'source-license']);
    for (const [label, className] of entries) {
        const tag = document.createElement('span');
        tag.className = className;
        tag.textContent = label;
        tags.appendChild(tag);
    }
    if (image.source_url) {
        const link = document.createElement('a');
        link.href = image.source_url;
        link.target = '_blank';
        link.rel = 'noopener';
        link.textContent = '查看来源';
        tags.appendChild(link);
    }
    const rejectButton = document.getElementById('rejectImageBtn');
    if (rejectButton) {
        rejectButton.disabled = Boolean(image.in_training_set);
        rejectButton.textContent = image.review_decision === 'rejected' ? '恢复候选' : '淘汰图片';
        rejectButton.title = image.in_training_set ? '已入人工训练库的图片不能在此淘汰' : '不删除原始文件，只从待标注队列移出';
    }
}

/**
 * 渲染单张图片预览器
 */
function renderImageViewer() {
    const viewer = document.getElementById('singleImageViewer');
    const img = document.getElementById('viewerImage');
    const empty = document.getElementById('viewerEmpty');
    const badge = document.getElementById('viewerBadge');
    const counter = document.getElementById('viewerCounter');
    const progress = document.getElementById('viewerProgress');
    const prevBtn = document.getElementById('viewerPrevBtn');
    const nextBtn = document.getElementById('viewerNextBtn');

    const filteredTotal = getFilteredTotal();
    if (!annotationState.imageList.length || filteredTotal === 0) {
        img.style.display = 'none';
        empty.style.display = '';
        const emptyText = empty.querySelector('.text');
        if (emptyText) {
            emptyText.textContent = !annotationState.imageList.length
                ? '暂无图片，请上传或导入'
                : (annotationState.filterMode === 'unannotated' ? '当前没有待标注图片' : '当前筛选条件下没有图片');
        }
        if (badge) badge.style.display = 'none';
        prevBtn.disabled = true;
        nextBtn.disabled = true;
        counter.textContent = '第 0/0 张';
        if (progress) progress.textContent = `${annotationState.imageList.length} 张总计`;
        renderViewerMetadata(null);
        const rejectButton = document.getElementById('rejectImageBtn');
        if (rejectButton) rejectButton.disabled = true;
        return;
    }

    // 计算已标注数量
    const annotatedCount = annotationState.imageList.filter(
        img => img.annotation_count > 0 || img.annotated
    ).length;

    // 筛选模式
    const filterMode = annotationState.filterMode || 'all';
    // currentImageIndex 存的是全量列表中的索引，转换为显示序号
    const realIdx = annotationState.currentImageIndex || 0;
    const displayIdx = annotationState.filteredIndices
        ? annotationState.filteredIndices.indexOf(realIdx)
        : realIdx;
    const effectiveIdx = displayIdx >= 0 ? displayIdx : 0;

    const cur = annotationState.imageList[realIdx];
    if (!cur) {
        annotationState.currentImageIndex = 0;
        renderImageViewer();
        return;
    }
    const thumbUrl = getImageUrl(cur.image_id);

    // 显示图片
    img.style.display = '';
    img.src = thumbUrl;
    img.alt = cur.filename || '未命名';
    empty.style.display = 'none';
    renderViewerMetadata(cur);

    // 已标注标记
    const isAnnotated = isImageAnnotated(cur);
    if (cur.review_decision === 'rejected' && !cur.in_training_set) {
        badge.style.display = '';
        badge.textContent = '已淘汰';
        badge.className = 'viewer-badge rejected';
    } else if (isAnnotated) {
        badge.style.display = '';
        badge.textContent = cur.in_training_set
            ? `已划分至 ${cur.dataset_split || '数据集'} · ${cur.annotation_count || 0} 框`
            : `已标注 · ${cur.annotation_count || 0} 框`;
        badge.className = 'viewer-badge annotated';
    } else {
        badge.style.display = '';
        badge.textContent = '待标注';
        badge.className = 'viewer-badge';
    }

    // 导航按钮（在筛选列表中判断）
    const maxIdx = filteredTotal - 1;
    prevBtn.disabled = effectiveIdx <= 0;
    nextBtn.disabled = effectiveIdx >= maxIdx;

    // 计数器 + 筛选标签
    counter.textContent = `第 ${effectiveIdx + 1}/${filteredTotal} 张 ▾`;
    const filterLabel = {
        unannotated: '待标注', annotated: '已标注未入库', training: '已划分', rejected: '已淘汰', all: '全部',
    }[filterMode];
    progress.textContent = `${filterLabel} ${filteredTotal} · 已标注 ${annotatedCount}`;

    // 更新跳转输入框的最大值
    const jumpInput = document.getElementById('viewerJumpInput');
    if (jumpInput) jumpInput.max = filteredTotal;

    checkDedupBtn();

    // 自动选中当前图片进行标注
    if (annotationState.currentImageId !== cur.image_id) {
        selectImage(cur.image_id, null);
    }
}

/**
 * 导航到上一张/下一张
 */
function navigateImage(dir) {
    const realIdx = annotationState.currentImageIndex || 0;
    let newIdx;
    if (annotationState.filteredIndices) {
        const pos = annotationState.filteredIndices.indexOf(realIdx);
        if (pos < 0) { newIdx = annotationState.filteredIndices[0]; }
        else {
            const newPos = pos + dir;
            if (newPos < 0 || newPos >= annotationState.filteredIndices.length) return;
            newIdx = annotationState.filteredIndices[newPos];
        }
    } else {
        newIdx = realIdx + dir;
        if (newIdx < 0 || newIdx >= annotationState.imageList.length) return;
    }

    // 如果当前有未保存的标注，先自动保存
    if (annotationState.annotations.length > 0) {
        saveCurrentAnnotations(true);
    }

    annotationState.currentImageIndex = newIdx;
    renderImageViewer();
}

/**
 * 键盘导航
 */
document.addEventListener('keydown', function (e) {
    if (currentTab !== 'annotation') return;
    // 箭头键导航图片（在非输入框时）
    if (document.activeElement && document.activeElement.tagName === 'INPUT') return;
    if (e.key === 'ArrowLeft') {
        e.preventDefault();
        navigateImage(-1);
    } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        navigateImage(1);
    }
});

/**
 * 从文件夹批量导入图片
 */
async function importFromFolder(folder) {
    if (!confirm(`将从 training/${folder}/images/ 导入所有图片到系统，确定吗？`)) return;
    try {
        const res = await fetch(`${API_BASE}/api/images/import-from-folder?folder=${folder}`, { method: 'POST' });
        const data = await res.json();
        showToast(data.message, 'success');
        await loadImageList();
        await loadFolderStats();
        checkDedupBtn();
    } catch (e) { showToast('导入失败: ' + e.message, 'error'); }
}

async function deduplicateImages() {
    if (!confirm('将按文件名去重，删除重复图片（保留最新一张），确定吗？')) return;
    try {
        const res = await fetch(`${API_BASE}/api/images/deduplicate`, { method: 'POST' });
        const data = await res.json();
        showToast(data.message, 'success');
        await loadImageList();
        checkDedupBtn();
    } catch (e) { showToast('去重失败: ' + e.message, 'error'); }
}

function checkDedupBtn() {
    const btn = document.getElementById('dedupBtn');
    const total = annotationState.imageList.length;
    // Check for duplicates by filename
    const names = annotationState.imageList.map(i => i.filename || '').filter(Boolean);
    const unique = new Set(names);
    const hasDupes = unique.size < names.length;
    if (btn) {
        btn.style.display = hasDupes ? 'inline-flex' : 'none';
        if (hasDupes) btn.textContent = `清理重复 (${names.length - unique.size}张)`;
    }
}

function toggleJumpMenu(e) {
    e.stopPropagation();
    const menu = document.getElementById('jumpMenu');
    const input = document.getElementById('jumpInput');
    const total = getFilteredTotal();
    if (!total) return;
    const isOpen = menu.style.display !== 'none';
    menu.style.display = isOpen ? 'none' : 'flex';
    if (!isOpen) {
        input.max = total;
        input.placeholder = `1-${total}`;
        input.focus();
    }
}

function jumpToImage() {
    const input = document.getElementById('jumpInput');
    const num = parseInt(input.value);
    const idx = getRealIndex(num);
    if (idx < 0) return;
    document.getElementById('jumpMenu').style.display = 'none';
    annotationState.currentImageIndex = idx;
    renderImageViewer();
}

function viewerJumpTo() {
    const input = document.getElementById('viewerJumpInput');
    const num = parseInt(input.value);
    const idx = getRealIndex(num);
    if (idx < 0) return;
    annotationState.currentImageIndex = idx;
    renderImageViewer();
    input.value = '';
}

function getRealIndex(num) {
    const total = getFilteredTotal();
    if (isNaN(num) || num < 1 || num > total) {
        showToast(`请输入 1-${total} 之间的数字`, 'info');
        return -1;
    }
    return annotationState.filteredIndices[num - 1] ?? -1;
}

function applyFilter(mode) {
    annotationState.filterMode = mode;
    rebuildAnnotationFilters();
    renderImageViewer();
}

function applySourceFilter(source) {
    annotationState.sourceFilter = source;
    rebuildAnnotationFilters();
    renderImageViewer();
}

async function toggleRejectCurrentImage() {
    const current = annotationState.imageList[annotationState.currentImageIndex];
    if (!current) return;
    if (current.in_training_set) {
        showToast('该图片已经进入人工训练库，不能直接淘汰', 'info');
        return;
    }
    const restore = current.review_decision === 'rejected';
    if (!restore && !window.confirm('将该图片移出待标注队列吗？原始文件和来源记录会保留。')) return;
    try {
        const endpoint = restore ? 'restore' : 'reject';
        const response = await fetch(`${API_BASE}/api/images/${current.image_id}/${endpoint}`, { method: 'POST' });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        showToast(restore ? '图片已恢复到候选队列' : '图片已标记为淘汰', 'success');
        await loadImageList();
    } catch (error) {
        showToast(`操作失败：${error.message}`, 'error');
    }
}

function getFilteredTotal() {
    return annotationState.filteredIndices?.length ?? 0;
}

// 点击其他地方关闭菜单
document.addEventListener('click', function (e) {
    const jumpMenu = document.getElementById('jumpMenu');
    const jumpCounter = document.getElementById('viewerCounter');
    if (jumpMenu && jumpMenu.style.display !== 'none' && !jumpMenu.contains(e.target) && e.target !== jumpCounter) {
        jumpMenu.style.display = 'none';
    }
});

/**
 * 加载文件夹统计
 */
async function loadFolderStats() {
    try {
        const res = await fetch(`${API_BASE}/api/images/folder-stats`);
        const data = await res.json();
        const el = document.getElementById('folderStats');
        if (el) {
            const parts = [];
            if (data.raw_pending > 0) parts.push(`${data.raw_pending} 张本地待导入`);
            if (data.reserve_pending > 0) parts.push(`${data.reserve_pending} 张网络候选`);
            el.textContent = parts.length > 0 ? '(' + parts.join(', ') + ')' : '';
        }
    } catch (e) { /* ignore */ }
}

/**
 * 批量上传图片
 */
async function batchUploadImages() {
    document.getElementById('batchUploadInput').click();
}

/**
 * 处理批量上传
 */
async function handleBatchUpload(event) {
    const files = event.target.files;
    if (!files || files.length === 0) return;

    try {
        const result = await uploadImages(files);
        showToast(`成功上传 ${files.length} 张图片`, 'success');
        await loadImageList();
    } catch (error) {
        showToast('上传失败: ' + error.message, 'error');
    }
    event.target.value = '';
}

/**
 * 选择图片进行标注
 */
async function selectImage(imageId, thumbEl) {
    // 如果有未保存的标注，先提示
    if (annotationState.currentImageId && annotationState.annotations.length > 0) {
        const autoSave = document.getElementById('autoSaveCheckbox').checked;
        if (autoSave) {
            await saveCurrentAnnotations(true);
        }
    }

    annotationState.currentImageId = imageId;
    annotationState.selectedAnnotationId = null;
    annotationState.undoStack = [];

    // 更新缩略图选中状态
    document.querySelectorAll('.image-thumb').forEach(el => el.classList.remove('selected'));
    if (thumbEl) {
        thumbEl.classList.add('selected');
    }

    // 加载图片
    const loading = document.getElementById('annotationLoading');
    const empty = document.getElementById('annotationEmpty');
    loading.style.display = 'flex';
    empty.style.display = 'none';

    try {
        // 清理旧图片对象
        if (annotationState.currentImageObj) {
            annotationState.currentImageObj.onload = null;
            annotationState.currentImageObj.src = '';
            annotationState.currentImageObj = null;
        }
        // 加载图片对象
        const img = new Image();
        img.onload = () => {
            annotationState.currentImageObj = img;
            loading.style.display = 'none';
            initAnnotationCanvas();
            loadAnnotationsForImage(imageId);
        };
        img.onerror = () => {
            loading.style.display = 'none';
            annotationState.currentImageObj = null;
            annotationState.annotations = [];
            // 不要显示巨大的空状态，只在小预览区显示错误提示
            renderAnnotationCanvas();
            renderAnnotationList();
            const viewerImg = document.getElementById('viewerImage');
            if (viewerImg) {
                viewerImg.style.display = 'none';
            }
            const viewerBadge = document.getElementById('viewerBadge');
            if (viewerBadge) {
                viewerBadge.textContent = '⚠ 加载失败';
                viewerBadge.className = 'viewer-badge';
                viewerBadge.style.display = '';
            }
        };
        img.src = getImageUrl(imageId);

        // 获取图片信息
        const imgInfo = annotationState.imageList.find(i => i.image_id === imageId);
        annotationState.currentImageInfo = imgInfo || { image_id: imageId };
    } catch (error) {
        loading.style.display = 'none';
        showToast('加载图片失败: ' + error.message, 'error');
    }
}

/**
 * 加载图片的标注数据
 */
async function loadAnnotationsForImage(imageId) {
    try {
        const result = await getAnnotations(imageId);
        const annList = result.annotations || result || [];
        const imgW = result.image_width || (annotationState.currentImageObj ? annotationState.currentImageObj.naturalWidth : 640);
        const imgH = result.image_height || (annotationState.currentImageObj ? annotationState.currentImageObj.naturalHeight : 480);

        annotationState.annotations = annList.map(ann => {
            const [xc, yc, nw, nh] = ann.bbox || [0, 0, 0, 0];
            const px = (xc - nw / 2) * imgW;
            const py = (yc - nh / 2) * imgH;
            const pw = nw * imgW;
            const ph = nh * imgH;
            return {
                id: ann.id || generateUUID(),
                class_id: ann.class_id,
                class_name: CLASS_CONFIG[ann.class_id]?.name || 'bud',
                bbox: [px, py, pw, ph],
                color: CLASS_CONFIG[ann.class_id]?.color || '#22c55e'
            };
        });
        renderAnnotationCanvas();
        renderAnnotationList();
    } catch (error) {
        annotationState.annotations = [];
        renderAnnotationCanvas();
        renderAnnotationList();
    }
}

/**
 * 初始化标注 Canvas
 */
function initAnnotationCanvas() {
    const canvas = document.getElementById('annotationCanvas');
    const container = document.getElementById('annotationCanvasContainer');
    const img = annotationState.currentImageObj;

    if (!img) return;

    // 计算基础缩放比例
    const containerW = container.clientWidth - 20;
    const containerH = container.clientHeight - 20;
    const baseScale = Math.min(containerW / img.width, containerH / img.height, 1);

    canvas.width = img.width * baseScale;
    canvas.height = img.height * baseScale;

    annotationState.canvasBaseScale = baseScale;
    annotationState.canvasZoom = 1;
    annotationState.canvasScale = baseScale;
    annotationState.canvasPanX = 0;
    annotationState.canvasPanY = 0;

    document.getElementById('annotationEmpty').style.display = 'none';
    document.getElementById('annotationListContainer').style.display = 'block';
    updateZoomBadge();
}

/**
 * 更新缩放指示器
 */
function updateZoomBadge() {
    const badge = document.getElementById('zoomBadge');
    if (badge) {
        const pct = Math.round(annotationState.canvasZoom * 100);
        badge.textContent = pct + '%';
        badge.style.display = pct === 100 ? 'none' : 'block';
    }
}

/**
 * 缩放 Canvas
 */
function applyCanvasZoom(newZoom, cx, cy) {
    const oldZoom = annotationState.canvasZoom;
    if (newZoom === oldZoom) return;

    const canvas = document.getElementById('annotationCanvas');
    const img = annotationState.currentImageObj;
    if (!img || !canvas) return;

    const newW = img.width * annotationState.canvasBaseScale * newZoom;
    const newH = img.height * annotationState.canvasBaseScale * newZoom;

    // Keep the point under (cx, cy) stable
    const ratio = newZoom / oldZoom;
    annotationState.canvasPanX = cx - ratio * (cx - annotationState.canvasPanX);
    annotationState.canvasPanY = cy - ratio * (cy - annotationState.canvasPanY);

    annotationState.canvasZoom = newZoom;
    annotationState.canvasScale = annotationState.canvasBaseScale * newZoom;

    canvas.width = newW;
    canvas.height = newH;

    renderAnnotationCanvas();
    updateZoomBadge();
}

/**
 * 渲染标注 Canvas
 */
function renderAnnotationCanvas() {
    const canvas = document.getElementById('annotationCanvas');
    const ctx = canvas.getContext('2d');
    const img = annotationState.currentImageObj;
    if (!img) return;

    const scale = annotationState.canvasScale;
    const px = annotationState.canvasPanX || 0;
    const py = annotationState.canvasPanY || 0;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Apply pan offset via transform
    ctx.save();
    ctx.translate(-px, -py);
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    ctx.restore();

    // 绘制所有标注框
    annotationState.annotations.forEach(ann => {
        const isSelected = ann.id === annotationState.selectedAnnotationId;
        drawAnnotationBox(ctx, ann, scale, isSelected);
    });

    // 绘制临时画框
    if (annotationState.tempBox) {
        const tb = annotationState.tempBox;
        const currentClassId = parseInt(document.getElementById('currentClassSelect').value);
        const config = CLASS_CONFIG[currentClassId];
        ctx.strokeStyle = config.color;
        ctx.lineWidth = 2;
        ctx.setLineDash([5, 5]);
        ctx.strokeRect(tb.x * scale - px, tb.y * scale - py, tb.w * scale, tb.h * scale);
        ctx.setLineDash([]);
    }
}

/**
 * 绘制单个标注框
 */
function drawAnnotationBox(ctx, ann, scale, isSelected) {
    const config = CLASS_CONFIG[ann.class_id] || CLASS_CONFIG[0];
    const [x, y, w, h] = ann.bbox;
    const px = annotationState.canvasPanX || 0;
    const py = annotationState.canvasPanY || 0;

    const bx = x * scale - px;
    const by = y * scale - py;
    const bw = w * scale;
    const bh = h * scale;

    // 绘制边框
    ctx.strokeStyle = config.color;
    ctx.lineWidth = isSelected ? 3 : 2;
    ctx.strokeRect(bx, by, bw, bh);

    // 选中时绘制半透明填充
    if (isSelected) {
        ctx.fillStyle = config.color + '20';
        ctx.fillRect(bx, by, bw, bh);
    }

    // 绘制标签
    const label = config.label;
    ctx.font = 'bold 12px sans-serif';
    const textW = ctx.measureText(label).width + 8;
    const labelH = 18;
    ctx.fillStyle = config.color;
    ctx.fillRect(bx, by - labelH, textW, labelH);
    ctx.fillStyle = '#fff';
    ctx.fillText(label, bx + 4, by - 5);

    // 选中时绘制8个调整手柄
    if (isSelected) {
        drawResizeHandles(ctx, ann.bbox, scale);
    }
}

/**
 * 绘制8个调整手柄
 */
function drawResizeHandles(ctx, bbox, scale) {
    const [x, y, w, h] = bbox;
    const handles = getHandlePositions(bbox, scale);

    handles.forEach(handle => {
        ctx.fillStyle = '#fff';
        ctx.strokeStyle = '#166534';
        ctx.lineWidth = 2;
        ctx.fillRect(handle.x - HANDLE_SIZE / 2, handle.y - HANDLE_SIZE / 2,
                     HANDLE_SIZE, HANDLE_SIZE);
        ctx.strokeRect(handle.x - HANDLE_SIZE / 2, handle.y - HANDLE_SIZE / 2,
                      HANDLE_SIZE, HANDLE_SIZE);
    });
}

/**
 * 获取8个手柄的位置（Canvas 坐标）
 */
function getHandlePositions(bbox, scale) {
    const [x, y, w, h] = bbox;
    const px = annotationState.canvasPanX || 0;
    const py = annotationState.canvasPanY || 0;
    const cx = x + w / 2;
    const cy = y + h / 2;
    return [
        { x: x * scale - px, y: y * scale - py, cursor: 'nw-resize', type: 'tl' },
        { x: cx * scale - px, y: y * scale - py, cursor: 'n-resize', type: 'tc' },
        { x: (x + w) * scale - px, y: y * scale - py, cursor: 'ne-resize', type: 'tr' },
        { x: (x + w) * scale - px, y: cy * scale - py, cursor: 'e-resize', type: 'mr' },
        { x: (x + w) * scale - px, y: (y + h) * scale - py, cursor: 'se-resize', type: 'br' },
        { x: cx * scale - px, y: (y + h) * scale - py, cursor: 's-resize', type: 'bc' },
        { x: x * scale - px, y: (y + h) * scale - py, cursor: 'sw-resize', type: 'bl' },
        { x: x * scale - px, y: cy * scale - py, cursor: 'w-resize', type: 'ml' }
    ];
}

// ==================== Canvas 鼠标交互 ====================

const annoCanvas = document.getElementById('annotationCanvas');

/**
 * Canvas 坐标转图片坐标
 */
function canvasToImage(canvasX, canvasY) {
    const scale = annotationState.canvasScale;
    const px = annotationState.canvasPanX || 0;
    const py = annotationState.canvasPanY || 0;
    return {
        x: (canvasX + px) / scale,
        y: (canvasY + py) / scale
    };
}

/**
 * 获取鼠标在 Canvas 上的坐标
 */
function getCanvasMousePos(e) {
    const rect = annoCanvas.getBoundingClientRect();
    // Canvas 像素尺寸可能大于 CSS 显示尺寸（缩放后），需换算
    const scaleX = annoCanvas.width / rect.width;
    const scaleY = annoCanvas.height / rect.height;
    return {
        x: (e.clientX - rect.left) * scaleX,
        y: (e.clientY - rect.top) * scaleY
    };
}

/**
 * 检测点击了哪个手柄
 */
function hitTestHandle(canvasX, canvasY) {
    if (!annotationState.selectedAnnotationId) return null;
    const ann = annotationState.annotations.find(a => a.id === annotationState.selectedAnnotationId);
    if (!ann) return null;

    const scale = annotationState.canvasScale;
    const handles = getHandlePositions(ann.bbox, scale);

    for (let i = 0; i < handles.length; i++) {
        const h = handles[i];
        if (Math.abs(canvasX - h.x) <= HANDLE_SIZE &&
            Math.abs(canvasY - h.y) <= HANDLE_SIZE) {
            return { index: i, handle: h };
        }
    }
    return null;
}

/**
 * 检测点击了哪个标注框
 */
function hitTestAnnotation(canvasX, canvasY) {
    const scale = annotationState.canvasScale;
    const imgPos = canvasToImage(canvasX, canvasY);

    // 从后往前检测（后绘制的在上层）
    for (let i = annotationState.annotations.length - 1; i >= 0; i--) {
        const ann = annotationState.annotations[i];
        const [x, y, w, h] = ann.bbox;
        if (imgPos.x >= x && imgPos.x <= x + w &&
            imgPos.y >= y && imgPos.y <= y + h) {
            return ann;
        }
    }
    return null;
}

/**
 * 鼠标按下事件
 */
annoCanvas.addEventListener('mousedown', (e) => {
    if (e.button === 2) return; // 右键另外处理
    if (!annotationState.currentImageObj) return;

    // Ctrl+左键 或 中键 → 平移画布
    if (e.ctrlKey || e.button === 1) {
        e.preventDefault();
        annotationState.isPanning = true;
        annotationState.panStartX = e.clientX;
        annotationState.panStartY = e.clientY;
        annotationState.panOrigX = annotationState.canvasPanX || 0;
        annotationState.panOrigY = annotationState.canvasPanY || 0;
        annoCanvas.style.cursor = 'grabbing';
        return;
    }

    const pos = getCanvasMousePos(e);
    const scale = annotationState.canvasScale;

    // 1. 检测是否点击了手柄
    const handleHit = hitTestHandle(pos.x, pos.y);
    if (handleHit) {
        annotationState.interactionMode = 'resizing';
        annotationState.resizeHandle = handleHit;
        // 保存当前标注的副本用于撤销
        pushUndo();
        return;
    }

    // 2. 检测是否点击了标注框
    const annHit = hitTestAnnotation(pos.x, pos.y);
    if (annHit) {
        annotationState.selectedAnnotationId = annHit.id;
        annotationState.interactionMode = 'moving';
        const imgPos = canvasToImage(pos.x, pos.y);
        annotationState.dragOffset = {
            x: imgPos.x - annHit.bbox[0],
            y: imgPos.y - annHit.bbox[1]
        };
        pushUndo();
        renderAnnotationCanvas();
        renderAnnotationList();
        return;
    }

    // 3. 没有点击到标注框，开始画新框
    annotationState.selectedAnnotationId = null;
    annotationState.interactionMode = 'drawing';
    const imgPos = canvasToImage(pos.x, pos.y);
    annotationState.drawStart = imgPos;
    annotationState.tempBox = { x: imgPos.x, y: imgPos.y, w: 0, h: 0 };
    renderAnnotationCanvas();
    renderAnnotationList();
});

/**
 * 鼠标移动事件
 */
annoCanvas.addEventListener('mousemove', (e) => {
    if (!annotationState.currentImageObj) return;

    // 平移模式
    if (annotationState.isPanning) {
        const dx = e.clientX - annotationState.panStartX;
        const dy = e.clientY - annotationState.panStartY;
        const rect = annoCanvas.getBoundingClientRect();
        const ratio = annoCanvas.width / rect.width;
        annotationState.canvasPanX = annotationState.panOrigX - dx * ratio;
        annotationState.canvasPanY = annotationState.panOrigY - dy * ratio;
        renderAnnotationCanvas();
        return;
    }

    const pos = getCanvasMousePos(e);
    const scale = annotationState.canvasScale;
    const imgPos = canvasToImage(pos.x, pos.y);

    // 更新鼠标样式
    if (annotationState.interactionMode === 'idle') {
        const handleHit = hitTestHandle(pos.x, pos.y);
        if (handleHit) {
            annoCanvas.style.cursor = handleHit.handle.cursor;
        } else {
            const annHit = hitTestAnnotation(pos.x, pos.y);
            annoCanvas.style.cursor = annHit ? 'move' : 'crosshair';
        }
    }

    // 画框模式
    if (annotationState.interactionMode === 'drawing') {
        const start = annotationState.drawStart;
        annotationState.tempBox = {
            x: Math.min(start.x, imgPos.x),
            y: Math.min(start.y, imgPos.y),
            w: Math.abs(imgPos.x - start.x),
            h: Math.abs(imgPos.y - start.y)
        };
        renderAnnotationCanvas();
    }

    // 移动模式
    if (annotationState.interactionMode === 'moving' && annotationState.selectedAnnotationId) {
        const ann = annotationState.annotations.find(a => a.id === annotationState.selectedAnnotationId);
        if (ann) {
            const newX = imgPos.x - annotationState.dragOffset.x;
            const newY = imgPos.y - annotationState.dragOffset.y;
            ann.bbox[0] = Math.max(0, newX);
            ann.bbox[1] = Math.max(0, newY);
            renderAnnotationCanvas();
            renderAnnotationList();
        }
    }

    // 缩放模式
    if (annotationState.interactionMode === 'resizing' && annotationState.selectedAnnotationId) {
        const ann = annotationState.annotations.find(a => a.id === annotationState.selectedAnnotationId);
        if (ann) {
            resizeAnnotation(ann, imgPos);
            renderAnnotationCanvas();
            renderAnnotationList();
        }
    }
});

/**
 * 鼠标松开事件
 */
annoCanvas.addEventListener('mouseup', (e) => {
    if (annotationState.isPanning) {
        annotationState.isPanning = false;
        annoCanvas.style.cursor = 'crosshair';
        return;
    }
    if (!annotationState.currentImageObj) return;

    // 画框完成
    if (annotationState.interactionMode === 'drawing') {
        const tb = annotationState.tempBox;
        if (tb && tb.w > 5 && tb.h > 5) {
            // 将临时框保存到 pendingBox 中，等选择类别后再清除
            annotationState.pendingBox = { ...tb };
            annotationState.tempBox = null;
            annotationState.drawStart = null;
            // 显示类别选择弹窗
            showClassSelectPopup(e.clientX, e.clientY);
        } else {
            // 框太小，直接清除
            annotationState.tempBox = null;
            annotationState.drawStart = null;
        }
    }

    annotationState.interactionMode = 'idle';
    annotationState.dragOffset = null;
    annotationState.resizeHandle = null;
    renderAnnotationCanvas();
});

/**
 * 鼠标离开 Canvas
 */
annoCanvas.addEventListener('mouseleave', () => {
    if (annotationState.interactionMode === 'drawing') {
        annotationState.tempBox = null;
        annotationState.drawStart = null;
        annotationState.interactionMode = 'idle';
        renderAnnotationCanvas();
    }
});

/**
 * 右键删除标注
 */
annoCanvas.addEventListener('contextmenu', (e) => {
    e.preventDefault();
    if (!annotationState.currentImageObj) return;

    const pos = getCanvasMousePos(e);
    const annHit = hitTestAnnotation(pos.x, pos.y);
    if (annHit) {
        pushUndo();
        annotationState.annotations = annotationState.annotations.filter(a => a.id !== annHit.id);
        if (annotationState.selectedAnnotationId === annHit.id) {
            annotationState.selectedAnnotationId = null;
        }
        renderAnnotationCanvas();
        renderAnnotationList();
        autoSaveIfNeeded();
        showToast('已删除标注', 'info');
    }
});

/**
 * 滚轮缩放 Canvas
 */
annoCanvas.addEventListener('wheel', (e) => {
    if (!annotationState.currentImageObj) return;
    e.preventDefault();
    const rect = annoCanvas.getBoundingClientRect();
    const scaleX = annoCanvas.width / rect.width;
    const scaleY = annoCanvas.height / rect.height;
    const cx = (e.clientX - rect.left) * scaleX;
    const cy = (e.clientY - rect.top) * scaleY;
    const delta = e.deltaY > 0 ? -0.15 : 0.15;
    const newZoom = Math.max(0.3, Math.min(5, annotationState.canvasZoom + delta));
    applyCanvasZoom(newZoom, cx, cy);
}, { passive: false });

/**
 * 调整标注框大小
 */
function resizeAnnotation(ann, imgPos) {
    const [x, y, w, h] = ann.bbox;
    const handle = annotationState.resizeHandle.handle;
    const minSize = 10;

    switch (handle.type) {
        case 'tl': // 左上
            ann.bbox[2] = Math.max(minSize, w + (x - imgPos.x));
            ann.bbox[3] = Math.max(minSize, h + (y - imgPos.y));
            ann.bbox[0] = x + w - ann.bbox[2];
            ann.bbox[1] = y + h - ann.bbox[3];
            break;
        case 'tc': // 上中
            ann.bbox[3] = Math.max(minSize, h + (y - imgPos.y));
            ann.bbox[1] = y + h - ann.bbox[3];
            break;
        case 'tr': // 右上
            ann.bbox[2] = Math.max(minSize, imgPos.x - x);
            ann.bbox[3] = Math.max(minSize, h + (y - imgPos.y));
            ann.bbox[1] = y + h - ann.bbox[3];
            break;
        case 'mr': // 右中
            ann.bbox[2] = Math.max(minSize, imgPos.x - x);
            break;
        case 'br': // 右下
            ann.bbox[2] = Math.max(minSize, imgPos.x - x);
            ann.bbox[3] = Math.max(minSize, imgPos.y - y);
            break;
        case 'bc': // 下中
            ann.bbox[3] = Math.max(minSize, imgPos.y - y);
            break;
        case 'bl': // 左下
            ann.bbox[2] = Math.max(minSize, w + (x - imgPos.x));
            ann.bbox[3] = Math.max(minSize, imgPos.y - y);
            ann.bbox[0] = x + w - ann.bbox[2];
            break;
        case 'ml': // 左中
            ann.bbox[2] = Math.max(minSize, w + (x - imgPos.x));
            ann.bbox[0] = x + w - ann.bbox[2];
            break;
    }

    // 确保坐标不为负
    ann.bbox[0] = Math.max(0, ann.bbox[0]);
    ann.bbox[1] = Math.max(0, ann.bbox[1]);
}

/**
 * 显示类别选择弹窗
 */
function showClassSelectPopup(clientX, clientY) {
    const popup = document.getElementById('classSelectPopup');
    const container = document.getElementById('annotationCanvasContainer');
    const rect = container.getBoundingClientRect();

    popup.style.left = (clientX - rect.left) + 'px';
    popup.style.top = (clientY - rect.top) + 'px';
    popup.classList.add('show');
}

/**
 * 为新画的框选择类别
 */
function selectClassForBox(classId) {
    const popup = document.getElementById('classSelectPopup');
    popup.classList.remove('show');

    const tb = annotationState.pendingBox;
    annotationState.pendingBox = null;
    if (!tb || tb.w < 5 || tb.h < 5) return;

    const config = CLASS_CONFIG[classId];
    const newAnnotation = {
        id: generateUUID(),
        class_id: classId,
        class_name: config.name,
        bbox: [tb.x, tb.y, tb.w, tb.h],
        color: config.color
    };

    pushUndo();
    annotationState.annotations.push(newAnnotation);
    annotationState.selectedAnnotationId = newAnnotation.id;

    renderAnnotationCanvas();
    renderAnnotationList();
    autoSaveIfNeeded();
}

// 点击其他区域关闭弹窗
document.addEventListener('click', (e) => {
    if (currentTab !== 'annotation') return;
    const popup = document.getElementById('classSelectPopup');
    if (!e.target.closest('.class-select-popup') && !e.target.closest('#annotationCanvas')) {
        popup.classList.remove('show');
        // 关闭弹窗时清除tempBox
        annotationState.tempBox = null;
        annotationState.drawStart = null;
        renderAnnotationCanvas();
    }
});

/**
 * 当前类别切换
 */
function onCurrentClassChange() {
    // 更新当前画笔类别
}

/**
 * 撤销操作
 */
function pushUndo() {
    annotationState.undoStack.push(JSON.parse(JSON.stringify(annotationState.annotations)));
    // 限制撤销栈大小
    if (annotationState.undoStack.length > 50) {
        annotationState.undoStack.shift();
    }
}

function undoAnnotation() {
    if (annotationState.undoStack.length === 0) {
        showToast('没有可撤销的操作', 'info');
        return;
    }
    annotationState.annotations = annotationState.undoStack.pop();
    annotationState.selectedAnnotationId = null;
    renderAnnotationCanvas();
    renderAnnotationList();
    autoSaveIfNeeded();
    showToast('已撤销', 'info');
}

/**
 * 删除选中的标注
 */
function deleteSelectedAnnotation() {
    if (!annotationState.selectedAnnotationId) {
        showToast('请先选择一个标注', 'info');
        return;
    }
    pushUndo();
    annotationState.annotations = annotationState.annotations.filter(
        a => a.id !== annotationState.selectedAnnotationId
    );
    annotationState.selectedAnnotationId = null;
    renderAnnotationCanvas();
    renderAnnotationList();
    autoSaveIfNeeded();
    showToast('已删除标注', 'info');
}

/**
 * 自动保存（如果开启）
 */
async function autoSaveIfNeeded() {
    if (document.getElementById('autoSaveCheckbox').checked && annotationState.currentImageId) {
        await saveCurrentAnnotations(true);
    }
}

/**
 * 保存当前标注
 */
async function saveCurrentAnnotations(silent = false, refreshQueue = true) {
    if (!annotationState.currentImageId) {
        if (!silent) showToast('请先选择一张图片', 'info');
        return;
    }

    try {
        const img = annotationState.currentImageObj;
        const imgW = img ? img.naturalWidth : 640;
        const imgH = img ? img.naturalHeight : 480;

        const yoloAnnotations = annotationState.annotations.map(ann => {
            const [px, py, pw, ph] = ann.bbox;
            const x_center = (px + pw / 2) / imgW;
            const y_center = (py + ph / 2) / imgH;
            const norm_w = pw / imgW;
            const norm_h = ph / imgH;
            return {
                id: ann.id,
                class_id: ann.class_id,
                class_name: ann.class_name,
                bbox: [x_center, y_center, norm_w, norm_h],
            };
        });

        await saveAnnotations(annotationState.currentImageId, yoloAnnotations);
        if (!silent) showToast('标注保存成功', 'success');
        if (refreshQueue) await loadImageList();
    } catch (error) {
        if (!silent) showToast('保存失败: ' + error.message, 'error');
    }
}

/**
 * 保存标注到训练集
 */
async function loadTrainingCount() {
    try {
        const res = await fetch(`${API_BASE}/api/training/pipeline-info`);
        const info = await res.json();
        const count = info.data_overview?.manual_annotated ?? 0;
        const badge = document.getElementById('trainingCountBadge');
        if (badge) {
            badge.style.display = 'inline-flex';
            badge.textContent = `人工标注库: ${count} 张`;
        }
    } catch (e) {
        // 静默失败
    }
}

async function saveAnnotationToTraining() {
    if (!annotationState.currentImageId) {
        showToast('请先选择一张图片', 'info');
        return;
    }

    if (annotationState.annotations.length === 0) {
        showToast('没有标注数据可保存，请先标注', 'error');
        return;
    }

    try {
        const targetImageId = annotationState.currentImageId;
        // 先保存标注到系统
        await saveCurrentAnnotations(true, false);

        // 转换标注为 YOLO 格式，直接发送给后端
        const img = annotationState.currentImageObj;
        const imgW = img ? img.naturalWidth : 640;
        const imgH = img ? img.naturalHeight : 480;

        const yoloAnnotations = annotationState.annotations.map(ann => {
            const [px, py, pw, ph] = ann.bbox;
            return {
                id: ann.id,
                class_id: ann.class_id,
                class_name: ann.class_name,
                bbox: [
                    (px + pw / 2) / imgW,
                    (py + ph / 2) / imgH,
                    pw / imgW,
                    ph / imgH
                ],
            };
        });

        const res = await fetch(`${API_BASE}/api/training/save-to-training`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                image_id: targetImageId,
                annotations: yoloAnnotations,
                source: 'manual'
            })
        });
        if (!res.ok) {
            const errData = await res.json();
            throw new Error(errData.detail || '保存失败');
        }
        const data = await res.json();
        const isUpdate = data.action === 'updated';
        showToast(isUpdate ? '已更新训练集标注' : '已保存到训练集', 'success');
        // 更新训练集数量显示
        const badge = document.getElementById('trainingCountBadge');
        if (badge && data.training_image_count !== undefined) {
            badge.style.display = 'inline-flex';
            badge.textContent = `人工标注库: ${data.training_image_count} 张`;
        }
        // 标记当前图片为已保存
        const curImg = annotationState.imageList[annotationState.currentImageIndex];
        if (curImg) {
            curImg.annotated = true;
            curImg.annotation_count = annotationState.annotations.length;
            curImg.in_training_set = true;
            curImg.workflow_status = 'training';
        }
        updateQueueStats();
        await loadImageList();
        // 立即刷新训练流水线统计（如果训练Tab已渲染）
        const pipelineStats = document.getElementById('pipelineStats');
        if (pipelineStats) {
            try { loadPipelineInfo(); } catch (_) {}
        }
        loadTrainingCount();
    } catch (error) {
        showToast('保存到训练集失败: ' + error.message, 'error');
    }
}

/**
 * 自动标注当前图片
 */
async function autoAnnotateCurrent() {
    if (!annotationState.currentImageId) {
        showToast('请先选择一张图片', 'info');
        return;
    }

    const loading = document.getElementById('annotationLoading');
    loading.style.display = 'flex';

    try {
        const result = await detectImageById(annotationState.currentImageId);
        const detections = result.detections || result.results || result || [];

        pushUndo();

        // 将检测结果转为标注
        const newAnnotations = detections.map(det => {
            const classId = det.class_id !== undefined ? det.class_id : (det.category_id || 0);
            const config = CLASS_CONFIG[classId] || CLASS_CONFIG[0];
            return {
                id: generateUUID(),
                class_id: classId,
                class_name: config.name,
                bbox: det.bbox || det.box || [0, 0, 0, 0],
                color: config.color
            };
        });

        annotationState.annotations = newAnnotations;
        annotationState.selectedAnnotationId = null;
        renderAnnotationCanvas();
        renderAnnotationList();
        loading.style.display = 'none';
        showToast(`自动标注完成，共 ${newAnnotations.length} 个目标`, 'success');
    } catch (error) {
        loading.style.display = 'none';
        showToast('自动标注失败: ' + error.message, 'error');
    }
}

/**
 * 全部自动标注
 */
async function batchAutoAnnotate() {
    if (annotationState.imageList.length === 0) {
        showToast('暂无图片可标注', 'info');
        return;
    }

    if (!confirm(`确定要对全部 ${annotationState.imageList.length} 张图片进行自动标注吗？`)) return;

    const imageIds = annotationState.imageList.map(img => img.image_id);
    showToast('正在批量自动标注...', 'info');

    try {
        await batchDetect(imageIds);
        showToast('批量自动标注完成', 'success');
        await loadImageList();
        // 如果有当前选中的图片，刷新其标注
        if (annotationState.currentImageId) {
            await loadAnnotationsForImage(annotationState.currentImageId);
        }
    } catch (error) {
        showToast('批量标注失败: ' + error.message, 'error');
    }
}

/**
 * 导出标注
 */
async function exportAnnotations() {
    if (annotationState.imageList.length === 0) {
        showToast('暂无标注数据可导出', 'info');
        return;
    }

    try {
        const imageIds = annotationState.imageList.map(img => img.image_id);
        const result = await _exportAnnotationsApi(imageIds);

        // 如果返回的是文件，下载它
        if (result instanceof Blob) {
            downloadBlob(result, 'annotations_export.zip');
        } else if (typeof result === 'string' && result.startsWith('data:')) {
            // base64 或 data URL
            const link = document.createElement('a');
            link.href = result;
            link.download = 'annotations_export.json';
            link.click();
        } else {
            // JSON 数据，直接下载
            const blob = new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' });
            downloadBlob(blob, 'annotations_export.json');
        }
        showToast('标注导出成功', 'success');
    } catch (error) {
        showToast('导出失败: ' + error.message, 'error');
    }
}

/**
 * 导入标注
 */
function importAnnotations() {
    document.getElementById('importInput').click();
}

async function handleImportAnnotations(event) {
    const file = event.target.files[0];
    if (!file) return;

    try {
        const result = await _importAnnotationsApi(file);
        showToast('标注导入成功', 'success');
        await loadImageList();
        if (annotationState.currentImageId) {
            await loadAnnotationsForImage(annotationState.currentImageId);
        }
    } catch (error) {
        showToast('导入失败: ' + error.message, 'error');
    }
    event.target.value = '';
}

/**
 * 导出 VOC XML 格式标注
 */
async function exportVOCAnnotations() {
    if (annotationState.imageList.length === 0) {
        showToast('暂无标注数据可导出', 'info');
        return;
    }

    try {
        const response = await fetch(`${API_BASE}/api/annotations/export-voc`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ image_ids: null }),
        });

        if (!response.ok) {
            const err = await response.text();
            throw new Error(err);
        }

        const blob = await response.blob();
        downloadBlob(blob, 'voc_annotations.zip');
        showToast('VOC 标注导出成功', 'success');
    } catch (error) {
        showToast('导出失败: ' + error.message, 'error');
    }
}

/**
 * 导入 VOC XML 格式标注
 */
function importVOCAnnotations() {
    document.getElementById('vocImportInput').click();
}

async function handleVOCImport(event) {
    const file = event.target.files[0];
    if (!file) return;

    try {
        const formData = new FormData();
        formData.append('file', file);
        const response = await fetch(`${API_BASE}/api/annotations/import-voc`, {
            method: 'POST',
            body: formData,
        });
        const result = await response.json();
        if (!response.ok) throw new Error(result.detail || '导入失败');
        showToast(`VOC 导入成功: ${result.success_count} 张，失败: ${result.fail_count} 张`, 'success');
        await loadImageList();
        if (annotationState.currentImageId) {
            await loadAnnotationsForImage(annotationState.currentImageId);
        }
    } catch (error) {
        showToast('VOC 导入失败: ' + error.message, 'error');
    }
    event.target.value = '';
}

/**
 * 下载 Blob 文件
 */
function downloadBlob(blob, filename) {
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    link.click();
    URL.revokeObjectURL(url);
}

/**
 * 渲染标注列表
 */
function renderAnnotationList() {
    const container = document.getElementById('annotationListContainer');
    const tbody = document.getElementById('annotationListBody');
    const title = document.getElementById('annotationListTitle');

    if (annotationState.annotations.length === 0) {
        container.style.display = 'none';
        return;
    }

    container.style.display = 'block';
    if (title) title.textContent = `标注列表 (${annotationState.annotations.length})`;
    tbody.innerHTML = annotationState.annotations.map((ann, i) => {
        const config = CLASS_CONFIG[ann.class_id] || CLASS_CONFIG[0];
        const isSelected = ann.id === annotationState.selectedAnnotationId;
        const [x, y, w, h] = ann.bbox;
        const options = Object.entries(CLASS_CONFIG).map(([cid, cfg]) =>
            `<option value="${cid}" ${Number(cid) === ann.class_id ? 'selected' : ''}>${cfg.label}</option>`
        ).join('');
        return `<tr class="${isSelected ? 'selected' : ''}"
                    onclick="selectAnnotationById('${ann.id}')">
            <td>${i + 1}</td>
            <td>
                <select class="annotation-class-select"
                        onclick="event.stopPropagation()"
                        onchange="changeAnnotationClass('${ann.id}', this.value)">
                    ${options}
                </select>
            </td>
            <td>(${x.toFixed(0)}, ${y.toFixed(0)}, ${w.toFixed(0)}, ${h.toFixed(0)})</td>
            <td>
                <button class="btn btn-danger btn-sm" onclick="event.stopPropagation();deleteAnnotationById('${ann.id}')">
                    删除
                </button>
            </td>
        </tr>`;
    }).join('');
}

/**
 * 折叠/展开标注列表
 */
function toggleAnnotationList() {
    const container = document.getElementById('annotationListContainer');
    if (!container) return;
    container.classList.toggle('collapsed');
    const arrow = container.querySelector('.toggle-arrow');
    if (arrow) {
        arrow.textContent = container.classList.contains('collapsed') ? '▶' : '▼';
    }
}

/**
 * 通过 ID 选中标注
 */
function selectAnnotationById(id) {
    annotationState.selectedAnnotationId = id;
    renderAnnotationCanvas();
    renderAnnotationList();
}

/**
 * 通过 ID 删除标注
 */
function deleteAnnotationById(id) {
    pushUndo();
    annotationState.annotations = annotationState.annotations.filter(a => a.id !== id);
    if (annotationState.selectedAnnotationId === id) {
        annotationState.selectedAnnotationId = null;
    }
    renderAnnotationCanvas();
    renderAnnotationList();
    autoSaveIfNeeded();
}

/**
 * 通过下拉框修改标注类别
 */
function changeAnnotationClass(annId, classId) {
    const ann = annotationState.annotations.find(a => a.id === annId);
    if (!ann) return;
    const cid = Number(classId);
    const cfg = CLASS_CONFIG[cid];
    if (!cfg) return;
    pushUndo();
    ann.class_id = cid;
    ann.class_name = cfg.name;
    renderAnnotationCanvas();
    renderAnnotationList();
    autoSaveIfNeeded();
}

// ==================== 键盘快捷键 ====================
document.addEventListener('keydown', (e) => {
    if (currentTab !== 'annotation') return;
    // Ctrl+Z 撤销
    if (e.ctrlKey && e.key === 'z') {
        e.preventDefault();
        undoAnnotation();
    }
    // Delete 删除选中
    if (e.key === 'Delete' || e.key === 'Backspace') {
        if (annotationState.selectedAnnotationId && document.activeElement.tagName !== 'INPUT') {
            e.preventDefault();
            deleteSelectedAnnotation();
        }
    }
    // Ctrl+S 保存
    if (e.ctrlKey && e.key === 's') {
        e.preventDefault();
        saveCurrentAnnotations();
    }
});
