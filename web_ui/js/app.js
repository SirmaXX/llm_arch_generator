let editor;
let currentDataset = 'names.txt';
let undoStack = [];
let redoStack = [];
const MAX_UNDO = 30;
let codeGenTimer = null;

// Guvenli sayisal config okuma: element yoksa fallback kullan
function cfgVal(id, fallback, isFloat) {
    const el = document.getElementById(id);
    if (!el) return fallback;
    const v = isFloat ? parseFloat(el.value) : parseInt(el.value);
    return isNaN(v) ? fallback : v;
}

window.addEventListener('load', () => {
    buildDynamicSidebar();
    initDrawflow();
    loadDatasets();
    initLossChart();
    updateModelStats();
    if (!localStorage.getItem('llm_onboarding_seen')) showOnboarding();
    const infTemp = document.getElementById('inf-temp');
    if (infTemp) {
        infTemp.addEventListener('input', e => {
            const valEl = document.getElementById('inf-temp-val');
            if (valEl) valEl.textContent = e.target.value;
        });
    }
});

function buildDynamicSidebar() {
    const container = document.getElementById('dynamic-components');
    container.innerHTML = '';
    COMPONENT_REGISTRY.forEach(category => {
        const h3 = document.createElement('h3');
        h3.textContent = category.label;
        container.appendChild(h3);
        category.components.forEach(comp => {
            const item = document.createElement('div');
            item.className = 'draggable-item';
            item.draggable = true;
            item.dataset.type = comp.id;
            item.dataset.desc = comp.description;
            item.dataset.inputs = comp.inputs;
            item.dataset.outputs = comp.outputs;
            item.dataset.params = JSON.stringify(comp.params || []);
            const paramHint = comp.params && comp.params.length > 0 ? ` (${comp.params.join(', ')})` : '';
            item.innerHTML = `<span>${comp.label}${paramHint}</span><span class="info-icon">i</span>`;
            container.appendChild(item);
        });
    });
    document.querySelectorAll('.draggable-item').forEach(item => {
        item.addEventListener('dragstart', (e) => {
            e.dataTransfer.setData('type', item.dataset.type);
            e.dataTransfer.setData('label', item.querySelector('span').innerText);
            e.dataTransfer.setData('inputs', item.dataset.inputs || 1);
            e.dataTransfer.setData('outputs', item.dataset.outputs || 1);
            e.dataTransfer.setData('params', item.dataset.params || '[]');
        });
    });
    document.addEventListener('mousemove', (e) => {
        if (e.target.classList.contains('info-icon')) {
            const desc = e.target.parentElement.dataset.desc;
            let tooltip = document.getElementById('custom-tooltip');
            if (!tooltip) { tooltip = document.createElement('div'); tooltip.id = 'custom-tooltip'; tooltip.className = 'tooltip'; document.body.appendChild(tooltip); }
            tooltip.textContent = desc;
            tooltip.style.display = 'block';
            tooltip.style.left = (e.pageX + 15) + 'px';
            tooltip.style.top = (e.pageY + 15) + 'px';
        } else {
            const tooltip = document.getElementById('custom-tooltip');
            if (tooltip) tooltip.style.display = 'none';
        }
    });
}

function initDrawflow() {
    const id = document.getElementById('drawflow');
    editor = new Drawflow(id);
    editor.reroute = true;
    editor.start();
    id.addEventListener('dragover', (e) => e.preventDefault());
    id.addEventListener('drop', (e) => {
        e.preventDefault();
        const type = e.dataTransfer.getData('type');
        const label = e.dataTransfer.getData('label');
        const inputs = parseInt(e.dataTransfer.getData('inputs')) || 1;
        const outputs = parseInt(e.dataTransfer.getData('outputs')) || 1;
        const paramsJson = e.dataTransfer.getData('params') || '[]';
        const rect = id.getBoundingClientRect();
        const x = (e.clientX - rect.left + editor.precanvas.scrollLeft) / editor.zoom;
        const y = (e.clientY - rect.top + editor.precanvas.scrollTop) / editor.zoom;
        let nodeParams = {};
        try {
            const paramNames = JSON.parse(paramsJson);
            paramNames.forEach(p => {
                if (p === 'merge_count') nodeParams[p] = 100;
                else if (p === 'vocab_size') nodeParams[p] = 200;
                else if (p === 'n_head') nodeParams[p] = parseInt(document.getElementById('cfg-n-head').value) || 4;
                else if (p === 'n_kv_groups') nodeParams[p] = parseInt(document.getElementById('cfg-n-kv-groups').value) || 2;
                else if (p === 'norm_type') nodeParams[p] = 'rmsnorm';
                else if (p === 'attn_type') nodeParams[p] = 'attention';
                else if (p === 'mlp_type') nodeParams[p] = 'swiglu';
                else if (p === 'pos_type') nodeParams[p] = 'none';
                else if (p === 'n_gram') nodeParams[p] = 3;
                else if (p === 'n_sigs') nodeParams[p] = 8;
                else if (p === 'max_seq_len') nodeParams[p] = 128;
            });
        } catch(e) {}
        const newId = addNodeToDrawflow(type, label, x, y, inputs, outputs, nodeParams);
        autoConnectNode(newId, x, y);
        pushUndoState();
        scheduleCodeGen();
    });
    document.addEventListener('keydown', (e) => {
        if (document.activeElement && document.activeElement.tagName === 'INPUT') return;
        if (e.key === 'Delete' || e.key === 'Backspace') {
            if (editor.node_selected) { editor.removeNodeId(`node-${editor.node_selected}`); pushUndoState(); scheduleCodeGen(); }
        }
        if (e.ctrlKey && e.key === 'z') { e.preventDefault(); undo(); }
        if (e.ctrlKey && e.key === 'y') { e.preventDefault(); redo(); }
    });
    editor.on('connectionCreated', () => { markOrphanNodes(); pushUndoState(); scheduleCodeGen(); });
    editor.on('connectionRemoved', () => { markOrphanNodes(); pushUndoState(); scheduleCodeGen(); });
    editor.on('nodeCreated', () => { markOrphanNodes(); });
    editor.on('nodeRemoved', () => { markOrphanNodes(); pushUndoState(); scheduleCodeGen(); });
    editor.on('nodeMoved', () => { pushUndoState(); });
    editor.on('click', (e) => {
        if (e.target && e.target.classList.contains('param-value')) {
            if (e.target.classList.contains('cycle')) { cycleParamValue(e.target); }
            else { editNodeParam(e.target); }
        }
    });
    // Cift tikla -> node icin toplu duzenleme paneli ac (DOM seviyesinde,
    // cunku Drawflow 'dblclick' event'i dispatch etmez)
    id.addEventListener('dblclick', (e) => {
        const nodeEl = e.target && e.target.closest ? e.target.closest('.drawflow-node') : null;
        if (!nodeEl) return;
        const nodeId = nodeEl.id.replace('node-', '');
        const node = editor.drawflow.Home.data[nodeId];
        if (node && node.data && Object.keys(node.data).length > 0) {
            openNodeEditor(nodeId, node);
        }
    });
}

// Node parametrelerini tek panelde duzenle (Transformer Block ve diger parametreli node'lar)
function openNodeEditor(nodeId, node) {
    const comp = findComponentById(node.name);
    const params = (comp && comp.params) ? comp.params : Object.keys(node.data);
    if (params.length === 0) return;

    const overlay = document.getElementById('node-editor-overlay');
    const body = document.getElementById('node-editor-body');
    const titleEl = document.getElementById('node-editor-title');
    titleEl.textContent = (comp ? comp.label : node.name) + ' - Parametreler';
    body.innerHTML = '';

    const isGQAorMQA = () => {
        const sel = document.querySelector('#node-editor-body [data-param="attn_type"]');
        const val = sel ? sel.value : (node.data.attn_type || '');
        return val === 'grouped_query_attention' || val === 'multi_query_attention';
    };

    params.forEach(p => {
        const row = document.createElement('div');
        row.className = 'ne-row';
        const label = document.createElement('label');
        label.textContent = p;
        row.appendChild(label);

        if (CYCLE_PARAMS[p]) {
            const sel = document.createElement('select');
            sel.dataset.param = p;
            CYCLE_PARAMS[p].forEach(v => {
                const opt = document.createElement('option');
                opt.value = v; opt.textContent = v;
                if ((node.data[p] || CYCLE_PARAMS[p][0]) === v) opt.selected = true;
                sel.appendChild(opt);
            });
            if (p === 'attn_type') {
                sel.addEventListener('change', () => {
                    const kvRow = document.querySelector('#node-editor-body .ne-row[data-pname="n_kv_groups"]');
                    if (kvRow) kvRow.style.display = (sel.value === 'grouped_query_attention' || sel.value === 'multi_query_attention') ? '' : 'none';
                });
            }
            row.appendChild(sel);
        } else {
            const input = document.createElement('input');
            input.type = 'number';
            input.dataset.param = p;
            input.value = node.data[p] !== undefined ? node.data[p] : (p === 'merge_count' ? 100 : p === 'vocab_size' ? 200 : p === 'n_head' ? 4 : p === 'n_kv_groups' ? 2 : 0);
            row.appendChild(input);
        }
        row.dataset.pname = p;
        body.appendChild(row);
    });

    // GQA/MQA degilse n_kv_groups satirini gizle
    const kvRow = document.querySelector('#node-editor-body .ne-row[data-pname="n_kv_groups"]');
    if (kvRow && (node.data.attn_type !== 'grouped_query_attention' && node.data.attn_type !== 'multi_query_attention')) kvRow.style.display = 'none';

    overlay.dataset.nodeId = nodeId;
    overlay.style.display = 'flex';
}

function saveNodeEditor() {
    const overlay = document.getElementById('node-editor-overlay');
    const nodeId = overlay.dataset.nodeId;
    const node = editor.drawflow.Home.data[nodeId];
    if (!node) { closeNodeEditor(); return; }
    document.querySelectorAll('#node-editor-body [data-param]').forEach(el => {
        const p = el.dataset.param;
        const row = el.closest('.ne-row');
        if (row && row.style.display === 'none') return; // gizli (GQA disi n_kv_groups) -> atla
        if (el.tagName === 'SELECT') node.data[p] = el.value;
        else node.data[p] = parseFloat(el.value) || parseInt(el.value) || 0;
    });
    // Node HTML'ini yeniden uret ve guncelle
    refreshNodeHtml(nodeId, node);
    closeNodeEditor();
    markOrphanNodes();
    pushUndoState();
    scheduleCodeGen();
}

function closeNodeEditor() {
    document.getElementById('node-editor-overlay').style.display = 'none';
}

// Node'un govde HTML'ini guncel data ile yeniden cizer
function refreshNodeHtml(nodeId, node) {
    const comp = findComponentById(node.name);
    const label = comp ? comp.label : node.name;
    const newHtml = buildNodeHtml(node.name, comp, label, node.data);
    node.html = newHtml;
    const inner = document.querySelector('#node-' + nodeId + ' .drawflow_content_node');
    if (inner) inner.innerHTML = newHtml;
}

function autoConnectNode(newId, x, y) {
    const dfData = editor.drawflow.Home.data;
    const allIds = Object.keys(dfData).map(Number).filter(id => id !== newId);
    if (allIds.length === 0) return;
    let closestId = null;
    let closestDist = Infinity;
    allIds.forEach(id => {
        const n = dfData[id];
        const dist = Math.abs(n.pos_y - y);
        if (dist < closestDist) { closestDist = dist; closestId = id; }
    });
    if (closestId == null) return;
    const newNode = dfData[newId];
    const closestNode = dfData[closestId];
    const newHasInput = newNode.inputs && Object.keys(newNode.inputs).length > 0;
    const newHasOutput = newNode.outputs && Object.keys(newNode.outputs).length > 0;
    const closestHasOutput = closestNode.outputs && Object.keys(closestNode.outputs).length > 0;
    const closestHasInput = closestNode.inputs && Object.keys(closestNode.inputs).length > 0;
    if (y > closestNode.pos_y && newHasInput && closestHasOutput) {
        editor.addConnection(closestId, newId, 'output_1', 'input_1');
    } else if (y < closestNode.pos_y && newHasOutput && closestHasInput) {
        editor.addConnection(newId, closestId, 'output_1', 'input_1');
    }
}

function cycleParamValue(el) {
    // Param adi data-param attribute'undan (etiket metni 'Norm' degil, gercek anahtar 'norm_type')
    const paramKey = el.dataset.param;
    const validValues = CYCLE_PARAMS[paramKey];
    if (!validValues) return;
    const currentIdx = validValues.indexOf(el.textContent);
    const nextIdx = (currentIdx + 1) % validValues.length;
    const newVal = validValues[nextIdx];
    el.textContent = newVal;
    const nodeEl = el.closest('.drawflow-node');
    if (nodeEl) {
        const nodeId = nodeEl.id.replace('node-', '');
        const node = editor.drawflow.Home.data[nodeId];
        if (node && node.data) {
            node.data[paramKey] = newVal;
            // GQA secilince/kaldirinca node'u yeniden ciz (n_kv_groups satiri eklenir/silinir)
            if (paramKey === 'attn_type') refreshNodeHtml(nodeId, node);
        }
    }
    pushUndoState();
    scheduleCodeGen();
}

function editNodeParam(el) {
    const paramKey = el.dataset.param;
    const currentVal = el.textContent;
    const input = document.createElement('input');
    input.type = 'number';
    input.value = currentVal;
    input.className = 'node-param-input';
    input.style.width = '40px';
    input.dataset.param = paramKey || '';
    el.replaceWith(input);
    input.focus();
    input.select();
    const finish = () => {
        const newVal = input.value;
        const span = document.createElement('span');
        span.className = 'param-value';
        span.dataset.param = paramKey || '';
        span.textContent = newVal;
        input.replaceWith(span);
        const nodeEl = span.closest('.drawflow-node');
        if (nodeEl && paramKey) {
            const nodeId = nodeEl.id.replace('node-', '');
            const node = editor.drawflow.Home.data[nodeId];
            if (node && node.data) node.data[paramKey] = parseFloat(newVal) || parseInt(newVal) || 0;
        }
        pushUndoState();
        scheduleCodeGen();
    };
    input.addEventListener('blur', finish);
    input.addEventListener('keydown', (e) => { if (e.key === 'Enter') finish(); if (e.key === 'Escape') { input.value = currentVal; finish(); } });
}

function markOrphanNodes() {
    const exportData = editor.export();
    const dfNodes = exportData.drawflow.Home.data;
    const nodeIds = Object.keys(dfNodes);
    if (nodeIds.length === 0) return;
    const outNeighbors = {};
    nodeIds.forEach(id => { outNeighbors[id] = []; });
    nodeIds.forEach(id => {
        const node = dfNodes[id];
        if (node.outputs) Object.values(node.outputs).forEach(out => { if (out.connections) out.connections.forEach(conn => outNeighbors[id].push(String(conn.node))); });
    });
    const startIds = nodeIds.filter(id => {
        const node = dfNodes[id];
        return !node.inputs || !Object.values(node.inputs).some(inp => inp.connections && inp.connections.length > 0);
    });
    const visited = new Set();
    function dfs(id) { if (visited.has(id)) return; visited.add(id); (outNeighbors[id] || []).forEach(nextId => dfs(nextId)); }
    if (startIds.length > 0) startIds.forEach(id => dfs(id));
    else if (nodeIds.length > 0) visited.add(nodeIds[0]);
    nodeIds.forEach(id => {
        const el = document.querySelector(`#node-${id}`);
        if (!el) return;
        if (visited.has(id)) el.classList.remove('orphan-node'); else el.classList.add('orphan-node');
    });
    validateArchitecture();
}

function addNodeToDrawflow(type, label, x, y, inputs, outputs, data) {
    data = data || {};
    const comp = findComponentById(type);
    const html = buildNodeHtml(type, comp, comp ? comp.label : label, data);
    return editor.addNode(type, inputs, outputs, x, y, type, data, html);
}

function getModelConfig() {
    return {
        n_embd: cfgVal('cfg-n-embd', 16),
        vocab_size: cfgVal('cfg-vocab', 65),
        block_size: cfgVal('cfg-block', 16),
        n_head: cfgVal('cfg-n-head', 4),
        n_kv_groups: cfgVal('cfg-n-kv-groups', 2),
        n_layer: cfgVal('cfg-n-layer', 1),
        learning_rate: cfgVal('cfg-lr', 0.01, true),
        train_steps: cfgVal('cfg-steps', 30),
    };
}

function buildNodeHtml(type, comp, label, data) {
    let paramHtml = '';
    if (type === 'transformer_block') {
        const nLayer = parseInt(document.getElementById('cfg-n-layer').value) || 1;
        const normType = data.norm_type || 'rmsnorm';
        const attnType = data.attn_type || 'attention';
        const mlpType = data.mlp_type || 'swiglu';
        const posType = data.pos_type || 'none';
        const nHead = data.n_head || 4;
        const nKvGroups = data.n_kv_groups || 2;
        paramHtml += '<div class="block-flow">Norm-Attn-+-Norm-MLP-+</div>';
        paramHtml += '<div class="block-nx">x' + nLayer + '</div>';
        paramHtml += '<div class="node-param"><span class="param-label">Norm:</span><span class="param-value cycle" data-param="norm_type">' + normType + '</span></div>';
        paramHtml += '<div class="node-param"><span class="param-label">Attn:</span><span class="param-value cycle" data-param="attn_type">' + attnType + '</span></div>';
        paramHtml += '<div class="node-param"><span class="param-label">MLP:</span><span class="param-value cycle" data-param="mlp_type">' + mlpType + '</span></div>';
        paramHtml += '<div class="node-param"><span class="param-label">Pos:</span><span class="param-value cycle" data-param="pos_type">' + posType + '</span></div>';
        paramHtml += '<div class="node-param"><span class="param-label">n_head:</span><span class="param-value" data-param="n_head">' + nHead + '</span></div>';
        if (attnType === 'grouped_query_attention') {
            paramHtml += '<div class="node-param"><span class="param-label">n_kv_groups:</span><span class="param-value" data-param="n_kv_groups">' + nKvGroups + '</span></div>';
        }
    } else if (comp && comp.params && comp.params.length > 0) {
        comp.params.forEach(p => {
            const val = data[p] !== undefined ? data[p] : (p === 'merge_count' ? 100 : p === 'vocab_size' ? 200 : p === 'n_head' ? 4 : p === 'n_kv_groups' ? 2 : '');
            const isCycle = CYCLE_PARAMS[p] ? ' cycle' : '';
            paramHtml += '<div class="node-param"><span class="param-label">' + p + ':</span><span class="param-value' + isCycle + '" data-param="' + p + '">' + val + '</span></div>';
        });
    }
    const title = comp ? comp.label : label;
    const content = type === 'transformer_block' ? paramHtml : ('Tip: ' + type.toUpperCase() + paramHtml);
    return '<div class="title">' + title + '</div><div class="content">' + content + '</div>';
}

function loadPreset(key) {
    if (!key) return;
    clearCanvas();
    const preset = COMPONENT_PRESETS[key];
    if (preset.config) {
        if (preset.config.n_layer) document.getElementById('cfg-n-layer').value = preset.config.n_layer;
        if (preset.config.n_head) document.getElementById('cfg-n-head').value = preset.config.n_head;
        if (preset.config.n_kv_groups) document.getElementById('cfg-n-kv-groups').value = preset.config.n_kv_groups;
    }

    // Tum drawflow data yapisini elle insa edip import et (en guvenilir yontem)
    const data = {};
    preset.nodes.forEach((n, idx) => {
        const id = idx + 1;
        const comp = findComponentById(n.type);
        const label = comp ? comp.label : n.type.toUpperCase();
        const numIn = comp ? comp.inputs : 1;
        const numOut = comp ? comp.outputs : 1;
        let nodeData = {};
        if (comp && comp.params) {
            comp.params.forEach(p => {
                if (p === 'merge_count') nodeData[p] = 100;
                else if (p === 'vocab_size') nodeData[p] = 200;
                else if (p === 'n_head') nodeData[p] = (preset.config && preset.config.n_head) || 4;
                else if (p === 'n_kv_groups') nodeData[p] = (preset.config && preset.config.n_kv_groups) || 2;
                else if (p === 'norm_type') nodeData[p] = (preset.blockConfig && preset.blockConfig.norm_type) || 'rmsnorm';
                else if (p === 'attn_type') nodeData[p] = (preset.blockConfig && preset.blockConfig.attn_type) || 'attention';
                else if (p === 'mlp_type') nodeData[p] = (preset.blockConfig && preset.blockConfig.mlp_type) || 'swiglu';
                else if (p === 'pos_type') nodeData[p] = (preset.blockConfig && preset.blockConfig.pos_type) || 'none';
            });
        }
        const inputs = {};
        for (let i = 1; i <= numIn; i++) inputs['input_' + i] = { connections: [] };
        const outputs = {};
        for (let i = 1; i <= numOut; i++) outputs['output_' + i] = { connections: [] };
        data[id] = {
            id: id,
            name: n.type,
            data: nodeData,
            class: n.type,
            html: buildNodeHtml(n.type, comp, label, nodeData),
            typenode: false,
            inputs: inputs,
            outputs: outputs,
            pos_x: n.x,
            pos_y: n.y
        };
    });
    preset.connections.forEach(([fromIdx, toIdx]) => {
        const fromId = fromIdx + 1;
        const toId = toIdx + 1;
        if (data[fromId] && data[toId]) {
            if (data[fromId].outputs['output_1']) data[fromId].outputs['output_1'].connections.push({ node: String(toId), output: 'input_1' });
            if (data[toId].inputs['input_1']) data[toId].inputs['input_1'].connections.push({ node: String(fromId), input: 'output_1' });
        }
    });

    editor.import({ drawflow: { Home: { data: data } } });
    markOrphanNodes();
    pushUndoState();
    scheduleCodeGen();
    document.getElementById('preset-select').value = "";
}

function findComponentById(id) {
    for (const cat of COMPONENT_REGISTRY) for (const comp of cat.components) if (comp.id === id) return comp;
    return null;
}

function validateArchitecture() {
    const errors = [];
    const warnings = [];
    const exportData = editor.export();
    const dfNodes = exportData.drawflow.Home.data;
    const nodeIds = Object.keys(dfNodes);
    if (nodeIds.length === 0) { showValidation(errors, warnings); return; }
    const types = nodeIds.map(id => dfNodes[id].name);
    const hasTokenizer = types.some(t => t.includes('tokenizer'));
    const hasEmbedding = types.includes('embedding');
    const hasOutput = types.includes('output');
    const hasAttention = types.some(t => t === 'attention' || t === 'grouped_query_attention' || t === 'multi_query_attention' || t === 'transformer_block');
    if (!hasTokenizer && !hasEmbedding) errors.push('Tokenizer veya Embedding eksik');
    if (!hasOutput) errors.push('LM Head (Cikis) node\'u eksik');
    if (!hasAttention) warnings.push('Attention yok - model baglam ogrenemez');
    const n_embd = cfgVal('cfg-n-embd', 16);
    const n_head = cfgVal('cfg-n-head', 4);
    if (n_embd % n_head !== 0) errors.push(`n_embd (${n_embd}) n_head (${n_head}) ile bolunmuyor`);
    const n_kv_groups = cfgVal('cfg-n-kv-groups', 2);
    if (types.includes('grouped_query_attention') || (types.includes('transformer_block') && nodeIds.some(id => dfNodes[id].data && dfNodes[id].data.attn_type === 'grouped_query_attention'))) {
        if (n_head % n_kv_groups !== 0) errors.push(`GQA: n_head (${n_head}) n_kv_groups (${n_kv_groups}) ile bolunmuyor`);
    }
    const orphanCount = nodeIds.filter(id => {
        const el = document.getElementById('node-' + id);
        return el && el.classList.contains('orphan-node');
    }).length;
    if (orphanCount > 0) warnings.push(`${orphanCount} baglantisiz node var`);
    showValidation(errors, warnings);
}

function showValidation(errors, warnings) {
    const container = document.getElementById('validation-msg');
    container.innerHTML = '';
    errors.forEach(e => { container.innerHTML += `<div class="val-error">${e}</div>`; });
    warnings.forEach(w => { container.innerHTML += `<div class="val-warn">${w}</div>`; });
}

function updateModelStats() {
    const cfg = getModelConfig();
    const exportData = editor.export();
    const chain = traceConnectedChain(exportData);
    const types = new Set(chain.map(n => n.name));
    const n_layer = cfg.n_layer || 1;
    const n_embd = cfg.n_embd || 16;
    const vocab_size = cfg.vocab_size || 65;
    const block_size = cfg.block_size || 16;
    let params = vocab_size * n_embd + block_size * n_embd;
    let layerParams = 0;
    if (types.has('attention') || types.has('grouped_query_attention') || types.has('transformer_block')) layerParams += 4 * n_embd * n_embd;
    if (types.has('swiglu') || (types.has('transformer_block'))) layerParams += 3 * n_embd * 4 * n_embd;
    else if (types.has('relu') || types.has('gelu')) layerParams += 2 * n_embd * 4 * n_embd;
    if (types.has('transformer_block')) layerParams = 4 * n_embd * n_embd + 3 * n_embd * 4 * n_embd;
    params += n_layer * layerParams + vocab_size * n_embd;
    const sizeMB = (params * 4 / 1024 / 1024).toFixed(1);
    const flopsPerToken = 2 * params;
    document.getElementById('stat-params').textContent = params > 1000000 ? (params / 1000000).toFixed(1) + 'M' : params > 1000 ? (params / 1000).toFixed(1) + 'K' : params;
    document.getElementById('stat-size').textContent = sizeMB + ' MB';
    document.getElementById('stat-flops').textContent = flopsPerToken > 1000000 ? (flopsPerToken / 1000000).toFixed(1) + 'M' : flopsPerToken > 1000 ? (flopsPerToken / 1000).toFixed(1) + 'K' : flopsPerToken;
}

function scheduleCodeGen() {
    clearTimeout(codeGenTimer);
    updateModelStats();
    codeGenTimer = setTimeout(() => { generateCode(); }, 600);
}

async function loadDatasets() {
    const sel = document.getElementById('dataset-select');
    const info = document.getElementById('dataset-info');
    sel.innerHTML = '<option value="">-- Veri Seti Secin --</option>';
    try {
        const resp = await fetch('http://localhost:5000/api/datasets');
        const datasets = await resp.json();
        datasets.forEach(ds => {
            const opt = document.createElement('option');
            opt.value = ds.filename;
            opt.textContent = `${ds.label} (${formatSize(ds.size)})`;
            opt.dataset.lines = ds.lines;
            opt.dataset.sample = ds.sample;
            sel.appendChild(opt);
        });
        if (datasets.length > 0) { sel.value = currentDataset; onDatasetChange(currentDataset); }
    } catch (e) {
        sel.innerHTML = '<option value="names.txt">Names (Yerel)</option>';
        info.textContent = 'Sunucuya baglanilamadi.';
    }
}

function onDatasetChange(val) {
    currentDataset = val;
    const info = document.getElementById('dataset-info');
    const opt = document.querySelector(`#dataset-select option[value="${val}"]`);
    if (opt && opt.dataset.lines) info.innerHTML = `${opt.dataset.lines} satir <span class="dataset-badge">${val}</span>`;
    else info.textContent = val ? `Secili: ${val}` : '';
}

async function uploadDataset(input) {
    const file = input.files[0]; if (!file) return;
    const info = document.getElementById('dataset-info'); info.textContent = 'Yukleniyor...';
    try {
        const formData = new FormData(); formData.append('file', file);
        const resp = await fetch('http://localhost:5000/api/datasets/upload', { method: 'POST', body: formData });
        const result = await resp.json();
        if (result.error) info.textContent = 'Hata: ' + result.error;
        else { currentDataset = result.filename; await loadDatasets(); info.textContent = `Yuklendi! ${result.lines} satir`; }
    } catch (e) { info.textContent = 'Sunucu gerekli.'; }
    input.value = '';
}

function formatSize(bytes) { if (bytes < 1024) return bytes + ' B'; if (bytes < 1048576) return (bytes / 1024).toFixed(1) + ' KB'; return (bytes / 1048576).toFixed(1) + ' MB'; }

function clearCanvas() {
    editor.clear(); closeCodePanel(); closeConsole(); closeInference();
    undoStack = []; redoStack = [];
    if (window.lossChart) { window.lossChart.data.labels = []; window.lossChart.data.datasets[0].data = []; window.lossChart.update(); }
}

function closeCodePanel() { document.getElementById('code-panel').style.display = 'none'; }
function closeConsole() { document.getElementById('console-panel').style.display = 'none'; }
function closeInference() { document.getElementById('inference-panel').style.display = 'none'; }

function pushUndoState() {
    const state = JSON.stringify(editor.export());
    if (undoStack.length > 0 && undoStack[undoStack.length - 1] === state) return;
    undoStack.push(state);
    if (undoStack.length > MAX_UNDO) undoStack.shift();
    redoStack = [];
}

function undo() {
    if (undoStack.length <= 1) return;
    redoStack.push(undoStack.pop());
    const prev = undoStack[undoStack.length - 1];
    editor.import(JSON.parse(prev));
    markOrphanNodes();
    scheduleCodeGen();
}

function redo() {
    if (redoStack.length === 0) return;
    undoStack.push(redoStack.pop());
    const state = undoStack[undoStack.length - 1];
    editor.import(JSON.parse(state));
    markOrphanNodes();
    scheduleCodeGen();
}

function saveArchitecture() {
    const data = { drawflow: editor.export(), config: getModelConfig(), dataset: currentDataset, timestamp: new Date().toISOString() };
    localStorage.setItem('llm_arch_save', JSON.stringify(data));
    showToast('Mimari kaydedildi!', 'success');
}

function loadArchitecture() {
    const saved = localStorage.getItem('llm_arch_save');
    if (!saved) { showToast('Kayitli mimari yok', 'warn'); return; }
    try {
        const data = JSON.parse(saved);
        editor.import(data.drawflow);
        if (data.config) Object.entries(data.config).forEach(([key, val]) => { const el = document.getElementById('cfg-' + key.replace('_', '-')); if (el) el.value = val; });
        if (data.dataset) { currentDataset = data.dataset; document.getElementById('dataset-select').value = data.dataset; }
        markOrphanNodes(); undoStack = []; redoStack = []; pushUndoState(); scheduleCodeGen();
        showToast('Mimari yuklendi!', 'success');
    } catch (e) { showToast('Yukleme hatasi: ' + e.message, 'error'); }
}

function exportArchitecture() {
    const data = { drawflow: editor.export(), config: getModelConfig(), dataset: currentDataset, timestamp: new Date().toISOString() };
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a'); a.href = url; a.download = 'llm_arch_' + Date.now() + '.json'; a.click();
    URL.revokeObjectURL(url);
    showToast('Disa aktarildi', 'success');
}

function importArchitecture() {
    const input = document.createElement('input'); input.type = 'file'; input.accept = '.json';
    input.onchange = (e) => {
        const file = e.target.files[0]; if (!file) return;
        const reader = new FileReader();
        reader.onload = (ev) => {
            try {
                const data = JSON.parse(ev.target.result);
                editor.import(data.drawflow);
                if (data.config) Object.entries(data.config).forEach(([key, val]) => { const el = document.getElementById('cfg-' + key.replace('_', '-')); if (el) el.value = val; });
                if (data.dataset) { currentDataset = data.dataset; document.getElementById('dataset-select').value = data.dataset; }
                markOrphanNodes(); undoStack = []; redoStack = []; pushUndoState(); scheduleCodeGen();
                showToast('Ice aktarildi!', 'success');
            } catch (err) { showToast('Gecersiz dosya', 'error'); }
        };
        reader.readAsText(file);
    };
    input.click();
}

function initLossChart() {
    const ctx = document.getElementById('loss-chart');
    if (!ctx) return;
    window.lossChart = new Chart(ctx, {
        type: 'line',
        data: { labels: [], datasets: [{ label: 'Loss', data: [], borderColor: '#e0af68', backgroundColor: 'rgba(224, 175, 104, 0.1)', borderWidth: 2, pointRadius: 2, pointBackgroundColor: '#e0af68', fill: true, tension: 0.3 }] },
        options: { responsive: false, animation: { duration: 0 }, scales: { x: { display: true, title: { display: true, text: 'Adim', color: '#565f89' }, ticks: { color: '#565f89' }, grid: { color: '#2f3346' } }, y: { display: true, title: { display: true, text: 'Loss', color: '#565f89' }, ticks: { color: '#565f89' }, grid: { color: '#2f3346' } } }, plugins: { legend: { labels: { color: '#c0caf5' } } } }
    });
}

function showToast(msg, type) {
    const container = document.getElementById('toast-container');
    const toast = document.createElement('div');
    toast.className = 'toast ' + (type || '');
    toast.textContent = msg;
    container.appendChild(toast);
    setTimeout(() => { if (toast.parentNode) toast.parentNode.removeChild(toast); }, 3000);
}

function showOnboarding() { document.getElementById('onboarding-overlay').style.display = 'flex'; localStorage.setItem('llm_onboarding_seen', '1'); }
function hideOnboarding() { document.getElementById('onboarding-overlay').style.display = 'none'; }

function runInference() {
    const prompt = document.getElementById('inf-prompt').value;
    const temp = parseFloat(document.getElementById('inf-temp').value) || 0.8;
    const maxTokens = parseInt(document.getElementById('inf-max').value) || 30;
    const output = document.getElementById('inference-output');
    output.textContent = 'Uretiyor...';
    const code = document.getElementById('code-output').textContent;
    if (!code || !window.pyodide) { output.textContent = 'Once kodu Pyodide ile calistirin.'; return; }
    const infCode = generateInferenceCode(prompt, temp, maxTokens);
    window.pyodide.runPythonAsync(infCode).then(() => {
        output.textContent = window.pyodide.runPython('_last_generated_text') || '(cikti yok)';
    }).catch(err => { output.textContent = 'Hata: ' + err.message; });
}

function generateInferenceCode(prompt, temp, maxTokens) {
    return `
_last_generated_text = ""
try:
    clear_cache()
    token_id = BOS
    sample = []
    for pos_id in range(${maxTokens}):
        logits = forward(token_id if token_id < vocab_size else 0, pos_id)
        probs = softmax([l * ${(1/temp).toFixed(2)} for l in logits])
        token_id = random.choices(range(len(probs)), weights=[p.data for p in probs])[0]
        if token_id == BOS: break
        if token_id < len(tok.vocab) if hasattr(tok, 'vocab') else len(tok.uchars): sample.append(token_id)
    _last_generated_text = tok.decode(sample)
    print('Uretilen:', _last_generated_text)
except Exception as e:
    _last_generated_text = "Hata: " + str(e)
`;
}
