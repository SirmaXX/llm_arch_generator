let editor;
let currentDataset = 'names.txt';
let undoStack = [];
let redoStack = [];
const MAX_UNDO = 30;
let codeGenTimer = null;

// Soldaki model ayarlari: config adi -> [element, varsayilan]. Okuma, kaydetme ve geri yukleme bunu kullanir.
const CONFIG_FIELDS = {
    n_embd: ['cfg-n-embd', 16], vocab_size: ['cfg-vocab', 65], n_layer: ['cfg-n-layer', 1], block_size: ['cfg-block', 16],
    n_head: ['cfg-n-head', 4], n_kv_groups: ['cfg-n-kv-groups', 2], learning_rate: ['cfg-lr', 0.01], train_steps: ['cfg-steps', 30],
    optimizer: ['cfg-optimizer', 'adam'], lr_schedule: ['cfg-lr-schedule', 'linear'], warmup_steps: ['cfg-warmup-steps', 5],
    type_vocab_size: ['cfg-type-vocab', 2], hidden_dropout_prob: ['cfg-hidden-dropout', 0.1], attention_probs_dropout_prob: ['cfg-attn-dropout', 0.1],
    initializer_range: ['cfg-init-range', 0.02], layer_norm_eps: ['cfg-ln-eps', 1e-12],
};
const FLOAT_FIELDS = ['learning_rate', 'hidden_dropout_prob', 'attention_probs_dropout_prob', 'initializer_range', 'layer_norm_eps'];

function getModelConfig() {
    const cfg = {};
    Object.entries(CONFIG_FIELDS).forEach(([key, [id, fallback]]) => {
        const raw = document.getElementById(id).value;
        const value = typeof fallback === 'string' ? raw : FLOAT_FIELDS.includes(key) ? parseFloat(raw) : parseInt(raw);
        cfg[key] = value === '' || Number.isNaN(value) ? fallback : value;
    });
    return cfg;
}

function applyModelConfig(saved) {
    Object.entries(CONFIG_FIELDS).forEach(([key, [id]]) => { if (saved[key] !== undefined) document.getElementById(id).value = saved[key]; });
}

// n_head ve n_kv_groups node'larda saklanir: soldaki deger degisince tum node'lara yazilir
function onConfigChange(e) {
    const param = { 'cfg-n-head': 'n_head', 'cfg-n-kv-groups': 'n_kv_groups' }[e.target.id];
    const nodes = editor.drawflow.drawflow.Home.data;
    Object.keys(nodes).forEach(id => {
        if (param && nodes[id].data[param] !== undefined) nodes[id].data[param] = getModelConfig()[param];
        refreshNodeHtml(id, nodes[id]);
    });
    markOrphanNodes();
    pushUndoState();
    scheduleCodeGen();
}

window.addEventListener('load', () => {
    buildDynamicSidebar();
    initDrawflow();
    loadDatasets();
    initLossChart();
    updateModelStats();
    Object.values(CONFIG_FIELDS).forEach(([id]) => document.getElementById(id).addEventListener('change', onConfigChange));
    if (!localStorage.getItem('llm_onboarding_seen')) showOnboarding();
    document.getElementById('inf-temp').addEventListener('input', e => { document.getElementById('inf-temp-val').textContent = e.target.value; });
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
            const nParams = comp.params ? comp.params.length : 0;
            const paramHint = nParams > 6 ? ` (${nParams} ayar)` : nParams > 0 ? ` (${comp.params.join(', ')})` : '';
            item.innerHTML = `<span>${comp.label}${paramHint}</span><span class="info-icon">i</span>`;
            container.appendChild(item);
        });
    });
    document.querySelectorAll('.draggable-item').forEach(item => {
        item.addEventListener('dragstart', (e) => {
            e.dataTransfer.setData('type', item.dataset.type);
            e.dataTransfer.setData('label', item.querySelector('span').innerText);
            e.dataTransfer.setData('inputs', item.dataset.inputs);
            e.dataTransfer.setData('outputs', item.dataset.outputs);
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
        const inputs = parseInt(e.dataTransfer.getData('inputs'));
        const outputs = parseInt(e.dataTransfer.getData('outputs'));
        const rect = id.getBoundingClientRect();
        const x = (e.clientX - rect.left + editor.precanvas.scrollLeft) / editor.zoom;
        const y = (e.clientY - rect.top + editor.precanvas.scrollTop) / editor.zoom;
        const newId = addNodeToDrawflow(type, label, x, y, inputs, outputs, defaultNodeData(type));
        autoConnectNode(newId, x, y);
        markOrphanNodes();
        pushUndoState();
        scheduleCodeGen();
    });
    document.addEventListener('keydown', (e) => {
        if (document.activeElement && ['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement.tagName)) return;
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
        const node = editor.drawflow.drawflow.Home.data[nodeId];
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

    // Secimlere bagli satirlari goster/gizle (orn. uzman sayilari yalnizca MoE'de)
    const syncRows = () => {
        const current = Object.assign({}, node.data);
        body.querySelectorAll('[data-param]').forEach(el => { current[el.dataset.param] = el.tagName === 'SELECT' ? el.value : parseFloat(el.value); });
        body.querySelectorAll('.ne-row').forEach(row => { row.style.display = node.name !== 'transformer_block' || isParamVisible(row.dataset.pname, current) ? '' : 'none'; });
    };

    params.forEach(p => {
        const row = document.createElement('div');
        row.className = 'ne-row';
        const label = document.createElement('label');
        label.textContent = p;
        row.appendChild(label);
        if (PARAM_HINTS[p]) {
            const hint = document.createElement('div');
            hint.className = 'ne-hint';
            hint.textContent = PARAM_HINTS[p];
            row.appendChild(hint);
        }

        if (CYCLE_PARAMS[p]) {
            const sel = document.createElement('select');
            sel.dataset.param = p;
            CYCLE_PARAMS[p].forEach(v => {
                const opt = document.createElement('option');
                opt.value = v; opt.textContent = v;
                if ((node.data[p] || defaultParam(node.name, p, getModelConfig())) === v) opt.selected = true;
                sel.appendChild(opt);
            });
            sel.addEventListener('change', syncRows);
            row.appendChild(sel);
        } else {
            const input = document.createElement('input');
            input.type = 'number';
            input.dataset.param = p;
            input.value = node.data[p] !== undefined ? node.data[p] : defaultParam(node.name, p, getModelConfig());
            if (p === 'exit_threshold') input.step = '0.05';
            input.addEventListener('input', syncRows);
            row.appendChild(input);
        }
        row.dataset.pname = p;
        body.appendChild(row);
    });

    syncRows();
    overlay.dataset.nodeId = nodeId;
    overlay.style.display = 'flex';
}

function saveNodeEditor() {
    const overlay = document.getElementById('node-editor-overlay');
    const nodeId = overlay.dataset.nodeId;
    const node = editor.drawflow.drawflow.Home.data[nodeId];
    if (!node) { closeNodeEditor(); return; }
    document.querySelectorAll('#node-editor-body [data-param]').forEach(el => {
        const p = el.dataset.param;
        const row = el.closest('.ne-row');
        if (row && row.style.display === 'none') return; // secimle ilgisiz (gizli) ayar -> atla
        if (el.tagName === 'SELECT') node.data[p] = el.value;
        else node.data[p] = Number(el.value) || 0;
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
    const dfData = editor.drawflow.drawflow.Home.data;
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
    const [from, to] = y > closestNode.pos_y ? [closestNode, newNode] : [newNode, closestNode];
    // Yalnizca bos girise baglanir: dolu girise ikinci baglanti gecersiz bir model olurdu
    const freeInput = Object.keys(to.inputs).find(name => to.inputs[name].connections.length === 0);
    if (freeInput && Object.keys(from.outputs).length > 0) editor.addConnection(from.id, to.id, 'output_1', freeInput);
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
        const node = editor.drawflow.drawflow.Home.data[nodeId];
        if (node && node.data) {
            node.data[paramKey] = newVal;
            // Secime bagli satirlar (n_kv_groups, uzman sayilari...) eklenir/silinir
            refreshNodeHtml(nodeId, node);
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
            const node = editor.drawflow.drawflow.Home.data[nodeId];
            if (node && node.data) {
                node.data[paramKey] = Number(newVal) || 0;
                refreshNodeHtml(nodeId, node);
            }
        }
        pushUndoState();
        scheduleCodeGen();
    };
    input.addEventListener('blur', finish);
    input.addEventListener('keydown', (e) => { if (e.key === 'Enter') finish(); if (e.key === 'Escape') { input.value = currentVal; finish(); } });
}

// LM Head'e ulasmayan node'lari soluk gosterir ve dogrulama mesajlarini yeniler
function markOrphanNodes() {
    const orphans = validateArchitecture().orphans.map(n => String(n.id));
    Object.keys(editor.drawflow.drawflow.Home.data).forEach(id => {
        const el = document.querySelector(`#node-${id}`);
        if (el) el.classList.toggle('orphan-node', orphans.includes(id));
    });
}

function defaultNodeData(type) {
    const comp = findComponentById(type), cfg = getModelConfig(), data = {};
    ((comp && comp.params) || []).forEach(p => { data[p] = defaultParam(type, p, cfg); });
    return data;
}

function addNodeToDrawflow(type, label, x, y, inputs, outputs, data) {
    const comp = findComponentById(type);
    const html = buildNodeHtml(type, comp, comp ? comp.label : label, data);
    return editor.addNode(type, inputs, outputs, x, y, type, data, html);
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
        const flows = { post: 'Attn-Norm-+-MLP-Norm-+', sandwich: 'Norm-Attn-Norm-+-Norm-MLP-Norm-+', sandwich_residual: 'Norm-Attn-+-Norm-Norm-MLP-+-Norm' };
        paramHtml += '<div class="block-flow">' + (data.residual_type === 'parallel' ? 'Norm-(Attn & MLP)-+' : flows[data.norm_pos] || 'Norm-Attn-+-Norm-MLP-+') + '</div>';
        paramHtml += '<div class="block-nx">x' + nLayer + '</div>';
        if (data.loop_count > 1) {
            const prelude = data.loop_prelude || 0, coda = data.loop_coda || 0;
            const parts = [prelude > 0 ? prelude + ' giris' : '', (nLayer - prelude - coda) + ' katman x ' + data.loop_count + ' tur', coda > 0 ? coda + ' cikis' : ''];
            paramHtml += ' <div class="block-loop">&#8635; ' + parts.filter(Boolean).join(' &rarr; ') + '</div>';
        }
        paramHtml += '<div class="node-param"><span class="param-label">Norm:</span><span class="param-value cycle" data-param="norm_type">' + normType + '</span></div>';
        paramHtml += '<div class="node-param"><span class="param-label">Attn:</span><span class="param-value cycle" data-param="attn_type">' + attnType + '</span></div>';
        paramHtml += '<div class="node-param"><span class="param-label">MLP:</span><span class="param-value cycle" data-param="mlp_type">' + mlpType + '</span></div>';
        paramHtml += '<div class="node-param"><span class="param-label">Pos:</span><span class="param-value cycle" data-param="pos_type">' + posType + '</span></div>';
        paramHtml += '<div class="node-param"><span class="param-label">n_head:</span><span class="param-value" data-param="n_head">' + nHead + '</span></div>';
        if (attnType === 'grouped_query_attention') {
            paramHtml += '<div class="node-param"><span class="param-label">n_kv_groups:</span><span class="param-value" data-param="n_kv_groups">' + nKvGroups + '</span></div>';
        }
        // Diger ayarlardan yalnizca gecerli ve varsayilandan farkli olanlar (tamami: cift tikla)
        const shown = ['norm_type', 'attn_type', 'mlp_type', 'pos_type', 'n_head', 'n_kv_groups'];
        const always = ['n_experts', 'n_active_experts', 'mla_latent_dim'];
        ((comp && comp.params) || []).filter(p => !shown.includes(p) && isParamVisible(p, data)).forEach(p => {
            const val = data[p] !== undefined ? data[p] : BLOCK_PARAM_DEFAULTS[p];
            if (val === BLOCK_PARAM_DEFAULTS[p] && !always.includes(p)) return;
            paramHtml += '<div class="node-param"><span class="param-label">' + p + ':</span><span class="param-value' + (CYCLE_PARAMS[p] ? ' cycle' : '') + '" data-param="' + p + '">' + val + '</span></div>';
        });
    } else if (type === 'encoder_block') {
        const nLayer = parseInt(document.getElementById('cfg-n-layer').value) || 1;
        const normType = data.norm_type || 'layernorm';
        const mlpType = data.mlp_type || 'gelu';
        const nHead = data.n_head || 4;
        paramHtml += '<div class="block-flow">Norm-BidirAttn-+-Norm-MLP-+</div>';
        paramHtml += '<div class="block-nx">x' + nLayer + '</div>';
        paramHtml += '<div class="node-param"><span class="param-label">Norm:</span><span class="param-value cycle" data-param="norm_type">' + normType + '</span></div>';
        paramHtml += '<div class="node-param"><span class="param-label">MLP:</span><span class="param-value cycle" data-param="mlp_type">' + mlpType + '</span></div>';
        paramHtml += '<div class="node-param"><span class="param-label">n_head:</span><span class="param-value" data-param="n_head">' + nHead + '</span></div>';
    } else if (comp && comp.params && comp.params.length > 0) {
        comp.params.forEach(p => {
            const val = data[p] !== undefined ? data[p] : defaultParam(type, p, getModelConfig());
            const isCycle = CYCLE_PARAMS[p] ? ' cycle' : '';
            paramHtml += '<div class="node-param"><span class="param-label">' + p + ':</span><span class="param-value' + isCycle + '" data-param="' + p + '">' + val + '</span></div>';
        });
    }
    const title = comp ? comp.label : label;
    const content = (type === 'transformer_block' || type === 'encoder_block') ? paramHtml : ('Tip: ' + type.toUpperCase() + paramHtml);
    return '<div class="title">' + title + '</div><div class="content">' + content + '</div>';
}

function loadPreset(key) {
    if (!key) return;
    clearCanvas();
    const preset = COMPONENT_PRESETS[key];
    applyModelConfig(preset.config);

    // Tum drawflow data yapisini elle insa edip import et (en guvenilir yontem)
    const data = {};
    preset.nodes.forEach((n, idx) => {
        const id = idx + 1;
        const comp = findComponentById(n.type);
        const label = comp ? comp.label : n.type.toUpperCase();
        const numIn = comp ? comp.inputs : 1;
        const numOut = comp ? comp.outputs : 1;
        const nodeData = Object.assign(defaultNodeData(n.type), BLOCK_NODES.includes(n.type) ? preset.blockConfig : {});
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
    preset.connections.forEach(([fromIdx, toIdx, inputNo]) => {
        const input = 'input_' + (inputNo || 1);
        const fromId = fromIdx + 1;
        const toId = toIdx + 1;
        if (data[fromId] && data[toId]) {
            if (data[fromId].outputs['output_1']) data[fromId].outputs['output_1'].connections.push({ node: String(toId), output: input });
            if (data[toId].inputs[input]) data[toId].inputs[input].connections.push({ node: String(fromId), input: 'output_1' });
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
    const model = readCanvasModel();
    showValidation(model.empty ? [] : model.errors, model.warnings);
    return model;
}

function showValidation(errors, warnings) {
    const escape = text => text.replace(/&/g, '&amp;').replace(/</g, '&lt;');
    document.getElementById('validation-msg').innerHTML = errors.map(e => `<div class="val-error">${escape(e)}</div>`)
        .concat(warnings.map(w => `<div class="val-warn">${escape(w)}</div>`)).join('');
}

function updateModelStats() {
    const model = readCanvasModel();
    const show = (id, text) => { document.getElementById(id).textContent = text; };
    if (model.errors.length > 0) { ['stat-params', 'stat-size', 'stat-flops'].forEach(id => show(id, '-')); return; }
    const { params, flops } = countCanvasModel(model, model.cfg.vocab_size);
    const short = n => n > 1000000 ? (n / 1000000).toFixed(1) + 'M' : n > 1000 ? (n / 1000).toFixed(1) + 'K' : String(n);
    document.getElementById('stat-params').dataset.raw = params;
    show('stat-params', short(params));
    show('stat-size', formatSize(params * 4));
    show('stat-flops', short(flops));
}

// Yalnizca bu tuvalde ise yarayan ayarlari goster
function syncConfigVisibility() {
    const nodes = Object.values(editor.drawflow.drawflow.Home.data);
    const show = (id, visible) => {
        const field = document.getElementById(id).closest('label');
        if (field) field.style.display = visible ? '' : 'none';
    };
    document.getElementById('bert-config').style.display = nodes.some(n => n.name === 'encoder_block') ? 'block' : 'none';
    show('cfg-warmup-steps', getModelConfig().lr_schedule === 'warmup_cosine');
    show('cfg-n-kv-groups', nodes.some(n => n.name === 'grouped_query_attention' || n.data.attn_type === 'grouped_query_attention'));
}

function scheduleCodeGen() {
    clearTimeout(codeGenTimer);
    syncConfigVisibility();
    updateModelStats();
    codeGenTimer = setTimeout(() => {
        if (Object.keys(editor.drawflow.drawflow.Home.data).length === 0) return;
        if (shownCodeKind === 'pt') generatePyTorchCode(); else generateCode();
    }, 600);
}

async function loadDatasets() {
    const sel = document.getElementById('dataset-select');
    const info = document.getElementById('dataset-info');
    sel.innerHTML = '<option value="">-- Veri Seti Secin --</option>';
    try {
        const resp = await fetch('/api/datasets');
        const datasets = await resp.json();
        datasets.forEach(ds => {
            const opt = document.createElement('option');
            opt.value = ds.filename;
            opt.textContent = `${ds.label} (${formatSize(ds.size)})`;
            opt.dataset.lines = ds.lines;
            opt.dataset.sample = ds.sample;
            sel.appendChild(opt);
        });
        if (datasets.length > 0) {
            if (!datasets.some(ds => ds.filename === currentDataset)) currentDataset = datasets[0].filename;
            sel.value = currentDataset;
            onDatasetChange(currentDataset);
        }
    } catch (e) {
        sel.innerHTML = '<option value="">Ornek metinler (sunucu yok)</option>';
        info.textContent = 'Veri setleri icin: python3 python_core/server.py';
    }
}

function onDatasetChange(val) {
    currentDataset = val || 'names.txt';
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
        const resp = await fetch('/api/datasets/upload', { method: 'POST', body: formData });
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
    resetLossChart();
    validateArchitecture(); updateModelStats();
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

function restoreArchitecture(data) {
    editor.import(data.drawflow);
    applyModelConfig(data.config || {});
    const select = document.getElementById('dataset-select');
    if (data.dataset && [...select.options].some(o => o.value === data.dataset)) { select.value = data.dataset; onDatasetChange(data.dataset); }
    markOrphanNodes(); undoStack = []; redoStack = []; pushUndoState(); scheduleCodeGen();
}

function loadArchitecture() {
    const saved = localStorage.getItem('llm_arch_save');
    if (!saved) { showToast('Kayitli mimari yok', 'warn'); return; }
    try {
        restoreArchitecture(JSON.parse(saved));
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
                restoreArchitecture(JSON.parse(ev.target.result));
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
