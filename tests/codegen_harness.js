// Gercek web_ui/js dosyalarini (app.js + codegen.js) DOM taklidiyle calistirir.
// stdin: JSON istek listesi, stdout: JSON sonuc listesi.
//   { preset | chain: [node tipleri], edges: [[kaynak, hedef, giris_no]], block: {node parametreleri}, nodes: {sira: {parametreler}},
//     click: tiklanan parametre, change: {config alani: yeni deger}, cfg: {n_embd, n_layer, ...}, kind: "py" | "pt",
//     prompt: metin uretme panelinin kodunu da dondurur }
// Sonuc: { code, errors: [...], warnings: [...], params: <istatistik parametre sayisi>, html: <block node html> }
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const WEB = path.join(__dirname, '..', 'web_ui');
const html = fs.readFileSync(path.join(WEB, 'index.html'), 'utf8');
const scripts = [...html.matchAll(/<script src="(js\/[^"]+)"/g)].map(m => m[1]);
const CFG_IDS = {
    warmup_steps: 'cfg-warmup-steps', type_vocab_size: 'cfg-type-vocab', hidden_dropout_prob: 'cfg-hidden-dropout',
    attention_probs_dropout_prob: 'cfg-attn-dropout', initializer_range: 'cfg-init-range', layer_norm_eps: 'cfg-ln-eps',
    n_embd: 'cfg-n-embd', vocab_size: 'cfg-vocab', n_layer: 'cfg-n-layer', block_size: 'cfg-block',
    n_head: 'cfg-n-head', n_kv_groups: 'cfg-n-kv-groups', learning_rate: 'cfg-lr', train_steps: 'cfg-steps',
    optimizer: 'cfg-optimizer', lr_schedule: 'cfg-lr-schedule',
};

function defaultValue(id) {
    const input = html.match(new RegExp(`<input[^>]*id="${id}"[^>]*>`));
    if (input) return (input[0].match(/value="([^"]*)"/) || [])[1] || '';
    const select = html.match(new RegExp(`<select[^>]*id="${id}"[^>]*>\\s*<option value="([^"]*)"`));
    return select ? select[1] : '';
}

function makeContext() {
    const elements = {};
    const getElementById = id => elements[id] || (elements[id] = {
        id, value: defaultValue(id), textContent: '', innerHTML: '', style: {}, dataset: {},
        removeAttribute() {}, appendChild() {}, addEventListener() {}, closest() { return null; },
        classList: { add() {}, remove() {}, contains() { return false; } },
    });
    const ctx = {
        console, setTimeout: () => 0, clearTimeout: () => {},
        window: { addEventListener() {} },
        document: { getElementById, querySelector: () => null, querySelectorAll: () => [], addEventListener() {},
                    createElement: () => ({ style: {}, dataset: {}, appendChild() {} }), body: { appendChild() {} } },
        localStorage: { getItem: () => null, setItem() {} },
    };
    vm.createContext(ctx);
    for (const s of scripts) vm.runInContext(fs.readFileSync(path.join(WEB, s), 'utf8'), ctx, { filename: s });
    vm.runInContext(`
        editor = {
            state: { drawflow: { Home: { data: {} } } },
            get drawflow() { return this.state; },  // gercek Drawflow: editor.drawflow = { drawflow: { Home: ... } }
            clear() { this.state = { drawflow: { Home: { data: {} } } }; },
            import(d) { this.state = JSON.parse(JSON.stringify(d)); },
            export() { return JSON.parse(JSON.stringify(this.state)); },
        };`, ctx);
    return { ctx, getElementById };
}

function run(req) {
    const { ctx, getElementById } = makeContext();
    if (req.chain) {
        ctx.__chain = {
            nodes: req.chain.map((type, i) => ({ type, x: 0, y: i * 80 })),
            connections: req.edges || req.chain.slice(1).map((_, i) => [i, i + 1]),
            config: {}, blockConfig: {},
        };
        vm.runInContext('COMPONENT_PRESETS.__test = __chain; loadPreset("__test");', ctx);
    } else {
        vm.runInContext(`if (!COMPONENT_PRESETS[${JSON.stringify(req.preset)}]) throw new Error('preset yok: ${req.preset}'); loadPreset(${JSON.stringify(req.preset)});`, ctx);
    }
    for (const [k, v] of Object.entries(req.cfg || {})) getElementById(CFG_IDS[k]).value = String(v);
    for (const [k, v] of Object.entries(req.change || {})) getElementById(CFG_IDS[k]).value = String(v);
    ctx.__changes = Object.keys(req.change || {}).map(k => CFG_IDS[k]);
    if (req.restore) { ctx.__restore = req.restore; vm.runInContext('applyModelConfig(__restore)', ctx); }
    ctx.__block = req.block || {};
    ctx.__click = req.click || null;
    ctx.__nodes = req.nodes || {};
    ctx.__prompt = req.prompt === undefined ? null : req.prompt;
    vm.runInContext(`
        Object.values(editor.drawflow.drawflow.Home.data).forEach(n => {
            if (n.name.endsWith('_block')) Object.assign(n.data, __block);
            // Node uzerindeki bir secime tek tiklama
            if (n.name.endsWith('_block') && __click) cycleParamValue({ dataset: { param: __click }, textContent: String(n.data[__click]), closest: () => ({ id: 'node-' + n.id }) });
        });
        Object.entries(__nodes).forEach(([i, p]) => Object.assign(editor.drawflow.drawflow.Home.data[Number(i) + 1].data, p));
        __changes.forEach(id => onConfigChange({ target: { id } }));
        __saved = JSON.parse(JSON.stringify(getModelConfig()));
        updateModelStats(); validateArchitecture();
        ${req.kind === 'pt' ? 'generatePyTorchCode' : 'generateCode'}();
        __out = {
            config: __saved,
            inference: __prompt === null ? null : generateInferenceCode(__prompt, 0.8, 5),
            html: Object.values(editor.drawflow.drawflow.Home.data).filter(n => n.name.endsWith('_block'))
                .map(n => buildNodeHtml(n.name, findComponentById(n.name), '', n.data)).join(''),
        };`, ctx);
    const msgs = cls => [...getElementById('validation-msg').innerHTML.matchAll(new RegExp(`<div class="${cls}">(.*?)</div>`, 'g'))].map(m => m[1]);
    return {
        code: getElementById('code-output').textContent, errors: msgs('val-error'), warnings: msgs('val-warn'),
        params: getElementById('stat-params').dataset.raw, html: ctx.__out.html, config: ctx.__out.config, inference: ctx.__out.inference,
    };
}

const requests = JSON.parse(fs.readFileSync(0, 'utf8'));
process.stdout.write(JSON.stringify(requests.map(r => {
    try { return run(r); } catch (e) { return { exception: String(e && e.stack || e) }; }
})));
