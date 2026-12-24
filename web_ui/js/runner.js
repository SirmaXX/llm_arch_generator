// Uretilen kodu calistirma: tarayicida (Pyodide) veya yerel sunucuda; loss grafigi ve metin uretme.

let trainedModel = null;     // metin uretme panelinin kullandigi model: { generate(prompt, temperature, maxTokens) }
let currentServerPid = null;
let stopRequested = false;

function appendConsole(text) {
    const output = document.getElementById('console-output');
    output.textContent += text;
    output.scrollTop = output.scrollHeight;
    text.split('\n').forEach(readProgress);
}

// Konsol satirindan loss grafigini ve gercek sozluk boyutunu gunceller
function readProgress(line) {
    const step = line.match(/Adim\s+(\d+)\s*\|\s*Loss:\s*([\d.]+)/);
    if (step && window.lossChart) {
        window.lossChart.data.labels.push(step[1]);
        window.lossChart.data.datasets[0].data.push(parseFloat(step[2]));
        window.lossChart.update();
    }
    const vocab = line.match(/^Vocab: (\d+),/);
    if (vocab) { document.getElementById('cfg-vocab').value = vocab[1]; updateModelStats(); }
}

function resetLossChart() {
    if (!window.lossChart) return;
    window.lossChart.data.labels = [];
    window.lossChart.data.datasets[0].data = [];
    window.lossChart.update();
}

// Calistirilabilir kod varsa konsolu hazirlayip kodu dondurur
function startRun(buttonId, target) {
    if (!shownCodeKind) { showToast('Once kod uretin', 'warn'); return null; }
    if (shownCodeKind === 'error') { showToast('Once soldaki hatalari duzeltin', 'error'); return null; }
    if (shownCodeKind === 'pt' && target === 'browser') { showToast("PyTorch tarayicida calismaz: 'Sunucuda Calistir'i kullanin", 'warn'); return null; }
    document.getElementById('console-panel').style.display = 'flex';
    document.getElementById('loss-chart-panel').style.display = 'block';
    document.getElementById('console-output').textContent = '';
    ['btn-run', 'btn-local', 'btn-generate'].forEach(id => { document.getElementById(id).disabled = true; });
    document.getElementById(buttonId).textContent = 'Calisiyor...';
    document.getElementById('btn-stop').style.display = 'inline-block';
    resetLossChart();
    trainedModel = null;
    stopRequested = false;
    return document.getElementById('code-output').textContent;
}

function finishRun(model) {
    trainedModel = model;
    ['btn-run', 'btn-local'].forEach(id => { document.getElementById(id).disabled = false; });
    document.getElementById('btn-run').textContent = 'Tarayicida Calistir';
    document.getElementById('btn-local').textContent = 'Sunucuda Calistir';
    document.getElementById('btn-stop').style.display = 'none';
    document.getElementById('btn-generate').disabled = !model;
}

// Tarayicida her egitim adimindan sonra cagrilir: ekran yenilenir ve Durdur dugmesi islenir
window.trainingPause = () => new Promise((resolve, reject) => {
    setTimeout(() => stopRequested ? reject(new Error('Durduruldu')) : resolve(), 0);
});

function withTrainingPauses(code) {
    return code.replace(/^( +)print\(f'Adim .*$/m, (line, indent) => `${line}\n${indent}await __import__('js').trainingPause()`);
}

async function runInBrowser() {
    const code = startRun('btn-run', 'browser');
    if (code === null) return;
    let model = null;
    try {
        if (!window.pyodide) {
            appendConsole('Pyodide yukleniyor...\n');
            window.pyodide = await loadPyodide();
        }
        const py = window.pyodide;
        py.setStdout({ batched: text => appendConsole(text + '\n') });
        py.setStderr({ batched: text => appendConsole(text + '\n') });
        const dataset = await fetch('/api/datasets/' + encodeURIComponent(currentDataset)).catch(() => null);
        if (dataset && dataset.ok) py.FS.writeFile(currentDataset, await dataset.text());
        const namespace = py.globals.get('dict')();  // onceki calistirmanin degiskenleri karismasin
        await py.runPythonAsync(withTrainingPauses(code), { globals: namespace });
        appendConsole('---\nTamamlandi.');
        model = {
            generate: async (prompt, temperature, maxTokens) => {
                await py.runPythonAsync(generateInferenceCode(prompt, temperature, maxTokens), { globals: namespace });
                return namespace.get('_last_generated_text');
            },
        };
    } catch (err) {
        appendConsole(stopRequested ? '\nDurduruldu.' : '\nHATA: ' + err.message);
    }
    finishRun(model);
}

async function runOnServer() {
    const code = startRun('btn-local', 'server');
    if (code === null) return;
    let model = null;
    try {
        const resp = await fetch('/api/run', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ code, dataset: currentDataset }) });
        if (!resp.ok) throw new Error('Sunucu yaniti: ' + resp.status);
        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split('\n');
            buffer = lines.pop();
            lines.filter(line => line.startsWith('data: ')).map(line => JSON.parse(line.slice(6))).forEach(msg => {
                if (msg.type === 'start') currentServerPid = msg.pid;
                else if (msg.type === 'stdout') appendConsole(msg.data);
                else if (msg.type === 'error') appendConsole('\nHATA: ' + msg.data);
                else if (msg.type === 'exit') {
                    appendConsole(stopRequested ? '\nDurduruldu.' : msg.code === 0 ? '---\nTamamlandi.' : `---\nHata ile bitti (kod ${msg.code})`);
                    if (msg.ready) model = serverModel(currentServerPid);
                }
            });
        }
    } catch (err) {
        appendConsole('\nHATA: ' + err.message + '\nSunucuyu baslatin: python3 python_core/server.py');
    }
    currentServerPid = null;
    finishRun(model);
}

function serverModel(pid) {
    return {
        generate: async (prompt, temperature, maxTokens) => {
            const resp = await fetch('/api/generate/' + pid, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ prompt, temperature, max_tokens: maxTokens }) });
            const result = JSON.parse(await resp.text());
            if (result.error) throw new Error(result.error);
            return result.text;
        },
    };
}

async function stopRun() {
    stopRequested = true;
    if (currentServerPid) await fetch('/api/stop/' + currentServerPid, { method: 'POST' }).catch(() => null);
}

function openInference() {
    document.getElementById('inference-panel').style.display = 'flex';
    if (!trainedModel) document.getElementById('inference-output').textContent = "Once modeli egitin: 'Tarayicida Calistir' veya 'Sunucuda Calistir'.";
}

async function runInference() {
    const output = document.getElementById('inference-output');
    if (!trainedModel) { openInference(); return; }
    const prompt = document.getElementById('inf-prompt').value;
    const temperature = parseFloat(document.getElementById('inf-temp').value) || 0.8;
    const maxTokens = parseInt(document.getElementById('inf-max').value) || 30;
    output.textContent = 'Uretiyor...';
    try { output.textContent = await trainedModel.generate(prompt, temperature, maxTokens) || '(model bos metin uretti)'; }
    catch (err) { output.textContent = 'Hata: ' + err.message; }
}

function generateInferenceCode(prompt, temperature, maxTokens) {
    return `_last_generated_text = generate(${JSON.stringify(prompt)}, max_tokens=${maxTokens}, temperature=${temperature})`;
}

function copyCode() {
    const code = document.getElementById('code-output').textContent;
    if (!code) return;
    navigator.clipboard.writeText(code).then(() => {
        const btn = document.getElementById('btn-copy');
        btn.textContent = 'Kopyalandi!';
        setTimeout(() => { btn.textContent = 'Kopyala'; }, 1500);
    });
}

function downloadPyScript() {
    if (!shownCodeKind || shownCodeKind === 'error') { showToast('Once calisan bir kod uretin', 'warn'); return; }
    const name = shownCodeKind === 'pt' ? 'llm_model_pytorch.py' : 'llm_model.py';
    const url = URL.createObjectURL(new Blob([document.getElementById('code-output').textContent], { type: 'text/plain;charset=utf-8' }));
    const a = document.createElement('a');
    a.href = url;
    a.download = name;
    a.click();
    URL.revokeObjectURL(url);
    showToast('Indiriliyor: ' + name, 'success');
}
