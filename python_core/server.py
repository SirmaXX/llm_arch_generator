import subprocess
import sys
import os
import json
import socket
import threading
from flask import Flask, request, Response, send_from_directory

app = Flask(__name__)

RUNNING_PROCESSES = {}  # pid -> egitimi suren surec
TRAINED_MODELS = {}     # pid -> egitimi bitmis, prompt bekleyen surec (en fazla bir tane)
process_lock = threading.Lock()
generate_lock = threading.Lock()
process_counter = 0

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
WEB_UI_DIR = os.path.join(PROJECT_DIR, 'web_ui')
DATASETS_DIR = os.path.join(PROJECT_DIR, 'datasets')

# Uretilen kod bu surecte calisir. generate() tanimliysa surec egitimden sonra acik kalir ve
# stdin'den gelen istekleri yanitlar; sunucu kapaninca stdin biter, surec de kapanir.
CONTROL = '\x1e'  # program ciktisindan ayirt etmek icin kontrol satirlarinin isareti
RUNNER = r"""
import json, sys
namespace = {'__name__': '__main__'}
exec(compile(json.loads(sys.stdin.readline()), 'llm_model.py', 'exec'), namespace)
if 'generate' in namespace:
    print('\x1e', flush=True)
    for line in sys.stdin:
        try: reply = {'text': namespace['generate'](**json.loads(line))}
        except Exception as e: reply = {'error': f'{type(e).__name__}: {e}'}
        print('\x1e' + json.dumps(reply), flush=True)
"""


@app.route('/')
def serve_index():
    return send_from_directory(WEB_UI_DIR, 'index.html')


@app.route('/<path:filename>')
def serve_static(filename):
    return send_from_directory(WEB_UI_DIR, filename)


@app.route('/api/datasets', methods=['GET'])
def list_datasets():
    datasets = []
    if os.path.isdir(DATASETS_DIR):
        for fname in sorted(os.listdir(DATASETS_DIR)):
            fpath = os.path.join(DATASETS_DIR, fname)
            if os.path.isfile(fpath):
                size = os.path.getsize(fpath)
                with open(fpath, 'r', encoding='utf-8', errors='ignore') as f:
                    sample = f.read(500)
                    lines = f.readlines()
                    line_count = sum(1 for _ in open(fpath, 'r', encoding='utf-8', errors='ignore'))
                datasets.append({
                    'id': fname,
                    'label': fname.replace('.txt', '').replace('_', ' ').title(),
                    'filename': fname,
                    'size': size,
                    'lines': line_count,
                    'sample': sample[:200]
                })
    return json.dumps(datasets)


@app.route('/api/datasets/<filename>', methods=['GET'])
def get_dataset(filename):
    # Tarayicida calistirma (Pyodide) veri setini buradan alir
    return send_from_directory(DATASETS_DIR, filename, mimetype='text/plain')


@app.route('/api/datasets/upload', methods=['POST'])
def upload_dataset():
    if 'file' not in request.files:
        return json.dumps({'error': 'Dosya bulunamadi'}), 400
    f = request.files['file']
    if f.filename == '':
        return json.dumps({'error': 'Dosya secilmedi'}), 400
    
    safe_name = "".join(c for c in f.filename if c.isalnum() or c in '._-').lower()
    if not safe_name.endswith('.txt'):
        safe_name += '.txt'
    
    os.makedirs(DATASETS_DIR, exist_ok=True)
    fpath = os.path.join(DATASETS_DIR, safe_name)
    f.save(fpath)
    
    line_count = sum(1 for _ in open(fpath, 'r', encoding='utf-8', errors='ignore'))
    return json.dumps({
        'id': safe_name,
        'label': safe_name.replace('.txt', '').replace('_', ' ').title(),
        'filename': safe_name,
        'lines': line_count
    })


@app.route('/api/datasets/<filename>', methods=['DELETE'])
def delete_dataset(filename):
    fpath = os.path.join(DATASETS_DIR, filename)
    if os.path.isfile(fpath):
        os.remove(fpath)
        return json.dumps({'status': 'deleted'})
    return json.dumps({'error': 'Bulunamadi'}), 404


def close_trained_models():
    with process_lock:
        idle = list(TRAINED_MODELS.values())
        TRAINED_MODELS.clear()
    for proc in idle:
        proc.terminate()


@app.route('/api/run', methods=['POST'])
def run_code():
    global process_counter
    data = request.get_json()
    code = data.get('code', '')
    dataset = data.get('dataset', 'names.txt')
    close_trained_models()

    with process_lock:
        process_counter += 1
        pid = process_counter

    def event(**fields):
        return f"data: {json.dumps(fields)}\n\n"

    def generate():
        yield event(type='start', pid=pid)
        proc, ready = None, False
        try:
            env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8', LLM_DATASET=dataset)
            proc = subprocess.Popen(
                [sys.executable, '-c', RUNNER],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding='utf-8',
                errors='replace',
                bufsize=1,
                cwd=PROJECT_DIR,
                env=env
            )
            with process_lock:
                RUNNING_PROCESSES[pid] = proc
            proc.stdin.write(json.dumps(code) + '\n')
            proc.stdin.flush()

            for line in proc.stdout:
                output, ready = line.split(CONTROL)[0], CONTROL in line
                if output:
                    yield event(type='stdout', data=output)
                if ready:
                    break
            if ready:
                with process_lock:
                    TRAINED_MODELS[pid] = proc
            yield event(type='exit', code=0 if ready else proc.wait(), ready=ready)
        except Exception as e:
            yield event(type='error', data=str(e))
        finally:
            with process_lock:
                RUNNING_PROCESSES.pop(pid, None)
            # Sayfa kapatilirsa egitim arka planda surmesin
            if proc and not ready and proc.poll() is None:
                proc.terminate()

    return Response(generate(), mimetype='text/event-stream')


@app.route('/api/generate/<int:pid>', methods=['POST'])
def generate_text(pid):
    """Egitilmis modelden metin uretir: {prompt, max_tokens, temperature} -> {text} veya {error}."""
    with process_lock:
        proc = TRAINED_MODELS.get(pid)
    if proc is None or proc.poll() is not None:
        return json.dumps({'error': 'Bu model artik acik degil; kodu yeniden calistirin'}), 404
    try:
        with generate_lock:
            proc.stdin.write(json.dumps(request.get_json()) + '\n')
            proc.stdin.flush()
            for line in proc.stdout:
                if CONTROL in line:
                    return line.split(CONTROL)[1]
    except OSError:
        pass
    return json.dumps({'error': 'Model sureci kapandi; kodu yeniden calistirin'}), 500


@app.route('/api/stop/<int:pid>', methods=['POST'])
def stop_code(pid):
    with process_lock:
        proc = RUNNING_PROCESSES.get(pid)
    if proc and proc.poll() is None:
        proc.terminate()
        return json.dumps({'status': 'stopped'})
    return json.dumps({'status': 'not_found'})


@app.route('/api/status')
def status():
    return json.dumps({'status': 'ok', 'python': sys.executable})


def find_free_port(host, port):
    """port doluysa ondan sonraki ilk bos port."""
    for candidate in range(port, port + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, candidate))
                return candidate
            except OSError:
                continue
    raise SystemExit(f'{port}-{port + 49} arasinda bos port yok; LLM_PORT ile baska bir port secin')


if __name__ == '__main__':
    host = os.environ.get('LLM_HOST', '127.0.0.1')  # disariya acmak icin 0.0.0.0 (README: guvenlik uyarisi)
    wanted = int(os.environ.get('LLM_PORT', '5000'))
    port = find_free_port(host, wanted)
    if port != wanted:
        print(f'Port {wanted} baska bir program tarafindan kullaniliyor; {port} secildi')
    print(f'Python: {sys.executable}')
    print(f'Arayuz: http://localhost:{port}', flush=True)
    app.run(host=host, port=port, debug=False, threaded=True)
