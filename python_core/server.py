import subprocess
import sys
import os
import json
import threading
from flask import Flask, request, Response, send_from_directory
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

RUNNING_PROCESSES = {}
process_lock = threading.Lock()
process_counter = 0

WEB_UI_DIR = os.path.join(os.path.dirname(__file__), '..', 'web_ui')
DATASETS_DIR = os.path.join(os.path.dirname(__file__), '..', 'datasets')
PROJECT_DIR = os.path.join(os.path.dirname(__file__), '..')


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


@app.route('/api/run', methods=['POST'])
def run_code():
    global process_counter
    data = request.get_json()
    code = data.get('code', '')
    dataset = data.get('dataset', 'names.txt')
    
    with process_lock:
        process_counter += 1
        pid = process_counter
    
    def generate():
        yield f"data: {json.dumps({'type': 'start', 'pid': pid})}\n\n"
        
        try:
            env = os.environ.copy()
            env['PYTHONUNBUFFERED'] = '1'
            env['LLM_DATASET'] = dataset
            
            proc = subprocess.Popen(
                [sys.executable, '-c', code],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                cwd=PROJECT_DIR,
                env=env
            )
            
            RUNNING_PROCESSES[pid] = proc
            
            for line in proc.stdout:
                yield f"data: {json.dumps({'type': 'stdout', 'data': line})}\n\n"
            
            proc.wait()
            rc = proc.returncode
            
            with process_lock:
                RUNNING_PROCESSES.pop(pid, None)
            
            yield f"data: {json.dumps({'type': 'exit', 'code': rc})}\n\n"
            
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'data': str(e)})}\n\n"

    return Response(generate(), mimetype='text/event-stream')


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


if __name__ == '__main__':
    print(f"Python: {sys.executable}")
    print(f"Arayuz: http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
