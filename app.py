import sys, os
proj_root = os.path.dirname(os.path.abspath(__file__))
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)

from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
import subprocess
import threading
import json
from datetime import datetime
from db.db_utils import get_connection

app = Flask(__name__)
app.secret_key = "replace-with-a-secret"

recognition_process = None
recognition_log = []

def monitor_recognition_process():
    global recognition_process, recognition_log
    if recognition_process is None:
        return
    
    try:
        stdout, stderr = recognition_process.communicate(timeout=1)
        if stdout:
            recognition_log.append(f"[{datetime.now().strftime('%H:%M:%S')}] {stdout.decode()}")
        if stderr:
            recognition_log.append(f"[{datetime.now().strftime('%H:%M:%S')}] ERROR: {stderr.decode()}")
    except subprocess.TimeoutExpired:
        pass
    except Exception as e:
        recognition_log.append(f"[Monitor Error] {str(e)}")

@app.route('/')
def index():
    model_path = os.path.join(proj_root, "models", "lbph_model.yml")
    labels_path = os.path.join(proj_root, "models", "labels.pkl")
    has_model = os.path.exists(model_path) and os.path.exists(labels_path)
    
    is_running = recognition_process is not None and recognition_process.poll() is None
    
    return render_template('index.html', has_model=has_model, is_running=is_running)

@app.route('/register', methods=['GET','POST'])
def register():
    if request.method == 'POST':
        user_id = request.form.get('user_id')
        name = request.form.get('name')
        try:
            conn = get_connection()
            cur = conn.cursor()
            cur.execute("INSERT INTO users (user_id, name) VALUES (%s, %s)", (user_id, name))
            conn.commit()
            cur.close()
            conn.close()
            flash('User registered. Capture window will open.', 'success')
            
            script_path = os.path.join(proj_root, "scripts", "capture.py")
            cmd = [sys.executable, script_path, "--user_id", user_id, "--name", name, "--n", "80"]
            subprocess.Popen(cmd, cwd=proj_root)
            return redirect(url_for('index'))
        except Exception as e:
            flash(f'Error: {e}', 'danger')
    return render_template('register.html')

@app.route('/attendance')
def attendance():
    try:
        conn = get_connection()
        cur = conn.cursor(dictionary=True)
        cur.execute("SELECT * FROM attendance ORDER BY timestamp DESC LIMIT 200")
        rows = cur.fetchall()
        cur.close()
        conn.close()
        return render_template('attendance.html', logs=rows)
    except Exception as e:
        return str(e)

@app.route('/start_recognition')
def start_recognition():
    global recognition_process, recognition_log
    
    model_path = os.path.join(proj_root, "models", "lbph_model.yml")
    labels_path = os.path.join(proj_root, "models", "labels.pkl")
    
    if not os.path.exists(model_path) or not os.path.exists(labels_path):
        flash('ERROR: Model not trained. Run: python scripts/train_lbph.py', 'danger')
        return redirect(url_for('index'))
    
    if recognition_process is not None and recognition_process.poll() is None:
        flash('Recognition already running.', 'warning')
        return redirect(url_for('index'))
    
    try:
        recognition_log = [f"[{datetime.now().strftime('%H:%M:%S')}] Starting recognition..."]
        script_path = os.path.join(proj_root, "scripts", "realtime_recognize.py")
        
        recognition_process = subprocess.Popen(
            [sys.executable, script_path],
            cwd=proj_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True
        )
        
        def read_output():
            global recognition_log
            try:
                if recognition_process and recognition_process.stdout:
                    for line in iter(recognition_process.stdout.readline, ''):
                        if line:
                            timestamp = datetime.now().strftime('%H:%M:%S')
                            recognition_log.append(f"[{timestamp}] {line.rstrip()}")
                recognition_process.wait()
            except Exception as e:
                recognition_log.append(f"[ERROR] Read output error: {str(e)}")
        
        monitor_thread = threading.Thread(target=read_output, daemon=True)
        monitor_thread.start()
        
        flash('✓ Recognition started. Camera window opening...', 'success')
        recognition_log.append(f"[{datetime.now().strftime('%H:%M:%S')}] Process started, check console output")
        
    except Exception as e:
        flash(f'✗ Error starting recognition: {str(e)}', 'danger')
        recognition_log.append(f"[ERROR] {str(e)}")
    
    return redirect(url_for('index'))

@app.route('/stop_recognition')
def stop_recognition():
    global recognition_process
    
    if recognition_process is not None and recognition_process.poll() is None:
        try:
            recognition_process.terminate()
            recognition_process.wait(timeout=3)
            flash('Recognition stopped.', 'info')
        except subprocess.TimeoutExpired:
            recognition_process.kill()
            flash('Recognition force stopped.', 'warning')
        except Exception as e:
            flash(f'Error stopping recognition: {e}', 'danger')
    else:
        flash('Recognition not running.', 'info')
    
    return redirect(url_for('index'))

@app.route('/status')
def status():
    global recognition_process, recognition_log
    
    model_path = os.path.join(proj_root, "models", "lbph_model.yml")
    labels_path = os.path.join(proj_root, "models", "labels.pkl")
    
    return jsonify({
        'has_model': os.path.exists(model_path) and os.path.exists(labels_path),
        'is_running': recognition_process is not None and recognition_process.poll() is None,
        'log': recognition_log[-20:]
    })

if __name__ == '__main__':
    app.run(debug=True)
