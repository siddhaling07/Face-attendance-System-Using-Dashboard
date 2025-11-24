import sys, os
# ensure project root is on sys.path
proj_root = os.path.dirname(os.path.abspath(__file__))
if proj_root not in sys.path:
    sys.path.insert(0, proj_root)

from flask import Flask, render_template, request, redirect, url_for, flash
import subprocess
from db.db_utils import get_connection

app = Flask(__name__)
app.secret_key = "replace-with-a-secret"

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register', methods=['GET','POST'])
def register():
    if request.method == 'POST':
        user_id = request.form.get('user_id')
        name = request.form.get('name')
        # insert into users table
        try:
            conn = get_connection()
            cur = conn.cursor()
            cur.execute("INSERT INTO users (user_id, name) VALUES (%s, %s)", (user_id, name))
            conn.commit()
            cur.close()
            conn.close()
            flash('User registered. Capture window will open.', 'success')
            # Launch capture in background
            cmd = f"python scripts/capture.py --user_id {user_id} --name \"{name}\" --n 40"
            subprocess.Popen(cmd, shell=True)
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
    subprocess.Popen("python scripts/realtime_recognize.py", shell=True)
    flash('Recognition started.', 'info')
    return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=True)
