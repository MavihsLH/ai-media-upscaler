import os
import sys
import uuid
import threading
from flask import Flask, render_template, request, jsonify, Response, send_file
import time
import json

# Add scripts directory to path to import our unified upscaler
APP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(APP_DIR, '..', '..'))
sys.path.insert(0, os.path.join(ROOT_DIR, 'scripts', 'upscaling'))

from unified_upscaler import process_image_file, process_video_file

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = os.path.join(APP_DIR, 'uploads')
app.config['OUTPUT_FOLDER'] = os.path.join(APP_DIR, 'outputs')
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500 MB max upload

# Ensure directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

# Define available models based on weights in the models/ directory
# In a fully dynamic app, we'd scan the directory. Here we map the known weights.
AVAILABLE_MODELS = {
    "EDSR": [2, 4],
    "ESPCN": [3, 4],
    "FSRCNN": [3, 4],
    "LapSRN": [2, 4, 8],
    "RealESRGAN": [2, 4, 8]
}

# Task tracker for SSE progress
# format: {task_id: {"progress": 0, "status": "Initiating", "output": None, "error": None}}
tasks = {}

def background_upscale(task_id, input_path, output_path, model_name, scale, is_video):
    try:
        if is_video:
            generator = process_video_file(input_path, output_path, model_name, scale)
        else:
            generator = process_image_file(input_path, output_path, model_name, scale)
            
        for update in generator:
            tasks[task_id].update(update)
            if "error" in update:
                break
    except Exception as e:
        tasks[task_id].update({"progress": 0, "status": "Error", "error": str(e)})

@app.route('/')
def index():
    return render_template('index.html', models=AVAILABLE_MODELS)

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    model_name = request.form.get('model')
    scale = int(request.form.get('scale', 2))
    
    if model_name not in AVAILABLE_MODELS or scale not in AVAILABLE_MODELS[model_name]:
        return jsonify({"error": "Invalid model or scale selected"}), 400

    task_id = str(uuid.uuid4())
    ext = os.path.splitext(file.filename)[1].lower()
    input_filename = f"{task_id}_input{ext}"
    input_path = os.path.join(app.config['UPLOAD_FOLDER'], input_filename)
    
    output_filename = f"{task_id}_upscaled{ext}"
    # If video, moviepy might save as mp4 regardless, so enforce mp4
    is_video = ext in ['.mp4', '.avi', '.mov', '.mkv']
    if is_video:
        output_filename = f"{task_id}_upscaled.mp4"
        
    output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)
    
    file.save(input_path)
    
    tasks[task_id] = {"progress": 0, "status": "Queued", "output": None, "error": None}
    
    # Start background thread
    thread = threading.Thread(
        target=background_upscale, 
        args=(task_id, input_path, output_path, model_name, scale, is_video)
    )
    thread.start()
    
    return jsonify({"task_id": task_id})

@app.route('/progress/<task_id>')
def progress(task_id):
    def generate():
        while True:
            if task_id in tasks:
                data = tasks[task_id]
                yield f"data: {json.dumps(data)}\n\n"
                if data.get("status") == "complete" or data.get("error"):
                    break
            else:
                yield f"data: {json.dumps({'error': 'Task not found'})}\n\n"
                break
            time.sleep(1)
            
    return Response(generate(), mimetype='text/event-stream')

@app.route('/download/<task_id>')
def download(task_id):
    if task_id not in tasks or not tasks[task_id].get("output"):
        return "File not ready or task not found", 404
        
    output_path = tasks[task_id]["output"]
    if os.path.exists(output_path):
        return send_file(output_path, as_attachment=True)
    return "File not found on disk", 404

if __name__ == '__main__':
    app.run(debug=True, port=5000)
