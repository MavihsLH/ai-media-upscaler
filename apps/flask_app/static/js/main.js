document.addEventListener('DOMContentLoaded', () => {
    // Elements
    const modelSelect = document.getElementById('modelSelect');
    const scaleButtons = document.querySelectorAll('.scale-btn');
    const scaleInput = document.getElementById('scaleInput');
    const uploadArea = document.getElementById('uploadArea');
    const fileInput = document.getElementById('fileInput');
    const fileNameDisplay = document.getElementById('fileNameDisplay');
    const submitBtn = document.getElementById('submitBtn');
    const form = document.getElementById('upscaleForm');
    
    const progressContainer = document.getElementById('progressContainer');
    const progressBar = document.getElementById('progressBar');
    const progressPercentage = document.getElementById('progressPercentage');
    const progressStatus = document.getElementById('progressStatus');
    
    const resultContainer = document.getElementById('resultContainer');
    const downloadBtn = document.getElementById('downloadBtn');
    const errorContainer = document.getElementById('errorContainer');
    const errorText = document.getElementById('errorText');

    let currentEventSource = null;

    // Initialize Models Dropdown
    function initModels() {
        const models = Object.keys(AVAILABLE_MODELS);
        models.forEach(model => {
            const option = document.createElement('option');
            option.value = model;
            option.textContent = model;
            if(model === 'RealESRGAN') option.selected = true; // Default
            modelSelect.appendChild(option);
        });
        updateScaleButtons();
    }

    // Update available scales based on model selection
    function updateScaleButtons() {
        const selectedModel = modelSelect.value;
        const availableScales = AVAILABLE_MODELS[selectedModel];
        
        let firstAvailableScale = null;
        let currentScaleAvailable = false;
        const currentSelectedScale = parseInt(scaleInput.value);

        scaleButtons.forEach(btn => {
            const scale = parseInt(btn.dataset.scale);
            if (availableScales.includes(scale)) {
                btn.disabled = false;
                if (!firstAvailableScale) firstAvailableScale = scale;
                if (scale === currentSelectedScale) currentScaleAvailable = true;
            } else {
                btn.disabled = true;
                btn.classList.remove('active');
            }
        });

        // Automatically select valid scale if current is invalid
        if (!currentScaleAvailable && firstAvailableScale) {
            selectScale(firstAvailableScale);
        } else {
            selectScale(currentSelectedScale);
        }
    }

    function selectScale(scale) {
        scaleInput.value = scale;
        scaleButtons.forEach(btn => {
            if (parseInt(btn.dataset.scale) === scale) {
                btn.classList.add('active');
            } else {
                btn.classList.remove('active');
            }
        });
    }

    // Event Listeners
    modelSelect.addEventListener('change', updateScaleButtons);

    scaleButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            if (!btn.disabled) {
                selectScale(parseInt(btn.dataset.scale));
            }
        });
    });

    // File Upload handling
    uploadArea.addEventListener('click', () => fileInput.click());

    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('dragover');
    });

    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('dragover');
    });

    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('dragover');
        if (e.dataTransfer.files.length) {
            fileInput.files = e.dataTransfer.files;
            updateFileName();
        }
    });

    fileInput.addEventListener('change', updateFileName);

    function updateFileName() {
        if (fileInput.files.length > 0) {
            fileNameDisplay.textContent = fileInput.files[0].name;
            submitBtn.disabled = false;
        } else {
            fileNameDisplay.textContent = '';
            submitBtn.disabled = true;
        }
    }

    // Form Submission & SSE
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        // Reset UI
        submitBtn.disabled = true;
        errorContainer.classList.add('hidden');
        resultContainer.classList.add('hidden');
        progressContainer.classList.remove('hidden');
        progressBar.style.width = '0%';
        progressPercentage.textContent = '0%';
        progressStatus.textContent = 'Uploading file...';

        const formData = new FormData(form);
        
        try {
            const response = await fetch('/upload', {
                method: 'POST',
                body: formData
            });
            
            const data = await response.json();
            
            if (response.ok) {
                listenToProgress(data.task_id);
            } else {
                showError(data.error || 'Failed to upload file.');
            }
        } catch (err) {
            showError('Network error occurred.');
        }
    });

    function listenToProgress(taskId) {
        if (currentEventSource) {
            currentEventSource.close();
        }

        currentEventSource = new EventSource(`/progress/${taskId}`);
        
        currentEventSource.onmessage = (event) => {
            const data = JSON.parse(event.data);
            
            if (data.error) {
                showError(data.error);
                currentEventSource.close();
                return;
            }
            
            // Update Progress Bar
            progressBar.style.width = `${data.progress}%`;
            progressPercentage.textContent = `${data.progress}%`;
            progressStatus.textContent = data.status;
            
            if (data.status === 'complete' && data.output) {
                currentEventSource.close();
                progressContainer.classList.add('hidden');
                resultContainer.classList.remove('hidden');
                downloadBtn.href = `/download/${taskId}`;
                submitBtn.disabled = false;
            }
        };

        currentEventSource.onerror = () => {
            showError("Connection to server lost.");
            currentEventSource.close();
        };
    }

    function showError(msg) {
        progressContainer.classList.add('hidden');
        errorContainer.classList.remove('hidden');
        errorText.textContent = msg;
        submitBtn.disabled = false;
    }

    // Init
    initModels();
});
