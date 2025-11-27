/**
 * AeroVision - Radar Object Classification
 * Frontend JavaScript Application
 */

// ===== Constants =====
const API_BASE_URL = 'http://localhost:8000/api';

const CLASSES = ['Drone', 'Bird', 'Aircraft', 'Ground Vehicle'];
const CLASS_ICONS = {
    'Drone': 'fa-drone',
    'Bird': 'fa-dove',
    'Aircraft': 'fa-plane',
    'Ground Vehicle': 'fa-car'
};

// ===== State =====
let uploadedFiles = [];
let currentTab = 'image';

// ===== DOM Elements =====
const imageDropzone = document.getElementById('image-dropzone');
const radarDropzone = document.getElementById('radar-dropzone');
const imageInput = document.getElementById('image-input');
const radarInput = document.getElementById('radar-input');
const imagePreview = document.getElementById('image-preview');
const radarPreview = document.getElementById('radar-preview');
const classifyBtn = document.getElementById('classify-btn');
const resultsContainer = document.getElementById('results-container');
const loadingOverlay = document.getElementById('loading-overlay');

// ===== Tab Switching =====
document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
        const tab = btn.dataset.tab;
        
        // Update tab buttons
        document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        
        // Update upload areas
        document.querySelectorAll('.upload-area').forEach(area => area.classList.remove('active'));
        document.getElementById(`${tab}-upload`).classList.add('active');
        
        // Reset state
        currentTab = tab;
        uploadedFiles = [];
        updatePreviews();
        updateClassifyButton();
    });
});

// ===== Drag & Drop Handlers =====
function setupDropzone(dropzone, input, type) {
    // Click to browse
    dropzone.addEventListener('click', () => input.click());
    
    // Drag events
    ['dragenter', 'dragover'].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.add('dragover');
        });
    });
    
    ['dragleave', 'drop'].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.remove('dragover');
        });
    });
    
    // Handle drop
    dropzone.addEventListener('drop', (e) => {
        const files = Array.from(e.dataTransfer.files);
        handleFiles(files, type);
    });
    
    // Handle file input change
    input.addEventListener('change', (e) => {
        const files = Array.from(e.target.files);
        handleFiles(files, type);
    });
}

setupDropzone(imageDropzone, imageInput, 'image');
setupDropzone(radarDropzone, radarInput, 'radar');

// ===== File Handling =====
function handleFiles(files, type) {
    const validExtensions = type === 'image' 
        ? ['png', 'jpg', 'jpeg', 'bmp']
        : ['csv', 'npy', 'json'];
    
    files.forEach(file => {
        const ext = file.name.split('.').pop().toLowerCase();
        if (validExtensions.includes(ext)) {
            uploadedFiles.push({ file, type });
        } else {
            showNotification(`Invalid file type: ${file.name}`, 'error');
        }
    });
    
    updatePreviews();
    updateClassifyButton();
}

function updatePreviews() {
    const previewContainer = currentTab === 'image' ? imagePreview : radarPreview;
    previewContainer.innerHTML = '';
    
    uploadedFiles.forEach((item, index) => {
        const previewItem = document.createElement('div');
        previewItem.className = 'preview-item';
        
        if (item.type === 'image') {
            const reader = new FileReader();
            reader.onload = (e) => {
                previewItem.innerHTML = `
                    <img src="${e.target.result}" alt="Preview">
                    <button class="remove-btn" onclick="removeFile(${index})">
                        <i class="fas fa-times"></i>
                    </button>
                `;
            };
            reader.readAsDataURL(item.file);
        } else {
            previewItem.innerHTML = `
                <div class="file-icon">
                    <i class="fas fa-file-alt"></i>
                    <span>${item.file.name}</span>
                </div>
                <button class="remove-btn" onclick="removeFile(${index})">
                    <i class="fas fa-times"></i>
                </button>
            `;
        }
        
        previewContainer.appendChild(previewItem);
    });
}

function removeFile(index) {
    uploadedFiles.splice(index, 1);
    updatePreviews();
    updateClassifyButton();
}

function updateClassifyButton() {
    classifyBtn.disabled = uploadedFiles.length === 0;
}

// ===== Classification =====
classifyBtn.addEventListener('click', async () => {
    if (uploadedFiles.length === 0) return;
    
    showLoading(true);
    
    try {
        const formData = new FormData();
        uploadedFiles.forEach((item, index) => {
            formData.append('files', item.file);
        });
        formData.append('data_type', currentTab);
        
        // Send to backend
        const response = await fetch(`${API_BASE_URL}/classify`, {
            method: 'POST',
            body: formData
        });
        
        if (!response.ok) {
            throw new Error('Classification failed');
        }
        
        const result = await response.json();
        displayResults(result);
        
    } catch (error) {
        console.error('Classification error:', error);
        // For demo purposes, show mock results if API is not available
        displayMockResults();
    } finally {
        showLoading(false);
    }
});

// ===== Display Results =====
function displayResults(result) {
    resultsContainer.style.display = 'block';
    
    // Detected class
    const detectedClass = document.getElementById('detected-class');
    const confidenceFill = document.getElementById('confidence-fill');
    const confidenceText = document.getElementById('confidence-text');
    
    detectedClass.textContent = result.predicted_class;
    confidenceFill.style.width = `${result.confidence * 100}%`;
    confidenceText.textContent = `Confidence: ${(result.confidence * 100).toFixed(1)}%`;
    
    // Jamming status
    const jammingStatus = document.getElementById('jamming-status');
    const jammingConfidence = document.getElementById('jamming-confidence');
    const statusIndicator = jammingStatus.querySelector('.status-indicator');
    const statusText = jammingStatus.querySelector('span');
    
    statusIndicator.className = 'status-indicator ' + (result.is_jammed ? 'jammed' : 'clean');
    statusText.textContent = result.is_jammed ? 'Jammed Signal' : 'Clean Signal';
    jammingConfidence.textContent = `Probability: ${(result.jamming_probability * 100).toFixed(1)}%`;
    
    // Class probabilities
    CLASSES.forEach((cls, index) => {
        const probKey = cls.toLowerCase().replace(' ', '-');
        const probFill = document.getElementById(`prob-${probKey.replace(' ', '')}`);
        const probVal = document.getElementById(`prob-${probKey.replace(' ', '')}-val`);
        
        // Map class names to probability keys
        const classKey = cls === 'Ground Vehicle' ? 'vehicle' : cls.toLowerCase();
        const prob = result.probabilities[classKey] || 0;
        
        if (probFill) probFill.style.width = `${prob * 100}%`;
        if (probVal) probVal.textContent = `${(prob * 100).toFixed(1)}%`;
    });
    
    // Attention weights visualization
    if (result.attention_weights && result.attention_weights.length > 0) {
        displayAttentionWeights(result.attention_weights);
    }
    
    // Scroll to results
    resultsContainer.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function displayAttentionWeights(weights) {
    const attentionSection = document.getElementById('attention-section');
    const attentionViz = document.getElementById('attention-viz');
    
    attentionSection.style.display = 'block';
    attentionViz.innerHTML = '';
    
    const maxWeight = Math.max(...weights);
    
    weights.forEach((weight, index) => {
        const bar = document.createElement('div');
        bar.className = 'attention-bar';
        bar.style.height = `${(weight / maxWeight) * 80}px`;
        bar.title = `Frame ${index + 1}: ${(weight * 100).toFixed(1)}%`;
        attentionViz.appendChild(bar);
    });
}

// ===== Mock Results (for demo) =====
function displayMockResults() {
    const mockResult = {
        predicted_class: 'Drone',
        confidence: 0.87,
        is_jammed: false,
        jamming_probability: 0.12,
        probabilities: {
            drone: 0.87,
            bird: 0.08,
            aircraft: 0.03,
            vehicle: 0.02
        },
        attention_weights: [0.15, 0.22, 0.45, 0.78, 0.92, 0.85, 0.62, 0.38, 0.25, 0.18]
    };
    
    displayResults(mockResult);
    showNotification('Demo mode: Using mock classification results', 'info');
}

// ===== Loading State =====
function showLoading(show) {
    if (show) {
        loadingOverlay.classList.add('active');
        animateLoadingSteps();
    } else {
        loadingOverlay.classList.remove('active');
    }
}

function animateLoadingSteps() {
    const steps = [
        'Preprocessing input data...',
        'Extracting CNN features...',
        'Applying temporal attention...',
        'Running classification...',
        'Analyzing jamming status...'
    ];
    
    const loadingStep = document.getElementById('loading-step');
    let stepIndex = 0;
    
    const interval = setInterval(() => {
        if (!loadingOverlay.classList.contains('active')) {
            clearInterval(interval);
            return;
        }
        
        loadingStep.textContent = steps[stepIndex];
        stepIndex = (stepIndex + 1) % steps.length;
    }, 800);
}

// ===== Notifications =====
function showNotification(message, type = 'info') {
    // Simple console notification for now
    console.log(`[${type.toUpperCase()}] ${message}`);
    
    // Could add toast notifications here
    const colors = {
        info: '#0ea5e9',
        success: '#10b981',
        error: '#ef4444',
        warning: '#f59e0b'
    };
    
    console.log(`%c${message}`, `color: ${colors[type]}; font-weight: bold;`);
}

// ===== Smooth Scrolling =====
document.querySelectorAll('a[href^="#"]').forEach(anchor => {
    anchor.addEventListener('click', function(e) {
        e.preventDefault();
        const target = document.querySelector(this.getAttribute('href'));
        if (target) {
            target.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
    });
});

// ===== Initialize =====
console.log('AeroVision Frontend Initialized');
console.log('Classes:', CLASSES);
