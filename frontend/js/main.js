document.addEventListener('DOMContentLoaded', () => {
    
    // --- Upload Logic ---
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const dropZoneContent = document.getElementById('drop-zone-content');
    const previewContainer = document.getElementById('preview-container');
    const imagePreview = document.getElementById('image-preview');
    const fileName = document.getElementById('file-name');
    const fileSize = document.getElementById('file-size');
    const runBtn = document.getElementById('run-btn');
    const btnText = document.getElementById('btn-text');
    const btnSpinner = document.getElementById('btn-spinner');

    // To prevent clicking multiple times during loading
    let isProcessing = false;

    // Trigger file input dialog when dropzone is central-clicked
    dropZone.addEventListener('click', () => {
        if (!isProcessing) {
            fileInput.click();
        }
    });

    // Drag & Drop specific handling
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    // Highlight state on hover/drag
    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => {
            if (!isProcessing) dropZone.classList.add('dragover');
        }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => dropZone.classList.remove('dragover'), false);
    });

    // Handle dropped files
    dropZone.addEventListener('drop', (e) => {
        if (isProcessing) return;
        let dt = e.dataTransfer;
        let files = dt.files;
        handleFiles(files);
    });

    // Handle file input changes
    fileInput.addEventListener('change', function() {
        if (isProcessing) return;
        handleFiles(this.files);
    });

    function handleFiles(files) {
        if (files.length === 0) return;
        const file = files[0];
        
        // Allowed format validation
        if (!['image/jpeg', 'image/png'].includes(file.type)) {
            alert('Please select a PNG or JPG image file.');
            return;
        }

        // Preview rendering
        fileName.textContent = file.name;
        // Formatting to MB
        fileSize.textContent = (file.size / (1024 * 1024)).toFixed(2) + " MB";
        
        const reader = new FileReader();
        reader.onload = function(e) {
            imagePreview.src = e.target.result;
            dropZoneContent.classList.add('hidden');
            previewContainer.classList.remove('hidden');
            runBtn.disabled = false; // Enable button
            
            // Store file reference globally 
            window.selectedFileUrl = e.target.result;
        }
        reader.readAsDataURL(file);
    }

    // --- Run Prediction ---
    runBtn.addEventListener('click', async (e) => {
        e.stopPropagation(); // prevent opening file dialog if clicked inside dropzone
        if (!window.selectedFileUrl || isProcessing) return;

        // Visual loading state
        isProcessing = true;
        runBtn.disabled = true;
        btnText.textContent = "Processing...";
        btnSpinner.classList.remove('hidden');

        try {
            const file = fileInput.files[0];
            const result = await uploadImage(file);
            
            // Add original_image data URL to the result so results.html can display it
            result.original_image = window.selectedFileUrl;
            
            // Expected backend format maps directly, except predict_class vs predicted_class naming.
            // Backend returns: {"predictions": {}, "ood": {...}, "gradcam": null}
            sessionStorage.setItem('dermoScanResult', JSON.stringify(result));
            window.location.href = "results.html";
        } catch (error) {
            alert("Error: " + error.message);
            isProcessing = false;
            runBtn.disabled = false;
            btnText.textContent = "Run Prediction";
            btnSpinner.classList.add('hidden');
        }
    });


    // --- Confusion Matrix Rendering ---
    // Actual class labels (alphabetical order = training index order)
    const labels = ['akiec', 'bcc', 'df', 'mel', 'nv', 'pbk', 'scc', 'sk', 'vasc'];
    const labelDisplay = {
        akiec: 'AKIEC',
        bcc:   'BCC',
        df:    'DF',
        mel:   'MEL',
        nv:    'NV',
        pbk:   'PBK',
        scc:   'SCC',
        sk:    'SK',
        vasc:  'VASC'
    };
    // Real confusion matrix data (rows = True label, cols = Predicted label)
    // Row/col order: akiec, bcc, df, mel, nv, pbk, scc, sk, vasc
    const cmData = [
        [145, 2,   0,   0,   5,   3,   4,   0,   0],
        [  1, 149, 0,   1,   1,   4,   6,   1,   4],
        [  0, 1,   152, 1,   2,   2,   1,   0,   0],
        [  1, 1,   3,   108, 15,  3,   3,   44,  0],
        [ 24, 3,   0,   9,   138, 3,   0,   2,   1],
        [  1, 9,   2,   5,   6,   143, 12,  1,   1],
        [  6, 7,   0,   0,   3,   2,   134, 0,   0],
        [  0, 2,   0,   11,  3,   0,   2,   133, 0],
        [  0, 0,   0,   0,   0,   1,   0,   0,   154]
    ];
    
    let maxVal = 0;
    cmData.forEach(row => row.forEach(val => {
        if (val > maxVal) maxVal = val;
    }));

    const cmContainer = document.getElementById('confusion-matrix');
    if(cmContainer) {
        cmContainer.appendChild(createCell('', 'cm-header'));
        labels.forEach(label => cmContainer.appendChild(createCell(labelDisplay[label], 'cm-header')));

        cmData.forEach((row, i) => {
            cmContainer.appendChild(createCell(labelDisplay[labels[i]], 'cm-header row-header'));
            row.forEach((val, j) => {
                const isDiagonal = (i === j); 
                const cell = createCell(val.toString(), 'cm-data');
                
                if (val > 0) {
                    const ratio = val / maxVal;
                    let opacity = Math.min(1.0, 0.05 + (ratio * 0.95));
                    
                    if (isDiagonal && opacity < 0.6) {
                        opacity = Math.min(1.0, opacity + 0.3);
                    }
                    
                    cell.style.backgroundColor = `rgba(30, 64, 175, ${opacity})`;
                    if (opacity > 0.45) cell.style.color = '#FFFFFF';
                }
                cmContainer.appendChild(cell);
            });
        });
    }

    function createCell(text, className) {
        const div = document.createElement('div');
        div.className = `cm-cell ${className}`;
        div.textContent = text;
        return div;
    }
});
