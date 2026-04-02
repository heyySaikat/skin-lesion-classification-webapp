document.addEventListener('DOMContentLoaded', () => {
    console.log("Results page initialized");

    // --- Class label mapping: short backend key → human-readable display name ---
    const CLASS_DISPLAY = {
        akiec: "Actinic Keratosis",
        bcc:   "Basal Cell Carcinoma",
        df:    "Dermatofibroma",
        mel:   "Melanoma",
        nv:    "Melanocytic Nevus",
        pbk:   "Pigmented Benign Keratosis",
        scc:   "Squamous Cell Carcinoma",
        sk:    "Seborrheic Keratosis",
        vasc:  "Vascular Lesion"
    };

    // Malignant classes (per clinical classification)
    const MALIGNANT_CLASSES = new Set(['mel', 'bcc', 'akiec', 'scc']);

    function displayName(key) {
        return CLASS_DISPLAY[key] || key.toUpperCase();
    }

    // --- Confidence tier helper ---
    // Returns { colorClass, fillColor, barColor, badgeText, badgeClass }
    function getConfidenceTier(pcnt) {
        if (pcnt >= 70) {
            return { colorClass: 'text-green',  fillColor: '#10b981', barColorTop: '#10b981', barColorOther: '#6b7280', badgeText: 'High Confidence', badgeClass: 'bg-green' };
        } else if (pcnt >= 50) {
            return { colorClass: 'text-amber',  fillColor: '#f59e0b', barColorTop: '#f59e0b', barColorOther: '#9ca3af', badgeText: 'Moderate',         badgeClass: 'bg-amber' };
        } else {
            return { colorClass: 'text-red',    fillColor: '#ef4444', barColorTop: '#ef4444', barColorOther: '#9ca3af', badgeText: 'Low Confidence',   badgeClass: 'bg-red'   };
        }
    }

    // Read from session storage
    const rawData = sessionStorage.getItem('dermoScanResult');
    if (!rawData) {
        window.location.href = "index.html";
        return;
    }

    // Parse result
    const result = JSON.parse(rawData);

    // Hide skeleton loading
    document.getElementById('loading-state').classList.add('hidden');

    // Check for OOD
    if (result.ood && result.ood.is_ood) {
        document.getElementById('ood-state').classList.remove('hidden');

        let reason = result.ood.ood_reason || "Unknown";
        if (reason === "high_entropy")   reason = "High uncertainty (the model's prediction is scattered).";
        if (reason === "low_confidence") reason = "Low confidence (the highest probability is very low).";

        document.getElementById('ood-reason').textContent = "Reason: " + reason;
        return;
    }

    // Show success block
    document.getElementById('success-state').classList.remove('hidden');

    // --- Find top 2 classes ---
    const probs = result.predictions || {};
    const sortedProbs = Object.entries(probs).sort((a, b) => b[1] - a[1]);

    const maxClass = sortedProbs[0]?.[0] ?? 'unknown';
    const maxVal   = sortedProbs[0]?.[1] ?? 0;
    const confPcnt = parseFloat((maxVal * 100).toFixed(1));
    const tier     = getConfidenceTier(confPcnt);

    // --- Predicted class name ---
    document.getElementById('pred-class-name').textContent = displayName(maxClass);

    // --- Confidence badge (High / Moderate / Low) ---
    const predBadge = document.getElementById('pred-badge');
    predBadge.textContent = tier.badgeText;
    predBadge.className   = `badge ${tier.badgeClass}`;

    // --- Medical Risk Indicator (Malignant / Benign) ---
    const riskBadge = document.getElementById('risk-badge');
    const isMalignant = MALIGNANT_CLASSES.has(maxClass);
    riskBadge.textContent = isMalignant ? '⚠ Malignant' : '✓ Benign';
    riskBadge.className   = `risk-badge ${isMalignant ? 'risk-malignant' : 'risk-benign'}`;
    riskBadge.classList.remove('hidden');

    // --- Confidence value (colored by tier) ---
    const confEl = document.getElementById('confidence-value');
    confEl.textContent = confPcnt + '%';
    confEl.className   = `confidence-value ${tier.colorClass}`;

    // --- Progress bar (colored by tier) ---
    const fill = document.getElementById('main-progress-fill');
    fill.style.width           = confPcnt + '%';
    fill.style.backgroundColor = tier.fillColor;

    // --- Low Confidence Warning banner (shown if < 70%) ---
    if (confPcnt < 70) {
        document.getElementById('low-conf-warning').classList.remove('hidden');
    }

    // --- Original Image ---
    const origImg = document.getElementById('orig-img');
    const origPlh = document.getElementById('orig-placeholder');
    if (result.original_image) {
        origImg.src = result.original_image;
        origImg.classList.remove('hidden');
        origPlh.classList.add('hidden');
    }

    // --- Grad-CAM Image ---
    const gcImg = document.getElementById('gradcam-img');
    const gcPlh = document.getElementById('gradcam-placeholder');
    if (result.gradcam) {
        gcImg.src = result.gradcam.startsWith('data:image')
            ? result.gradcam
            : 'data:image/png;base64,' + result.gradcam;
        gcImg.classList.remove('hidden');
        gcPlh.classList.add('hidden');
    } else {
        gcPlh.textContent = 'Grad-CAM disabled or not connected';
    }

    // --- Probability bars (top 2 bolded) ---
    const container = document.getElementById('prob-rows-container');
    container.innerHTML = '';

    sortedProbs.forEach(([cls, val], idx) => {
        const pcnt    = (val * 100).toFixed(1);
        const label   = displayName(cls);
        const isTop   = idx === 0;
        const isTop2  = idx < 2;
        const barColor = isTop ? tier.barColorTop : (idx === 1 ? '#94a3b8' : '#d1d5db');
        const fontW   = isTop2 ? '700' : '500';
        const fontSize = isTop2 ? '13.5px' : '13px';
        const opacity  = isTop2 ? '1' : '0.85';

        const rowHTML = `
            <div class="prob-row" style="display:flex;align-items:center;margin-bottom:8px;opacity:${opacity};">
                <div class="prob-label" style="width:175px;font-weight:${fontW};font-size:${fontSize};white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:${isTop2 ? 'var(--text-primary)' : 'var(--text-secondary)'};" title="${label}">${label}</div>
                <div class="prob-bar-bg" style="flex:1;background:#e5e7eb;height:${isTop2 ? '13px' : '10px'};border-radius:6px;overflow:hidden;margin:0 12px;">
                    <div class="prob-bar-fill" style="height:100%;border-radius:6px;background-color:${barColor};width:${pcnt}%;transition:width 0.8s ease;"></div>
                </div>
                <div class="prob-val" style="width:45px;text-align:right;font-size:${fontSize};font-weight:${fontW};">${pcnt}%</div>
            </div>
        `;
        container.insertAdjacentHTML('beforeend', rowHTML);
    });
});
