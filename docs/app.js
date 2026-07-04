/**
 * FraudShield AI — Client-side Fraud Detection
 * Runs Logistic Regression inference entirely in the browser.
 * No data is ever sent to a server.
 */

// ====== Model Data (will be loaded from web_model.json or embedded) ======
let MODEL = null;
let EXAMPLES = null;
let THRESHOLD = 0.5;

const FEATURE_NAMES = [
    'V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10',
    'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 'V19', 'V20',
    'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28',
    'Scaled_Amount', 'Scaled_Time'
];

// ====== Initialize ======
document.addEventListener('DOMContentLoaded', () => {
    generateFeatureInputs();
    loadModel();
});

function generateFeatureInputs() {
    const form = document.getElementById('predictionForm');
    form.innerHTML = '';

    FEATURE_NAMES.forEach((name, i) => {
        const group = document.createElement('div');
        group.className = 'feature-group';

        const label = document.createElement('label');
        label.setAttribute('for', `feature_${i}`);
        label.textContent = name;

        const input = document.createElement('input');
        input.type = 'number';
        input.step = 'any';
        input.id = `feature_${i}`;
        input.name = name;
        input.placeholder = '0.0';
        input.setAttribute('autocomplete', 'off');

        group.appendChild(label);
        group.appendChild(input);
        form.appendChild(group);
    });
}

async function loadModel() {
    try {
        // Try to load from relative path (for GitHub Pages)
        const modelResp = await fetch('web_model.json');
        if (modelResp.ok) {
            MODEL = await modelResp.json();
        }
    } catch (e) {
        // Try parent directory
        try {
            const modelResp2 = await fetch('../models/web_model.json');
            if (modelResp2.ok) {
                MODEL = await modelResp2.json();
            }
        } catch (e2) {
            console.log('Model file not found. Using embedded fallback.');
        }
    }

    // Load examples
    try {
        const exResp = await fetch('example_transactions.json');
        if (exResp.ok) {
            EXAMPLES = await exResp.json();
        }
    } catch (e) {
        try {
            const exResp2 = await fetch('../models/example_transactions.json');
            if (exResp2.ok) {
                EXAMPLES = await exResp2.json();
            }
        } catch (e2) {
            console.log('Example transactions not found.');
        }
    }

    // Update UI
    if (MODEL) {
        document.getElementById('modelBadge').textContent = `Model: Logistic Regression`;
        document.getElementById('aucBadge').textContent = `AUC: ${MODEL.roc_auc.toFixed(4)}`;
        document.getElementById('statAuc').textContent = MODEL.roc_auc.toFixed(4);
        document.getElementById('statFeatures').textContent = MODEL.feature_names.length;

        if (MODEL.optimal_threshold) {
            THRESHOLD = MODEL.optimal_threshold;
            document.getElementById('thresholdSlider').value = THRESHOLD * 100;
            document.getElementById('thresholdValue').textContent = THRESHOLD.toFixed(2);
        }
    } else {
        document.getElementById('modelBadge').textContent = 'Model: Demo Mode';
    }
}

// ====== Sigmoid Function ======
function sigmoid(z) {
    if (z > 500) return 1.0;
    if (z < -500) return 0.0;
    return 1.0 / (1.0 + Math.exp(-z));
}

// ====== Prediction ======
function predict() {
    const btn = document.getElementById('btnPredict');
    const btnText = btn.querySelector('.btn-text');
    const btnLoader = btn.querySelector('.btn-loader');

    // Show loader
    btnText.style.display = 'none';
    btnLoader.style.display = 'inline-flex';

    // Get feature values
    const features = [];
    let hasEmpty = false;

    FEATURE_NAMES.forEach((name, i) => {
        const input = document.getElementById(`feature_${i}`);
        const val = parseFloat(input.value);
        if (isNaN(val) && input.value.trim() === '') {
            features.push(0);
            hasEmpty = true;
        } else {
            features.push(isNaN(val) ? 0 : val);
        }
    });

    // Simulate slight delay for UX
    setTimeout(() => {
        const startTime = performance.now();

        let fraudProb;

        if (MODEL && MODEL.coefficients) {
            // Logistic Regression: sigmoid(w·x + b)
            let z = MODEL.intercept;
            for (let i = 0; i < features.length; i++) {
                z += MODEL.coefficients[i] * features[i];
            }
            fraudProb = sigmoid(z);
        } else {
            // Demo mode — random prediction
            fraudProb = Math.random() * 0.3;
        }

        const endTime = performance.now();
        const predTime = (endTime - startTime).toFixed(2);

        displayResult(fraudProb, predTime);

        // Reset button
        btnText.style.display = 'inline-flex';
        btnLoader.style.display = 'none';
    }, 300);
}

// ====== Display Result ======
function displayResult(fraudProb, predTime) {
    const placeholder = document.getElementById('resultPlaceholder');
    const content = document.getElementById('resultContent');
    const resultCard = document.getElementById('resultCard');

    placeholder.style.display = 'none';
    content.style.display = 'block';

    // Remove old animation class to re-trigger
    content.style.animation = 'none';
    content.offsetHeight; // trigger reflow
    content.style.animation = null;

    const isFraud = fraudProb >= THRESHOLD;
    const isSuspicious = !isFraud && fraudProb >= THRESHOLD * 0.5;

    // Verdict
    const verdictDiv = document.getElementById('resultVerdict');
    const verdictIcon = document.getElementById('verdictIcon');
    const verdictText = document.getElementById('verdictText');
    const verdictDesc = document.getElementById('verdictDesc');

    verdictDiv.className = 'result-verdict';

    if (isFraud) {
        verdictDiv.classList.add('verdict-fraud');
        verdictIcon.textContent = '🚨';
        verdictText.textContent = 'FRAUDULENT';
        verdictDesc.textContent = 'This transaction is flagged as potentially fraudulent.';
        resultCard.style.borderColor = 'rgba(239, 68, 68, 0.4)';
    } else if (isSuspicious) {
        verdictDiv.classList.add('verdict-suspicious');
        verdictIcon.textContent = '⚠️';
        verdictText.textContent = 'SUSPICIOUS';
        verdictDesc.textContent = 'This transaction has some suspicious characteristics.';
        resultCard.style.borderColor = 'rgba(245, 158, 11, 0.4)';
    } else {
        verdictDiv.classList.add('verdict-legit');
        verdictIcon.textContent = '✅';
        verdictText.textContent = 'LEGITIMATE';
        verdictDesc.textContent = 'This transaction appears to be legitimate.';
        resultCard.style.borderColor = 'rgba(16, 185, 129, 0.4)';
    }

    // Confidence meter
    const meterFill = document.getElementById('meterFill');
    const probPct = (fraudProb * 100);
    document.getElementById('fraudProbability').textContent = probPct.toFixed(2) + '%';

    // Animate meter
    setTimeout(() => {
        meterFill.style.width = probPct + '%';
        if (isFraud) {
            meterFill.style.background = 'linear-gradient(90deg, #ef4444, #dc2626)';
        } else if (isSuspicious) {
            meterFill.style.background = 'linear-gradient(90deg, #f59e0b, #d97706)';
        } else {
            meterFill.style.background = 'linear-gradient(90deg, #10b981, #059669)';
        }
    }, 50);

    // Risk badge
    const riskBadge = document.getElementById('riskBadge');
    riskBadge.className = 'risk-badge';
    if (isFraud) {
        riskBadge.textContent = '🔴 HIGH RISK';
        riskBadge.classList.add('risk-high');
    } else if (isSuspicious) {
        riskBadge.textContent = '🟡 MEDIUM RISK';
        riskBadge.classList.add('risk-medium');
    } else {
        riskBadge.textContent = '🟢 LOW RISK';
        riskBadge.classList.add('risk-low');
    }

    // Details
    document.getElementById('detailFraudScore').textContent = fraudProb.toFixed(6);
    document.getElementById('detailLegitScore').textContent = (1 - fraudProb).toFixed(6);
    document.getElementById('detailThreshold').textContent = THRESHOLD.toFixed(2);
    document.getElementById('detailTime').textContent = predTime + ' ms';
}

// ====== Load Examples ======
function loadExample(type) {
    if (!EXAMPLES) {
        // Fallback hardcoded examples
        const fallback = {
            fraud: [
                -1.36, -0.07, 2.54, 1.38, -0.34, 0.46, 0.24, 0.10, 0.36, 0.09,
                -0.55, -0.62, -0.99, -0.31, 1.47, -0.47, 0.21, 0.03, 0.40, 0.25,
                -0.02, 0.28, -0.11, 0.07, 0.13, -0.19, 0.13, -0.02, 0.00, 0.00
            ],
            legit: [
                1.19, 0.27, 0.17, 0.45, 0.06, -0.08, -0.08, 0.09, -0.26, -0.17,
                1.61, 1.07, 0.49, -0.14, 0.64, 0.46, -0.11, -0.18, -0.15, -0.07,
                -0.23, -0.64, 0.10, -0.34, 0.17, 0.13, -0.01, 0.01, -0.15, -0.50
            ]
        };

        const values = type === 'fraud' ? fallback.fraud : fallback.legit;
        FEATURE_NAMES.forEach((name, i) => {
            document.getElementById(`feature_${i}`).value = values[i];
        });
        return;
    }

    let values;
    if (type === 'fraud' && EXAMPLES.fraud_examples && EXAMPLES.fraud_examples.length > 0) {
        const idx = Math.floor(Math.random() * EXAMPLES.fraud_examples.length);
        values = EXAMPLES.fraud_examples[idx];
    } else if (type === 'legit' && EXAMPLES.legit_examples && EXAMPLES.legit_examples.length > 0) {
        const idx = Math.floor(Math.random() * EXAMPLES.legit_examples.length);
        values = EXAMPLES.legit_examples[idx];
    } else {
        return;
    }

    FEATURE_NAMES.forEach((name, i) => {
        const input = document.getElementById(`feature_${i}`);
        if (i < values.length) {
            input.value = values[i].toFixed(6);
        }
    });

    // Flash the button
    const btn = type === 'fraud' ? document.getElementById('btnFraud') : document.getElementById('btnLegit');
    btn.style.transform = 'scale(0.95)';
    setTimeout(() => { btn.style.transform = ''; }, 150);
}

// ====== Clear Form ======
function clearForm() {
    FEATURE_NAMES.forEach((name, i) => {
        document.getElementById(`feature_${i}`).value = '';
    });

    // Reset result
    document.getElementById('resultPlaceholder').style.display = 'flex';
    document.getElementById('resultContent').style.display = 'none';
    document.getElementById('resultCard').style.borderColor = 'var(--glass-border)';
    document.getElementById('meterFill').style.width = '0%';
}

// ====== Threshold Slider ======
function updateThreshold(value) {
    THRESHOLD = value / 100;
    document.getElementById('thresholdValue').textContent = THRESHOLD.toFixed(2);
}
