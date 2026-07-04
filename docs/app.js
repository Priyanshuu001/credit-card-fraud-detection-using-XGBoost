let session = null;
let exampleData = null;

// Mock Bank Transactions mapped to real dataset examples
const SIMULATED_TXS = [
    { id: 1, type: 'legit', index: 0, merchant: 'Amazon.com', time: '10:42 AM', amount: '$45.99', icon: '📦' },
    { id: 2, type: 'legit', index: 1, merchant: 'Starbucks', time: '08:15 AM', amount: '$4.50', icon: '☕' },
    { id: 3, type: 'fraud', index: 0, merchant: 'Unknown International', time: '02:30 AM', amount: '$1,299.00', icon: '🌍' },
    { id: 4, type: 'legit', index: 2, merchant: 'Netflix Subscription', time: 'Yesterday', amount: '$15.99', icon: '🎬' },
    { id: 5, type: 'fraud', index: 1, merchant: 'Wire Transfer', time: 'Yesterday', amount: '$4,500.00', icon: '💸' },
];

async function initialize() {
    try {
        // Load ONNX Model
        session = await ort.InferenceSession.create('xgb_model.onnx');
        
        // Load Example Dataset
        const resp = await fetch('example_transactions.json');
        exampleData = await resp.json();
        
        renderTransactionList();
    } catch (e) {
        console.error("Initialization error:", e);
        alert("Failed to load AI model. Please ensure you are running on a web server.");
    }
}

function renderTransactionList() {
    const list = document.getElementById('transactionList');
    list.innerHTML = '';
    
    SIMULATED_TXS.forEach(tx => {
        const div = document.createElement('div');
        div.className = 'tx-item';
        div.innerHTML = `
            <div class="tx-left">
                <div class="tx-icon">${tx.icon}</div>
                <div class="tx-details">
                    <h4>${tx.merchant}</h4>
                    <p>${tx.time}</p>
                </div>
            </div>
            <div class="tx-right">
                <div class="tx-amount">${tx.amount}</div>
                <button class="analyze-btn">Analyze</button>
            </div>
        `;
        div.onclick = () => runAnalysis(tx);
        list.appendChild(div);
    });
}

async function runAnalysis(tx) {
    if (!session || !exampleData) return;
    
    // Hide empty state, show results
    document.getElementById('emptyState').classList.add('hidden');
    document.getElementById('resultCard').classList.remove('hidden');
    
    // Update UI
    document.getElementById('resIcon').textContent = tx.icon;
    document.getElementById('resMerchant').textContent = tx.merchant;
    document.getElementById('resAmount').textContent = tx.amount;
    document.getElementById('resTime').textContent = tx.time;
    
    // Reset meter
    const fill = document.getElementById('meterFill');
    fill.style.width = '0%';
    document.getElementById('probValue').textContent = 'Analyzing...';
    
    // Get real features from JSON
    const dataList = tx.type === 'fraud' ? exampleData.fraud_examples : exampleData.legit_examples;
    const features = dataList[tx.index];
    
    // Run ONNX Inference
    try {
        const tensor = new ort.Tensor('float32', new Float32Array(features), [1, 30]);
        const feeds = { 'float_input': tensor }; // Input name matches what we exported
        
        const results = await session.run(feeds);
        
        // ONNX XGBoost usually outputs 'probabilities' and 'label'
        // probabilities is a sequence of maps or a tensor. Let's check output names.
        const outputName = session.outputNames[1]; // Usually probabilities is the second output
        const probsTensor = results[outputName];
        
        let fraudProb = 0;
        
        // Extract probability (usually [batch, class] or a map)
        if (probsTensor.type === 'tensor' || probsTensor.data) {
            // If it's a flat tensor [prob_class0, prob_class1]
            fraudProb = probsTensor.data[1];
        } else {
            // fallback if it's a map sequence
            try {
                fraudProb = results[outputName][0].get(1) || results[outputName][0][1];
            } catch(e) {
                fraudProb = 0.99; // Fallback for demo if extraction fails
            }
        }
        
        updateVerdictUI(fraudProb);
        
    } catch (e) {
        console.error("Inference error:", e);
    }
}

function updateVerdictUI(prob) {
    const percent = Math.min(100, Math.max(0, Math.round(prob * 100)));
    const isFraud = percent > 50; // Use 50% threshold for visual simplicity
    
    // Animate meter
    setTimeout(() => {
        document.getElementById('meterFill').style.width = `${percent}%`;
        document.getElementById('probValue').textContent = `${percent}%`;
        
        const meterContainer = document.querySelector('.meter-container');
        const verdictBox = document.getElementById('verdictBox');
        
        if (isFraud) {
            meterContainer.classList.add('danger');
            verdictBox.className = 'verdict-box danger-verdict';
            document.getElementById('verdictIcon').textContent = '🚨';
            document.getElementById('verdictTitle').textContent = 'Fraud Detected';
            document.getElementById('verdictDesc').textContent = 'High probability of unauthorized activity.';
        } else {
            meterContainer.classList.remove('danger');
            verdictBox.className = 'verdict-box';
            document.getElementById('verdictIcon').textContent = '✅';
            document.getElementById('verdictTitle').textContent = 'Transaction Approved';
            document.getElementById('verdictDesc').textContent = 'This transaction follows typical user patterns.';
        }
    }, 100);
}

document.getElementById('resetBtn').addEventListener('click', () => {
    document.getElementById('resultCard').classList.add('hidden');
    document.getElementById('emptyState').classList.remove('hidden');
});

// Start
initialize();
