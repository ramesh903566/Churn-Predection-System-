document.getElementById('prediction-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    
    const form = e.target;
    const btn = document.getElementById('submit-btn');
    const spinner = document.getElementById('spinner');
    const btnText = btn.querySelector('span');
    
    // UI Loading state
    btn.disabled = true;
    spinner.style.display = 'block';
    btnText.textContent = 'Analyzing...';
    
    // Gather data
    const formData = new FormData(form);
    const data = {
        tenure: parseInt(formData.get('tenure')),
        MonthlyCharges: parseFloat(formData.get('MonthlyCharges')),
        TotalCharges: parseFloat(formData.get('TotalCharges')),
        Contract: formData.get('Contract'),
        PaymentMethod: formData.get('PaymentMethod'),
        InternetService: formData.get('InternetService'),
        TechSupport: formData.get('TechSupport'),
        OnlineSecurity: formData.get('OnlineSecurity')
    };

    try {
        // Send request to local FastAPI server
        const response = await fetch('http://localhost:8000/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(data)
        });

        if (!response.ok) {
            throw new Error('API Error: ' + response.statusText);
        }

        const result = await response.json();
        displayResult(result);
        
    } catch (error) {
        console.error('Error:', error);
        alert('Failed to get prediction. Is your FastAPI server running? Make sure to run `make serve`. Error: ' + error.message);
    } finally {
        // Reset UI
        btn.disabled = false;
        spinner.style.display = 'none';
        btnText.textContent = 'Predict Churn Risk';
    }
});

function displayResult(result) {
    document.getElementById('result-placeholder').classList.add('hidden');
    const resultContent = document.getElementById('result-content');
    resultContent.classList.remove('hidden');

    // Reset animations
    resultContent.style.animation = 'none';
    resultContent.offsetHeight; /* trigger reflow */
    resultContent.style.animation = null;

    // Update Badge
    const badge = document.getElementById('risk-badge');
    badge.textContent = result.risk_level + ' RISK';
    badge.className = 'risk-badge'; // reset
    badge.classList.add('risk-' + result.risk_level.toLowerCase());

    // Update Probability & Progress bar
    const probPercent = Math.round(result.churn_probability * 100);
    document.getElementById('prob-value').textContent = probPercent + '%';
    
    const progressFill = document.getElementById('progress-fill');
    // Animate width from 0 to target
    setTimeout(() => {
        progressFill.style.width = probPercent + '%';
    }, 100);

    // Color logic for progress bar
    if (result.risk_level === 'HIGH') {
        progressFill.style.background = 'var(--danger)';
    } else if (result.risk_level === 'MEDIUM') {
        progressFill.style.background = 'var(--warning)';
    } else {
        progressFill.style.background = 'var(--success)';
    }

    // Update Insights
    const heading = document.getElementById('prediction-text');
    const detail = document.getElementById('insight-detail');
    const insightBox = document.querySelector('.insight-box');

    if (result.churn_prediction) {
        heading.textContent = 'Customer is likely to churn.';
        detail.textContent = `The AI model detected a ${probPercent}% probability of attrition. It is highly recommended to reach out with a retention offer or discount immediately.`;
        insightBox.style.borderLeftColor = 'var(--danger)';
    } else {
        heading.textContent = 'Customer is likely to stay.';
        detail.textContent = `The model shows a strong retention signal (${100 - probPercent}% probability to stay). Keep monitoring their usage, but no immediate intervention is required.`;
        insightBox.style.borderLeftColor = 'var(--success)';
    }
}
