document.addEventListener('DOMContentLoaded', function() {
    const form = document.getElementById('predictionForm');
    const resultsCard = document.getElementById('resultsCard');
    
    form.addEventListener('submit', async function(e) {
        e.preventDefault();
        
        const formData = {
            age: parseFloat(document.getElementById('age').value),
            gender: document.getElementById('gender').value,
            education: parseFloat(document.getElementById('education').value),
            ses: parseFloat(document.getElementById('ses').value),
            mmse: parseFloat(document.getElementById('mmse').value),
            cdr: parseFloat(document.getElementById('cdr').value),
            etiv: parseFloat(document.getElementById('etiv').value),
            nwbv: parseFloat(document.getElementById('nwbv').value),
            asf: parseFloat(document.getElementById('asf').value)
        };
        
        if (!validateFormData(formData)) {
            alert('Please ensure all fields are filled correctly!');
            return;
        }
        
        const submitBtn = form.querySelector('.btn-predict');
        const originalText = submitBtn.textContent;
        submitBtn.textContent = 'Predicting...';
        submitBtn.disabled = true;
        
        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(formData)
            });
            
            const result = await response.json();
            
            if (result.success) {
                displayResults(result);
            } else {
                alert('Error: ' + result.error);
            }
            
        } catch (error) {
            console.error('Error:', error);
            alert('Failed to get prediction. Please try again.');
        } finally {
            submitBtn.textContent = originalText;
            submitBtn.disabled = false;
        }
    });
});

function validateFormData(data) {
    if (data.age < 60 || data.age > 96) return false;
    if (data.education < 6 || data.education > 23) return false;
    if (data.ses < 1 || data.ses > 5) return false;
    if (data.mmse < 0 || data.mmse > 30) return false;
    if (data.etiv < 1000 || data.etiv > 2000) return false;
    if (data.nwbv < 0.6 || data.nwbv > 0.9) return false;
    if (data.asf < 0.8 || data.asf > 1.6) return false;
    return true;
}

function displayResults(result) {
    const resultsCard = document.getElementById('resultsCard');
    const riskBadge = document.getElementById('riskBadge');
    const riskLevel = document.getElementById('riskLevel');
    const noDementiaBar = document.getElementById('noDementiaBar');
    const dementiaBar = document.getElementById('dementiaBar');
    const noDementiaProb = document.getElementById('noDementiaProb');
    const dementiaProb = document.getElementById('dementiaProb');
    const predictionLabel = document.getElementById('predictionLabel');
    
    resultsCard.style.display = 'flex';
    resultsCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    
    riskLevel.textContent = result.risk_level;
    riskBadge.className = 'risk-badge ' + result.risk_class;
    
    const noDementiaPercent = result.probability.no_dementia;
    const dementiaPercent = result.probability.dementia;
    
    noDementiaBar.style.width = noDementiaPercent + '%';
    dementiaBar.style.width = dementiaPercent + '%';
    
    noDementiaProb.textContent = noDementiaPercent.toFixed(2) + '%';
    dementiaProb.textContent = dementiaPercent.toFixed(2) + '%';
    
    predictionLabel.textContent = `Prediction: ${result.prediction_label}`;
    
    resultsCard.style.animation = 'fadeIn 0.5s';
}

document.querySelectorAll('input, select').forEach(element => {
    element.addEventListener('invalid', function(e) {
        e.preventDefault();
        this.style.borderColor = '#ff6b6b';
    });
    
    element.addEventListener('input', function() {
        this.style.borderColor = '#e0e0e0';
    });
});
