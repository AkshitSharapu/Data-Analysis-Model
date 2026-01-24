document.addEventListener('DOMContentLoaded', () => {
    const textInput = document.getElementById('textInput');
    const charCount = document.getElementById('charCount');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const resultCard = document.getElementById('resultCard');
    const sentimentResult = document.getElementById('sentimentResult');

    // Character counter
    textInput.addEventListener('input', () => {
        const length = textInput.value.length;
        charCount.textContent = `${length} characters`;
    });

    // Analyze action
    analyzeBtn.addEventListener('click', async () => {
        const text = textInput.value.trim();
        if (!text) return;

        // Loading state
        analyzeBtn.textContent = 'Analyzing...';
        analyzeBtn.disabled = true;
        resultCard.classList.add('hidden');
        resultCard.className = 'result-card hidden'; // Reset classes

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ text: text })
            });

            const data = await response.json();

            if (data.error) {
                alert('Error: ' + data.error);
                return;
            }

            // Show result
            sentimentResult.textContent = data.sentiment;
            resultCard.classList.remove('hidden');

            if (data.sentiment === 'Positive') {
                resultCard.classList.add('sentiment-positive');
            } else if (data.sentiment === 'Neutral') {
                resultCard.classList.add('sentiment-neutral');
            } else {
                resultCard.classList.add('sentiment-negative');
            }

        } catch (error) {
            console.error('Error:', error);
            alert('Something went wrong. Please try again.');
        } finally {
            analyzeBtn.textContent = 'Analyze Sentiment';
            analyzeBtn.disabled = false;
        }
    });
});
