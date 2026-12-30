const promptInput = document.querySelector('#prompt');
const predictButton = document.querySelector('#predict-button');
const clearButton = document.querySelector('#clear-button');
const charCount = document.querySelector('#char-count');
const emptyState = document.querySelector('#empty-state');
const loadingState = document.querySelector('#loading-state');
const results = document.querySelector('#results');
const errorState = document.querySelector('#error-state');
const modelStatus = document.querySelector('#model-status');
const topKInput = document.querySelector('#top-k');

function updateCount() {
  charCount.textContent = `${promptInput.value.length} / 2000`;
}

function setBusy(busy) {
  predictButton.disabled = busy;
  predictButton.querySelector('span:first-child').textContent = busy ? 'Tahlil qilinmoqda…' : 'Keyingi so‘zni topish';
  emptyState.hidden = true;
  results.hidden = true;
  errorState.hidden = true;
  loadingState.hidden = !busy;
}

function renderSuggestions(payload) {
  const items = payload.suggestions || [];
  loadingState.hidden = true;
  if (!items.length) {
    emptyState.hidden = false;
    return;
  }
  results.hidden = false;
  const [best, ...rest] = items;
  document.querySelector('#best-word').textContent = best.word;
  document.querySelector('#best-percent').textContent = `${(best.probability * 100).toFixed(1)}% ehtimol`;
  const list = document.querySelector('#suggestions-list');
  list.replaceChildren();
  for (const item of rest) {
    const row = document.createElement('div');
    row.className = 'suggestion';
    const word = document.createElement('span');
    word.className = 'suggestion-word';
    word.textContent = item.word;
    const track = document.createElement('span');
    track.className = 'bar-track';
    const fill = document.createElement('span');
    fill.className = 'bar-fill';
    fill.style.width = `${Math.max(3, item.probability * 100)}%`;
    track.append(fill);
    const pct = document.createElement('span');
    pct.className = 'suggestion-pct';
    pct.textContent = `${(item.probability * 100).toFixed(1)}%`;
    row.append(word, track, pct);
    list.append(row);
  }
  document.querySelector('#mode-note').textContent = payload.mode === 'rnn'
    ? 'O‘qitilgan RNN modeli bashorati.'
    : 'Demo rejimi: natija namuna matnidagi so‘z ketma-ketligiga asoslangan.';
  modelStatus.textContent = payload.mode === 'rnn' ? 'RNN model faol' : 'Demo rejimi';
}

async function predict() {
  if (!promptInput.value.trim()) {
    promptInput.focus();
    errorState.textContent = 'Avval bashorat uchun matn kiriting.';
    errorState.hidden = false;
    emptyState.hidden = true;
    results.hidden = true;
    return;
  }
  setBusy(true);
  try {
    const response = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: promptInput.value, top_k: Number(topKInput.value) }),
    });
    if (!response.ok) throw new Error('Server javob bermadi. Sayt serveri ishlab turganini tekshiring.');
    renderSuggestions(await response.json());
  } catch (error) {
    loadingState.hidden = true;
    errorState.textContent = error.message;
    errorState.hidden = false;
  } finally {
    predictButton.disabled = false;
    predictButton.querySelector('span:first-child').textContent = 'Keyingi so‘zni topish';
  }
}

promptInput.addEventListener('input', updateCount);
promptInput.addEventListener('keydown', (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') predict();
});
predictButton.addEventListener('click', predict);
clearButton.addEventListener('click', () => {
  promptInput.value = '';
  updateCount();
  results.hidden = true;
  errorState.hidden = true;
  loadingState.hidden = true;
  emptyState.hidden = false;
  promptInput.focus();
});
document.querySelectorAll('.example-chip').forEach((chip) => {
  chip.addEventListener('click', () => {
    promptInput.value = chip.dataset.text;
    updateCount();
    promptInput.focus();
  });
});
updateCount();
