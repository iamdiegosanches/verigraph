const $ = (selector) => document.querySelector(selector);
const question = $('#question');
const askButton = $('#ask');
let loadingTimer;

function escapeHtml(value) {
  return String(value).replace(/[&<>'"]/g, (char) => ({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','"':'&quot;'}[char]));
}

async function api(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) {
    let detail = `Erro HTTP ${response.status}`;
    try { detail = (await response.json()).detail || detail; } catch (_) {}
    throw new Error(detail);
  }
  return response.json();
}

function toast(message, success = false) {
  const element = $('#toast');
  element.textContent = message;
  element.className = `toast${success ? ' success' : ''}`;
  setTimeout(() => element.classList.add('hidden'), 5000);
}

async function loadHealth() {
  try {
    const health = await api('/api/health');
    $('#metric-docs').textContent = health.documents;
    $('#metric-chunks').textContent = health.chunks;
    $('#metric-nodes').textContent = health.nodes;
    $('#system-label').textContent = `${health.graph_backend} · ${health.llm_provider}`;
    try {
      const evaluation = await api('/api/evaluation/latest');
      $('#metric-eval').textContent = `${Math.round(evaluation.metrics.faithfulness * 100)}%`;
      $('#metric-eval').title = evaluation.passed ? 'Todos os gates passaram' : 'Há gates reprovados';
    } catch (_) { $('#metric-eval').textContent = 'n/d'; }
  } catch (error) {
    $('#system-label').textContent = 'offline';
    toast(error.message);
  }
}

function renderAnswer(data) {
  $('#result').classList.remove('hidden');
  const answered = data.status === 'answered';
  $('#answer-title').textContent = answered ? 'Resposta verificada' : 'Resposta bloqueada';
  const badge = $('#answer-badge');
  badge.textContent = answered ? 'Fontes e relevância aprovadas' : 'Sistema absteve-se';
  badge.className = `badge${answered ? '' : ' abstained'}`;
  $('#answer').innerHTML = escapeHtml(data.answer).replace(/\[(C\d+)\]/g, '<a class="citation-link" data-citation="$1" href="#source-$1" aria-label="Ir para a fonte $1">$1</a>');

  $('#verification').innerHTML = data.verification.length ? '<h3 class="subheading">Verificação por afirmação</h3>' + data.verification.map((item) => `
    <div class="verification-item${item.supported ? '' : ' failed'}">
      <div class="verification-top"><span>${escapeHtml(item.claim)}</span><span class="score">${item.supported ? '✓' : '×'} ${Math.round(item.score * 100)}%</span></div>
      <p>${escapeHtml(item.reason)} ${item.citation_ids.map(escapeHtml).join(', ')}</p>
    </div>`).join('') : '';

  const assessment = data.relevance;
  const completeness = assessment?.complete === true
    ? 'Cobertura completa dos fatos retornados pelo plano do grafo.'
    : assessment?.complete === false
      ? 'Cobertura incompleta: a resposta foi bloqueada.'
      : 'Completude semântica não verificada para esta resposta pontual.';
  $('#relevance').innerHTML = assessment ? `
    <h3 class="subheading">Adequação à pergunta</h3>
    <div class="relevance-item${assessment.relevant ? '' : ' failed'}">
      <div class="verification-top">
        <span>${assessment.relevant ? 'Relação com a pergunta aprovada' : 'Relação com a pergunta rejeitada'}</span>
        <span class="score">${Math.round(assessment.score * 100)}%</span>
      </div>
      <p>${escapeHtml(assessment.reason)}</p>
      <p class="relevance-meta">${escapeHtml(completeness)}</p>
    </div>` : '';

  $('#graph-facts').innerHTML = data.graph_facts.length ? `<h3 class="subheading">Fatos resolvidos no grafo · ${data.graph_facts.length}</h3>` + data.graph_facts.map((fact) => `<div class="fact">${escapeHtml(fact.text)}</div>`).join('') : '';
  $('#citations').innerHTML = data.citations.length ? '<h3 class="subheading">Fontes recuperadas e utilizadas</h3>' + data.citations.map((citation) => `
    <article class="citation" id="source-${citation.id}">
      <div class="citation-head"><span class="citation-id">[${citation.id}]</span><span class="citation-doc">${escapeHtml(citation.document)}</span><span class="citation-section">${escapeHtml(citation.section)}</span></div>
      <blockquote>${escapeHtml(citation.excerpt)}</blockquote>
    </article>`).join('') : '';
}

function renderTrace(trace) {
  $('#trace-empty').classList.add('hidden');
  $('#trace-time').textContent = `${Math.round(trace.duration_ms)} ms`;
  $('#trace').innerHTML = trace.events.map((event, index) => `
    <details class="trace-event" ${index === trace.events.length - 1 ? 'open' : ''}>
      <summary><b>${String(index + 1).padStart(2, '0')} ${escapeHtml(event.name)}</b><span>${event.duration_ms.toFixed(1)} ms</span></summary>
      <pre>${escapeHtml(JSON.stringify(event.payload, null, 2))}</pre>
    </details>`).join('');
}

async function ask() {
  if (!question.value.trim()) return;
  askButton.disabled = true;
  $('#result').classList.add('hidden');
  $('#loading').classList.remove('hidden');
  const steps = ['Recuperando e relacionando fontes…', 'Gerando afirmações citáveis…', 'Verificando fidelidade às fontes…', 'Avaliando relevância e completude…'];
  let step = 0;
  loadingTimer = setInterval(() => { step = (step + 1) % steps.length; $('#loading-step').textContent = steps[step]; }, 1300);
  try {
    const data = await api('/api/query', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({question:question.value})});
    renderAnswer(data);
    renderTrace(await api(`/api/traces/${data.trace_id}`));
  } catch (error) { toast(error.message); }
  finally {
    clearInterval(loadingTimer);
    askButton.disabled = false;
    $('#loading').classList.add('hidden');
  }
}

askButton.addEventListener('click', ask);
question.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); ask(); }
});
document.querySelectorAll('[data-question]').forEach((button) => button.addEventListener('click', () => {
  question.value = button.dataset.question;
  ask();
}));
document.addEventListener('click', (event) => {
  const target = event.target.closest('[data-citation]');
  if (target) {
    event.preventDefault();
    document.getElementById(`source-${target.dataset.citation}`)?.scrollIntoView({behavior:'smooth', block:'center'});
  }
});
$('#ingest').addEventListener('click', async () => {
  try {
    const result = await api('/api/ingest', {method:'POST'});
    toast(`${result.documents} documentos e ${result.chunks} chunks reindexados.`, true);
    loadHealth();
  } catch (error) { toast(error.message); }
});

loadHealth();
