import './style.css';
import { createAtlasScene } from './scene.js';
import { createTextAtlas } from './text-atlas.js';

const app = document.querySelector('#app');
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmt = (number, digits = 2) => Number.isFinite(number) ? number.toLocaleString(undefined, { maximumFractionDigits: digits }) : '—';
const pct = number => Number.isFinite(number) ? `${fmt(number * 100, 1)}%` : '—';
const safeUrl = value => { try { const url = new URL(value); return ['https:', 'http:'].includes(url.protocol) ? esc(url.href) : '#'; } catch { return '#'; } };
const palette = ['#a7ceb8', '#e7b685', '#97b5df', '#ccabd5', '#e0cf81', '#8fcbd0', '#d8989f', '#8f9c5b', '#c0c7cb', '#db7c66'];
let data, scene, timer, selected = null, year, embedding = 'pca', mode = 'atlas', trails = true, search = '';
let pilotStatus = null, textSearch = '', trajectoryCones = null, showCone = false;
let countryMap = new Map(), yearMap = new Map(), observationMap = new Map(), excludedMap = new Map(), regionColors = new Map();
const colorFor = region => regionColors.get(region) || '#aeb9c6';
const countryName = id => countryMap.get(id)?.name || id;
const countryCode = country => country.source_code || country.id;
const indicatorScope = () => data?.meta.sources?.length > 1 ? 'recorded institutions and public indicators' : 'recorded institutions';
function coverageDetail(observation) {
  if (!Number.isFinite(observation.active_coverage)) return '';
  return `<p class="active-coverage"><strong>${pct(observation.active_coverage)}</strong> coverage among ${fmt(observation.source_active_features, 0)} features observed somewhere in the source in ${observation.year}. ${fmt(observation.observed_active_features, 0)} of those are available for this record.</p><p>Global source-module gaps and a missing country measurement are different kinds of missingness. Active-feature coverage is descriptive; the plot threshold still uses all retained features.</p>`;
}

app.innerHTML = `
  <header class="topbar">
    <a class="brand" href="./" aria-label="State Space home"><svg viewBox="0 0 40 40" aria-hidden="true"><ellipse cx="20" cy="20" rx="17" ry="7" transform="rotate(-35 20 20)"/><ellipse cx="20" cy="20" rx="17" ry="7" transform="rotate(35 20 20)"/><circle cx="20" cy="20" r="3"/></svg><span>STATE SPACE<small>A GOVERNANCE ATLAS</small></span></a>
    <nav class="topnav" aria-label="Research views"><button class="active" data-mode="atlas" aria-pressed="true">Global atlas<span>01</span></button><button data-mode="text" aria-pressed="false">Text space<span>02</span></button><button data-mode="forecast" aria-pressed="false">Forecast lab<span>03</span></button><button data-mode="evidence" aria-pressed="false">Evidence<span>04</span></button></nav>
    <div class="research-tag"><i></i> RESEARCH PROTOTYPE <span>v0.1</span></div>
  </header>
  <div class="workspace">
    <aside class="sidebar" aria-label="Country selection">
      <div class="sidebar-heading"><span class="eyebrow">THE OBSERVATORY</span><h1>Societies in<br>state space<span>.</span></h1><p>Explore similarities.<br>Follow historical trajectories.</p></div>
      <label class="search"><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="10" cy="10" r="6"/><path d="m15 15 5 5"/></svg><input id="country-search" type="search" placeholder="Find a country" autocomplete="off" aria-label="Find a country"/><kbd>/</kbd></label>
      <div class="list-heading"><span id="list-title">IN FOCUS</span><button id="show-all" aria-pressed="false">All countries ↗</button></div>
      <div id="country-list" class="country-list" role="group" aria-label="Countries"><p class="muted">Loading country records…</p></div>
      <div class="sidebar-bottom"><div class="small-rule"></div><span class="eyebrow" id="sidebar-source-label">OBSERVED INDICATORS</span><p id="sidebar-source-note">This atlas uses recorded indicators. Text embeddings have their own pilot view.</p><button class="text-link" data-open="methods">How to read this atlas <span>↗</span></button></div>
    </aside>
    <main class="main-panel">
      <section id="atlas-view" class="atlas-view" aria-label="State space explorer">
        <div class="chart-heading"><div><span class="eyebrow">GLOBAL STATE SPACE</span><h2 id="chart-title">A world of political systems</h2></div><div class="projection-control"><label for="projection">PROJECTION</label><select id="projection" aria-label="Projection"><option value="pca">PCA · linear</option></select></div></div>
        <div class="scene-wrap"><div id="scene" class="scene"></div><div class="chart-watermark" id="year-watermark">—</div><div class="chart-meta"><span class="status-dot"></span><span id="visible-count">Loading observations</span></div><div id="scene-status" class="scene-status" role="status"><span class="loader"></span><strong>Opening the atlas</strong><p>Loading recorded observations and fitted projections.</p></div><div class="chart-toolbar" aria-label="Chart controls"><button id="zoom-in" title="Zoom in" aria-label="Zoom in">+</button><button id="zoom-out" title="Zoom out" aria-label="Zoom out">−</button><span></span><button id="reset-view" title="Reset camera" aria-label="Reset camera">↺</button></div><div class="chart-caption"><span>DRAG TO ORBIT <i>·</i> SCROLL TO ZOOM</span><div class="caption-toggles"><button id="cone-toggle" aria-pressed="false" disabled title="Trajectory cones unavailable"><i></i> Trajectory cone</button><button id="trail-toggle" aria-pressed="true"><i></i> Historical trail</button></div></div><div id="tooltip" class="tooltip" role="status" hidden></div></div>
        <div class="legend" id="legend" aria-label="Region legend"></div>
        <div class="timeline"><div class="timeline-top"><div><span class="eyebrow">TIME TRAVEL</span><span class="year-value" id="year-label">—</span></div><p id="year-summary">One bubble. One country. One year.</p><button id="play" aria-label="Play timeline" aria-pressed="false"><span>▶</span> Play</button></div><input id="year-slider" type="range" min="1945" max="2025" value="2025" aria-label="Observation year" disabled/><div class="timeline-ticks" id="timeline-ticks"></div></div>
        <div class="atlas-footnote"><span id="dataset-summary">Preparing data</span><button data-open="methods">Projection notes ↗</button></div>
      </section>
      <section id="text-view" class="atlas-view text-atlas-view" aria-labelledby="text-title" hidden></section>
      <section id="forecast-view" class="reading-view" aria-labelledby="forecast-title" hidden></section>
      <section id="evidence-view" class="reading-view" aria-labelledby="evidence-title" hidden></section>
    </main>
    <aside id="inspector" class="inspector" aria-label="Selected country details"><div class="empty-inspector"><span class="eyebrow">COUNTRY LENS</span><h2>Choose a perspective.</h2><p>Select a bubble or a country to inspect its measured profile and closest neighbors.</p></div></aside>
  </div>
  <footer class="site-footer"><span>GOVERNANCE MANIFOLD <i>/</i> An open research workspace</span><span id="release-label">Source provenance travels with every observation.</span></footer>
  <dialog id="methods-dialog" aria-labelledby="methods-title"><div class="dialog-heading"><span class="eyebrow">A NOTE ON THE MAP</span><button id="close-methods" aria-label="Close projection notes">×</button></div><div id="methods-content"></div></dialog>
`;

const $ = selector => document.querySelector(selector);
const textAtlas = createTextAtlas($('#text-view'), $('#inspector'), () => {
  if (mode === 'text') renderCountries();
  if (mode === 'evidence' && data) renderEvidence();
});
let showAll = false;
function observationsAtYear() { return yearMap.get(year) || []; }
function currentObservation() { return observationMap.get(`${selected}:${year}`); }
function renderCountries() {
  if (mode === 'text') {
    $('#list-title').textContent = 'TEXT PILOT COUNTRIES';
    $('#country-list').innerHTML = textAtlas.renderCountries(textSearch);
    return;
  }
  if (!data) return;
  const available = new Set(observationsAtYear().map(o => o.country));
  const countries = data.countries.filter(c => (showAll || search || c.focus) && (!search || `${c.name} ${c.id} ${c.source_code || ''}`.toLowerCase().includes(search))).sort((a, b) => a.name.localeCompare(b.name));
  $('#list-title').textContent = search ? `${countries.length} MATCHES` : showAll ? 'ALL COUNTRIES' : 'IN FOCUS';
  $('#country-list').innerHTML = countries.length ? countries.map(c => `<button class="country-item ${c.id === selected ? 'selected' : ''} ${available.has(c.id) ? '' : 'unavailable'}" data-country="${esc(c.id)}" aria-pressed="${c.id === selected}"><i style="--region:${colorFor(c.region)}"></i><span>${esc(c.name)}</span><small>${available.has(c.id) ? esc(countryCode(c)) : excludedMap.has(`${c.id}:${year}`) ? 'partial record' : Array.isArray(data.excluded_observations) ? 'no source row' : 'not plotted'}</small></button>`).join('') : '<p class="empty-search">No matching countries.</p>';
}
function unavailableRecord(country, history) {
  const excluded = excludedMap.get(`${country.id}:${year}`);
  const exclusionMetadataAvailable = Array.isArray(data.excluded_observations);
  const eligibleHistory = history.length > 0;
  const nearest = eligibleHistory ? history.reduce((a, b) => Math.abs(a - year) <= Math.abs(b - year) ? a : b) : null;
  return `<div class="no-record"><h3>${excluded ? `Partial record in ${year}` : exclusionMetadataAvailable ? `No source row for ${year}` : `No plotted observation in ${year}`}</h3>${excluded ? `<p>The source contains this country-year, but ${pct(excluded.coverage)} of the retained measurements are observed. The atlas requires ${pct(excluded.minimum_coverage ?? data.meta.minimum_state_coverage)} coverage before plotting a state.</p><p class="coverage-explanation">${fmt(excluded.observed_features, 0)} of ${fmt(excluded.feature_count, 0)} features observed. Missingness can reflect source-module coverage, not a country's condition. No position is estimated for this excluded record.</p>${coverageDetail(excluded)}` : exclusionMetadataAvailable ? '<p>No country-year source record is available in the downloaded study window. The atlas does not interpolate an absent record.</p>' : '<p>This year has no eligible plotted state. An observation may be absent from the source or excluded for insufficient measurement coverage.</p>'}${eligibleHistory ? `<p>Eligible plotted records span ${Math.min(...history)}–${Math.max(...history)}, with possible gaps.</p><button class="secondary-button" id="nearest-year" data-year="${nearest}">Go to nearest eligible year · ${nearest} ↗</button>` : '<p>No eligible plotted years are available for this source identity.</p>'}</div>`;
}
function renderInspector() {
  if (mode === 'text') { textAtlas.renderInspector(); return; }
  const country = countryMap.get(selected);
  if (!country) {
    $('#inspector').innerHTML = '<div class="empty-inspector"><span class="eyebrow">COUNTRY LENS</span><div class="lens-symbol">⌖</div><h2>Choose a perspective.</h2><p>Select any country to reveal its observed indicator profile, historical trail, and neighbors in the measured state space.</p><span class="muted">Click empty space to clear a selection.</span></div>';
    return;
  }
  const observation = currentObservation();
  const history = data.observations.filter(o => o.country === selected).map(o => o.year);
  const trailCoverage = data.observations.filter(o => o.country === selected && o.year <= year).map(o => o.coverage);
  const coverageVaries = trailCoverage.length > 1 && Math.max(...trailCoverage) - Math.min(...trailCoverage) >= 0.1;
  const coneEntry = embedding === 'pca' ? trajectoryCones?.cones?.[selected] : null;
  const coneMeta = coneEntry ? `<div class="cone-meta"><span>PCA cone · ${coneEntry.origin_year}</span><strong>1 yr speed ${fmt(coneEntry.kinetic_speed_1yr, 2)}</strong></div>` : '';
  $('#inspector').innerHTML = `<div class="inspector-top"><span class="eyebrow">COUNTRY LENS</span><button id="clear-selection" aria-label="Clear country selection">×</button></div><div class="country-title"><span class="country-code" style="--region:${colorFor(country.region)}">${esc(countryCode(country))}</span><h2>${esc(country.name)}</h2><p>${esc(country.region)} <span>·</span> ${year}</p>${observation?.historical_name && observation.historical_name !== country.name ? `<p class="historical-name">Recorded as <strong>${esc(observation.historical_name)}</strong> in this year.</p>` : ''}</div>${!observation ? unavailableRecord(country, history) : `
    <div class="regime-block"><span class="eyebrow">SOURCE-DEFINED REGIME</span><strong>${esc(observation.regime?.label || 'Not classified')}</strong><span class="muted">Recorded category, not inferred from the map.</span>${coneMeta}</div>
    <div class="coverage-block"><div><span>All retained-feature coverage</span><strong>${pct(observation.coverage)}</strong></div><div class="coverage-track"><span style="width:${Math.max(0, Math.min(1, observation.coverage || 0)) * 100}%"></span></div><p>${observation.observed_features ?? observation.values.filter(Number.isFinite).length} of ${observation.feature_count ?? data.features.length} retained measurements observed. ${fmt(observation.imputed_features ?? data.features.length - observation.values.filter(Number.isFinite).length, 0)} filled with reference medians.</p>${coverageDetail(observation)}${coverageVaries ? `<p>Coverage along this trail ranges from ${pct(Math.min(...trailCoverage))} to ${pct(Math.max(...trailCoverage))}. Some apparent movement may reflect missing measurements filled with reference medians.</p>` : ''}</div>
    <div class="inspector-section"><div class="section-title"><h3>Closest measured profiles</h3><span>↔</span></div><p class="microcopy">Same-year neighbors in the high-dimensional analysis space.</p><div class="neighbors">${(observation.neighbors || []).slice(0, 5).map((n, i) => `<button data-country="${esc(n.country)}"><span class="rank">0${i + 1}</span><span>${esc(countryName(n.country))}</span><small>${fmt(n.distance)}</small></button>`).join('') || '<p class="muted">No neighbors provided.</p>'}</div><span class="microcopy">Lower distance means more similar measured profiles.</span></div>
    <details class="feature-details"><summary>Inspect raw measurements <span>${data.features.length}</span></summary><div class="feature-values">${data.features.map((f, i) => `<div><span>${esc(f.label)}<small>${esc(f.group)} · ${esc(f.unit || f.source)}</small></span><strong>${Number.isFinite(observation.values[i]) ? fmt(observation.values[i], 3) : '<span class="missing">missing</span>'}</strong></div>`).join('')}</div></details>
    <div class="inspector-note"><span class="note-mark">↳</span><p>Profiles follow source country identity conventions. A continuous identifier does not imply unchanged borders or uninterrupted state identity. Similarity describes recorded indicators, not societal quality.</p></div>`}`;
}
function updateConeControl() {
  const btn = $('#cone-toggle');
  if (!btn) return;
  if (!trajectoryCones) {
    btn.disabled = true;
    btn.setAttribute('aria-pressed', 'false');
    btn.title = 'Trajectory cones unavailable';
    return;
  }
  const isPca = embedding === 'pca';
  const entry = selected ? trajectoryCones.cones[selected] : null;
  btn.disabled = !isPca;
  btn.setAttribute('aria-pressed', String(showCone && isPca));
  btn.title = !isPca
    ? 'Trajectory cones use the shared 3D PCA frame (switch projection to PCA)'
    : entry
      ? `1–3 yr PCA cone · origin ${entry.origin_year} · 1 yr speed ${fmt(entry.kinetic_speed_1yr, 2)}`
      : selected
        ? 'No trajectory cone available for selected country'
        : 'Show 1–3 yr forward trajectory cone (PCA only)';
}
function updateScene() {
  scene?.update({ data, embedding, activeYear: year, selectedCountry: selected, trails, trajectoryCones, showTrajectoryCone: showCone });
  updateConeControl();
  const count = observationsAtYear().filter(o => o.positions?.[embedding]).length;
  $('#visible-count').textContent = `${count} country states · ${year}`;
  $('#year-watermark').textContent = year;
  $('#year-label').textContent = year;
  $('#year-slider').value = year;
  $('#year-slider').setAttribute('aria-valuetext', String(year));
  $('#year-summary').textContent = selected ? `${countryName(selected)} · ${trails ? 'trail through ' + year : 'single year'}` : 'One bubble. One country. One year.';
  $('#chart-title').textContent = `${data.embeddings[embedding]?.label || embedding.toUpperCase()} · a view of observed indicators`;
}
function selectCountry(id) {
  selected = countryMap.has(id) ? id : null;
  renderCountries(); renderInspector(); updateScene();
  if (mode === 'forecast') renderForecast();
  const params = new URLSearchParams(location.search); selected ? params.set('country', selected) : params.delete('country');
  history.replaceState(null, '', `${location.pathname}?${params}`);
}
function setYear(value) {
  year = data.years.reduce((a, b) => Math.abs(a - value) <= Math.abs(b - value) ? a : b);
  renderCountries(); renderInspector(); updateScene();
}
function stopPlayback() {
  clearInterval(timer); timer = null; $('#play').innerHTML = '<span>▶</span> Play'; $('#play').setAttribute('aria-label', 'Play timeline'); $('#play').setAttribute('aria-pressed', 'false');
}
function setMode(next) {
  if (!['atlas', 'text', 'forecast', 'evidence'].includes(next)) return;
  mode = next;
  if (mode !== 'atlas') stopPlayback();
  for (const button of document.querySelectorAll('[data-mode]')) { const active = button.dataset.mode === mode; button.classList.toggle('active', active); button.setAttribute('aria-pressed', active); }
  for (const name of ['atlas', 'text', 'forecast', 'evidence']) $(`#${name}-view`).hidden = name !== mode;
  scene?.setActive(mode === 'atlas');
  $('#show-all').hidden = mode === 'text';
  $('#country-search').value = mode === 'text' ? textSearch : search;
  $('#country-search').placeholder = mode === 'text' ? 'Find a pilot country' : 'Find a country';
  $('#sidebar-source-label').textContent = mode === 'text' ? 'TEXT EMBEDDINGS / PILOT' : 'OBSERVED INDICATORS';
  $('#sidebar-source-note').textContent = mode === 'text' ? 'Four countries. Selected 2025 sources. News and official texts stay separate; no national trait scores enter this view.' : `This atlas uses ${indicatorScope()}. Text embeddings have their own pilot view.`;
  $('.sidebar-bottom [data-open="methods"]').hidden = mode === 'text';
  if (mode === 'text') textAtlas.activate(); else textAtlas.deactivate();
  renderCountries();
  if (data) {
    renderInspector();
    if (mode === 'forecast') renderForecast();
    if (mode === 'evidence') renderEvidence();
  }
  const params = new URLSearchParams(location.search); params.set('view', mode);
  history.replaceState(null, '', `${location.pathname}?${params}`);
}
function forecastFinding(forecast) {
  const summary = forecast.summary || [];
  const trajectory = summary.find(model => model.name === 'Logistic trajectory model');
  const currentState = summary.find(model => model.name === 'Logistic state model');
  const baseline = summary.find(model => model.name === 'Regime base rate');
  if (![trajectory, currentState, baseline].every(model => Number.isFinite(model?.brier))) return '';
  const worseThanBoth = trajectory.brier >= currentState.brier && trajectory.brier >= baseline.brier;
  const betterThanBoth = trajectory.brier < currentState.brier && trajectory.brier < baseline.brier;
  const headline = worseThanBoth ? 'Adding past movement did not improve the forecast.' : betterThanBoth ? 'Past movement reduced observed probability error.' : 'Past movement gives a mixed result.';
  const explanation = worseThanBoth ? 'On Brier error, the trajectory model performed worse than both the current-state model and the simple regime-rate baseline. This first experiment does not support a trajectory advantage.' : betterThanBoth ? 'The trajectory model has lower aggregate Brier error than these comparators in this historical experiment. This alone does not establish prospective forecasting skill.' : 'The trajectory model has not improved on both comparators in aggregate Brier error. Additional validation is needed before making a forecasting claim.';
  return `<div class="finding-card"><span class="eyebrow">FIRST RESULT / AGGREGATE HELD-OUT EVIDENCE</span><h3>${headline}</h3><p>${explanation}</p><div class="finding-metrics">${[[baseline, 'Regime baseline'], [currentState, 'Current state'], [trajectory, 'State + trajectory']].map(([model, label]) => `<div><span>${label}</span><strong>${fmt(model.brier, 4)}</strong><small>Brier error ↓</small></div>`).join('')}</div><div class="finding-sample">${fmt(forecast.splits?.length, 0)} time folds <i>·</i> ${fmt(trajectory.n, 0)} held-out country-years <i>·</i> ${fmt(trajectory.events, 0)} observed changes</div><p class="microcopy">Results use revised historical data and overlapping outcome windows. They are evidence about this experiment, not a live warning system.</p></div>`;
}
function renderForecast() {
  const f = data.forecast || {};
  const predictions = (f.predictions || []).filter(p => p.country === selected).sort((a, b) => b.year - a.year);
  $('#forecast-view').innerHTML = `<div class="reading-heading"><span class="eyebrow">EXPERIMENT 01 / TEMPORAL VALIDATION</span><h2 id="forecast-title">Can the past<br>tell us what changes?</h2><p>Keep the map exploratory. Test predictions against outcomes that were held out of model fitting.</p></div><p class="public-data-note">Publicly downloaded indicator data. The forecast does not use text embeddings or LLM-derived concept scores.</p><div class="experiment-target"><span class="eyebrow">THE QUESTION</span><h3>${esc(f.target || 'Event forecasting is not yet available')}</h3><p>${esc(f.description || 'No forecast results have been generated.')}</p></div>${f.status === 'ready' ? `${forecastFinding(f)}<div class="validation-label"><i></i> HISTORICAL HELD-OUT RESULTS <span>Not a live forecast</span></div><div class="metric-help"><p><strong>Brier score ↓</strong> Probability error; smaller is better.</p><p><strong>Average precision ↑</strong> Ability to prioritize observed events.</p><p><strong>ROC AUC ↑</strong> Ranking discrimination across thresholds.</p></div><div class="results-table-wrap"><table class="results-table"><caption>Expanding-window evaluation by held-out period</caption><thead><tr><th>Test years / model</th><th>Brier ↓</th><th>Avg. precision ↑</th><th>ROC AUC ↑</th></tr></thead><tbody>${(f.splits || []).map(s => `<tr class="split-row"><th colspan="4">${s.test_start}–${s.test_end}<span>Trained through ${s.train_end} · ${fmt(s.n, 0)} observations · ${fmt(s.events, 0)} events</span></th></tr>${(s.models || []).map(m => `<tr><th>${esc(m.name)}</th><td>${fmt(m.brier, 3)}</td><td>${fmt(m.average_precision, 3)}</td><td>${fmt(m.roc_auc, 3)}</td></tr>`).join('')}`).join('')}</tbody></table></div><div class="prediction-section"><span class="eyebrow">COUNTRY AUDIT</span><h3>${selected ? esc(countryName(selected)) : 'Select a country'} <small>Historical estimates</small></h3>${predictions.length ? `<div class="results-table-wrap"><table class="results-table"><thead><tr><th>Origin year</th><th>Trajectory</th><th>Current state</th><th>Regime baseline</th><th>Observed change</th></tr></thead><tbody>${predictions.slice(0, 12).map(p => `<tr><th>${p.year}</th><td>${pct(p.probability)}</td><td>${pct(p.state_probability)}</td><td>${pct(p.baseline_probability)}</td><td>${p.observed_event ? 'Yes' : 'No'}</td></tr>`).join('')}</tbody></table></div><p class="microcopy">Most recent 12 held-out origins shown. Each outcome covers the following ${f.horizon || 3} years. Trajectory uses state and historical movement; current state omits movement; the baseline uses regime-category event rates. These probabilities are model estimates, not event certainties.</p>` : '<p class="muted">No held-out estimates are available for this country.</p>'}</div>` : '<div class="pending-box">The forecasting experiment is not ready. No prediction values are being displayed.</div>'}<div class="limits-box"><h3>What this experiment cannot establish</h3><ul>${(f.limitations?.length ? f.limitations : ['Associations in a revised historical dataset do not demonstrate causal mechanisms or prospective forecasting skill.']).map(l => `<li>${esc(l)}</li>`).join('')}</ul></div>`;
}
function pilotStatusPanel() {
  if (!pilotStatus?.runs?.length) return '';
  const labels = { complete: 'Local checks passed', partial: 'Partially complete', failed: 'Stopped with failures', pending: 'Pending', uncertain: 'Attempt uncertain', not_started: 'Not started' };
  const stopLabels = { provider_quota: 'Stopped at the provider quota limit.', local_daily_budget: 'Stopped at the local daily budget.', local_input_budget: 'Stopped at the local input budget.', run_request_cap: 'Stopped at the per-run request cap.', provider_error: 'Stopped after a provider error.', validation_or_execution_stop: 'Stopped during validation or execution.' };
  return `<section class="pilot-status-panel" aria-labelledby="pilot-status-title"><div class="pilot-status-heading"><span class="eyebrow">ACTUAL PILOT STATUS</span><span>Separate from the institutional map</span></div><h3 id="pilot-status-title">Calibrating the text pipeline</h3><p>This reports aggregate processing results. Passing local checks does not establish representative sampling or scientifically valid national measurements.</p><div class="pilot-run-grid">${pilotStatus.runs.map(run => {
    const counts = run.request_counts || {};
    const named = run.pipeline === 'named_concepts';
    const unassigned = run.scope === 'unassigned_calibration';
    const cases = Array.isArray(run.country_periods) ? run.country_periods : [];
    return `<article class="pilot-run"><div class="pilot-run-heading"><h4>${named ? 'Named concepts' : 'Document embeddings'}</h4><span class="pilot-state ${run.status === 'complete' ? 'complete' : ''}">${esc(labels[run.status] || 'Status unavailable')}</span></div><p class="pilot-scope">${unassigned ? 'Unassigned framing calibration · no national attribution' : 'Country-case calibration · selected source material'}</p><code>${esc(run.model)}</code>${named ? '' : `<span class="pilot-dimensions">${fmt(run.dimensions, 0)} coordinates per document</span>`}<dl class="pilot-counts"><div><dt>Requests passed checks</dt><dd>${fmt(counts.success, 0)} / ${fmt(run.requests_total, 0)}</dd></div><div><dt>Failed / pending / uncertain</dt><dd>${fmt(counts.failed, 0)} / ${fmt(counts.pending, 0)} / ${fmt(counts.reserved, 0)}</dd></div><div><dt>Documents with accepted output</dt><dd>${fmt(run.documents_with_accepted_output, 0)} / ${fmt(run.documents_selected, 0)}</dd></div><div><dt>API calls in latest invocation</dt><dd>${fmt(run.calls_in_latest_run, 0)}</dd></div>${named ? `<div><dt>Scored / unknown concept observations</dt><dd>${fmt(run.concept_observations_with_scores, 0)} / ${fmt(run.concept_observations_unknown, 0)}</dd></div>` : ''}</dl>${run.stop_category ? `<p class="pilot-stop">${esc(stopLabels[run.stop_category] || 'The run stopped before completion.')} Remaining outputs are not assumed successful.</p>` : ''}${cases.length ? `<div class="pilot-case-list">${cases.map(item => `<div><span>${esc(item.country)} · ${item.year}</span><small>${Object.entries(item.selected_documents_by_channel || {}).map(([channel, count]) => `${esc(channel)} ${fmt(count, 0)}`).join(' · ')}</small></div>`).join('')}</div>` : ''}</article>`;
  }).join('')}</div><p class="microcopy">Accepted-output counts may include checkpoints from earlier invocations. Private source text, quotations, source/account names, embeddings, and trait scores are not published here. The Text space tab projects country-pilot embeddings separately. No pilot output contributes to the global indicator coordinates or the existing forecast.</p></section>`;
}
async function loadPilotStatus() {
  try {
    const response = await fetch(`${import.meta.env.BASE_URL}data/pilot-status.json`, { cache: 'no-store' });
    if (!response.ok) return;
    const value = await response.json();
    if (value.schema_version !== '1.0' || value.kind !== 'pilot_status' || value.included_in_atlas !== false || !Array.isArray(value.runs)) return;
    const runs = value.runs.filter(run => ['named_concepts', 'document_embeddings'].includes(run.pipeline) && run.included_in_atlas === false);
    if (!runs.length) return;
    pilotStatus = { ...value, runs };
    if (data && mode === 'evidence') renderEvidence();
  } catch { /* Optional public summary is absent; retain the planned-pilot view. */ }
}
async function loadTrajectoryCones() {
  try {
    const response = await fetch(`${import.meta.env.BASE_URL}data/trajectory-cones.json`);
    if (!response.ok) return;
    const value = await response.json();
    if (value.schema_version !== '1.0' || value.kind !== 'trajectory_cones' || !value.cones || typeof value.cones !== 'object') return;
    trajectoryCones = value;
    updateConeControl();
    if (data) { renderInspector(); updateScene(); }
  } catch { /* Optional trajectory-cone overlay is absent; keep toggle disabled. */ }
}
function renderEvidence() {
  const text = data.text_layer || {};
  $('#evidence-view').innerHTML = `
    <div class="reading-heading"><span class="eyebrow">BEYOND THE FIRST LAYER</span><h2 id="evidence-title">One national profile.<br>Many forms of evidence.</h2><p>The long-term aim is one country-at-time representation with thousands of features: measured institutions, named concepts, and learned representations of language and culture. Calibration comes first.</p></div>
    ${pilotStatusPanel()}
    <div class="evidence-stack">
      <article class="evidence-layer active-layer"><span class="layer-number">01</span><div><div class="layer-meta"><span>IN THE CURRENT MAP</span><i></i></div><h3>Institutions + observed indicators</h3><p>${fmt(data.features.length, 0)} recorded features from the sources below. This dataset was downloaded publicly; no API key was required. No LLM-derived scores or document embeddings enter the global indicator map.</p><p class="microcopy">The global atlas is an indicator baseline. Text concepts, cultural evidence, and population surveys do not yet contribute to those plotted coordinates.</p></div></article>
      <article class="evidence-layer"><span class="layer-number">02</span><div><div class="layer-meta"><span>${textAtlas.ready ? 'EMBEDDINGS IN TEXT SPACE · CONCEPTS UNDER REVIEW' : pilotStatus ? 'PRIVATE CALIBRATION · NOT IN THE MAP' : 'PLANNED · NOT IN THE MAP'}</span></div><h3>Named concepts + learned representations</h3><p>Use explicit, interpretable concepts alongside dense text embeddings. The first country comparison focuses on China, Rwanda, Ukraine, and India, with particular interest in material conditions, adaptation, policy implementation capacity, and trust.</p><div class="planned-method"><span>Concept score vectors</span><b>+</b><span>Document embeddings</span></div><p class="microcopy">Each extracted measurement needs dated evidence, uncertainty, a versioned rubric, and checks across languages. Named concept scores remain outside both maps during calibration and review. ${textAtlas.ready ? 'The separate Text space view shows actual document embeddings for the four pilot countries.' : 'The document-embedding projection will appear separately when its accepted pilot export is available.'}</p></div></article>
      <article class="evidence-layer"><span class="layer-number">03</span><div><div class="layer-meta"><span>${pilotStatus ? 'CHANNEL CALIBRATION · SEPARATE' : text.status === 'not_configured' ? 'TEXT PILOT · NOT CONFIGURED' : esc(text.status || 'PLANNED')}</span></div><h3>Keep the channels separate first</h3><p>Domestic news, official texts, social media, and art or cultural expression remain separate during calibration. Channel weights have not been selected; no integrated national text scores will be produced during this phase.</p><div class="evidence-channels"><span>Domestic news</span><span>Official texts</span><span>Social expression</span><span>Art & culture</span></div><p class="microcopy">Raw document volume is not a weight. Prolific outlets, duplicated stories, and overrepresented languages must not dominate a profile. No source is assumed neutral merely because it describes a country. Public-attitude surveys can help test what the concepts actually measure.</p><p class="microcopy">${textAtlas.ready ? 'The current text projection covers selected news and official excerpts only. Social and cultural channels still have no observations.' : esc(text.description || 'No text-derived measurements have been generated for the current map.')}</p></div></article>
    </div>
    <div class="source-section"><span class="eyebrow">TRACEABLE INPUTS</span><h3>Current source register</h3>${data.meta.sources.map(s => `<a class="source-card" href="${safeUrl(s.url)}" target="_blank" rel="noreferrer"><span><strong>${esc(s.name)}</strong><small>${esc(s.version || '')} ${s.license ? '· ' + esc(s.license) : ''}</small></span><span>↗</span></a>`).join('')}<p class="microcopy">Historical records follow source country definitions. A shared country identifier does not guarantee uninterrupted state identity or comparable borders.</p></div>`;
}
function renderMethods() {
  const e = data.embeddings[embedding] || {};
  $('#methods-content').innerHTML = `<h2 id="methods-title">A projection,<br>not the whole society.</h2><p>Each bubble is a country at one recorded year. The three plotted dimensions summarize a much larger set of recorded indicators. Equal bubble sizes avoid implying a ranking.</p><div class="method-stat-grid"><div><span>Input features</span><strong>${fmt(data.features.length, 0)}</strong></div><div><span>Neighbor overlap</span><strong>${pct(e.neighbor_overlap)}</strong></div><div><span>Trustworthiness</span><strong>${fmt(e.trustworthiness, 3)}</strong></div>${e.explained_variance ? `<div><span>Variance in 3D</span><strong>${pct(e.explained_variance.slice(0, 3).reduce((a, b) => a + b, 0))}</strong></div>` : ''}</div><p>${esc(e.description || '')}</p><p>Coordinates stay fixed across years within each projection. Rotation and zoom change your view, not the data. Historical trails connect consecutive observed years; gaps remain gaps. Neighbor lists use the high-dimensional analysis space, not apparent screen distance.</p><p class="microcopy">Trustworthiness and neighbor overlap describe local projection fidelity under the pipeline’s evaluation settings. They do not validate causality, a true social manifold, or predictive skill.</p>${e.loadings ? `<details><summary>What contributes to the PCA axes?</summary><div class="loading-columns">${e.loadings.slice(0, 3).map((axis, i) => `<div><h3>Component ${i + 1} <small>${pct(e.explained_variance?.[i])}</small></h3>${axis.slice(0, 8).map(l => `<p><span>${esc(data.features.find(f => f.id === l.feature)?.label || l.feature)}</span><b>${fmt(l.loading, 3)}</b></p>`).join('')}</div>`).join('')}</div></details>` : ''}<div class="limits-box"><h3>Interpretation limits</h3><ul>${(data.meta.limitations || []).map(l => `<li>${esc(l)}</li>`).join('')}</ul></div>`;
}
function showTooltip(observation, event) {
  const tooltip = $('#tooltip');
  if (!observation || !event) { tooltip.hidden = true; return; }
  const box = $('.scene-wrap').getBoundingClientRect();
  tooltip.innerHTML = `<strong>${esc(countryName(observation.country))}</strong><span>${observation.year} · ${esc(observation.regime?.label || 'Unclassified')}</span>${observation.historical_name && observation.historical_name !== countryName(observation.country) ? `<span>Recorded as ${esc(observation.historical_name)}</span>` : ''}<small>${pct(observation.coverage)} feature coverage</small>`;
  tooltip.hidden = false;
  tooltip.style.left = `${Math.min(event.clientX - box.left + 14, box.width - 225)}px`;
  tooltip.style.top = `${Math.max(8, Math.min(event.clientY - box.top + 12, box.height - 88))}px`;
}
function showDataError(error) {
  $('#scene-status').innerHTML = `<strong>The atlas is not available yet</strong><p>The real dataset could not be loaded. Generate <code>public/data/atlas.json</code> with the research pipeline, then reload.</p><small>${esc(error.message)}</small><button class="secondary-button" id="retry-load">Retry loading</button>`;
  $('#visible-count').textContent = 'No dataset loaded'; $('#dataset-summary').textContent = 'No synthetic observations are displayed.';
}
async function load() {
  try {
    const response = await fetch(`${import.meta.env.BASE_URL}data/atlas.json`);
    if (!response.ok) throw new Error(`Data request returned HTTP ${response.status}`);
    data = await response.json();
    if (data.schema_version !== '1.0' || !data.observations?.length || !data.countries?.length || !data.features?.length || !data.years?.length) throw new Error('The atlas file has no compatible observations.');
    countryMap = new Map(data.countries.map(c => [c.id, c])); yearMap = new Map(); observationMap = new Map();
    excludedMap = new Map((data.excluded_observations || []).map(o => [`${o.country}:${o.year}`, o]));
    for (const observation of data.observations) { if (!yearMap.has(observation.year)) yearMap.set(observation.year, []); yearMap.get(observation.year).push(observation); observationMap.set(`${observation.country}:${observation.year}`, observation); }
    const regions = [...new Set(data.countries.map(c => c.region))].sort(); regionColors = new Map(regions.map((r, i) => [r, palette[i % palette.length]]));
    const params = new URLSearchParams(location.search);
    const requestedCountry = data.countries.find(c => c.id === params.get('country') || (params.get('country') && c.source_code?.toUpperCase() === params.get('country').toUpperCase()));
    const defaultCountry = data.countries.find(c => c.source_code === 'USA' || /^United States(?: of America)?$/i.test(c.name)) || data.countries[0];
    selected = requestedCountry?.id || defaultCountry.id;
    year = Math.max(...data.years); embedding = data.embeddings.pca ? 'pca' : Object.keys(data.embeddings)[0];
    $('#projection').innerHTML = Object.entries(data.embeddings).filter(([key]) => data.observations.some(o => o.positions?.[key])).map(([key, value]) => `<option value="${esc(key)}">${esc(value.label || key.toUpperCase())}${key === 'pca' ? ' · linear' : ' · nonlinear'}</option>`).join(''); $('#projection').value = embedding;
    $('#year-slider').min = Math.min(...data.years); $('#year-slider').max = year; $('#year-slider').disabled = false;
    const first = Math.min(...data.years); const last = year; const ticks = [first, ...Array.from({ length: Math.ceil((last - first) / 10) }, (_, i) => Math.ceil((first + 1) / 10) * 10 + i * 10).filter(y => y > first + 4 && y < last - 4), last];
    $('#timeline-ticks').innerHTML = ticks.map(y => `<button style="left:${(y - first) / (last - first) * 100}%" data-year="${y}">${y}</button>`).join('');
    $('#legend').innerHTML = regions.map(r => `<span><i style="background:${colorFor(r)}"></i>${esc(r)}</span>`).join('');
    $('#dataset-summary').textContent = `${fmt(data.observations.length, 0)} observations / ${fmt(data.features.length, 0)} features / ${data.years[0]}–${last}`;
    $('#release-label').textContent = data.meta.sources.map(s => `${s.name}${s.version && !s.name.endsWith('v' + s.version) ? ' · version ' + s.version : ''}`).join(' · ');
    try {
      scene = createAtlasScene($('#scene'), { onSelect: selectCountry, onHover: showTooltip, colorFor });
      $('#scene-status').hidden = true;
    } catch (error) {
      $('#scene-status').innerHTML = `<strong>3D rendering is unavailable</strong><p>Your browser could not create a WebGL context. Use the country list and inspector to explore the same observations, measurements, and neighbors.</p><small>${esc(error.message)}</small>`;
    }
    renderCountries(); renderInspector(); updateScene(); renderMethods();
    setMode(['atlas', 'text', 'forecast', 'evidence'].includes(params.get('view')) ? params.get('view') : mode);
  } catch (error) { showDataError(error); }
}

document.addEventListener('click', event => {
  const textCountry = event.target.closest('[data-text-country]'); if (textCountry) textAtlas.select(textCountry.dataset.textCountry);
  if (event.target.closest('[data-text-clear]')) textAtlas.select(null);
  const country = event.target.closest('[data-country]'); if (country && data) selectCountry(country.dataset.country);
  const yearButton = event.target.closest('[data-year]'); if (yearButton && data) setYear(Number(yearButton.dataset.year));
  const modeButton = event.target.closest('[data-mode]'); if (modeButton && (data || modeButton.dataset.mode === 'text')) setMode(modeButton.dataset.mode);
  if (event.target.closest('[data-open="methods"]') && data) { renderMethods(); $('#methods-dialog').showModal(); }
  if (event.target.closest('#clear-selection')) selectCountry(null);
  if (event.target.closest('#retry-load')) load();
});
$('#country-search').addEventListener('input', event => { if (mode === 'text') textSearch = event.target.value.toLowerCase().trim(); else search = event.target.value.toLowerCase().trim(); renderCountries(); });
$('#show-all').addEventListener('click', event => { showAll = !showAll; event.currentTarget.textContent = showAll ? 'Focus countries ↗' : 'All countries ↗'; event.currentTarget.setAttribute('aria-pressed', showAll); if (data) renderCountries(); });
$('#projection').addEventListener('change', event => { embedding = event.target.value; updateScene(); renderInspector(); renderMethods(); });
$('#year-slider').addEventListener('input', event => { stopPlayback(); setYear(Number(event.target.value)); });
$('#play').addEventListener('click', () => { if (!data) return; if (timer) return stopPlayback(); if (year === Math.max(...data.years)) setYear(Math.min(...data.years)); $('#play').innerHTML = '<span>Ⅱ</span> Pause'; $('#play').setAttribute('aria-label', 'Pause timeline'); $('#play').setAttribute('aria-pressed', 'true'); timer = setInterval(() => { const index = data.years.indexOf(year); if (index >= data.years.length - 1) stopPlayback(); else setYear(data.years[index + 1]); }, 750); });
$('#trail-toggle').addEventListener('click', event => { trails = !trails; event.currentTarget.setAttribute('aria-pressed', trails); if (data) updateScene(); });
$('#cone-toggle').addEventListener('click', () => { if (!trajectoryCones || embedding !== 'pca') return; showCone = !showCone; updateConeControl(); if (data) { renderInspector(); updateScene(); } });
$('#zoom-in').addEventListener('click', () => scene?.zoom(0.8)); $('#zoom-out').addEventListener('click', () => scene?.zoom(1.25)); $('#reset-view').addEventListener('click', () => scene?.reset());
$('#close-methods').addEventListener('click', () => $('#methods-dialog').close());
$('#methods-dialog').addEventListener('click', event => { if (event.target === $('#methods-dialog')) { const rect = event.target.getBoundingClientRect(); if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) event.target.close(); } });
document.addEventListener('keydown', event => { if (event.key === '/' && !['INPUT', 'TEXTAREA'].includes(event.target.tagName)) { event.preventDefault(); $('#country-search').focus(); } });
window.addEventListener('pagehide', () => { stopPlayback(); scene?.dispose(); textAtlas.dispose(); });
load();
loadPilotStatus();
loadTrajectoryCones();
textAtlas.load();
