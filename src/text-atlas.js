import { createAtlasScene } from './scene.js';

const esc = value => String(value ?? '').replace(/[&<>"']/g, character => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[character]));
const fmt = (value, digits = 2) => Number.isFinite(value) ? value.toLocaleString(undefined, { maximumFractionDigits: digits }) : '—';
const pct = value => Number.isFinite(value) ? `${fmt(value * 100, 1)}%` : '—';
const channelLabel = channel => ({ news: 'News', official: 'Official texts' }[channel] || channel);
const countryColors = ['#e7b685', '#97b5df', '#a7ceb8', '#ccabd5'];

/** The pilot has its own identities, selection, year, and coordinate system. */
export function createTextAtlas(host, inspector, onChange) {
  let data = null, scene = null, selected = null, channel = 'news', active = false, loading = false;
  let countries = new Map(), colors = new Map(), failed = false;
  const query = selector => host.querySelector(selector);
  const observations = () => data?.channels[channel]?.observations || [];
  const name = id => countries.get(id)?.name || id;
  const color = region => colors.get(region) || '#a7ceb8';

  host.innerHTML = `
    <div class="chart-heading"><div><span class="eyebrow">TEXT PILOT / SINGLE-YEAR SNAPSHOT</span><h2 id="text-title">Selected texts in semantic space</h2></div><span class="text-projection-tag">SHARED PCA · 3D</span></div>
    <div class="text-channel-row"><div class="text-channel-control" role="group" aria-label="Text source channel"><button data-text-channel="news" aria-pressed="true">News</button><button data-text-channel="official" aria-pressed="false">Official texts</button></div><span id="text-period">Loading pilot</span></div>
    <div class="scene-wrap text-scene-wrap"><div id="text-scene" class="scene"></div><div class="chart-watermark" id="text-watermark">—</div><div class="chart-meta"><span class="status-dot"></span><span id="text-visible-count">Waiting for actual embeddings</span></div><div id="text-scene-status" class="scene-status" role="status"><span class="loader"></span><strong>Opening the text pilot</strong><p>Loading source-balanced document representations.</p></div><div class="chart-toolbar" aria-label="Text chart controls"><button data-text-zoom="in" title="Zoom in" aria-label="Zoom into text space">+</button><button data-text-zoom="out" title="Zoom out" aria-label="Zoom out of text space">−</button><span></span><button data-text-reset title="Reset camera" aria-label="Reset text camera">↺</button></div><div class="chart-caption"><span>DRAG TO ORBIT <i>·</i> SCROLL TO ZOOM</span><span>CLICK EMPTY SPACE TO CLEAR</span></div><div id="text-tooltip" class="tooltip" role="status" hidden></div></div>
    <div class="legend" id="text-legend" aria-label="Country color legend"></div>
    <div class="text-snapshot-stats" id="text-snapshot-stats"></div>
    <p class="text-scope-note">This small pilot compares selected source texts. Topic, language, translation, and publisher choices can shape similarity. The bubbles are uncalibrated country-channel summaries.</p>
    <details class="text-projection-notes"><summary>How this text map is made <span>↗</span></summary><div id="text-methods"></div></details>
    <div class="atlas-footnote"><span>INDEPENDENT OF THE INSTITUTIONAL MAP</span><button data-mode="evidence">Evidence & processing status ↗</button></div>`;

  function hover(observation, event) {
    const tooltip = query('#text-tooltip');
    if (!observation || !event) { tooltip.hidden = true; return; }
    const box = query('.scene-wrap').getBoundingClientRect();
    tooltip.innerHTML = `<strong>${esc(name(observation.country))}</strong><span>${esc(channelLabel(channel))} · ${observation.year}</span><small>${fmt(observation.documents, 0)} documents / ${fmt(observation.sources, 0)} sources</small>`;
    tooltip.hidden = false;
    tooltip.style.left = `${Math.max(8, Math.min(event.clientX - box.left + 14, box.width - 225))}px`;
    tooltip.style.top = `${Math.max(8, Math.min(event.clientY - box.top + 12, box.height - 88))}px`;
  }

  function renderInspector() {
    if (!active) return;
    inspector.classList.add('text-inspector');
    const country = countries.get(selected);
    if (!country) {
      inspector.innerHTML = `<div class="empty-inspector"><span class="eyebrow">TEXT LENS / ${esc(channelLabel(channel))}</span><div class="lens-symbol">⌖</div><h2>Read the resemblance.</h2><p>Select a pilot country to inspect its source counts and neighbors in the full embedding space.</p><span class="muted">The text selection is separate from the institutional atlas.</span></div>`;
      return;
    }
    const observation = observations().find(item => item.country === selected);
    inspector.innerHTML = `<div class="inspector-top"><span class="eyebrow">TEXT LENS</span><button data-text-clear aria-label="Clear text country selection">×</button></div><div class="country-title"><span class="country-code" style="--region:${color(country.region)}">${esc(country.source_code || country.id)}</span><h2>${esc(country.name)}</h2><p>${esc(channelLabel(channel))} <span>·</span> ${data.meta.year}</p></div>${observation ? `
      <div class="text-source-counts"><div><span>Source documents</span><strong>${fmt(observation.documents, 0)}</strong></div><div><span>Distinct sources</span><strong>${fmt(observation.sources, 0)}</strong></div><p>Documents are averaged within source, then across sources. More articles from one outlet do not automatically give it more weight.</p></div>
      <div class="inspector-section"><div class="section-title"><h3>Closest text profiles</h3><span>↔</span></div><p class="microcopy">Cosine distance in all ${fmt(data.meta.dimensions, 0)} embedding dimensions, within this channel.</p><div class="neighbors">${(observation.neighbors || []).map((neighbor, index) => `<button data-text-country="${esc(neighbor.country)}"><span class="rank">0${index + 1}</span><span>${esc(name(neighbor.country))}</span><small>${fmt(neighbor.distance, 4)}</small></button>`).join('') || '<p class="muted">No within-channel neighbors available.</p>'}</div><span class="microcopy">Smaller distance means more similar text representations. Screen distance uses only three projected dimensions.</span></div>
      <div class="text-model-note"><span class="eyebrow">EMBEDDING MODEL</span><code>${esc(data.meta.model)}</code><p>Named concept scores do not affect these positions. No channel weights or combined national text score have been selected.</p></div>
      <div class="inspector-note"><span class="note-mark">↳</span><p>A few selected documents cannot represent a population or its culture. News and official channels remain separate while source coverage and measurements are calibrated.</p></div>` : '<div class="no-record"><h3>No accepted text profile</h3><p>This country has no profile in the selected channel. Missing channels are not filled in.</p></div>'}`;
  }

  function refresh() {
    if (!data) return;
    const current = observations();
    const meta = data.meta;
    const explained = meta.projection?.explained_variance || [];
    for (const button of host.querySelectorAll('[data-text-channel]')) button.setAttribute('aria-pressed', button.dataset.textChannel === channel);
    query('#text-period').textContent = `${meta.year} · ${fmt(data.countries.length, 0)} pilot countries`;
    query('#text-watermark').textContent = meta.year;
    query('#text-visible-count').textContent = `${current.length} country-channel profiles · ${channelLabel(channel)}`;
    query('#text-snapshot-stats').innerHTML = `<div><span>Documents in channel</span><strong>${fmt(current.reduce((sum, item) => sum + item.documents, 0), 0)}</strong></div><div><span>Embedding dimensions</span><strong>${fmt(meta.dimensions, 0)}</strong></div><div><span>Document variance in 3D</span><strong>${explained.length ? pct(explained.slice(0, 3).reduce((sum, value) => sum + value, 0)) : '—'}</strong></div>`;
    query('#text-legend').innerHTML = data.countries.map(country => `<span><i style="background:${color(country.region)}"></i>${esc(country.name)}</span>`).join('');
    query('#text-methods').innerHTML = `<p>${esc(meta.projection?.description || 'A single PCA fit provides a shared three-dimensional coordinate system for the pilot documents.')}</p><p>${esc(data.channels[channel].description || '')}</p><p>The PCA basis and plot scale stay fixed when you change channels. This is one ${meta.year} pilot snapshot, with ${fmt(meta.document_count, 0)} documents across the available channels. No historical trajectory is inferred.</p><div class="text-axis-variance">${explained.slice(0, 3).map((value, index) => `<span>PC${index + 1}<strong>${pct(value)}</strong></span>`).join('')}</div><p><strong>Reference:</strong> ${esc(typeof meta.projection?.reference === 'string' ? meta.projection.reference : 'Shared fitted pilot document set')}</p>${meta.limitations?.length ? `<ul>${meta.limitations.map(item => `<li>${esc(item)}</li>`).join('')}</ul>` : ''}`;
    if (active && !scene) {
      try {
        scene = createAtlasScene(query('#text-scene'), { onSelect: select, onHover: hover, colorFor: color, pointRadius: 0.22 });
        query('#text-scene-status').hidden = true;
      } catch {
        query('#text-scene-status').innerHTML = '<strong>3D rendering is unavailable</strong><p>Use the country buttons and text inspector to read the same document counts and full-dimensional neighbors.</p>';
      }
    }
    const allPositions = Object.values(data.channels).flatMap(item => item.observations).flatMap(item => item.positions.pca);
    const extent = data.global_scale_extent || meta.global_scale_extent || Math.max(...allPositions.map(Math.abs), 0.001);
    scene?.update({ data: { countries: data.countries, observations: current, global_scale_extent: extent }, embedding: 'pca', activeYear: meta.year, selectedCountry: selected, trails: false });
    renderInspector(); onChange();
  }

  function select(id) {
    selected = countries.has(id) ? id : null;
    refresh();
  }

  async function load() {
    if (loading || data) return;
    loading = true; failed = false;
    try {
      const response = await fetch(`${import.meta.env.BASE_URL}data/text-atlas.json`, { cache: 'no-store' });
      if (!response.ok) throw new Error('Unavailable');
      const payload = await response.json();
      if (payload.schema_version !== '1.0' || payload.kind !== 'text_atlas' || !payload.countries?.length || !payload.meta || !Object.keys(payload.channels || {}).length) throw new Error('Incompatible');
      for (const group of Object.values(payload.channels)) {
        if (!Array.isArray(group.observations) || group.observations.some(item => !Array.isArray(item.positions?.pca) || item.positions.pca.length !== 3 || !item.positions.pca.every(Number.isFinite))) throw new Error('Invalid coordinates');
      }
      data = payload;
      countries = new Map(data.countries.map(country => [country.id, country]));
      colors = new Map(data.countries.map((country, index) => [country.region, countryColors[index % countryColors.length]]));
      channel = data.channels.news ? 'news' : Object.keys(data.channels)[0];
      selected = data.countries[0].id;
      query('.text-channel-control').innerHTML = Object.keys(data.channels).map(key => `<button data-text-channel="${esc(key)}" aria-pressed="${key === channel}">${esc(channelLabel(key))}</button>`).join('');
      refresh();
    } catch {
      failed = true;
      query('#text-scene-status').innerHTML = '<strong>No text map is loaded</strong><p>The accepted pilot embedding projection is not available yet. No example points or inferred national scores are substituted.</p><button class="secondary-button" data-text-retry>Retry loading</button>';
      query('#text-visible-count').textContent = 'No text observations loaded';
      query('#text-period').textContent = 'Awaiting pilot export';
      onChange();
    } finally { loading = false; }
  }

  host.addEventListener('click', event => {
    const channelButton = event.target.closest('[data-text-channel]');
    if (channelButton && data?.channels[channelButton.dataset.textChannel]) { channel = channelButton.dataset.textChannel; refresh(); }
    const zoomButton = event.target.closest('[data-text-zoom]');
    if (zoomButton) scene?.zoom(zoomButton.dataset.textZoom === 'in' ? 0.8 : 1.25);
    if (event.target.closest('[data-text-reset]')) scene?.reset();
    if (event.target.closest('[data-text-retry]')) load();
  });

  return {
    load,
    select,
    renderInspector,
    activate() { active = true; scene?.setActive(true); inspector.classList.add('text-inspector'); if (data) refresh(); else { renderInspector(); load(); } },
    deactivate() { active = false; scene?.setActive(false); inspector.classList.remove('text-inspector'); hover(null); },
    renderCountries(search = '') {
      if (!data) return `<p class="empty-search">${failed ? 'Text pilot data is not available yet.' : 'Loading the four-country pilot…'}</p>`;
      const filtered = data.countries.filter(country => `${country.name} ${country.id}`.toLowerCase().includes(search));
      return filtered.length ? filtered.map(country => `<button class="country-item ${country.id === selected ? 'selected' : ''}" data-text-country="${esc(country.id)}" aria-pressed="${country.id === selected}"><i style="--region:${color(country.region)}"></i><span>${esc(country.name)}</span><small>${esc(country.source_code || country.id)}</small></button>`).join('') : '<p class="empty-search">No matching pilot country.</p>';
    },
    get ready() { return Boolean(data); },
    dispose() { scene?.dispose(); },
  };
}
