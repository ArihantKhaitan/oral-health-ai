(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const { text, conditions, metrics } = JSON.parse($('page-data').textContent);
  const state = { lang: document.documentElement.lang, photo: null, result: null, message: null };
  const t = key => text[state.lang][key];
  const HEALTHY = 'Normal_Mouth';
  const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;

  // Builds an element. Text always goes in as text, never as markup.
  const el = (tag, props = {}, ...children) => {
    const node = Object.assign(document.createElement(tag), props);
    node.append(...children.filter(child => child != null));
    return node;
  };
  const list = items => el('ul', {}, ...items.map(item => el('li', { textContent: item })));
  const ticked = () => new FormData($('answers')).getAll('answer');

  /* Language */
  function setLanguage(lang) {
    state.lang = document.documentElement.lang = lang;
    try { localStorage.setItem('lang', lang); } catch { /* private mode */ }
    document.title = t('page_title');
    document.querySelectorAll('[data-lang]').forEach(b => b.setAttribute('aria-pressed', b.dataset.lang === lang));
    document.querySelectorAll('[data-t]').forEach(n => { n.textContent = t(n.dataset.t); });
    document.querySelectorAll('[data-alt]').forEach(n => { n.alt = t(n.dataset.alt); });
    document.querySelectorAll('[data-list]').forEach(n => n.replaceChildren(...t(n.dataset.list).map(item => el('li', { textContent: item }))));
    document.querySelectorAll('[data-condition]').forEach(card => {
      const info = conditions[card.dataset.condition][lang];
      card.querySelectorAll('[data-c]').forEach(n => {
        const value = info[n.dataset.c];
        if (Array.isArray(value)) n.replaceChildren(...value.slice(0, 5).map(item => el('li', { textContent: item })));
        else n.textContent = value;
      });
    });
    showMetrics(); showAdvice(); showMessage(); showResult();
  }

  function showMetrics() {
    if (!metrics) return;
    const whole = share => Math.round(share * 100);
    const values = { acc_caught: whole(metrics.suspicious_sensitivity), acc_false: whole(1 - metrics.suspicious_specificity), acc_exact: whole(metrics.accuracy) };
    document.querySelectorAll('[data-m]').forEach(n => {
      if (n.dataset.m === 'accuracy_text') { n.textContent = t('accuracy_text').replace('{photos}', metrics.test_photos); return; }
      const [before, after] = t(n.dataset.m).split('{n}');
      n.replaceChildren(before, el('strong', { textContent: values[n.dataset.m] }), after);
    });
  }

  /* Questions */
  function showAdvice() {
    const answers = ticked();
    const habits = answers.filter(a => a.startsWith('risk_'));
    $('warn-advice').hidden = !answers.some(a => a.startsWith('warn_'));
    $('risk-advice').hidden = !habits.length;
    const parts = [t(habits.length > 1 ? 'risk_msg_many' : 'risk_msg_one')];
    if (habits.some(h => h !== 'risk_alcohol' && h !== 'risk_paan')) parts.push(t('quit_line'));
    $('risk-advice').textContent = parts.join(' ');
  }

  /* Photo */
  function showMessage() {
    const status = $('status');
    status.textContent = state.message ? t(state.message.key) : '';
    status.classList.toggle('problem', Boolean(state.message && state.message.problem));
  }
  const say = (key, problem = false) => { state.message = key && { key, problem }; showMessage(); };

  // Phones take 5 to 12 MB photos. Shrinking here keeps the upload quick on a slow connection.
  async function shrink(file) {
    try {
      const bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' });
      const scale = Math.min(1, 1600 / Math.max(bitmap.width, bitmap.height));
      const canvas = el('canvas', { width: Math.round(bitmap.width * scale), height: Math.round(bitmap.height * scale) });
      canvas.getContext('2d').drawImage(bitmap, 0, 0, canvas.width, canvas.height);
      return await new Promise((done, fail) => canvas.toBlob(blob => blob ? done(blob) : fail(), 'image/jpeg', 0.92));
    } catch { return file; }      // the server gives the final word on files the browser cannot read
  }

  // Teeth on the chart are ticked off one by one while the photo is being checked.
  function startCounting() {
    const teeth = [...$('chart').querySelectorAll('rect')];
    let i = 0;
    const timer = setInterval(() => { if (i < teeth.length) teeth[i++].classList.add('done'); }, 55);
    return () => { clearInterval(timer); teeth.forEach(tooth => tooth.classList.remove('done')); };
  }

  /* Camera: phones open their own camera app, which has flash and focus. Computers use the webcam inside the frame. */
  let stream = null, opening = 0;
  function cameraOff() {
    opening++;
    if (stream) stream.getTracks().forEach(track => track.stop());
    stream = $('viewfinder').srcObject = null;
    $('viewfinder').hidden = $('camera-tools').hidden = true;
    $('frame').classList.remove('camera-on');
  }
  async function cameraOn() {
    if (matchMedia('(pointer: coarse)').matches) { $('phone-camera').click(); return; }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) { say('camera_missing', true); return; }
    const mine = ++opening;
    say('camera_starting');
    try {
      const found = await navigator.mediaDevices.getUserMedia({ audio: false, video: { width: { ideal: 1920 }, height: { ideal: 1080 }, facingMode: { ideal: 'environment' } } });
      if (mine !== opening) { found.getTracks().forEach(track => track.stop()); return; }
      stream = found;
    } catch (error) {
      if (mine === opening) say(error.name === 'NotAllowedError' || error.name === 'SecurityError' ? 'camera_blocked' : 'camera_missing', true);
      return;
    }
    const video = $('viewfinder');
    video.srcObject = stream;
    video.classList.toggle('mirror', stream.getVideoTracks()[0].getSettings().facingMode !== 'environment');
    video.hidden = $('camera-tools').hidden = false;
    $('frame').classList.add('camera-on');
    await video.play().catch(() => {});
    say('camera_ready');
    $('capture').focus();
  }
  // Saves exactly the square shown in the frame, not mirrored.
  function capture() {
    const video = $('viewfinder'), side = Math.min(video.videoWidth, video.videoHeight);
    if (!side) return;
    const canvas = el('canvas', { width: side, height: side });
    canvas.getContext('2d').drawImage(video, (video.videoWidth - side) / 2, (video.videoHeight - side) / 2, side, side, 0, 0, side, side);
    cameraOff();
    canvas.toBlob(blob => check(blob), 'image/jpeg', 0.95);
  }

  let run = 0;
  async function check(file) {
    if (!file) return;
    cameraOff();
    const mine = ++run;
    const frame = $('frame');
    state.result = null; showResult();
    $('photo-tools').hidden = true; $('heat').hidden = true; $('heat-toggle').checked = false; toggleHeat();
    say('checking');
    const photo = await shrink(file);
    if (mine !== run) return;
    URL.revokeObjectURL($('preview').src);
    $('preview').src = URL.createObjectURL(photo);
    $('preview').hidden = false;
    frame.classList.add('has-photo', 'checking');
    const stop = startCounting();
    const body = new FormData();
    body.append('photo', photo, 'photo.jpg');
    let result = null, problem = 'analysis_failed';
    try {
      const [reply] = await Promise.all([fetch('/api/check', { method: 'POST', body }), new Promise(r => setTimeout(r, calm ? 0 : 1300))]);
      const data = await reply.json();
      if (reply.ok) result = data; else problem = text.en[data.error] ? data.error : problem;
    } catch { /* offline, or not JSON */ }
    stop();
    if (mine !== run) return;
    frame.classList.remove('checking');
    if (!result) { reset(); say(problem, true); return; }
    say(null);
    Object.assign(state, { photo, result });
    $('photo-tools').hidden = false;
    $('heat-toggle').parentElement.hidden = !result.heatmap;
    if (result.heatmap) { $('heat').src = result.heatmap; $('heat').hidden = false; }
    showResult();
    $('slip').focus({ preventScroll: true });
    if (matchMedia('(max-width: 60rem)').matches) $('slip').scrollIntoView({ behavior: calm ? 'auto' : 'smooth', block: 'start' });
  }

  function reset() {
    Object.assign(state, { photo: null, result: null });
    $('photo').value = $('phone-camera').value = '';
    $('preview').hidden = $('heat').hidden = $('photo-tools').hidden = true;
    $('frame').classList.remove('has-photo', 'checking');
    showResult(); say(null);
  }

  function toggleHeat() {
    const on = $('heat-toggle').checked;
    $('frame').classList.toggle('heat-on', on);
    $('heat-help').hidden = !on;
  }

  /* Result */
  function scale(result) {
    const cross = el('span', { className: 'scale-mark' });
    cross.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 5 19 19M19 5 5 19"/></svg>';
    const line = el('div', { className: 'scale-line' }, el('span', { className: 'scale-value', textContent: `${Math.round(result.suspicious)}%` }), cross);
    line.style.setProperty('--at', `${result.suspicious}%`);
    const box = el('div', { className: 'scale' }, el('h3', { textContent: t('suspicious_title') }), line,
      el('div', { className: 'scale-note', textContent: `${t('alert_level')}: ${Math.round(result.alert_level)}%` }),
      el('p', { textContent: t(result.flagged ? 'suspicious_flag' : 'suspicious_ok') }));
    box.style.setProperty('--alert-at', `${result.alert_level}%`);
    return box;
  }
  const fold = (title, content, open = false) => el('details', { open }, el('summary', { textContent: title }), content);
  const todo = (level, message) => el('div', { className: `todo todo-${level}` }, el('h3', { textContent: t('what_to_do') }), el('p', { textContent: message }));

  function showResult() {
    const { result } = state, slip = $('slip');
    slip.hidden = !result;
    $('intro').hidden = Boolean(result);
    slip.setAttribute('aria-label', t('result_title'));
    if (!result) { slip.replaceChildren(); return; }
    if (result.status === 'not_mouth') {
      slip.replaceChildren(el('p', { className: 'finding', textContent: t('not_mouth_title') }), el('p', { className: 'about', textContent: t('not_mouth_msg') }));
      return;
    }
    const parts = [], sure = result.status === 'ok', info = conditions[result.top][state.lang];
    if (sure) {
      parts.push(el('h2', { textContent: t('closest_match') }), el('p', { className: 'finding', textContent: t(`disease_${result.top}`) }), el('p', { className: 'about', textContent: info.description }));
      parts.push(result.flagged && info.risk_level !== 'high' ? todo('alert', t('suspicious_flag')) : todo(info.risk_level, info.urgency));
    } else {
      parts.push(el('p', { className: 'finding', textContent: t('unsure_title') }), el('p', { className: 'about', textContent: t('unsure_msg') }));
      if (result.flagged) parts.push(todo('alert', t('suspicious_flag')));
    }
    if (result.issues.length) parts.push(el('p', { className: 'photo-issue', textContent: [...result.issues.map(i => t(`quality_${i}`)), t('quality_retake')].join(' ') }));
    parts.push(scale(result));
    if (sure && result.top !== HEALTHY) {
      parts.push(fold(t('signs_shown'), list(info.symptoms.slice(0, 6))), fold(t('causes_title'), list(info.causes.slice(0, 6))), fold(t('treatment_title'), list(info.treatments.slice(0, 6))));
    }
    const rows = result.scores.map(([name, score]) => el('tr', {}, el('td', { textContent: t(`disease_${name}`) }), el('td', { textContent: `${Math.round(score)}%` })));
    parts.push(fold(t('all_scores'), el('table', { className: 'scores' }, el('tbody', {}, ...rows)), !sure));
    const report = el('button', { type: 'button', className: 'button', textContent: t('download_report') });
    report.addEventListener('click', () => download(report));
    parts.push(el('div', { className: 'slip-actions' }, report,
      el('a', { href: 'https://www.google.com/maps/search/dentist+near+me', target: '_blank', rel: 'noopener', textContent: t('find_dentist') })));
    slip.replaceChildren(...parts);
  }

  async function download(button) {
    button.disabled = true;
    const body = new FormData();
    body.append('photo', state.photo, 'photo.jpg');
    body.append('lang', state.lang);
    body.append('when', new Date().toLocaleString(state.lang === 'hi' ? 'hi-IN' : 'en-IN', { dateStyle: 'long', timeStyle: 'short' }));
    ticked().forEach(answer => body.append('answer', answer));
    try {
      const reply = await fetch('/api/report', { method: 'POST', body });
      if (!reply.ok) throw new Error();
      const link = el('a', { href: URL.createObjectURL(await reply.blob()), download: 'mouth-photo-check.html' });
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 10000);
      say(null);
    } catch { say('analysis_failed', true); }
    button.disabled = false;
  }

  /* Events */
  $('photo').addEventListener('change', event => check(event.target.files[0]));
  $('phone-camera').addEventListener('change', event => check(event.target.files[0]));
  $('take').addEventListener('click', cameraOn);
  $('capture').addEventListener('click', capture);
  $('camera-off').addEventListener('click', () => { cameraOff(); say(null); $('take').focus(); });
  $('again').addEventListener('click', () => { run++; reset(); $('take').focus(); });
  addEventListener('pagehide', cameraOff);
  $('heat-toggle').addEventListener('change', toggleHeat);
  $('answers').addEventListener('change', showAdvice);
  document.querySelectorAll('[data-lang]').forEach(b => b.addEventListener('click', () => setLanguage(b.dataset.lang)));
  const frame = $('frame');
  ['dragenter', 'dragover'].forEach(name => frame.addEventListener(name, event => { event.preventDefault(); frame.classList.add('over'); }));
  ['dragleave', 'drop'].forEach(name => frame.addEventListener(name, event => { event.preventDefault(); frame.classList.remove('over'); }));
  frame.addEventListener('drop', event => check(event.dataTransfer.files[0]));

  let saved = null;
  try { saved = localStorage.getItem('lang'); } catch { /* private mode */ }
  setLanguage(new URLSearchParams(location.search).get('lang') === 'hi' ? 'hi' : text[saved] ? saved : state.lang);
})();
