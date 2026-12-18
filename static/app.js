// Shared player: play a moment, stop at its end, draw detection boxes while it plays.
const Player = (() => {
  const video = document.getElementById('player');
  if (!video) return null;
  const svg = document.querySelector('.player svg.boxes');
  const now = document.getElementById('now');
  const showBoxes = document.getElementById('showboxes');
  let stopAt = null, current = null;

  const fmt = t => { t = Math.floor(t); const h = Math.floor(t / 3600), m = Math.floor(t % 3600 / 60), s = t % 60;
    return (h ? h + ':' + String(m).padStart(2, '0') : m) + ':' + String(s).padStart(2, '0'); };

  function drawBoxes() {
    if (!svg) return;
    svg.innerHTML = '';
    if (!current || !current.boxes || !(showBoxes ? showBoxes.checked : true)) return;
    if (video.currentTime < current.start - 0.05 || video.currentTime > current.end + 0.05) return;
    // map normalised boxes into the letterboxed video area
    const W = svg.clientWidth, H = svg.clientHeight, vw = video.videoWidth || 16, vh = video.videoHeight || 9;
    const s = Math.min(W / vw, H / vh), ox = (W - vw * s) / 2, oy = (H - vh * s) / 2;
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    for (const b of current.boxes) {
      const [x1, y1, x2, y2] = b.box;
      const x = ox + x1 * vw * s, y = oy + y1 * vh * s, w = (x2 - x1) * vw * s, h = (y2 - y1) * vh * s;
      const label = `${b.label} ${Math.round(b.conf * 100)}%`;
      svg.insertAdjacentHTML('beforeend',
        `<rect x="${x}" y="${y}" width="${w}" height="${h}"/>` +
        `<rect class="lbl" x="${x}" y="${Math.max(0, y - 17)}" width="${label.length * 7 + 8}" height="17" style="stroke:none"/>` +
        `<text x="${x + 4}" y="${Math.max(0, y - 17) + 13}">${label}</text>`);
    }
  }

  function play(src, start, end, boxes, label) {
    current = {start, end, boxes};
    const go = () => { video.currentTime = start; stopAt = end; video.play().catch(() => {}); drawBoxes(); };
    if (video.getAttribute('src') !== src) { video.src = src; video.addEventListener('loadedmetadata', go, {once: true}); }
    else go();
    if (now) now.innerHTML = `<span class="tc">${fmt(start)} – ${fmt(end)}</span> <span>${label || ''}</span>`;
  }

  video.addEventListener('timeupdate', () => {
    if (stopAt !== null && video.currentTime >= stopAt) { video.pause(); stopAt = null; }
    drawBoxes();
    document.dispatchEvent(new CustomEvent('playhead', {detail: video.currentTime}));
  });
  video.addEventListener('seeking', drawBoxes);
  window.addEventListener('resize', drawBoxes);
  if (showBoxes) showBoxes.addEventListener('change', drawBoxes);
  return {play, video, fmt, setCurrent: c => { current = c; drawBoxes(); }, release: () => { stopAt = null; }};
})();

if (Player && window.START) Player.video.addEventListener('loadedmetadata', () => { Player.video.currentTime = window.START; }, {once: true});

// Result rows and any element with data-play
document.addEventListener('click', e => {
  const el = e.target.closest('[data-play]');
  if (!el || !Player) return;
  e.preventDefault();
  document.querySelectorAll('.hit.playing').forEach(x => x.classList.remove('playing'));
  el.classList.add('playing');
  const boxes = el.dataset.boxes ? JSON.parse(el.dataset.boxes) : null;
  Player.play(el.dataset.play, parseFloat(el.dataset.start), parseFloat(el.dataset.end), boxes, el.dataset.label);
  if (window.matchMedia('(max-width: 900px)').matches) Player.video.scrollIntoView({behavior: 'smooth', block: 'center'});
});

// Video page: timeline strip, playhead and boxes for whichever segment is playing
(() => {
  const strip = document.querySelector('.strip');
  if (!strip || !Player) return;
  const dur = parseFloat(strip.dataset.duration);
  const head = strip.querySelector('.head');
  const segs = JSON.parse(document.getElementById('segdata').textContent);
  strip.addEventListener('click', e => {
    const r = strip.getBoundingClientRect();
    Player.release();
    Player.video.currentTime = (e.clientX - r.left) / r.width * dur;
    Player.video.play().catch(() => {});
  });
  let last = -1;
  document.addEventListener('playhead', e => {
    const t = e.detail;
    head.style.left = (t / dur * 100) + '%';
    const i = segs.findIndex(s => t >= s.start && t < s.end);
    if (i !== last && i >= 0) {
      last = i;
      Player.setCurrent({start: segs[i].start, end: segs[i].end, boxes: segs[i].boxes});
      document.querySelectorAll('[data-seg]').forEach(x => x.classList.toggle('playing', +x.dataset.seg === i));
    }
  });
})();

// Library: drag-and-drop upload with upload progress, then live indexing progress
(() => {
  const form = document.getElementById('upload');
  if (!form) return;
  const zone = form.querySelector('.dropzone'), input = form.querySelector('input[name=video]');
  const list = document.getElementById('jobs');
  ['dragenter', 'dragover'].forEach(ev => zone.addEventListener(ev, e => { e.preventDefault(); zone.classList.add('over'); }));
  ['dragleave', 'drop'].forEach(ev => zone.addEventListener(ev, e => { e.preventDefault(); zone.classList.remove('over'); }));
  zone.addEventListener('drop', e => { input.files = e.dataTransfer.files; });

  form.addEventListener('submit', e => {
    e.preventDefault();
    if (!input.files.length) return;
    const li = document.createElement('li');
    li.className = 'job';
    li.innerHTML = `<b>Uploading ${input.files.length} file(s)</b> <span class="muted small"></span><div class="bar"><i style="width:0"></i></div>`;
    list.prepend(li);
    const xhr = new XMLHttpRequest();
    xhr.open('POST', form.action);
    xhr.setRequestHeader('X-Requested-With', 'fetch');
    xhr.upload.onprogress = ev => { if (ev.lengthComputable) li.querySelector('i').style.width = (ev.loaded / ev.total * 100) + '%'; };
    xhr.onload = () => {
      li.remove();
      let data = {};
      try { data = JSON.parse(xhr.responseText); } catch (_) {}
      if (xhr.status !== 200) { showError(data.error || 'Upload failed. Check the file and try again.'); return; }
      form.reset();
      poll();
    };
    xhr.onerror = () => { li.remove(); showError('Upload failed: the server could not be reached.'); };
    xhr.send(new FormData(form));
  });

  function showError(msg) {
    const n = document.getElementById('formmsg');
    n.textContent = msg; n.hidden = false;
  }

  let timer = null;
  async function poll() {
    clearTimeout(timer);
    const r = await fetch('/api/jobs');
    const {jobs} = await r.json();
    list.innerHTML = '';
    let running = false, finished = false;
    for (const j of jobs.sort((a, b) => b.created - a.created)) {
      const li = document.createElement('li');
      li.className = 'job' + (j.status === 'error' ? ' error' : '');
      const pct = Math.round(j.progress * 100);
      const state = j.status === 'done' ? `Indexed. <a href="/video/${j.video}">Open video</a>`
        : j.status === 'error' ? `Failed: ${j.error}` : j.status === 'queued' ? 'Waiting for the indexer' : `${j.message} (${pct}%)`;
      li.innerHTML = `<b></b> <span class="muted small">${state}</span>` +
        (j.status === 'running' || j.status === 'queued' ? `<div class="bar"><i style="width:${pct}%"></i></div>` : '');
      li.querySelector('b').textContent = j.name;
      list.append(li);
      running = running || j.status === 'running' || j.status === 'queued';
      finished = finished || (j.status === 'done' && !seen.has(j.id));
      if (j.status === 'done') seen.add(j.id);
    }
    if (finished && !firstPoll) location.reload();
    firstPoll = false;
    if (running) timer = setTimeout(poll, 1000);
  }
  const seen = new Set();
  let firstPoll = true;
  poll();
})();
