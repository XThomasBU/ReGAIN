/* ReGAIN project page interactions */
(() => {
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];

  /* ---------- signature: film-strip dividers, one frame per section ---------- */
  (() => {
    const divs = $$('.frame-div'), n = divs.length;
    divs.forEach((d, k) => {
      d.innerHTML = '<span class="strip">' + Array.from({ length: n }, (_, i) => `<i class="${i < k ? 'past' : i === k ? 'now' : ''}"></i>`).join('') + '</span>';
    });
    const fio = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add('in'); fio.unobserve(e.target); } }), { threshold: 1 });
    divs.forEach(d => fio.observe(d));
  })();

  /* ---------- captioning examples: frames flip through in order while on screen ---------- */
  (() => {
    const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
    $$('.capfb').forEach(fb => {
      const big = $('.capbig', fb), ts = $$('.capt', fb);
      if (!big || !ts.length) return;
      let k = 0, timer = null, held = false, seen = false;
      const show = i => { k = (i + ts.length) % ts.length; big.src = $('img', ts[k]).src; ts.forEach((t, j) => t.classList.toggle('on', j === k)); };
      const stop = () => { clearInterval(timer); timer = null; };
      const start = () => { if (calm || held || !seen || timer) return; timer = setInterval(() => show(k + 1), 300); };
      ts.forEach((t, i) => {
        t.addEventListener('mouseenter', () => { held = true; stop(); show(i); });
        t.addEventListener('focus', () => { held = true; stop(); show(i); });
        t.addEventListener('click', () => { held = true; stop(); show(i); });
        t.addEventListener('blur', () => { held = false; start(); });
      });
      fb.addEventListener('mouseleave', () => { held = false; start(); });
      new IntersectionObserver(es => es.forEach(e => { seen = e.isIntersecting; if (seen) ts.forEach(t => { $('img', t).loading = 'eager'; }); seen ? start() : stop(); }), { threshold: .4 }).observe(fb);
    });
  })();

  /* ---------- example gallery: load + play clips only while they are on screen ---------- */
  (() => {
    const vids = $$('video[data-src]'); if (!vids.length) return;
    // portrait clips (e.g. phone screen recordings) are shown whole instead of cropped to a wide box
    vids.forEach(v => {
      if (!v.poster) return;
      const im = new Image();
      im.onload = () => { if (im.naturalHeight > im.naturalWidth) v.closest('.exvids')?.classList.add('tall'); };
      im.src = v.poster;
    });
    // visitors who ask for reduced motion get posters with normal video controls instead of autoplay
    const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
    // tap / click / Enter toggles a clip, so anyone can pause or start it
    vids.forEach(v => {
      v.tabIndex = 0;
      v.setAttribute('aria-label', 'Example clip: tap or press Enter to play or pause');
      const toggle = () => {
        if (!v.src) v.src = v.dataset.src;
        if (v.paused) { v.dataset.user = ''; const pr = v.play(); if (pr && pr.catch) pr.catch(() => {}); }
        else { v.dataset.user = 'paused'; v.pause(); }
      };
      v.addEventListener('click', toggle);
      v.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggle(); } });
      if (calm) v.controls = true;
    });
    const vio = new IntersectionObserver(es => es.forEach(e => {
      const v = e.target;
      // load only once a quarter of the clip is visible (a card merely peeking in does not download)
      if (e.isIntersecting && e.intersectionRatio >= .25) {
        if (!v.src) { v.src = v.dataset.src; v.preload = calm ? 'none' : 'auto'; }
        if (!calm && v.dataset.user !== 'paused') {
          const pr = v.play(); if (pr && pr.catch) pr.catch(() => { v.controls = true; });   // autoplay blocked: show controls
        }
      } else if (!e.isIntersecting && v.src) { v.pause(); }
    }), { rootMargin: '200px 0px', threshold: [0, .25] });
    vids.forEach(v => vio.observe(v));
  })();

  /* ---------- nav: show after hero, progress, active link ---------- */
  const nav = $('#topnav'), prog = $('#progress');
  const links = $$('.topnav-links a');
  const secs = links.map(a => $(a.getAttribute('href')));
  const onScroll = () => {
    const y = window.scrollY, h = document.documentElement.scrollHeight - innerHeight;
    nav.classList.toggle('show', y > 420);
    prog.style.width = (100 * y / h) + '%';
    let cur = -1;
    secs.forEach((s, i) => { if (s && s.getBoundingClientRect().top < 140) cur = i; });
    links.forEach((a, i) => a.classList.toggle('active', i === cur));
  };
  addEventListener('scroll', onScroll, { passive: true }); onScroll();

  /* ---------- reveal + counters ---------- */
  const io = new IntersectionObserver(es => es.forEach(e => {
    if (!e.isIntersecting) return;
    e.target.classList.add('in'); io.unobserve(e.target);
    $$('[data-count]', e.target).forEach(countUp);
  }), { threshold: .12 });
  $$('.reveal').forEach(el => io.observe(el));
  function countUp(el) {
    const to = +el.dataset.count, dec = +el.dataset.dec, t0 = performance.now(), dur = 1200;
    if (to === 0) return;
    const tick = t => {
      const p = Math.min(1, Math.max(0, (t - t0) / dur)), e = 1 - Math.pow(1 - p, 3);
      el.textContent = (to * e).toFixed(dec);
      if (p < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  /* ---------- generic tabs ---------- */
  $$('[data-tabs]').forEach(group => {
    const name = group.dataset.tabs;
    $$('.tab', group).forEach(btn => btn.addEventListener('click', () => {
      $$('.tab', group).forEach(b => b.classList.toggle('on', b === btn));
      $$(`[data-p^="${name}:"]`).forEach(p => p.classList.toggle('on', p.dataset.p === `${name}:${btn.dataset.t}`));
    }));
  });

  /* ---------- three acts ---------- */
  const ACTS = {
    seen: {
      k: 'The reference', who: 'Vision encoder, final layer', cka: 1, color: 'var(--seen)',
      desc: 'Clear diagonal: neighbouring frames look alike.',
      pick: null
    },
    forgot: {
      k: 'Baseline Molmo2-4B', who: 'LLM layer 21, before fine-tuning', cka: .27, color: 'var(--forgot)',
      desc: 'Structure lost. Answers <b class="c-forgot">B ✗</b>',
      pick: 'B'
    },
    regain: {
      k: 'Molmo2-4B + ReGAIN', who: 'LLM layer 21, after fine-tuning', cka: .83, color: 'var(--regain)',
      desc: 'Structure back. Answers <b class="c-regain">A ✓</b>',
      pick: 'A'
    }
  };
  const steps = $$('.step'), order = ['seen', 'forgot', 'regain'];
  let actIdx = 0, auto = true, autoTimer, barAnim;
  function setAct(key) {
    actIdx = order.indexOf(key);
    const a = ACTS[key];
    steps.forEach(s => s.classList.toggle('on', s.dataset.k === key));
    $$('#gram img').forEach(im => im.classList.toggle('on', im.dataset.k === key));
    $('#gWhoK').textContent = a.k;
    $('#gWho').textContent = a.who;
    $('.gram-side .meter').style.display = key === 'seen' ? 'none' : '';   // vision encoder vs itself is trivially 1
    $('#gCka').textContent = a.cka.toFixed(2);
    $('#gCka').style.color = a.color;
    $('#gFill').style.width = (a.cka * 100) + '%';
    $('#gFill').style.background = a.color;
    $('#gDesc').innerHTML = a.desc;
    showPicks();
    setCompare(key === 'regain');
  }
  function showPicks() { /* picks are marked permanently in the HTML */ }
  function runAuto() {
    clearTimeout(autoTimer); cancelAnimationFrame(barAnim);
    steps.forEach(s => $('.bar', s).style.width = 0);
    if (!auto) return;
    const bar = $('.bar', steps[actIdx]), t0 = performance.now(), dur = 4800;
    const tick = t => { const p = Math.min(1, Math.max(0, (t - t0) / dur)); bar.style.width = (p * 100) + '%'; if (p < 1 && auto) barAnim = requestAnimationFrame(tick); };
    barAnim = requestAnimationFrame(tick);
    autoTimer = setTimeout(() => { setAct(order[(actIdx + 1) % 3]); runAuto(); }, dur);
  }

  steps.forEach(s => s.addEventListener('click', () => { auto = false; runAuto(); setAct(s.dataset.k); }));

  /* before / after wipe on the Regained step */
  const cmpBefore = $('#cmpBefore'), cmpHandle = $('#cmpHandle');
  let cmpX = 50, dragging = false, wipeAnim;
  const setX = x => { cmpX = Math.max(0, Math.min(100, x)); cmpBefore.style.clipPath = `inset(0 ${100 - cmpX}% 0 0)`; cmpHandle.style.left = cmpX + '%'; };
  function setCompare(on) {
    const g = $('#gram'); cancelAnimationFrame(wipeAnim);
    g.classList.toggle('cmp', on);
    if (!on) return;
    const t0 = performance.now(), dur = 1300;            // wipe from "before" to a 50/50 split
    const tick = t => { const p = Math.min(1, Math.max(0, (t - t0) / dur)), e = 1 - Math.pow(1 - p, 3); setX(100 - 50 * e); if (p < 1) wipeAnim = requestAnimationFrame(tick); };
    setX(100); wipeAnim = requestAnimationFrame(tick);
  }
  cmpHandle.addEventListener('pointerdown', e => { dragging = true; cmpHandle.setPointerCapture(e.pointerId); cancelAnimationFrame(wipeAnim); auto = false; runAuto(); e.stopPropagation(); });
  cmpHandle.addEventListener('pointermove', e => { if (!dragging) return; const r = $('#gram').getBoundingClientRect(); setX((e.clientX - r.left) / r.width * 100); });
  cmpHandle.addEventListener('pointerup', () => { dragging = false; });
  cmpHandle.addEventListener('keydown', e => { if (e.key === 'ArrowLeft') setX(cmpX - 5); if (e.key === 'ArrowRight') setX(cmpX + 5); });

  setAct('seen');
  // play the walkthrough once the viewer scrolls into view
  const storyIO = new IntersectionObserver(es => { if (es[0].isIntersecting && auto) { runAuto(); storyIO.disconnect(); } }, { threshold: .4 });
  storyIO.observe($('#gram'));

  /* frame order toggle: same frames, different order */
  const ORDER = {
    fwd: { seq: [0, 1, 2, 3, 4, 5, 6, 7] },
    rev: { seq: [7, 6, 5, 4, 3, 2, 1, 0] },
    shuf: { seq: [4, 0, 6, 2, 7, 1, 5, 3] },
  };
  const figs = $$('#strip figure');
  function setOrder(k) {
    const first = figs.map(f => f.getBoundingClientRect());
    ORDER[k].seq.forEach((fi, pos) => { figs[fi].style.order = pos; });
    figs.forEach((f, i) => {
      const dx = first[i].left - f.getBoundingClientRect().left;
      f.style.transition = 'none'; f.style.transform = `translateX(${dx}px)`;
      requestAnimationFrame(() => requestAnimationFrame(() => { f.style.transition = ''; f.style.transform = ''; }));
    });

  }
  $$('#orderTabs .tab').forEach(t => t.addEventListener('click', () => {
    $$('#orderTabs .tab').forEach(x => x.classList.toggle('on', x === t)); setOrder(t.dataset.o);
  }));


  // gram hover
  const gram = $('#gram'), cross = $('#gCross'), gRow = $('#gRow'), gCol = $('#gCol');
  // all 16 sampled frames of the clip, so every cell shows its exact pair
  const thumb = i => `static/images/frames16/f${String(i).padStart(2, '0')}.jpg`;
  for (let i = 0; i < 16; i++) { new Image().src = thumb(i); }   // preload for instant hover
  gram.addEventListener('mousemove', e => {
    if (dragging) return;
    const r = gram.getBoundingClientRect(), c = r.width / 16;
    const j = Math.max(0, Math.min(15, Math.floor((e.clientX - r.left) / c)));
    const i = Math.max(0, Math.min(15, Math.floor((e.clientY - r.top) / c)));
    Object.assign(cross.style, { display: 'block', left: j * c + 'px', top: i * c + 'px', width: c + 'px', height: c + 'px' });
    Object.assign(gRow.style, { display: 'block', left: 0, right: 0, top: i * c + 'px', height: c + 'px' });
    Object.assign(gCol.style, { display: 'block', top: 0, bottom: 0, left: j * c + 'px', width: c + 'px' });
    $('#hoverPair').classList.add('show');
    $('#hpLbl').textContent = `frame ${i}  ·  frame ${j}`;
    $('#hpA').src = thumb(i); $('#hpB').src = thumb(j);
  });
  gram.addEventListener('mouseleave', () => {
    [cross, gRow, gCol].forEach(el => el.style.display = 'none');
    $('#hoverPair').classList.remove('show');
  });

  /* ---------- method ②: final-token space, before vs. after training ---------- */
  (() => {
    const svg = $('#ordSvg'); if (!svg) return;
    const O = [150, 105];
    // similarity values shown in the explainer video (average over held-out videos)
    const S = {
      before: { pos: [170, 90, ''], rev: [177, 114, ''], shuf: [160, 128, ''], verdict: 'cos ≈ 0.997 · barely changes', vc: '#e0533f' },
      after:  { pos: [196, 62, '0.83'], rev: [248, 160, '0.34'], shuf: [58, 158, '0.28'], verdict: 'order now matters', vc: '#0e8a6d' },
    };
    const ks = ['pos', 'rev', 'shuf'];
    const cur = { pos: [...S.before.pos], rev: [...S.before.rev], shuf: [...S.before.shuf] };
    const paint = () => ks.forEach(k => {
      $(`.tk.${k}`, svg).setAttribute('transform', `translate(${cur[k][0]} ${cur[k][1]})`);
      const ln = $(`.ln.${k}`, svg); ln.setAttribute('x2', cur[k][0]); ln.setAttribute('y2', cur[k][1]);
    });
    let anim, state = 'before';
    function go(st) {
      state = st; cancelAnimationFrame(anim); svg.classList.toggle('after', st === 'after');
      $$('#ordTabs .tab').forEach(t => t.classList.toggle('on', t.dataset.s === st));
      const from = JSON.parse(JSON.stringify(cur)), to = S[st], t0 = performance.now(), dur = 900;
      ks.forEach(k => { $(`.tk.${k} .v`, svg).textContent = ''; });
      const v = $('#ordVerdict'); v.textContent = to.verdict; v.setAttribute('fill', to.vc);
      const tick = t => {
        const p = Math.min(1, Math.max(0, (t - t0) / dur)), e = 1 - Math.pow(1 - p, 3);
        ks.forEach(k => { cur[k][0] = from[k][0] + (to[k][0] - from[k][0]) * e; cur[k][1] = from[k][1] + (to[k][1] - from[k][1]) * e; });
        paint();
        if (p < 1) anim = requestAnimationFrame(tick);
        else ks.forEach(k => { $(`.tk.${k} .v`, svg).textContent = to[k][2]; });
      };
      anim = requestAnimationFrame(tick);
    }
    paint(); go('before');
    $$('#ordTabs .tab').forEach(t => t.addEventListener('click', () => { autoOrd = false; go(t.dataset.s); }));
    // when the card scrolls into view, play "before → after" once
    let autoOrd = true;
    const oio = new IntersectionObserver(es => { if (es[0].isIntersecting) { oio.disconnect(); setTimeout(() => autoOrd && go('after'), 1400); } }, { threshold: .5 });
    oio.observe(svg);
  })();

  /* ---------- pipeline 02: each frame -> one vision vector + one LLM vector ---------- */
  (() => {
    const host = $('#pfVec .pf-vec-rows'); if (!host) return;
    let seed = 11; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    const vec = (rgb) => '<div class="vec">' + Array.from({ length: 8 }, () => `<i style="background:rgba(${rgb},${(.15 + rnd() * .85).toFixed(2)})"></i>`).join('') + '</div>';
    const frames = [0, 4, 7];
    host.innerHTML = frames.map(f => `<div class="pf-col"><img src="static/images/frames/jump_${f}.jpg" alt=""><span class="arr">↓</span><div class="vecs">${vec('47,111,214')}${vec('14,138,109')}</div></div>`).join('');
  })();

  /* ---------- results dumbbell ---------- */
  // ORDER MUST MATCH THE DATA ARRAYS BELOW (= column order of Table 1)
  const METRICS = [
    { id: 'tb_acc', bench: 'TimeBlind', name: 'Acc', note: 'TimeBlind per-question accuracy.' },
    { id: 'tb_q', bench: 'TimeBlind', name: 'Q-Acc', note: 'TimeBlind question-level accuracy.' },
    { id: 'tb_v', bench: 'TimeBlind', name: 'V-Acc', note: 'TimeBlind video-level accuracy.' },
    { id: 'tb_i', bench: 'TimeBlind', name: 'I-Acc', note: 'TimeBlind I-Acc: a pair of videos counts as correct only if every question about both videos is answered correctly.' },
    { id: 'vg_t', bench: 'Vinoground', name: 'Text', note: 'Vinoground Text: one video, two captions with the same events in a different order.' },
    { id: 'vg_v', bench: 'Vinoground', name: 'Video', note: 'Vinoground Video: two clips joined by a black screen. ReGAIN trains on single videos only, which may explain the small drops here.' },
    { id: 'vg_g', bench: 'Vinoground', name: 'Group', note: 'Vinoground Group: correct only if both the Text and Video questions of a pair are correct.' },
    { id: 'tom', bench: 'TOMATO', name: 'Acc', note: 'TOMATO: temporal reasoning over motion, direction, counting and more.' },
    { id: 'tc', bench: 'TempCompass', name: 'Overall', note: 'TempCompass overall accuracy.' },
    { id: 'vi', bench: 'Video-Index', name: 'Overall', note: 'Video-Index overall accuracy.' },
  ];
  const keys = METRICS.map(m => m.id);
  const R = (a) => Object.fromEntries(keys.map((k, i) => [k, a[i]]));
  const CHANCE = R([50.0, 25.0, 25.0, 6.3, 25.0, 25.0, 16.7, 18.5, 40.0, 29.7]);
  // method name, linked to its project page (or arXiv when there is none)
  const link = r => r.url ? `<a class="m-link" href="${r.url}" target="_blank" rel="noopener">${r.name}</a>` : r.name;
  const GROUPS = [
    { title: 'Fine-tuned with ReGAIN', rows: [
      { name: 'Molmo2-4B', b: [70.0,42.7,53.4,30.2,51.2,33.4,19.2,38.0,72.6,21.1], o: [72.9,49.6,58.9,37.0,56.0,36.6,25.6,42.9,72.5,25.0] },
      { name: 'Molmo2-8B', b: [67.6,39.2,50.6,29.5,46.8,26.8,13.6,39.0,72.8,20.0], o: [71.9,47.5,57.2,36.7,52.2,28.0,16.8,44.7,74.3,23.5] },
      { name: 'Qwen3.5-4B', b: [64.3,33.3,43.3,21.2,59.0,34.4,25.0,34.8,69.7,21.0], o: [65.2,35.7,45.1,23.3,60.2,32.4,24.0,36.0,71.5,21.9] },
      { name: 'Qwen3.5-9B', b: [67.3,37.5,47.2,25.5,61.2,36.6,24.6,33.8,69.0,26.4], o: [69.6,42.8,51.5,30.3,65.4,34.4,26.0,35.2,75.5,29.3] },
      { name: 'LLaVA-OneVision-2-8B', b: [65.5,34.4,49.0,22.2,49.8,29.4,16.8,32.3,75.0,14.2], o: [67.8,40.2,51.7,27.5,52.0,26.6,15.8,35.8,75.8,17.5] },
      { name: 'InternVideo2.5-8B', b: [57.4,18.0,35.5,9.0,53.2,32.0,19.8,31.8,67.5,14.1], o: [58.8,21.2,36.5,11.3,53.8,32.0,19.4,33.2,67.8,15.6] },
    ]},
    { title: 'On top of prior temporal post-training', rows: [
      { name: 'ArrowRL', url: 'https://vision.cs.utexas.edu/projects/SeeAoT/', sub: 'Qwen2.5-VL-7B', dag: true, b: [60.6,24.8,33.8,12.3,43.6,40.6,24.4,26.0,71.0,13.4], o: [61.7,26.8,38.7,15.3,45.4,41.4,26.2,26.0,72.0,13.6] },
      { name: 'Visual Jigsaw', url: 'https://penghao-wu.github.io/visual_jigsaw/', sub: 'Qwen2.5-VL-7B', b: [60.3,25.3,41.3,15.5,46.2,31.6,18.0,26.6,70.3,10.9], o: [60.5,26.8,41.1,17.2,49.4,33.6,20.6,28.0,71.0,11.1] },
      { name: 'VT-Contrast', url: 'https://arxiv.org/abs/2609.04110', sub: 'Qwen3.5-4B', dag: true, b: [67.7,39.8,49.2,28.7,62.6,34.2,24.4,38.0,65.0,26.4], o: [68.4,41.0,50.3,29.8,63.2,32.0,24.4,37.4,66.0,26.9] },
    ]},
  ];
  GROUPS.forEach(g => g.rows.forEach(r => { r.b = R(r.b); r.o = R(r.o); }));
  const REFS = [
    { name: 'GPT-6 Astra', v: R([83.8,74.2,78.8,68.5,90.8,95.2,88.0,88.0,93.5,75.6]) },
    { name: 'Gemini-3.6-Flash', v: R([81.9,68.2,72.8,57.9,82.3,75.0,67.6,71.4,90.3,58.8]) },
    { name: 'Qwen3.5-27B', v: R([66.6,37.0,49.4,27.7,64.8,44.0,33.2,45.3,79.2,29.0]) },
    { name: 'Qwen3.6-27B', v: R([69.4,42.5,52.6,30.7,56.2,35.6,22.4,43.3,79.2,33.1]) },
    { name: 'Qwen3-VL-8B', v: R([64.8,34.5,43.6,19.7,45.4,32.4,16.0,35.7,73.5,9.5]) },
  ];
  // pre-ArrowRL base rows for the full table
  const QWEN25 = R([58.1,20.8,37.0,10.9,40.2,32.6,16.0,23.6,69.5,8.0]);

  const mt = $('#metricTabs');
  const shownMetrics = ['tb_i', 'tb_acc', 'vg_t', 'vg_g', 'tom', 'tc', 'vi'];
  shownMetrics.forEach((id, i) => {
    const m = METRICS.find(x => x.id === id);
    const b = document.createElement('button');
    b.className = 'tab' + (i === 0 ? ' on' : ''); b.dataset.m = id;
    b.textContent = m.name === 'Acc' || m.name === 'Overall' ? m.bench + (id === 'tb_acc' ? ' Acc' : '') : `${m.bench} ${m.name}`;
    b.onclick = () => { $$('.tab', mt).forEach(x => x.classList.toggle('on', x === b)); drawDumbbell(id); };
    mt.appendChild(b);
  });

  /* grouped bar chart: before (grey) vs + ReGAIN (emerald), one pair per model */
  const db = $('#dumbbell');
  const fmtD = d => (d > 0 ? '+' : d < 0 ? '−' : '±') + Math.abs(d).toFixed(1);
  db.innerHTML = '<div class="bc"><div class="bc-layer"><div class="bc-gridlines"></div><div class="bc-chance"><span>random</span></div></div><div class="bc-secs"></div></div>';
  const bcSecs = $('.bc-secs', db);
  GROUPS.forEach(g => {
    const sec = document.createElement('div'); sec.className = 'bc-sec'; sec.style.flex = g.rows.length;
    sec.innerHTML = `<div class="bc-sec-t">${g.title}</div><div class="bc-cols" style="grid-template-columns:repeat(${g.rows.length},1fr)"></div>`;
    g.rows.forEach(r => {
      const col = document.createElement('div'); col.className = 'bc-col';
      col.innerHTML = `<div class="bc-area"><div class="bc-pair">
          <i class="bc-b base"><em></em></i><i class="bc-b ours"><em></em></i>
        </div><span class="bc-gain"></span></div>
        <div class="bc-name">${link(r)}${r.dag ? '<sup>†</sup>' : ''}${r.sub ? `<small>${r.sub}</small>` : ''}</div>`;
      r.el = col; $('.bc-cols', sec).appendChild(col);
    });
    bcSecs.appendChild(sec);
  });

  function drawDumbbell(id) {
    const all = GROUPS.flatMap(g => g.rows.flatMap(r => [r.b[id], r.o[id]])).concat(CHANCE[id]);
    const hi = Math.min(100, Math.ceil((Math.max(...all) + 6) / 10) * 10);
    const Y = v => v / hi * 100;
    GROUPS.forEach(g => g.rows.forEach(r => {
      const b = r.b[id], o = r.o[id], d = +(o - b).toFixed(1);
      const bb = $('.bc-b.base', r.el), ob = $('.bc-b.ours', r.el);
      bb.style.height = Y(b) + '%'; $('em', bb).textContent = b.toFixed(1);
      ob.style.height = Y(o) + '%'; $('em', ob).textContent = o.toFixed(1);
      ob.classList.toggle('neg', d < 0);
      const gp = $('.bc-gain', r.el);
      gp.textContent = fmtD(d); gp.className = 'bc-gain ' + (d > 0 ? 'pos' : d < 0 ? 'neg' : 'zero');
      gp.style.bottom = `calc(${Y(Math.max(b, o))}% + 22px)`;
    }));
    const step = hi > 60 ? 20 : 10, gl = $('.bc-gridlines', db); gl.innerHTML = '';
    for (let v = 0; v <= hi; v += step) gl.insertAdjacentHTML('beforeend', `<div style="bottom:${Y(v)}%"><span>${v}</span></div>`);
    $('.bc-chance', db).style.bottom = Y(CHANCE[id]) + '%';
    $('#dbRefs').innerHTML = '<span>For reference:</span>' + REFS.map(r => `<span>${r.name} <b>${r.v[id].toFixed(1)}</b></span>`).join('') +
      `<span>Random <b>${CHANCE[id].toFixed(1)}</b></span>`;
    $('#metricNote').textContent = id === 'vg_v' ? 'ReGAIN trains on single videos; this two-clip format can dip.' : '';
  }
  drawDumbbell('tb_i');

  /* full table */
  (() => {
    const t = $('#fullTable');
    const benches = [['TimeBlind', 4], ['Vinoground', 3], ['TOMATO', 1], ['TempCompass', 1], ['Video-Index', 1]];
    let h = '<thead><tr><th></th>' + benches.map(([b, n]) => `<th colspan="${n}" class="bl">${b}</th>`).join('') + '</tr><tr><th>Model</th>';
    const starts = new Set([0, 4, 7, 8, 9]);
    h += METRICS.map((m, i) => `<th class="${starts.has(i) ? 'bl' : ''}">${m.name}</th>`).join('') + '</tr></thead><tbody>';
    const cells = (v, prev) => keys.map((k, i) => {
      let g = '';
      if (prev) { const d = +(v[k] - prev[k]).toFixed(1); g = `<span class="g ${d > 0 ? 'pos' : d < 0 ? 'neg' : 'zero'}">${d > 0 ? '+' : d < 0 ? '−' : '±'}${Math.abs(d).toFixed(1)}</span>`; }
      return `<td class="${starts.has(i) ? 'bl' : ''}">${v[k].toFixed(1)}${g}</td>`;
    }).join('');
    h += `<tr class="chance"><td>Random chance</td>${cells(CHANCE)}</tr>`;
    GROUPS.forEach((g, gi) => {
      h += `<tr class="grp"><td colspan="11">${g.title}</td></tr>`;
      g.rows.forEach(r => {
        if (gi === 1 && r.name === 'ArrowRL') h += `<tr><td>Qwen2.5-VL-7B</td>${cells(QWEN25)}</tr>`;
        if (gi === 1 && r.name === 'VT-Contrast') h += `<tr><td>Qwen3.5-4B</td>${cells(GROUPS[0].rows[2].b)}</tr>`;
        const nm = gi === 1 ? `&nbsp;&nbsp;+ ${link(r)}${r.dag ? '<sup>†</sup>' : ''}` : r.name;
        h += `<tr><td>${nm}</td>${cells(r.b)}</tr>`;
        h += `<tr class="ours"><td>${gi === 1 ? '&nbsp;&nbsp;&nbsp;&nbsp;' : '&nbsp;&nbsp;'}+ ReGAIN</td>${cells(r.o, r.b)}</tr>`;
      });
    });
    h += `<tr class="grp"><td colspan="11">Other MLLMs</td></tr>`;
    REFS.slice().reverse().forEach(r => h += `<tr><td>${r.name}</td>${cells(r.v)}</tr>`);
    t.innerHTML = h + '</tbody>';
  })();

  /* ---------- ablations ---------- */
  const AB = {
    data: {
      rows: [
        { l: 'Supervised fine-tuning', s: 'same videos, with QA labels', tb: 3.5, vg: 1.6 },
        { l: 'ReGAIN', s: 'same videos, no labels', tb: 6.8, vg: 6.4, hero: true },
      ],
      note: 'Same videos. No labels, ~2× the gain.'
    },
    obj: {
      rows: [
        { l: 'Alignment only', s: 'L_align + L_KL', tb: 3.5, vg: 3.2 },
        { l: 'Order only', s: 'L_order + L_KL', tb: 2.8, vg: 1.2 },
        { l: 'Both (ReGAIN)', s: 'L_align + L_order + L_KL', tb: 6.8, vg: 6.4, hero: true },
        { l: 'Without KL', s: 'L_align + L_order', tb: -6.0, vg: -11.4 },
      ],
      note: 'Both objectives together; KL is essential.'
    },
    ref: {
      rows: [
        { l: 'Own vision encoder', s: 'ReGAIN default, no extra model', tb: 6.8, vg: 6.4, hero: true },
        { l: 'DINOv2', s: 'external image encoder', tb: 7.3, vg: 4.8 },
        { l: 'V-JEPA 2', s: 'external video encoder', tb: 5.6, vg: 3.8 },
        { l: 'VideoMAE', s: 'external video encoder', tb: 0.6, vg: 1.4 },
      ],
      note: 'Own encoder ≈ best external one, at no extra cost.'
    },
    layers: {
      rows: [
        { l: 'Middle (20–22)', s: 'where CKA is lowest', tb: 6.8, vg: 6.4, hero: true },
        { l: 'Late (34–36)', s: '', tb: 6.3, vg: 5.4 },
        { l: 'All layers', s: 'loss averaged over all', tb: 5.1, vg: 1.2 },
      ],
      note: 'Align where CKA is lowest.'
    }
  };
  function drawAb(k) {
    const { rows, note } = AB[k];
    const mn = Math.min(0, ...rows.flatMap(r => [r.tb, r.vg])), mx = Math.max(...rows.flatMap(r => [r.tb, r.vg]));
    const span = mx - mn, X = v => (v - mn) / span * 100;
    const bar = (v, cls) => {
      const l = X(Math.min(0, v)), w = Math.abs(X(v) - X(0));
      return `<div class="bar-line"><div class="bar-track"><div class="bar-zero" style="left:${X(0)}%"></div><div class="bar-fill ${cls}${v < 0 ? ' neg' : ''}" style="left:${X(0)}%;width:0" data-l="${l}" data-w="${w}"></div></div><span class="bar-val">${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(v).toFixed(1)}%</span></div>`;
    };
    $('#abBars').innerHTML = rows.map(r => `<div class="bar-row${r.hero ? ' hero-row' : ''}"><div class="bar-label">${r.l}${r.s ? `<small>${r.s}</small>` : ''}</div><div class="bar-pair">${bar(r.tb, 'tb')}${bar(r.vg, 'vg')}</div></div>`).join('');
    $('#abNote').textContent = note;
    setTimeout(() => $$('#abBars .bar-fill').forEach(f => { f.style.left = f.dataset.l + '%'; f.style.width = f.dataset.w + '%'; }), 40);
  }
  $$('#abTabs .tab').forEach(b => b.addEventListener('click', () => {
    $$('#abTabs .tab').forEach(x => x.classList.toggle('on', x === b)); drawAb(b.dataset.ab);
  }));
  const abIO = new IntersectionObserver(es => { if (es[0].isIntersecting) { drawAb('obj'); abIO.disconnect(); } }, { threshold: .3 });
  if ($('#abBars')) abIO.observe($('#abBars'));

  /* ---------- grounding timelines ---------- */
  const GROUND = [
    {
      id: 'pantry', q: '“What did it say on the red packet I pointed at earlier?”',
      cat: 'Visual detail recall', T: 78, gt: [54, 59], gtAns: 'Knorr Hollandaise sauce mix',
      base: { span: [13, 16], ans: '“Turkey Gravy”', iou: 0.0 },
      ours: { span: [54, 57], ans: '“Hollandaise”', iou: 0.60 },
      text: 'The baseline grounds the wrong moment (13–16 s) and reads the wrong packet. ReGAIN finds the moment of pointing and reads it correctly.',
      media: `<figure><video src="static/videos/pantry_gt_54-59s.mp4" autoplay muted loop playsinline></video><figcaption>ground truth, 54–59 s</figcaption></figure>`
    },
    {
      id: 'coffee', q: '“How much time passed from when I first pressed the Nespresso button to when I removed the mug from under the spout?”',
      cat: 'Time duration', T: 233, gt: [102, 218], gtAns: 'about 1 min 54 s',
      base: { span: [100, 110], ans: '“1 min 10 s”', iou: 0.07 },
      ours: { span: [108, 222], ans: '“117 seconds”', iou: 0.92 },
      text: 'The baseline marks only the first ten seconds and underestimates the duration. ReGAIN spans the whole event (IoU 0.92) and gets the duration right.',
      media: `<figure><img src="static/images/grounding/coffee/f07.jpg" alt=""><figcaption>button press</figcaption></figure><figure><img src="static/images/grounding/coffee/f14.jpg" alt=""><figcaption>mug removed</figcaption></figure>`
    }
  ];
  const gw = $('#grounding');
  GROUND.forEach(ex => {
    const seg = ex.T / 16, P = v => (v / ex.T * 100);
    const frames = [...Array(16)].map((_, i) => `<img src="static/images/grounding/${ex.id}/f${String(i).padStart(2, '0')}.jpg" data-c="${(i + .5) * seg}" alt="frame at ${((i + .5) * seg).toFixed(0)} s" loading="lazy">`).join('');
    const track = (cls, label, sp, ans) => `<div class="tl-track ${cls}" data-s="${sp[0]}" data-e="${sp[1]}"><span class="tl-label">${label}</span><div class="tl-bar"><div class="tl-span" style="left:${P(sp[0])}%;width:${P(sp[1] - sp[0])}%"></div></div><span class="tl-ans">${ans}</span></div>`;
    const ticks = [0, .25, .5, .75, 1].map(f => `<span style="left:${f * 100}%">${Math.round(f * ex.T)} s</span>`).join('');
    const el = document.createElement('div'); el.className = 'ground reveal';
    el.innerHTML = `
      <div class="ground-head"><p class="ground-q">${ex.q}</p><div class="ground-meta"><b>${ex.cat}</b><br>asked at ${ex.T} s · answer: ${ex.gtAns}</div></div>
      <div class="tl">
        <div class="tl-frames">${frames}</div>
        <div class="tl-tracks">
          ${track('gt', 'Ground truth', ex.gt, `<b>${ex.gt[0]}–${ex.gt[1]} s</b>`)}
          ${track('base', 'Baseline ✗', ex.base.span, `${ex.base.ans} · <b>IoU ${ex.base.iou.toFixed(2)}</b>`)}
          ${track('ours', 'ReGAIN ✓', ex.ours.span, `${ex.ours.ans} · <b>IoU ${ex.ours.iou.toFixed(2)}</b>`)}
        </div>
        <div class="tl-axis">${ticks}</div>
      </div>
      <div class="ground-foot"><p>${ex.text}</p><div class="gt-media">${ex.media}</div></div>`;
    gw.appendChild(el); io.observe(el);
    const fr = $('.tl-frames', el);
    $$('.tl-track', el).forEach(tr => {
      const on = () => { const s = +tr.dataset.s, e = +tr.dataset.e; fr.classList.add('dim'); $$('img', fr).forEach(im => { const c = +im.dataset.c; im.classList.toggle('in', c >= s - seg / 2 && c <= e + seg / 2); }); };
      const off = () => fr.classList.remove('dim');
      tr.addEventListener('mouseenter', on); tr.addEventListener('mouseleave', off);
      tr.addEventListener('click', () => fr.classList.contains('dim') ? off() : on());
    });
  });

  /* ---------- lightbox ---------- */
  const lb = $('#lightbox'), lbImg = $('img', lb);
  document.addEventListener('click', e => {
    const t = e.target;
    if (t.matches('.zoomable, .tl-frames img')) { lbImg.src = t.src; lb.classList.add('on'); }
  });
  lb.addEventListener('click', () => lb.classList.remove('on'));
  addEventListener('keydown', e => { if (e.key === 'Escape') lb.classList.remove('on'); });

  /* ---------- copy bibtex ---------- */
  if ($('#copyBib')) $('#copyBib').addEventListener('click', async () => {
    try { await navigator.clipboard.writeText($('#bibtex').textContent); $('#copyBib').textContent = 'Copied ✓'; }
    catch { $('#copyBib').textContent = 'Select & copy'; }
    setTimeout(() => $('#copyBib').textContent = 'Copy', 1800);
  });
})();
