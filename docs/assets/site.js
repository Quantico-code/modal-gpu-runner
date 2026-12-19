/* =========================================================
   Quanti AI — site.js
   Shared behaviour for every page: nav, reveals, count-ups,
   the Rune 1 countdown and the constellation background.
   ========================================================= */

(() => {
  'use strict';

  document.documentElement.classList.add('js');

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ---------- scroll progress + header state ---------- */

  const progress = $('#progress');
  const header = $('.site-header');
  let ticking = false;

  const onScroll = () => {
    if (ticking) return;
    ticking = true;
    requestAnimationFrame(() => {
      const doc = document.documentElement;
      const max = doc.scrollHeight - doc.clientHeight;
      const ratio = max > 0 ? Math.min(1, Math.max(0, doc.scrollTop / max)) : 0;
      if (progress) progress.style.transform = `scaleX(${ratio})`;
      if (header) header.classList.toggle('scrolled', doc.scrollTop > 14);
      ticking = false;
    });
  };

  window.addEventListener('scroll', onScroll, { passive: true });
  onScroll();

  /* ---------- mobile nav ---------- */

  const navToggle = $('#navToggle');
  const siteNav = $('#siteNav');

  if (navToggle && siteNav) {
    const setNav = (open) => {
      navToggle.setAttribute('aria-expanded', String(open));
      navToggle.setAttribute('aria-label', open ? 'Close menu' : 'Open menu');
      siteNav.classList.toggle('open', open);
      document.body.classList.toggle('nav-open', open);
    };

    navToggle.addEventListener('click', () => {
      setNav(navToggle.getAttribute('aria-expanded') !== 'true');
    });

    siteNav.addEventListener('click', (event) => {
      if (event.target.closest('a')) setNav(false);
    });

    window.addEventListener('keydown', (event) => {
      if (event.key === 'Escape') setNav(false);
    });

    window.addEventListener('resize', () => {
      if (window.innerWidth >= 980) setNav(false);
    });
  }

  /* ---------- reveal on scroll ---------- */

  const reveals = $$('.reveal');
  const canObserve = 'IntersectionObserver' in window;

  if (reduce || !canObserve) {
    reveals.forEach((el) => el.classList.add('in'));
  } else {
    const revealObserver = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add('in');
            revealObserver.unobserve(entry.target);
          }
        });
      },
      { rootMargin: '0px 0px -7% 0px', threshold: 0.08 }
    );
    reveals.forEach((el) => revealObserver.observe(el));
  }

  /* ---------- count up ---------- */

  const counters = $$('.count');

  if (counters.length && canObserve) {
    const run = (el) => {
      const to = Number(el.dataset.to || 0);
      const prefix = el.dataset.prefix || '';
      const suffix = el.dataset.suffix || '';
      const decimals = Number(el.dataset.decimals || 0);

      const format = (value) => {
        const fixed = value.toFixed(decimals);
        const parts = fixed.split('.');
        const grouped = parts[0].replace(/\B(?=(\d{3})+(?!\d))/g, ',');
        return prefix + grouped + (parts[1] ? '.' + parts[1] : '') + suffix;
      };

      if (reduce) {
        el.textContent = format(to);
        return;
      }

      const started = performance.now();
      const duration = 1500;

      const step = (now) => {
        const t = Math.min(1, (now - started) / duration);
        const eased = 1 - Math.pow(1 - t, 3);
        el.textContent = format(to * eased);
        if (t < 1) requestAnimationFrame(step);
      };

      requestAnimationFrame(step);
    };

    const countObserver = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            run(entry.target);
            countObserver.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.4 }
    );

    counters.forEach((el) => countObserver.observe(el));
  }

  /* ---------- rotating words ---------- */

  const rotator = $('#rotator');

  if (rotator && !reduce) {
    const words = (rotator.dataset.words || '')
      .split('|')
      .map((word) => word.trim())
      .filter(Boolean);

    if (words.length > 1) {
      let index = 0;
      window.setInterval(() => {
        index = (index + 1) % words.length;
        rotator.classList.add('swap');
        window.setTimeout(() => {
          rotator.textContent = words[index];
          rotator.classList.remove('swap');
        }, 240);
      }, 2800);
    }
  }

  /* ---------- card spotlight ---------- */

  $$('.card').forEach((card) => {
    card.addEventListener('pointermove', (event) => {
      const rect = card.getBoundingClientRect();
      card.style.setProperty('--px', `${event.clientX - rect.left}px`);
      card.style.setProperty('--py', `${event.clientY - rect.top}px`);
    });
  });

  /* ---------- countdown ---------- */

  $$('[data-deadline]').forEach((el) => {
    const target = Date.parse(el.dataset.deadline);
    if (Number.isNaN(target)) return;

    const liveText = el.dataset.live || 'Live now';
    const fields = {
      d: $('[data-cd="d"]', el),
      h: $('[data-cd="h"]', el),
      m: $('[data-cd="m"]', el),
      s: $('[data-cd="s"]', el),
    };
    const pad = (n) => String(n).padStart(2, '0');
    let timer = 0;

    const tick = () => {
      const left = target - Date.now();

      if (left <= 0) {
        el.classList.add('live');
        el.innerHTML = `<span class="cd-live"><i></i>${liveText}</span>`;
        window.clearInterval(timer);
        return;
      }

      const days = Math.floor(left / 86400000);
      const hours = Math.floor(left / 3600000) % 24;
      const mins = Math.floor(left / 60000) % 60;
      const secs = Math.floor(left / 1000) % 60;

      if (fields.d) fields.d.textContent = String(days);
      if (fields.h) fields.h.textContent = pad(hours);
      if (fields.m) fields.m.textContent = pad(mins);
      if (fields.s) fields.s.textContent = pad(secs);
    };

    tick();
    timer = window.setInterval(tick, 1000);
  });

  /* ---------- motion 2: varied reveals, assigned by element type ---------- */

  const wrapWords = (heading) => {
    if (heading.dataset.wsplit) return;
    heading.dataset.wsplit = '1';
    const frag = document.createDocumentFragment();
    let wi = 0;
    const push = (content, isNode) => {
      const w = document.createElement('span');
      w.className = 'w';
      const inner = document.createElement('span');
      inner.style.setProperty('--wi', String(wi++));
      if (isNode) inner.appendChild(content);
      else inner.textContent = content;
      w.appendChild(inner);
      frag.appendChild(w);
      frag.appendChild(document.createTextNode(' '));
    };
    Array.from(heading.childNodes).forEach((n) => {
      if (n.nodeType === 3) {
        n.textContent.split(/\s+/).filter(Boolean).forEach((word) => push(word, false));
      } else {
        push(n, true);
      }
    });
    heading.textContent = '';
    heading.appendChild(frag);
    heading.classList.add('split-words');
  };

  const tag = (el, rv, delay) => {
    if (el.hasAttribute('data-rv')) return;
    el.setAttribute('data-rv', rv);
    if (delay) el.style.setProperty('--d', `${delay}s`);
  };

  if (!reduce) {
    $$('.section-head').forEach((h) => {
      tag(h, 'blur');
      const hh = h.querySelector('h2');
      if (hh) wrapWords(hh);
    });
    $$('.grid').forEach((g) => {
      Array.from(g.children).forEach((c, i) => {
        if (c.classList.contains('card')) tag(c, ['left', 'up', 'right'][i % 3]);
      });
    });
    $$('.stats').forEach((s) => {
      s.classList.remove('reveal');
      Array.from(s.children).forEach((c, i) => tag(c, 'zoom', i * 0.08));
    });
    $$('.timeline').forEach((t) => {
      t.classList.remove('reveal');
      Array.from(t.children).forEach((li, i) => tag(li, 'left', i * 0.1));
    });
    $$('.spec').forEach((s) => {
      Array.from(s.children).forEach((c, i) => tag(c, 'up', i * 0.05));
    });
    $$('.fr-status').forEach((s) => {
      s.classList.remove('reveal');
      Array.from(s.children).forEach((c, i) => tag(c, 'up', i * 0.07));
    });
    $$('.chips').forEach((c) => {
      Array.from(c.children).forEach((el, i) => tag(el, 'up', i * 0.05));
    });
    $$('.price-grid').forEach((g) => {
      Array.from(g.children).forEach((c, i) => tag(c, 'up', i * 0.08));
    });
    $$('.panel.reveal').forEach((p) => tag(p, 'zoom'));
    $$('.quote.reveal').forEach((q) => tag(q, 'blur'));
    $$('.fr-diagram').forEach((f) => {
      tag(f, '');
      f.querySelectorAll('.fr-flow rect, .fr-flow line, .fr-flow circle').forEach((s, i) => {
        s.setAttribute('pathLength', '1');
        s.style.setProperty('--di', String(i % 10));
      });
    });
    // any remaining .reveal without a variant keeps a soft upward slide
    $$('.reveal').forEach((el) => {
      if (!el.hasAttribute('data-rv') && !el.matches('.timeline, .stats')) tag(el, 'up');
    });
  }

  const dataRvs = $$('[data-rv]');
  if (reduce || !canObserve) {
    dataRvs.forEach((el) => el.classList.add('in'));
  } else {
    const rvObserver = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add('in');
            rvObserver.unobserve(entry.target);
          }
        });
      },
      { rootMargin: '0px 0px -8% 0px', threshold: 0.06 }
    );
    dataRvs.forEach((el) => rvObserver.observe(el));
  }

  /* ---------- aurora field + HUD corners ---------- */

  if (!reduce) {
    $$('.hero, .page-hero').forEach((h) => {
      const a = document.createElement('div');
      a.className = 'aurora';
      a.setAttribute('aria-hidden', 'true');
      h.appendChild(a);
    });
  }
  $$('.fr-status, .stats .stat').forEach((el) => el.classList.add('hud-corners'));

  /* ---------- parallax orbs + marquee scroll skew ---------- */

  if (!reduce) {
    const parallaxItems = [];
    $$('.orb').forEach((o) => {
      const w = document.createElement('div');
      w.className = 'parallax';
      w.style.cssText = 'position:absolute;inset:0;pointer-events:none;';
      o.parentNode.insertBefore(w, o);
      w.appendChild(o);
      parallaxItems.push({ el: w, f: 0.14 });
    });

    let lastY = window.scrollY;
    let skew = 0;
    const tracks = $$('.marquee-track');

    const updateMotion = () => {
      const vh = window.innerHeight;
      parallaxItems.forEach((p) => {
        const r = p.el.getBoundingClientRect();
        if (r.bottom < -80 || r.top > vh + 80) return;
        const off = (r.top + r.height / 2 - vh / 2) * p.f;
        p.el.style.setProperty('--py', Math.max(-70, Math.min(70, off)).toFixed(1));
      });
      const dy = window.scrollY - lastY;
      lastY = window.scrollY;
      skew = skew * 0.88 + Math.max(-5, Math.min(5, dy * 0.35)) * 0.12;
      if (tracks.length) tracks.forEach((t) => t.style.setProperty('--sk', skew.toFixed(2)));
    };

    window.addEventListener('scroll', () => requestAnimationFrame(updateMotion), { passive: true });
    updateMotion();
  }

  /* ---------- star fly-by: the Quanti logo streaks across and lights the hero up ---------- */

  const starFlyby = (hero) => {
    const items = Array.from(hero.querySelectorAll('.hero-rise'));
    if (!items.length) return;
    items.forEach((el) => {
      el.classList.remove('hero-rise');
      el.style.removeProperty('--i');
      el.classList.add('star-reveal');
    });

    const fly = document.createElement('div');
    fly.className = 'star-fly';
    fly.setAttribute('aria-hidden', 'true');
    const trail = document.createElement('span');
    trail.className = 'trail';
    const head = document.createElement('span');
    head.className = 'head';
    const headImg = document.createElement('img');
    headImg.src = 'assets/logo.png';
    headImg.alt = '';
    head.appendChild(headImg);
    const burst = document.createElement('span');
    burst.className = 'burst';
    fly.appendChild(trail);
    fly.appendChild(head);
    fly.appendChild(burst);
    hero.appendChild(fly);

    const r = hero.getBoundingClientRect();
    const x0 = -90, y0 = r.height * 0.08;
    const x1 = r.width + 90, y1 = r.height * 0.62;
    const dx = x1 - x0, dy = y1 - y0;
    trail.style.transform = `rotate(${Math.atan2(dy, dx) * 180 / Math.PI}deg)`;

    const midX = (x0 + x1) / 2, midY = (y0 + y1) / 2 - r.height * 0.16;
    const flight = fly.animate(
      [
        { transform: `translate(${x0}px, ${y0}px) scale(1)`, opacity: 0, offset: 0 },
        { transform: `translate(${x0 + dx * 0.08}px, ${y0 + dy * 0.08}px) scale(1.15)`, opacity: 1, offset: 0.1 },
        { transform: `translate(${midX}px, ${midY}px) scale(1.05)`, opacity: 1, offset: 0.52 },
        { transform: `translate(${x1}px, ${y1}px) scale(1.25)`, opacity: 1, offset: 0.92 },
        { transform: `translate(${x1 + 60}px, ${y1 + dy * 0.05}px) scale(.6)`, opacity: 0, offset: 1 },
      ],
      { duration: 1700, easing: 'cubic-bezier(.3,.6,.35,1)' }
    );

    const settle = 420 + items.length * 210;
    items.forEach((el, i) => {
      window.setTimeout(() => el.classList.add('lit'), 460 + i * 210);
    });

    flight.onfinish = () => {
      burst.animate(
        [
          { opacity: 0.9, transform: 'scale(.2)' },
          { opacity: 0, transform: 'scale(1.4)' },
        ],
        { duration: 700, easing: 'ease-out' }
      );
      window.setTimeout(() => fly.remove(), 760);
    };
  };

  if (!reduce) {
    $$('.hero, .page-hero').forEach((hero) => {
      if (hero.querySelector('.hero-rise')) {
        window.setTimeout(() => starFlyby(hero), 350);
      }
    });
  }


  /* ---------- product logo constellation (auto-cycling on a timer) ---------- */

  $$('.logo-constellation').forEach((band) => {
    const items = Array.from(band.querySelectorAll('.lc-item'));
    if (!items.length) return;
    let idx = 0;
    const show = () => {
      items.forEach((it, i) => it.classList.toggle('active', i === idx));
      idx = (idx + 1) % items.length;
    };
    show();
    if (!reduce) window.setInterval(show, 2100);
  });

  /* ---------- cursor glow (follows the pointer across the page) ---------- */

  if (!reduce) {
    const glow = document.createElement('div');
    glow.className = 'cursor-glow';
    glow.setAttribute('aria-hidden', 'true');
    document.body.appendChild(glow);
    let gx = window.innerWidth / 2, gy = window.innerHeight * 0.4, tx = gx, ty = gy;
    window.addEventListener('pointermove', (e) => { tx = e.clientX; ty = e.clientY; }, { passive: true });
    (function glowFrame() {
      gx += (tx - gx) * 0.08;
      gy += (ty - gy) * 0.08;
      glow.style.left = `${gx}px`;
      glow.style.top = `${gy}px`;
      requestAnimationFrame(glowFrame);
    })();
  }



  /* ---------- constellation background ---------- */

  const canvas = $('#bg');

  if (canvas && !reduce) {
    const ctx = canvas.getContext('2d');

    if (ctx) {
      const palette = ['31,232,198', '37,194,244', '47,111,246'];
      let width = 0;
      let height = 0;
      let particles = [];
      let raf = 0;

      const resize = () => {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        width = window.innerWidth;
        height = window.innerHeight;
        canvas.width = Math.floor(width * dpr);
        canvas.height = Math.floor(height * dpr);
        canvas.style.width = `${width}px`;
        canvas.style.height = `${height}px`;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

        const count = Math.min(68, Math.max(18, Math.floor((width * height) / 17000)));

        particles = Array.from({ length: count }, () => ({
          x: Math.random() * width,
          y: Math.random() * height,
          vx: (Math.random() - 0.5) * 0.32,
          vy: (Math.random() - 0.5) * 0.32,
          r: Math.random() * 1.5 + 0.6,
          c: palette[Math.floor(Math.random() * palette.length)],
          phase: Math.random() * Math.PI * 2,
        }));
      };

      const frame = (time) => {
        const linkAt = Math.min(150, Math.max(92, Math.min(width, height) * 0.24));
        ctx.clearRect(0, 0, width, height);

        for (let i = 0; i < particles.length; i += 1) {
          const p = particles[i];
          p.x += p.vx;
          p.y += p.vy;

          if (p.x < -24) p.x = width + 24;
          if (p.x > width + 24) p.x = -24;
          if (p.y < -24) p.y = height + 24;
          if (p.y > height + 24) p.y = -24;

          const alpha = 0.3 + Math.sin(time / 1000 + p.phase) * 0.18;
          ctx.beginPath();
          ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
          ctx.fillStyle = `rgba(${p.c},${alpha})`;
          ctx.fill();

          for (let j = i + 1; j < particles.length; j += 1) {
            const q = particles[j];
            const dx = p.x - q.x;
            const dy = p.y - q.y;
            const dist = Math.hypot(dx, dy);

            if (dist < linkAt) {
              const a = (1 - dist / linkAt) * 0.15;
              ctx.beginPath();
              ctx.moveTo(p.x, p.y);
              ctx.lineTo(q.x, q.y);
              ctx.strokeStyle = `rgba(${p.c},${a})`;
              ctx.lineWidth = 0.7;
              ctx.stroke();
            }
          }
        }

        raf = requestAnimationFrame(frame);
      };

      const start = () => {
        if (!raf) raf = requestAnimationFrame(frame);
      };

      const stop = () => {
        if (raf) cancelAnimationFrame(raf);
        raf = 0;
      };

      resize();
      start();
      window.addEventListener('resize', resize);
      document.addEventListener('visibilitychange', () => {
        if (document.hidden) stop();
        else start();
      });
    }
  }
})();
