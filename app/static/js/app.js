/* TrustShield AI — core interactions
   Theme, navigation, reveals, 3D tilt, counters, forms and result actions. */
(function () {
  'use strict';

  const csrf = document.querySelector('meta[name="csrf-token"]')?.content || '';
  const prefersReduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const store = {
    get(k, d) { try { return localStorage.getItem(k) ?? d; } catch { return d; } },
    set(k, v) { try { localStorage.setItem(k, v); } catch { /* private mode */ } },
  };

  /* ---------------- theme ---------------- */
  const root = document.documentElement;
  if (store.get('ts-theme', 'dark') === 'light') root.classList.remove('dark');
  if (store.get('ts-readable', '0') === '1') root.classList.add('readable');

  document.getElementById('theme-toggle')?.addEventListener('click', () => {
    root.classList.toggle('dark');
    store.set('ts-theme', root.classList.contains('dark') ? 'dark' : 'light');
    window.dispatchEvent(new CustomEvent('ts:theme', {
      detail: { dark: root.classList.contains('dark') },
    }));
  });

  document.querySelectorAll('[data-readable-toggle]').forEach((btn) => {
    btn.addEventListener('click', () => {
      root.classList.toggle('readable');
      store.set('ts-readable', root.classList.contains('readable') ? '1' : '0');
    });
  });

  /* ---------------- dropdowns ---------------- */
  document.querySelectorAll('[data-dropdown]').forEach((wrap) => {
    const toggle = wrap.querySelector('[data-dropdown-toggle]');
    const menu = wrap.querySelector('[data-dropdown-menu]');
    if (!toggle || !menu) return;
    toggle.addEventListener('click', (e) => {
      e.stopPropagation();
      const open = !menu.classList.contains('hidden');
      document.querySelectorAll('[data-dropdown-menu]').forEach((m) => m.classList.add('hidden'));
      menu.classList.toggle('hidden', open);
      toggle.setAttribute('aria-expanded', String(!open));
    });
  });
  document.addEventListener('click', () => {
    document.querySelectorAll('[data-dropdown-menu]').forEach((m) => m.classList.add('hidden'));
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      document.querySelectorAll('[data-dropdown-menu]').forEach((m) => m.classList.add('hidden'));
    }
  });

  /* ---------------- mobile nav ---------------- */
  document.getElementById('mobile-toggle')?.addEventListener('click', () => {
    document.getElementById('mobile-menu')?.classList.toggle('hidden');
  });

  /* ---------------- flash toasts ---------------- */
  document.querySelectorAll('.flash').forEach((el, i) => {
    el.style.animationDelay = `${i * 70}ms`;
    el.querySelector('.flash-close')?.addEventListener('click', () => dismiss(el));
    setTimeout(() => dismiss(el), 6500 + i * 400);
  });
  function dismiss(el) {
    el.style.transition = 'opacity .3s, transform .3s';
    el.style.opacity = '0';
    el.style.transform = 'translateX(16px)';
    setTimeout(() => el.remove(), 320);
  }

  /* ---------------- scroll reveal ---------------- */
  const revealables = document.querySelectorAll('.reveal');
  if (revealables.length) {
    if (prefersReduced || !('IntersectionObserver' in window)) {
      revealables.forEach((el) => el.classList.add('in'));
    } else {
      const io = new IntersectionObserver((entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            const delay = Number(entry.target.dataset.revealDelay || 0);
            setTimeout(() => entry.target.classList.add('in'), delay);
            io.unobserve(entry.target);
          }
        });
      }, { threshold: 0.12, rootMargin: '0px 0px -40px 0px' });
      revealables.forEach((el) => io.observe(el));
    }
  }

  /* ---------------- animated counters ---------------- */
  document.querySelectorAll('[data-count]').forEach((el) => {
    const target = parseFloat(el.dataset.count) || 0;
    const suffix = el.dataset.countSuffix || '';
    const decimals = Number(el.dataset.countDecimals || 0);
    if (prefersReduced) { el.textContent = target.toFixed(decimals) + suffix; return; }

    const run = () => {
      const duration = 1400;
      const start = performance.now();
      const step = (now) => {
        const p = Math.min((now - start) / duration, 1);
        const eased = 1 - Math.pow(1 - p, 3);
        el.textContent = (target * eased).toFixed(decimals) + suffix;
        if (p < 1) requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    };

    if ('IntersectionObserver' in window) {
      const io = new IntersectionObserver((entries) => {
        entries.forEach((e) => { if (e.isIntersecting) { run(); io.unobserve(e.target); } });
      }, { threshold: 0.5 });
      io.observe(el);
    } else { run(); }
  });

  /* ---------------- 3D tilt cards ---------------- */
  if (!prefersReduced && window.matchMedia('(pointer: fine)').matches) {
    document.querySelectorAll('.tilt').forEach((card) => {
      const strength = Number(card.dataset.tilt || 9);
      card.addEventListener('mousemove', (e) => {
        const r = card.getBoundingClientRect();
        const px = (e.clientX - r.left) / r.width - 0.5;
        const py = (e.clientY - r.top) / r.height - 0.5;
        card.style.transform =
          `perspective(900px) rotateY(${px * strength}deg) rotateX(${-py * strength}deg) translateY(-4px)`;
        card.style.setProperty('--mx', `${(px + 0.5) * 100}%`);
        card.style.setProperty('--my', `${(py + 0.5) * 100}%`);
      });
      card.addEventListener('mouseleave', () => { card.style.transform = ''; });
    });
  }

  /* ---------------- attention / progress bars ---------------- */
  const fills = document.querySelectorAll('.attn-fill[data-width]');
  if (fills.length) {
    const paint = () => fills.forEach((f, i) => {
      setTimeout(() => { f.style.width = `${Math.max(2, Math.min(100, Number(f.dataset.width)))}%`; }, 90 * i);
    });
    setTimeout(paint, 200);
  }

  /* ---------------- forms: busy state ---------------- */
  document.querySelectorAll('form[data-busy]').forEach((form) => {
    form.addEventListener('submit', () => {
      const btn = form.querySelector('[type=submit]');
      if (!btn || btn.dataset.busyLocked) return;
      btn.dataset.busyLocked = '1';
      btn.disabled = true;
      const label = btn.dataset.busyLabel || 'Analysing…';
      btn.innerHTML =
        `<svg class="h-4 w-4 animate-spin" viewBox="0 0 24 24" fill="none">
           <circle cx="12" cy="12" r="9" stroke="currentColor" stroke-width="3" opacity=".25"/>
           <path d="M21 12a9 9 0 0 0-9-9" stroke="currentColor" stroke-width="3" stroke-linecap="round"/>
         </svg><span>${label}</span>`;
    });
  });

  /* ---------------- example fillers ---------------- */
  document.querySelectorAll('[data-fill-target]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = document.querySelector(btn.dataset.fillTarget);
      if (!target) return;
      target.value = btn.dataset.fillValue || '';
      target.focus();
      target.dispatchEvent(new Event('input', { bubbles: true }));
      target.scrollIntoView({ behavior: prefersReduced ? 'auto' : 'smooth', block: 'center' });
    });
  });

  /* ---------------- character counter ---------------- */
  document.querySelectorAll('[data-counter-for]').forEach((out) => {
    const input = document.querySelector(out.dataset.counterFor);
    if (!input) return;
    const max = Number(input.getAttribute('maxlength') || 5000);
    const update = () => {
      out.textContent = `${input.value.length} / ${max}`;
      out.classList.toggle('text-rose-300', input.value.length > max * 0.92);
    };
    input.addEventListener('input', update);
    update();
  });

  /* ---------------- file dropzone ---------------- */
  document.querySelectorAll('[data-dropzone]').forEach((zone) => {
    const input = zone.querySelector('input[type=file]');
    const preview = zone.querySelector('[data-preview]');
    const placeholder = zone.querySelector('[data-placeholder]');
    if (!input) return;

    zone.addEventListener('click', (e) => { if (e.target !== input) input.click(); });
    ['dragenter', 'dragover'].forEach((ev) =>
      zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.add('is-drag'); }));
    ['dragleave', 'drop'].forEach((ev) =>
      zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.remove('is-drag'); }));

    zone.addEventListener('drop', (e) => {
      const file = e.dataTransfer?.files?.[0];
      if (!file) return;
      const dt = new DataTransfer();
      dt.items.add(file);
      input.files = dt.files;
      input.dispatchEvent(new Event('change'));
    });

    input.addEventListener('change', () => {
      const file = input.files?.[0];
      if (!file || !preview) return;
      const url = URL.createObjectURL(file);
      preview.innerHTML =
        `<img src="${url}" alt="Selected QR code" class="mx-auto max-h-44 rounded-xl border border-white/15 shadow-xl">
         <p class="mt-2 text-xs text-slate-400 truncate">${file.name}</p>`;
      preview.classList.remove('hidden');
      placeholder?.classList.add('hidden');
    });
  });

  /* ---------------- result actions ---------------- */
  document.querySelectorAll('[data-action-endpoint]').forEach((group) => {
    const endpoint = group.dataset.actionEndpoint;
    group.querySelectorAll('[data-action]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const action = btn.dataset.action;
        group.querySelectorAll('[data-action]').forEach((b) => { b.disabled = true; });
        try {
          await fetch(endpoint, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'X-CSRFToken': csrf },
            body: JSON.stringify({ action }),
          });
          const done = group.querySelector('[data-action-done]');
          if (done) {
            done.classList.remove('hidden');
            group.querySelectorAll('[data-action]').forEach((b) => b.classList.add('opacity-40'));
            btn.classList.remove('opacity-40');
            btn.classList.add('ring-2', 'ring-guard-400/60');
          }
        } catch { group.querySelectorAll('[data-action]').forEach((b) => { b.disabled = false; }); }
      });
    });
  });

  document.querySelectorAll('[data-feedback-endpoint]').forEach((group) => {
    const endpoint = group.dataset.feedbackEndpoint;
    group.querySelectorAll('[data-agrees]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        group.querySelectorAll('[data-agrees]').forEach((b) => { b.disabled = true; });
        try {
          await fetch(endpoint, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'X-CSRFToken': csrf },
            body: JSON.stringify({ agrees: btn.dataset.agrees }),
          });
          const thanks = group.querySelector('[data-feedback-done]');
          const prompt = group.querySelector('[data-feedback-prompt]');
          thanks?.classList.remove('hidden');
          prompt?.classList.add('hidden');
        } catch { group.querySelectorAll('[data-agrees]').forEach((b) => { b.disabled = false; }); }
      });
    });
  });

  /* ---------------- copy buttons ---------------- */
  document.querySelectorAll('[data-copy]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(btn.dataset.copy);
        const original = btn.textContent;
        btn.textContent = 'Copied';
        setTimeout(() => { btn.textContent = original; }, 1600);
      } catch { /* clipboard blocked */ }
    });
  });

  /* ---------------- auto-scroll to a fresh result ---------------- */
  const result = document.getElementById('result-panel');
  if (result) {
    setTimeout(() => {
      result.scrollIntoView({ behavior: prefersReduced ? 'auto' : 'smooth', block: 'start' });
    }, 180);
  }
})();
