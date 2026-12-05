/* Chat, read-aloud, share, print and screenshot reading. */
(function () {
  'use strict';
  const csrf = document.querySelector('meta[name="csrf-token"]')?.content || '';
  const VOICES = { en: 'en-IN', hi: 'hi-IN', te: 'te-IN' };

  document.querySelectorAll('[data-do]').forEach((btn) => {
    const box = btn.closest('[data-speak]');
    btn.addEventListener('click', async () => {
      if (btn.dataset.do === 'print') {
        document.querySelectorAll('details').forEach((d) => { d.open = true; });
        window.print();
      } else if (btn.dataset.do === 'speak') {
        if (!('speechSynthesis' in window)) { btn.textContent = 'Not supported on this browser'; return; }
        if (speechSynthesis.speaking) { speechSynthesis.cancel(); return; }
        const u = new SpeechSynthesisUtterance(box.dataset.speak);
        u.lang = VOICES[box.dataset.speakLang] || 'en-IN';
        u.rate = 0.92;
        speechSynthesis.speak(u);
      } else if (btn.dataset.do === 'share') {
        const text = box.dataset.share;
        try {
          if (navigator.share) await navigator.share({ text });
          else window.open('https://wa.me/?text=' + encodeURIComponent(text), '_blank', 'noopener');
        } catch { /* user closed the share sheet */ }
      }
    });
  });

  document.querySelectorAll('[data-chat]').forEach((box) => {
    const form = box.querySelector('[data-chat-form]');
    if (!form) return;
    const input = form.querySelector('input');
    const button = form.querySelector('button');
    const log = box.querySelector('[data-chat-log]');
    const history = [];
    const bubble = (text, mine) => {
      const el = document.createElement('div');
      el.className = 'chat-bubble ' + (mine ? 'chat-me' : 'chat-bot');
      el.textContent = text;           // never inject model output as HTML
      log.appendChild(el);
      el.scrollIntoView({ block: 'nearest' });
      return el;
    };
    box.querySelectorAll('[data-chat-suggest]').forEach((b) => b.addEventListener('click', () => {
      input.value = b.textContent.trim();
      form.requestSubmit();
    }));
    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      const question = input.value.trim();
      if (!question || button.disabled) return;
      input.value = '';
      bubble(question, true);
      const reply = bubble('…', false);
      button.disabled = true;
      try {
        const resp = await fetch(box.dataset.endpoint, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-CSRFToken': csrf },
          body: JSON.stringify({ question, history, detection_id: box.dataset.detection || null }),
        });
        const data = await resp.json();
        reply.textContent = data.answer || data.error;
        if (data.answer) history.push({ role: 'user', text: question }, { role: 'model', text: data.answer });
      } catch {
        reply.textContent = 'Could not reach the assistant. Please try again.';
      }
      button.disabled = false;
    });
  });

  document.querySelectorAll('[data-screenshot]').forEach((box) => {
    const input = box.querySelector('input[type=file]');
    const status = box.querySelector('[data-status]');
    input.addEventListener('change', async () => {
      if (!input.files[0]) return;
      status.textContent = 'Reading the screenshot…';
      const body = new FormData();
      body.append('image', input.files[0]);
      try {
        const resp = await fetch(box.dataset.endpoint, { method: 'POST', headers: { 'X-CSRFToken': csrf }, body });
        const data = await resp.json();
        if (data.text) {
          const target = document.querySelector(box.dataset.target);
          target.value = data.text;
          target.dispatchEvent(new Event('input', { bubbles: true }));
          status.textContent = 'Text added above. Check it, then press Analyse.';
        } else status.textContent = data.error || 'Could not read that image.';
      } catch { status.textContent = 'Could not read that image. Please try a smaller one.'; }
      input.value = '';
    });
  });

  if ('serviceWorker' in navigator) navigator.serviceWorker.register('/sw.js').catch(() => {});
})();
