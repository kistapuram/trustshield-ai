/* Scam-spotting quiz. */
(function () {
  'use strict';
  const all = JSON.parse(document.getElementById('quiz-data').textContent);
  const root = document.getElementById('quiz');
  const el = (name) => root.querySelector(`[data-${name}]`);
  let deck, index, score;

  function start() {
    deck = [...all].sort(() => Math.random() - 0.5);
    index = 0; score = 0;
    el('final').classList.add('hidden');
    show();
  }
  function show() {
    el('progress').textContent = `Question ${index + 1} of ${deck.length}`;
    el('question').textContent = deck[index].text;
    el('question').classList.remove('hidden');
    el('answers').classList.remove('hidden');
    el('feedback').classList.add('hidden');
  }
  root.querySelectorAll('[data-answer]').forEach((b) => b.addEventListener('click', () => {
    const right = (b.dataset.answer === 'true') === deck[index].scam;
    if (right) score += 1;
    el('mark').textContent = right ? 'Correct!' : `Not quite — this is ${deck[index].scam ? 'a scam' : 'genuine'}.`;
    el('mark').className = 'font-bold ' + (right ? 'text-emerald-300' : 'text-rose-300');
    el('why').textContent = deck[index].why;
    el('answers').classList.add('hidden');
    el('feedback').classList.remove('hidden');
  }));
  el('next').addEventListener('click', () => {
    index += 1;
    if (index < deck.length) { show(); return; }
    ['question', 'answers', 'feedback'].forEach((n) => el(n).classList.add('hidden'));
    el('progress').textContent = 'Finished';
    el('score').textContent = `${score} / ${deck.length}`;
    el('rank').textContent = score === deck.length ? 'Scam-proof. Now teach someone at home.'
      : score >= deck.length * 0.7 ? 'Good instincts. Review the ones you missed.'
      : 'Worth another round — these tricks cost people real money.';
    el('final').classList.remove('hidden');
  });
  el('restart').addEventListener('click', start);
  start();
})();
