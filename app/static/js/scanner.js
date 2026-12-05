/* TrustShield AI — live QR camera scanner.
 *
 * Live camera scanning of QR codes.
 *
 * Decoding strategy, best first:
 *   1. The browser's native BarcodeDetector (Chrome/Android) — instant, on-device.
 *   2. Falling back to posting a captured frame to /api/qr/decode, which reuses
 *      the same OpenCV decoder the upload path already uses.
 *
 * The camera stream never leaves the device in case 1. In case 2 only a single
 * still frame is sent, and only while the user has the scanner open.
 */
export function mountScanner(root) {
  if (!root) return null;

  const video = root.querySelector('[data-scanner-video]');
  const canvas = document.createElement('canvas');
  const startBtn = root.querySelector('[data-scanner-start]');
  const stopBtn = root.querySelector('[data-scanner-stop]');
  const stage = root.querySelector('[data-scanner-stage]');
  const status = root.querySelector('[data-scanner-status]');
  const target = document.querySelector(root.dataset.scannerTarget || '#payload');
  const form = root.closest('form');

  let stream = null;
  let detector = null;
  let timer = null;
  let busy = false;
  let stopped = true;

  const say = (msg, tone) => {
    if (!status) return;
    status.textContent = msg;
    status.className = 'mt-2 text-[12px] ' + (
      tone === 'error' ? 'text-rose-300'
      : tone === 'ok' ? 'text-emerald-300'
      : 'text-slate-400');
  };

  if (!navigator.mediaDevices?.getUserMedia) {
    startBtn?.setAttribute('disabled', 'true');
    say('This browser cannot open the camera. Please upload a photo instead.', 'error');
    return null;
  }

  async function start() {
    try {
      say('Opening the camera…');
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
    } catch (err) {
      const denied = err && (err.name === 'NotAllowedError' || err.name === 'SecurityError');
      say(denied
        ? 'Camera permission was refused. You can still upload a photo of the code.'
        : 'No camera could be opened. Please upload a photo instead.', 'error');
      return;
    }

    stopped = false;
    video.srcObject = stream;
    video.setAttribute('playsinline', 'true');
    await video.play().catch(() => {});

    stage?.classList.remove('hidden');
    startBtn?.classList.add('hidden');
    stopBtn?.classList.remove('hidden');

    if ('BarcodeDetector' in window) {
      try {
        const formats = await window.BarcodeDetector.getSupportedFormats();
        if (formats.includes('qr_code')) {
          detector = new window.BarcodeDetector({ formats: ['qr_code'] });
        }
      } catch { detector = null; }
    }

    say('Point the camera at the QR code.');
    timer = setInterval(tick, detector ? 250 : 900);
  }

  async function tick() {
    if (busy || stopped || video.readyState < 2) return;
    busy = true;
    try {
      let payload = null;

      if (detector) {
        const codes = await detector.detect(video);
        if (codes && codes.length) payload = codes[0].rawValue;
      }

      if (!payload) {
        payload = await decodeOnServer();
      }

      if (payload) {
        found(payload);
      }
    } catch {
      /* a single failed frame is not worth reporting */
    } finally {
      busy = false;
    }
  }

  async function decodeOnServer() {
    const w = video.videoWidth, h = video.videoHeight;
    if (!w || !h) return null;

    // centre crop: the code is framed inside the guide box
    const side = Math.min(w, h);
    canvas.width = canvas.height = Math.min(side, 720);
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, (w - side) / 2, (h - side) / 2, side, side,
                  0, 0, canvas.width, canvas.height);

    const blob = await new Promise((res) => canvas.toBlob(res, 'image/jpeg', 0.85));
    if (!blob) return null;

    const body = new FormData();
    body.append('image', blob, 'frame.jpg');
    const resp = await fetch('/api/qr/decode', { method: 'POST', body });
    if (!resp.ok) return null;
    const data = await resp.json();
    return data.found ? data.payloads[0] : null;
  }

  function found(payload) {
    say('Code found — analysing…', 'ok');
    if (target) target.value = payload;
    stop();
    if (form) {
      setTimeout(() => form.requestSubmit ? form.requestSubmit() : form.submit(), 250);
    }
  }

  function stop() {
    stopped = true;
    clearInterval(timer);
    timer = null;
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }
    if (video) video.srcObject = null;
    stage?.classList.add('hidden');
    startBtn?.classList.remove('hidden');
    stopBtn?.classList.add('hidden');
  }

  startBtn?.addEventListener('click', start);
  stopBtn?.addEventListener('click', () => { stop(); say(''); });
  window.addEventListener('pagehide', stop);
  document.addEventListener('visibilitychange', () => { if (document.hidden) stop(); });

  return { start, stop };
}
