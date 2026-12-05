/* TrustShield AI — 3D Fraud Risk Score gauge
   A volumetric arc that fills to the score, coloured by risk band, with a
   pulsing core whose intensity tracks the danger level. Falls back to a clean
   SVG ring when WebGL is unavailable. */
import * as THREE from 'three';

const BAND_COLORS = {
  low:    { main: 0x10b981, glow: 0x6ee7b7, css: '#34d399' },
  medium: { main: 0xf59e0b, glow: 0xfcd34d, css: '#fbbf24' },
  high:   { main: 0xf43f5e, glow: 0xfb7185, css: '#fb7185' },
};

const ARC_START = Math.PI * 0.75;     // 135deg — opening at the bottom
const ARC_SWEEP = Math.PI * 1.5;      // 270deg of travel

export function mountGauge(container) {
  if (!container) return null;

  const score = Math.max(0, Math.min(100, Number(container.dataset.score) || 0));
  const band = container.dataset.band || 'low';
  const palette = BAND_COLORS[band] || BAND_COLORS.low;
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  } catch (err) {
    return fallbackSVG(container, score, palette);
  }

  const size = () => Math.min(container.clientWidth || 260, 320);

  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(size(), size());
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  container.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 50);
  camera.position.set(0, 0, 5.6);

  const group = new THREE.Group();
  group.rotation.x = -0.22;
  scene.add(group);

  /* ---------- track (full 270deg, dim) ---------- */
  const track = new THREE.Mesh(
    new THREE.TorusGeometry(1.75, 0.085, 20, 160, ARC_SWEEP),
    new THREE.MeshStandardMaterial({
      color: 0x1e293b, metalness: 0.4, roughness: 0.75,
      transparent: true, opacity: 0.85,
    })
  );
  track.rotation.z = ARC_START;
  group.add(track);

  /* ---------- value arc (grows to the score) ---------- */
  const valueMat = new THREE.MeshStandardMaterial({
    color: palette.main, emissive: palette.main, emissiveIntensity: 0.85,
    metalness: 0.55, roughness: 0.25,
  });
  let valueArc = new THREE.Mesh(new THREE.TorusGeometry(1.75, 0.105, 20, 160, 0.001), valueMat);
  valueArc.rotation.z = ARC_START;
  group.add(valueArc);

  /* ---------- glow halo behind the arc ---------- */
  const glow = new THREE.Mesh(
    new THREE.TorusGeometry(1.75, 0.22, 16, 120, ARC_SWEEP),
    new THREE.MeshBasicMaterial({
      color: palette.glow, transparent: true, opacity: 0.07,
      blending: THREE.AdditiveBlending, depthWrite: false,
    })
  );
  glow.rotation.z = ARC_START;
  group.add(glow);

  /* ---------- pulsing core ---------- */
  const core = new THREE.Mesh(
    new THREE.IcosahedronGeometry(0.52, 2),
    new THREE.MeshPhysicalMaterial({
      color: palette.main, emissive: palette.main,
      emissiveIntensity: 0.35 + (score / 100) * 0.9,
      metalness: 0.3, roughness: 0.32, transparent: true, opacity: 0.55,
      transmission: 0.4, thickness: 0.8,
    })
  );
  group.add(core);

  const coreWire = new THREE.LineSegments(
    new THREE.WireframeGeometry(new THREE.IcosahedronGeometry(0.72, 1)),
    new THREE.LineBasicMaterial({ color: palette.glow, transparent: true, opacity: 0.32 })
  );
  group.add(coreWire);

  /* ---------- tick marks every 10 points ---------- */
  const ticks = new THREE.Group();
  for (let i = 0; i <= 10; i++) {
    const frac = i / 10;
    const angle = ARC_START + ARC_SWEEP * frac;
    const major = i % 5 === 0;
    const tick = new THREE.Mesh(
      new THREE.BoxGeometry(major ? 0.16 : 0.09, 0.022, 0.022),
      new THREE.MeshBasicMaterial({
        color: frac * 100 <= score ? palette.glow : 0x334155,
        transparent: true, opacity: major ? 0.9 : 0.5,
      })
    );
    const r = 2.05;
    tick.position.set(Math.cos(angle) * r, Math.sin(angle) * r, 0);
    tick.rotation.z = angle;
    ticks.add(tick);
  }
  group.add(ticks);

  /* ---------- lighting ---------- */
  scene.add(new THREE.AmbientLight(0x64748b, 1.4));
  const l1 = new THREE.PointLight(palette.glow, 45, 18);
  l1.position.set(2.5, 2.5, 4);
  scene.add(l1);
  const l2 = new THREE.PointLight(0x8b5cf6, 22, 18);
  l2.position.set(-3, -2, 3);
  scene.add(l2);

  /* ---------- resize ---------- */
  const onResize = () => { renderer.setSize(size(), size()); };
  const ro = new ResizeObserver(onResize);
  ro.observe(container);

  /* ---------- animation ---------- */
  const clock = new THREE.Clock();
  const targetAngle = ARC_SWEEP * (score / 100);
  let current = 0;
  let raf = 0;
  const readout = container.parentElement?.querySelector('[data-gauge-readout]');

  function rebuildArc(angle) {
    valueArc.geometry.dispose();
    valueArc.geometry = new THREE.TorusGeometry(1.75, 0.105, 20, 160, Math.max(angle, 0.001));
  }

  function frame() {
    raf = requestAnimationFrame(frame);
    const t = clock.getElapsedTime();

    if (current < targetAngle - 0.002) {
      current += (targetAngle - current) * (reduced ? 1 : 0.055);
      rebuildArc(current);
      if (readout) {
        readout.textContent = Math.round((current / ARC_SWEEP) * 100);
      }
    } else if (readout) {
      readout.textContent = score;
    }

    if (!reduced) {
      const pulse = 1 + Math.sin(t * (1.4 + (score / 100) * 2.2)) * 0.05;
      core.scale.setScalar(pulse);
      coreWire.rotation.y += 0.006;
      coreWire.rotation.x += 0.003;
      core.rotation.y -= 0.004;
      group.rotation.y = Math.sin(t * 0.45) * 0.14;
      glow.material.opacity = 0.05 + Math.abs(Math.sin(t * 1.1)) * 0.06;
    }

    renderer.render(scene, camera);
  }
  frame();

  return {
    destroy() {
      cancelAnimationFrame(raf);
      ro.disconnect();
      renderer.dispose();
      container.innerHTML = '';
    },
  };
}

/* -------------------------------------------------------------------------- */
function fallbackSVG(container, score, palette) {
  const R = 78;
  const circumference = 2 * Math.PI * R * 0.75;
  const filled = circumference * (score / 100);
  container.innerHTML = `
    <svg viewBox="0 0 200 200" class="w-full max-w-[260px] mx-auto">
      <circle cx="100" cy="100" r="${R}" fill="none" stroke="#1e293b" stroke-width="13"
              stroke-linecap="round" stroke-dasharray="${circumference} 999"
              transform="rotate(135 100 100)"/>
      <circle cx="100" cy="100" r="${R}" fill="none" stroke="${palette.css}" stroke-width="13"
              stroke-linecap="round" stroke-dasharray="${filled} 999"
              transform="rotate(135 100 100)"/>
    </svg>`;
  const readout = container.parentElement?.querySelector('[data-gauge-readout]');
  if (readout) readout.textContent = score;
  return null;
}
