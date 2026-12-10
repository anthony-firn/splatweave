// Test harness for the renderer (not shipped). test_browser.py calls window.harness.* through Playwright.
import { SplatRenderer } from '/web/render.js';
import { PER_ROW, TEXELS, SH_PER_ROW, SH_TEXELS, backToFront, toHalf } from '/web/formats.js';

const canvas = document.getElementById('canvas');
const renderer = new SplatRenderer(canvas);

// One Gaussian written straight into the data texture (so any covariance can be tested), and optionally its 15
// direction-dependent coefficients (red, green, blue each) into the color texture.
function draw({ mean, cov, rgb, opacity, coefficients = null }, camera, width, height) {
  canvas.width = width; canvas.height = height;
  const tex = new Float32Array(PER_ROW * TEXELS * 4);
  tex.set([...mean, opacity, cov[0][0], cov[0][1], cov[0][2], cov[1][1], cov[1][2], cov[2][2], ...rgb, 0, 0, 0]);
  renderer.setData(tex, PER_ROW * TEXELS, 1, 1);
  if (coefficients) {
    const sh = new Uint16Array(SH_PER_ROW * SH_TEXELS * 4);
    coefficients.forEach((v, k) => { sh[k] = toHalf(v); });
    renderer.setColor({ tex: sh, width: SH_PER_ROW * SH_TEXELS, height: 1 });
  } else renderer.setColor(null);
  const order = new Uint32Array(1);
  backToFront(new Float32Array(mean), camera.eye, camera.forward, order, { depth: new Float32Array(1), key: new Uint16Array(1) }, new Uint32Array(65536));
  renderer.setOrder(order);
  renderer.draw(camera, width, height, [0, 0, 0]);
  return renderer.pixels(width, height);
}

window.harness = {
  // One Gaussian, white on black. Returns the picture's intensity moments in pixel coordinates (x right, y down,
  // pixel centers at +0.5) and its total intensity.
  geometry({ mean, cov, camera, width, height, opacity }) {
    const px = draw({ mean, cov, rgb: [1, 1, 1], opacity }, camera, width, height);
    let s = 0, sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0;
    for (let row = 0; row < height; row++) {
      for (let col = 0; col < width; col++) {
        const v = px[4 * (row * width + col)] / 255;
        if (!v) continue;
        const x = col + 0.5, y = height - 1 - row + 0.5;
        s += v; sx += v * x; sy += v * y; sxx += v * x * x; sxy += v * x * y; syy += v * y * y;
      }
    }
    const mx = sx / s, my = sy / s;
    return { mass: s, mean: [mx, my], cov: [[sxx / s - mx * mx, sxy / s - mx * my], [sxy / s - mx * my, syy / s - my * my]] };
  },

  // One large, opaque Gaussian with direction-dependent color, on black. Returns the color of the pixel at the
  // Gaussian's center (0 to 255).
  shading({ mean, base, coefficients, camera, width, height }) {
    const s = 0.5 * 0.5;
    const px = draw({ mean, cov: [[s, 0, 0], [0, s, 0], [0, 0, s]], rgb: base, opacity: 1, coefficients }, camera, width, height);
    const x = Math.floor(camera.cx), y = height - 1 - Math.floor(camera.cy); // (the test puts the mean on the camera's axis; rows come bottom up)
    return Array.from(px.slice(4 * (y * width + x), 4 * (y * width + x) + 3));
  },
};
document.documentElement.dataset.ready = 'yes';
