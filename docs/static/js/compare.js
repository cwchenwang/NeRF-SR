// Split-view video comparison. Each source video holds two methods side by side
// (left half = the baseline, right half = NeRF-SR). The canvas shows the baseline left of
// the divider and NeRF-SR right of it; the divider follows the pointer. The methods are named
// by the pills above the videos, not on the canvas.
// A block with data-src="...{method}..." follows the baseline pills (.method-pill[data-method]):
// a pill swaps the source of every such block and keeps its playback time.
(function () {
  var blocks = [], userPaused = false;
  function setup(wrap) {
    var video = wrap.querySelector('video'), canvas = wrap.querySelector('canvas');
    var ctx = canvas.getContext('2d'), pos = 0.5;
    var b = { wrap: wrap, video: video };
    function size() {                                // setting the size clears the canvas: only when it changes
      var w = video.videoWidth / 2, h = video.videoHeight;
      if (w && (canvas.width !== w || canvas.height !== h)) { canvas.width = w; canvas.height = h; }
    }
    function draw() {
      var w = canvas.width, h = canvas.height, x = Math.round(w * pos);
      if (w && video.readyState >= 2) {
        ctx.drawImage(video, 0, 0, w, h, 0, 0, w, h);                     // baseline, full
        ctx.drawImage(video, w + x, 0, w - x, h, x, 0, w - x, h);         // NeRF-SR, right of divider
        var cw = canvas.clientWidth || w, k = w / cw;                     // canvas pixels per CSS pixel: the divider
        var lw = Math.max(2, Math.round(1.2 * k));                        // and its handle keep their size on the page
        ctx.fillStyle = '#222'; ctx.fillRect(x - lw / 2, 0, lw, h);
        var r = k * Math.min(12, Math.max(9, cw / 45));
        ctx.beginPath(); ctx.arc(x, h / 2, r, 0, 2 * Math.PI); ctx.fillStyle = '#fff'; ctx.fill();
        ctx.lineWidth = lw; ctx.strokeStyle = '#222'; ctx.stroke();
        ctx.fillStyle = '#222'; ctx.beginPath();
        ctx.moveTo(x - 0.62 * r, h / 2); ctx.lineTo(x - 0.23 * r, h / 2 - 0.38 * r); ctx.lineTo(x - 0.23 * r, h / 2 + 0.38 * r);
        ctx.moveTo(x + 0.62 * r, h / 2); ctx.lineTo(x + 0.23 * r, h / 2 - 0.38 * r); ctx.lineTo(x + 0.23 * r, h / 2 + 0.38 * r); ctx.fill();
      }
      requestAnimationFrame(draw);
    }
    function move(e) {
      var r = canvas.getBoundingClientRect(), p = e.touches ? e.touches[0] : e;
      pos = Math.min(1, Math.max(0, (p.clientX - r.left) / r.width));
    }
    canvas.addEventListener('mousemove', move);
    canvas.addEventListener('touchstart', move, { passive: true });
    canvas.addEventListener('touchmove', move, { passive: true });
    if (video.readyState >= 1) size();
    video.addEventListener('loadedmetadata', size);
    video.muted = true;
    function start() { if (!userPaused) video.play().catch(function () {}); }
    start();
    video.addEventListener('canplay', start);
    canvas.addEventListener('click', start);        // fallback when autoplay is blocked
    requestAnimationFrame(draw);
    blocks.push(b);
  }
  function setMethod(key) {
    blocks.forEach(function (b) {
      var pattern = b.wrap.dataset.src;
      if (!pattern) return;
      var v = b.video, t = v.currentTime;             // the last frame stays on the canvas until the new video has one
      v.addEventListener('loadedmetadata', function once() {
        v.removeEventListener('loadedmetadata', once);
        try { v.currentTime = Math.min(t, v.duration || t); } catch (e) {}
        if (!userPaused) v.play().catch(function () {});
      });
      v.src = pattern.replace('{method}', key);
      v.load();
    });
  }
  function init() {
    document.querySelectorAll('.video-compare').forEach(setup);
    var pills = document.querySelectorAll('.method-pill[data-method]');
    pills.forEach(function (p) {
      p.addEventListener('click', function () {
        pills.forEach(function (q) { q.classList.toggle('active', q === p); });
        setMethod(p.dataset.method);
      });
    });
    var toggle = document.getElementById('compare_toggle_play');
    if (toggle) toggle.addEventListener('click', function () {
      userPaused = !userPaused;
      blocks.forEach(function (b) { if (userPaused) b.video.pause(); else b.video.play().catch(function () {}); });
      toggle.textContent = userPaused ? '▶' : '❚❚';
      toggle.setAttribute('aria-label', userPaused ? 'Play the comparison videos' : 'Pause the comparison videos');
    });
  }
  // the script may be loaded after DOMContentLoaded has already fired (e.g. when the page is embedded)
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
})();
