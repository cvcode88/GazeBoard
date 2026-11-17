/* ===========================================================================
   gaze-tracker.js — the Gaze Board eye tracker, browser side
   ===========================================================================
   Camera, MediaPipe, the frame loop, and every screen of the calibration.
   All of the mathematics lives in gaze-core.js, which must be loaded first;
   this file only gathers frames, draws, and hands numbers across.

   MediaPipe Tasks Vision is loaded from files next to this page when they
   are there (mediapipe/tasks-vision/...) and from public CDNs when they are
   not, so the tracker works whether or not those ~18MB of files have been
   uploaded alongside the page.

   Nothing here stores anything. A finished calibration is handed to the
   app as a plain JSON bundle through the 'calibrated' event; the app saves
   it wherever it saves everything else, and hands it back with setModel().

   Public API: window.GazeTracker
     start({ preview })        load MediaPipe, open the camera, begin tracking
     stop()                    release the camera
     calibrate({ mode })       'full' | 'tune' | 'improve'  -> Promise<result>
     measure(getGaze)          accuracy test for ANY gaze source -> Promise<stats>
     setModel(bundle)          restore a saved calibration
     on(event, fn) / off()     'gaze' | 'blink' | 'status' | 'calibrated'
     noteSelection(rect, ms) / confirmSelection() / rejectSelection()
                               confirmed key presses feed the drift corrector
     setPreview(bool), setBlinkMs(ms), isRunning(), isCalibrating(), hasModel()
   =========================================================================== */
(function(){
  'use strict';
  if(window.GazeTracker) return;
  var C = window.GazeCore;
  if(!C){ console.error('gaze-tracker.js: gaze-core.js must be loaded first.'); return; }

  /* ======================================================================
     WHERE MEDIAPIPE COMES FROM
     Tried in order. "local" is this page's own folder - same origin, works
     offline (a Raspberry Pi with no internet), and the only option inside
     a sandbox that blocks cross-origin fetches. "cdn" is the fallback, so
     a plain GitHub Pages upload works without the big files.
     ====================================================================== */
  var TV = '1.2.3';
  // Local files are found relative to THIS SCRIPT, not to the page - so
  // they only have to sit next to gaze-tracker.js, wherever the page that
  // loads it happens to live.
  var HERE = (document.currentScript && document.currentScript.src)
    ? document.currentScript.src.replace(/[^\/?#]*([?#].*)?$/, '') : '';
  var SOURCES = [
    { name: 'this site',
      bundle: HERE + 'mediapipe/tasks-vision/vision_bundle.js',
      wasm:   HERE + 'mediapipe/tasks-vision/wasm',
      model:  HERE + 'mediapipe/tasks-vision/face_landmarker.task' },
    { name: 'CDN',
      bundle: 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@' + TV + '/vision_bundle.js',
      wasm:   'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@' + TV + '/wasm',
      model:  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task' }
  ];

  // ---------------------------------------------------------------- state
  var landmarker = null, landmarkerPromise = null, delegate = null;
  var video = null, stream = null, running = false, frameHandle = null, rafHandle = null;
  var lastTs = 0, lastMediaTime = -1, detectErrors = 0;
  var latest = null;                 // { t, lm, f, q, usable }
  var lastFaceT = 0;
  var bundle = null;                 // { model, aff, noisePx, ... } - the saved calibration
  var model = null, affine = null;
  var filter = new C.FixationFilter({ threshPx: 110 });
  var drift = new C.DriftCorrector({});
  var blink = new C.BlinkDetector({ minMs: 420 });
  var rawHist = [];                  // [{t, x, y}] post-affine, pre-drift - what selections are compared against
  var outHist = [];                  // [{t, x, y}] filtered output - for "where was I looking before that blink"
  var pendingSel = null;
  var calib = null;                  // the active calibration session, if any
  var previewOn = false, previewCanvas = null, previewCtx = null, previewNextT = 0;
  var handlers = {};
  var statusNow = { state: 'off', text: '' };
  var geo = { pxPerCm: null, measured: false, distCm: 60 };

  function on(ev, fn){ (handlers[ev] = handlers[ev] || []).push(fn); }
  function off(ev, fn){ if(handlers[ev]) handlers[ev] = handlers[ev].filter(function(h){ return h !== fn; }); }
  function emit(ev, data){
    (handlers[ev] || []).slice().forEach(function(h){
      try{ h(data); }catch(e){ console.error('GazeTracker listener error (' + ev + ')', e); }
    });
  }
  function setStatus(state, text){
    if(statusNow.state === state && statusNow.text === text) return;
    statusNow = { state: state, text: text };
    emit('status', statusNow);
  }

  /* ======================================================================
     LOADING
     ====================================================================== */
  function loadScript(src){
    return new Promise(function(resolve, reject){
      var s = document.createElement('script');
      s.src = src; s.async = true;
      s.onload = function(){ resolve(); };
      s.onerror = function(){ s.remove(); reject(new Error('could not load ' + src)); };
      document.head.appendChild(s);
    });
  }
  async function exists(url){
    try{
      var r = await fetch(url, { method: 'HEAD', cache: 'no-store' });
      return r.ok;
    }catch(e){ return false; }
  }
  async function ensureVision(){
    if(window.Vision && window.Vision.FaceLandmarker) return 'already loaded';
    for(var i=0; i<SOURCES.length; i++){
      try{ await loadScript(SOURCES[i].bundle); if(window.Vision && window.Vision.FaceLandmarker) return SOURCES[i].name; }
      catch(e){ /* try the next source */ }
    }
    throw new Error('MediaPipe could not be loaded from this site or the CDN. Check the internet connection.');
  }
  // The model is fetched by hand rather than by path, so its download can
  // report progress and fall back from local to CDN independently of
  // where the WASM came from.
  async function fetchModel(onProgress){
    var lastErr = null;
    for(var i=0; i<SOURCES.length; i++){
      try{
        var r = await fetch(SOURCES[i].model);
        if(!r.ok) throw new Error('HTTP ' + r.status);
        var total = Number(r.headers.get('content-length')) || 3758596;
        if(!r.body || !r.body.getReader){
          var buf = new Uint8Array(await r.arrayBuffer());
          if(onProgress) onProgress(1);
          return buf;
        }
        var reader = r.body.getReader(), chunks = [], got = 0;
        for(;;){
          var part = await reader.read();
          if(part.done) break;
          chunks.push(part.value); got += part.value.length;
          if(onProgress) onProgress(Math.min(1, got/total));
        }
        var out = new Uint8Array(got), o = 0;
        chunks.forEach(function(c){ out.set(c, o); o += c.length; });
        return out;
      }catch(e){ lastErr = e; }
    }
    throw new Error('The face model could not be downloaded (' + (lastErr && lastErr.message) + ').');
  }
  async function ensureLandmarker(onProgress){
    if(landmarker) return landmarker;
    if(landmarkerPromise) return landmarkerPromise;
    landmarkerPromise = (async function(){
      setStatus('loading', 'Loading MediaPipe…');
      await ensureVision();
      var V = window.Vision;
      var wasmBase = (await exists(SOURCES[0].wasm + '/vision_wasm_internal.wasm')) ? SOURCES[0].wasm : SOURCES[1].wasm;
      setStatus('loading', 'Downloading the face model…');
      var modelBuf = await fetchModel(function(p){
        setStatus('loading', 'Downloading the face model… ' + Math.round(p*100) + '%');
        if(onProgress) onProgress(p);
      });
      setStatus('loading', 'Starting the face tracker…');
      var fileset = { wasmLoaderPath: wasmBase + '/vision_wasm_internal.js', wasmBinaryPath: wasmBase + '/vision_wasm_internal.wasm' };
      var opts = function(d){
        return {
          baseOptions: { modelAssetBuffer: modelBuf.slice(), delegate: d },
          runningMode: 'VIDEO',
          numFaces: 1,
          minFaceDetectionConfidence: 0.5,
          minFacePresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
          outputFaceBlendshapes: true,
          outputFacialTransformationMatrixes: true
        };
      };
      // GPU first - several times faster on a laptop. CPU if the GPU path
      // is unavailable (no WebGL2, a blocked context, a Raspberry Pi).
      var lastErr = null;
      for(var d of ['GPU', 'CPU']){
        try{
          var lmk = await V.FaceLandmarker.createFromOptions(fileset, opts(d));
          delegate = d;
          landmarker = lmk;
          return lmk;
        }catch(e){ lastErr = e; console.warn('GazeTracker: ' + d + ' delegate failed', e); }
      }
      throw new Error('The face tracker could not start (' + (lastErr && lastErr.message) + ').');
    })();
    try{ return await landmarkerPromise; }
    catch(e){ landmarkerPromise = null; throw e; }
  }

  /* ======================================================================
     CAMERA
     720p is requested, not demanded. More pixels across the eye is the
     single cheapest accuracy gain there is - iris landmark jitter is
     roughly fixed in pixels, so a sharper eye shrinks it relative to the
     eye's own movement - but a camera that cannot do 720p still works.
     ====================================================================== */
  async function startCamera(){
    if(stream) return;
    setStatus('loading', 'Asking for the camera…');
    try{
      stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 }, facingMode: 'user' },
        audio: false
      });
    }catch(e){
      var n = (e && e.name) || 'Error';
      var msg = n === 'NotAllowedError' ? 'Camera permission was refused, or this page is not allowed to ask (open it in its own browser tab).'
              : n === 'NotFoundError' ? 'No camera was found.'
              : n === 'NotReadableError' ? 'The camera is busy - close any other app or tab using it.'
              : 'The camera could not start (' + n + ').';
      var err = new Error(msg);
      err.gbtCamera = true;   // lets the host page tell "no camera" apart from "tracker failed to load"
      throw err;
    }
    video = document.createElement('video');
    video.setAttribute('playsinline', '');
    video.muted = true;
    video.className = 'gbt-video';
    video.srcObject = stream;
    document.body.appendChild(video);
    await new Promise(function(resolve){
      if(video.readyState >= 2) return resolve();
      video.addEventListener('loadeddata', function once(){ video.removeEventListener('loadeddata', once); resolve(); });
    });
    try{ await video.play(); }catch(e){ /* muted autoplay is allowed; ignore */ }
  }
  function stopCamera(){
    if(stream){ stream.getTracks().forEach(function(t){ t.stop(); }); stream = null; }
    if(video){ video.srcObject = null; video.remove(); video = null; }
  }
  function cameraInfo(){
    if(!video) return null;
    var tr = stream && stream.getVideoTracks()[0];
    var st = tr && tr.getSettings ? tr.getSettings() : {};
    return { w: video.videoWidth, h: video.videoHeight, fps: st.frameRate ? Math.round(st.frameRate) : null };
  }

  /* ======================================================================
     THE FRAME LOOP
     requestVideoFrameCallback runs once per NEW camera frame, so no frame
     is processed twice and none is skipped for no reason. Where it is not
     supported, a requestAnimationFrame loop checks whether the video has
     actually advanced before doing any work.
     ====================================================================== */
  function scheduleFrame(){
    if(!running || !video) return;
    if(video.requestVideoFrameCallback) frameHandle = video.requestVideoFrameCallback(onVideoFrame);
    else rafHandle = requestAnimationFrame(onRafFrame);
  }
  function onVideoFrame(){ processFrame(); scheduleFrame(); }
  function onRafFrame(){
    if(video && video.currentTime !== lastMediaTime){ lastMediaTime = video.currentTime; processFrame(); }
    scheduleFrame();
  }

  function processFrame(){
    if(!landmarker || !video || video.readyState < 2) return;
    var t = performance.now();
    if(t <= lastTs) t = lastTs + 0.5;              // MediaPipe demands strictly increasing timestamps
    lastTs = t;
    var res;
    try{ res = landmarker.detectForVideo(video, t); detectErrors = 0; }
    catch(e){
      if(++detectErrors === 30) setStatus('error', 'The face tracker keeps failing on this device (' + e.message + ').');
      return;
    }
    var lm = res && res.faceLandmarks && res.faceLandmarks[0];
    var fx = null, usable = false;
    if(lm){
      lastFaceT = t;
      var cats = res.faceBlendshapes && res.faceBlendshapes[0] && res.faceBlendshapes[0].categories;
      var mat = res.facialTransformationMatrixes && res.facialTransformationMatrixes[0] && res.facialTransformationMatrixes[0].data;
      fx = C.extractFeatures(lm, cats, mat, video.videoWidth, video.videoHeight);
      if(fx){
        var ev = blink.update(fx.q.blinkL, fx.q.blinkR, t);
        if(ev && ev.type === 'deliberate') onDeliberateBlink(ev);
        usable = blink.usable(t);
        // The head-pose matrix's translation is in centimetres only if
        // MediaPipe's default camera model roughly fits this camera; ignore
        // anything implausible rather than report nonsense degrees.
        if(fx.q.distCm > 25 && fx.q.distCm < 150) geo.distCm = geo.distCm*0.98 + fx.q.distCm*0.02;
      }
    }
    latest = { t: t, lm: lm || null, f: fx ? fx.f : null, q: fx ? fx.q : null, usable: usable };

    if(calib){
      calib.onFrame(t, latest);
      // Measuring this tracker needs its output to keep flowing while the
      // dots are up - but silently, so nothing behind the overlay gets
      // dwell-selected by a gaze that is busy looking at test targets.
      if(calib.mode === 'measure' && !calib.opts.external) track(t, latest, true);
    }
    else track(t, latest, false);

    if(previewOn && t >= previewNextT){ previewNextT = t + 70; drawPreview(previewCtx, previewCanvas, latest); }
  }

  /* ======================================================================
     FROM FEATURES TO A POINT ON THE SCREEN
       model -> tune-up correction -> window position -> drift -> filter
     ====================================================================== */
  function track(t, fr, silent){
    if(!model){ return; }
    if(!fr.lm){
      if(t - lastFaceT > 600) setStatus('noface', 'Can\'t see your face - check the camera and lighting.');
      return;
    }
    if(!fr.f || !fr.usable){
      if(blink.closed) setStatus('active', 'Eyes closed');
      return;
    }
    var p = model.predict(fr.f);
    if(affine) p = C.applyAffine(affine, p[0], p[1]);
    p = toViewport(p);
    rawHist.push({ t: t, x: p[0], y: p[1] });
    while(rawHist.length && rawHist[0].t < t - 3000) rawHist.shift();
    var off = drift.offset(p[0], p[1], Date.now());
    var o = filter.push(p[0] + off[0], p[1] + off[1], t);
    var x = clamp(o.x, -40, window.innerWidth + 40), y = clamp(o.y, -40, window.innerHeight + 40);
    outHist.push({ t: t, x: x, y: y });
    while(outHist.length && outHist[0].t < t - 1500) outHist.shift();
    if(silent) return;
    setStatus('active', 'Tracking');
    emit('gaze', { x: x, y: y, raw: [p[0], p[1]], t: t, jump: o.jump,
                   sigma: bundle && bundle.noisePx ? bundle.noisePx : 80, q: fr.q });
  }
  function clamp(v, a, b){ return v < a ? a : v > b ? b : v; }

  /* The calibration's screen positions are viewport pixels at the moment
     it ran. If the browser window later moves, or leaves full screen, the
     viewport moves on the physical screen while the eyes do not - so the
     difference in the viewport's on-screen origin is subtracted back out.
     Browsers report window geometry imperfectly, so an implausibly large
     shift is ignored rather than trusted. */
  function viewportOrigin(){
    if(document.fullscreenElement) return { x: 0, y: 0 };
    var chromeX = Math.max(0, (window.outerWidth - window.innerWidth) / 2);
    var chromeY = Math.max(0, window.outerHeight - window.innerHeight);
    return { x: (window.screenX || 0) + chromeX, y: (window.screenY || 0) + chromeY };
  }
  function toViewport(p){
    if(!bundle || !bundle.origin) return p;
    var now = viewportOrigin();
    var dx = now.x - bundle.origin.x, dy = now.y - bundle.origin.y;
    if(Math.abs(dx) > 600 || Math.abs(dy) > 600) return p;
    return [p[0] - dx, p[1] - dy];
  }

  /* ======================================================================
     BLINK TO SELECT
     The gaze point during a blink is meaningless - the lids are shut - so a
     deliberate blink is reported with where the person was looking JUST
     BEFORE their eyes started closing.
     ====================================================================== */
  function onDeliberateBlink(ev){
    if(calib || !model) return;
    var before = null;
    for(var i=outHist.length-1; i>=0; i--){ if(outHist[i].t <= ev.t0 - 80){ before = outHist[i]; break; } }
    emit('blink', { ms: ev.ms, t0: ev.t0, x: before ? before.x : null, y: before ? before.y : null });
  }

  /* ======================================================================
     IMPLICIT RECALIBRATION
     When a key is selected, the raw predictions from across its dwell are
     averaged and held until the app knows whether that selection stood.
     Only a selection the person did NOT take back becomes a calibration
     point - one they backspaced may well have been a misfire, where they
     were never looking at that key at all.
     ====================================================================== */
  // endT: when the person was last known to be looking at the target -
  // "now" for a dwell, the moment before the lids began to fall for a
  // blink. The first 120ms of the window are skipped: the eyes were still
  // arriving.
  function noteSelection(rect, dwellMs, endT){
    pendingSel = null;
    if(!running || !model || !rect) return;
    var to = endT || performance.now(), from = to - (dwellMs || 700) + 120;
    var sx = 0, sy = 0, n = 0;
    for(var i=0; i<rawHist.length; i++){ if(rawHist[i].t >= from && rawHist[i].t <= to){ sx += rawHist[i].x; sy += rawHist[i].y; n++; } }
    if(n < 4) return;
    pendingSel = { mx: sx/n, my: sy/n, cx: rect.left + rect.width/2, cy: rect.top + rect.height/2 };
  }
  function confirmSelection(){
    if(pendingSel) drift.add(pendingSel.mx, pendingSel.my, pendingSel.cx, pendingSel.cy, Date.now());
    pendingSel = null;
  }
  function rejectSelection(){ pendingSel = null; }

  /* ======================================================================
     STYLES
     Everything is drawn from the host page's own colour tokens where they
     exist, with fallbacks so the tracker still looks right on its own.
     ====================================================================== */
  var CSS = [
    '.gbt-video{position:fixed;left:-9999px;top:0;width:320px;height:180px;opacity:0;pointer-events:none}',
    '.gbt-ov{position:fixed;inset:0;z-index:90;background:var(--bg,#0b1014);color:var(--text,#e8f0f4);display:flex;align-items:center;justify-content:center;font-family:inherit;cursor:default}',
    '.gbt-ov[hidden],.gbt-ov [hidden],.gbt-stage [hidden],.gbt-pv[hidden]{display:none!important}',
    '.gbt-card{width:min(640px,calc(100vw - 32px));max-height:calc(100vh - 32px);overflow:auto;background:var(--panel,#121a20);border:1px solid var(--border,#26343d);border-radius:16px;padding:22px 24px;box-shadow:0 20px 60px rgba(0,0,0,.35)}',
    '.gbt-card h2{margin:0 0 6px;font-size:1.25rem}',
    '.gbt-card p{margin:0 0 12px;color:var(--muted,#93a5b0);font-size:.9rem;line-height:1.5}',
    '.gbt-row{display:flex;gap:16px;flex-wrap:wrap;align-items:flex-start}',
    '.gbt-prev{position:relative;flex:1 1 280px;min-width:0;border-radius:12px;overflow:hidden;background:#000;aspect-ratio:16/9}',
    '.gbt-prev canvas{width:100%;height:100%;display:block}',
    '.gbt-checks{flex:1 1 220px;display:flex;flex-direction:column;gap:7px;min-width:0}',
    '.gbt-chk{display:flex;gap:9px;align-items:flex-start;font-size:.86rem;line-height:1.35}',
    '.gbt-chk i{flex:none;width:18px;height:18px;border-radius:50%;margin-top:1px;background:var(--panel-2,#1b262d);border:1px solid var(--border,#26343d);position:relative}',
    '.gbt-chk.ok i{background:#2f9e5b;border-color:#2f9e5b}',
    '.gbt-chk.ok i::after{content:"";position:absolute;left:5px;top:2px;width:5px;height:9px;border:solid #fff;border-width:0 2px 2px 0;transform:rotate(45deg)}',
    '.gbt-chk.warn i{background:#d08a1c;border-color:#d08a1c}',
    '.gbt-chk b{display:block;font-weight:600}',
    '.gbt-chk span{color:var(--muted,#93a5b0);font-size:.8rem}',
    '.gbt-modes{display:flex;flex-direction:column;gap:6px;margin:14px 0 4px}',
    '.gbt-modes label{display:flex;gap:9px;align-items:flex-start;font-size:.88rem;cursor:pointer}',
    '.gbt-modes label span{color:var(--muted,#93a5b0);font-size:.8rem;display:block}',
    '.gbt-acts{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-top:14px}',
    '.gbt-btn{font:inherit;font-size:.92rem;font-weight:600;padding:10px 18px;border-radius:10px;border:1px solid var(--accent,#38d9e8);background:var(--accent,#38d9e8);color:var(--bg,#0b1014);cursor:pointer}',
    '.gbt-btn.alt{background:transparent;color:var(--text,#e8f0f4);border-color:var(--border,#26343d)}',
    '.gbt-btn:disabled{opacity:.45;cursor:not-allowed}',
    '.gbt-btn:focus-visible,.gbt-link:focus-visible{outline:2px solid var(--focus,#f0a93c);outline-offset:2px}',
    '.gbt-link{font:inherit;font-size:.85rem;background:none;border:none;color:var(--muted,#93a5b0);text-decoration:underline;cursor:pointer;padding:6px}',
    '.gbt-small{font-size:.78rem;color:var(--muted,#93a5b0)}',
    '.gbt-measure{margin-top:10px;padding:10px 12px;border:1px dashed var(--border,#26343d);border-radius:10px}',
    '.gbt-cardshape{margin:8px 0;border:2px solid var(--focus,#f0a93c);border-radius:10px;background:rgba(240,169,60,.08);aspect-ratio:85.6/53.98}',
    '.gbt-measure input[type=range]{width:100%}',
    '.gbt-stage{position:fixed;inset:0;z-index:91;pointer-events:none}',
    '.gbt-tgt{position:absolute;left:0;top:0;width:0;height:0}',
    '.gbt-ring{position:absolute;border-radius:50%;border:2.5px solid var(--focus,#f0a93c);transform:translate(-50%,-50%);box-shadow:0 0 18px rgba(240,169,60,.35)}',
    '.gbt-dot{position:absolute;width:10px;height:10px;border-radius:50%;background:var(--focus,#f0a93c);transform:translate(-50%,-50%);box-shadow:0 0 10px rgba(240,169,60,.8)}',
    '.gbt-dot::after{content:"";position:absolute;inset:3.5px;border-radius:50%;background:var(--bg,#0b1014)}',
    '.gbt-tgt.rec .gbt-dot{animation:gbtPulse .9s ease-in-out infinite}',
    '@keyframes gbtPulse{50%{transform:translate(-50%,-50%) scale(1.25)}}',
    '.gbt-prompt{position:absolute;transform:translate(-50%,0);margin-top:40px;font-size:.95rem;font-weight:600;white-space:nowrap;color:var(--text,#e8f0f4);background:var(--panel,#121a20);border:1px solid var(--border,#26343d);padding:6px 12px;border-radius:999px}',
    '.gbt-meter{position:absolute;transform:translate(-50%,-50%);width:58px;height:58px}',
    '.gbt-intro{position:fixed;left:50%;top:50%;transform:translate(-50%,-50%);width:min(520px,calc(100vw - 40px));text-align:center;pointer-events:none}',
    '.gbt-intro h2{font-size:1.6rem;margin:0 0 10px}',
    '.gbt-intro p{color:var(--muted,#93a5b0);font-size:1rem;line-height:1.55;margin:0 0 18px}',
    '.gbt-intro .bar{height:3px;background:var(--border,#26343d);border-radius:3px;overflow:hidden}',
    '.gbt-intro .bar i{display:block;height:100%;background:var(--accent,#38d9e8)}',
    '.gbt-prog{position:fixed;left:50%;bottom:calc(18px + env(safe-area-inset-bottom,0px));transform:translateX(-50%);width:min(420px,60vw);height:4px;background:var(--border,#26343d);border-radius:4px;overflow:hidden;opacity:.7}',
    '.gbt-prog i{display:block;height:100%;background:var(--accent,#38d9e8)}',
    '.gbt-esc{position:fixed;right:calc(14px + env(safe-area-inset-right,0px));bottom:calc(10px + env(safe-area-inset-bottom,0px));pointer-events:auto;opacity:.6}',
    '.gbt-map{width:100%;height:auto;display:block;border-radius:10px;background:var(--panel-2,#1b262d);margin:6px 0 10px}',
    '.gbt-big{font-size:2.1rem;font-weight:700;line-height:1.1;font-variant-numeric:tabular-nums}',
    '.gbt-badge{display:inline-block;padding:3px 10px;border-radius:999px;font-size:.78rem;font-weight:700;margin-left:8px;vertical-align:middle}',
    '.gbt-stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:8px;margin:10px 0}',
    '.gbt-stat{background:var(--panel-2,#1b262d);border-radius:10px;padding:8px 10px}',
    '.gbt-stat b{display:block;font-size:1.05rem;font-variant-numeric:tabular-nums}',
    '.gbt-stat span{font-size:.74rem;color:var(--muted,#93a5b0)}',
    '.gbt-cv{width:100%;border-collapse:collapse;font-size:.8rem;margin:6px 0 4px}',
    '.gbt-cv td,.gbt-cv th{text-align:left;padding:4px 6px;border-bottom:1px solid var(--border,#26343d)}',
    '.gbt-cv th{color:var(--muted,#93a5b0);font-weight:600}',
    '.gbt-cv tr.win td{font-weight:700;color:var(--accent,#38d9e8)}',
    '.gbt-bar{height:6px;border-radius:6px;background:var(--border,#26343d);overflow:hidden;margin:12px 0 4px}',
    '.gbt-bar i{display:block;height:100%;background:var(--accent,#38d9e8);transition:width .25s ease}',
    '.gbt-pv{position:fixed;left:16px;bottom:calc(16px + env(safe-area-inset-bottom,0px));width:176px;height:99px;border-radius:12px;overflow:hidden;z-index:15;box-shadow:0 6px 20px rgba(0,0,0,.35);background:#000;pointer-events:none}',
    '.gbt-pv canvas{width:100%;height:100%;display:block}',
    '@media (prefers-reduced-motion:reduce){.gbt-tgt.rec .gbt-dot{animation:none}}'
  ].join('\n');
  function ensureStyles(){
    if(document.getElementById('gbt-style')) return;
    var st = document.createElement('style'); st.id = 'gbt-style'; st.textContent = CSS;
    document.head.appendChild(st);
  }
  function el(tag, cls, html){
    var e = document.createElement(tag);
    if(cls) e.className = cls;
    if(html != null) e.innerHTML = html;
    return e;
  }
  function esc(s){ return String(s).replace(/[&<>"]/g, function(c){ return { '&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;' }[c]; }); }

  /* ======================================================================
     THE CAMERA PREVIEW
     Mirrored, because that is how people expect to see themselves. Draws
     the eye outlines and the iris rings MediaPipe found, so the person can
     see for themselves that it has found their eyes - and see straight
     away when glasses glare or a shadow is confusing it.
     ====================================================================== */
  var EYE_RINGS = [
    [33,246,161,160,159,158,157,173,133,155,154,153,145,144,163,7],
    [263,466,388,387,386,385,384,398,362,382,381,380,374,373,390,249]
  ];
  function drawPreview(ctx, cv, fr, guide){
    if(!ctx || !video || !video.videoWidth) return;
    var W = cv.width, H = cv.height;
    ctx.save();
    ctx.translate(W, 0); ctx.scale(-1, 1);
    ctx.drawImage(video, 0, 0, W, H);
    if(fr && fr.lm){
      var lm = fr.lm;
      ctx.lineWidth = Math.max(1, W/320);
      ctx.strokeStyle = 'rgba(56,217,232,0.9)';
      EYE_RINGS.forEach(function(ring){
        ctx.beginPath();
        ring.forEach(function(i, k){ var p = lm[i]; if(k) ctx.lineTo(p.x*W, p.y*H); else ctx.moveTo(p.x*W, p.y*H); });
        ctx.closePath(); ctx.stroke();
      });
      ctx.strokeStyle = 'rgba(240,169,60,0.95)';
      [C.IDX.R.iris, C.IDX.L.iris].forEach(function(ix){
        var cx = 0, cy = 0;
        ix.forEach(function(i){ cx += lm[i].x; cy += lm[i].y; }); cx /= 4; cy /= 4;
        var r = 0; ix.forEach(function(i){ r += Math.hypot((lm[i].x-cx)*W, (lm[i].y-cy)*H); }); r /= 4;
        ctx.beginPath(); ctx.arc(cx*W, cy*H, Math.max(2, r), 0, Math.PI*2); ctx.stroke();
      });
    }
    ctx.restore();
    if(guide){
      // where the eyes should sit: a soft band across the upper middle
      ctx.strokeStyle = 'rgba(255,255,255,0.35)'; ctx.setLineDash([6, 6]); ctx.lineWidth = 1.5;
      ctx.strokeRect(W*0.30, H*0.26, W*0.40, H*0.30);
      ctx.setLineDash([]);
    }
    if(fr && !fr.lm){
      ctx.fillStyle = 'rgba(0,0,0,0.55)'; ctx.fillRect(0, H-22, W, 22);
      ctx.fillStyle = '#fff'; ctx.font = '12px system-ui,sans-serif'; ctx.fillText('No face found', 8, H-7);
    }else if(fr && fr.q && !fr.usable){
      ctx.fillStyle = 'rgba(0,0,0,0.55)'; ctx.fillRect(0, H-22, W, 22);
      ctx.fillStyle = '#fff'; ctx.font = '12px system-ui,sans-serif'; ctx.fillText('Eyes closed', 8, H-7);
    }
  }
  function setPreview(onOff){
    previewOn = !!onOff;
    if(previewOn && !previewCanvas){
      ensureStyles();
      var box = el('div', 'gbt-pv');
      previewCanvas = document.createElement('canvas'); previewCanvas.width = 352; previewCanvas.height = 198;
      box.appendChild(previewCanvas);
      document.body.appendChild(box);
      previewCtx = previewCanvas.getContext('2d');
    }
    if(previewCanvas) previewCanvas.parentNode.hidden = !previewOn;
  }

  /* ======================================================================
     SETUP CHECKS
     Five things decide most of the accuracy before a single target is
     shown, and every one of them is something the person can fix in
     seconds once they know about it.
     ====================================================================== */
  var lightCanvas = null, lightCtx = null, lightNextT = 0, lightState = null;
  function lightingCheck(fr){
    var t = performance.now();
    if(t < lightNextT || !video || !fr || !fr.lm) return lightState;
    lightNextT = t + 600;
    if(!lightCanvas){ lightCanvas = document.createElement('canvas'); lightCanvas.width = 160; lightCanvas.height = 90; lightCtx = lightCanvas.getContext('2d', { willReadFrequently: true }); }
    try{
      lightCtx.drawImage(video, 0, 0, 160, 90);
      var img = lightCtx.getImageData(0, 0, 160, 90).data;
      var lm = fr.lm, x0 = 1, x1 = 0, y0 = 1, y1 = 0;
      [33,133,263,362,10,152,234,454].forEach(function(i){ var p = lm[i]; if(!p) return; x0 = Math.min(x0, p.x); x1 = Math.max(x1, p.x); y0 = Math.min(y0, p.y); y1 = Math.max(y1, p.y); });
      var face = 0, nf = 0, all = 0, na = 0;
      for(var y=0; y<90; y++) for(var x=0; x<160; x++){
        var i4 = (y*160 + x)*4, L = 0.2126*img[i4] + 0.7152*img[i4+1] + 0.0722*img[i4+2];
        all += L; na++;
        var u = x/160, v = y/90;
        if(u >= x0 && u <= x1 && v >= y0 && v <= y1){ face += L; nf++; }
      }
      face = nf ? face/nf : 0; all = all/na;
      lightState = { face: face, all: all };
    }catch(e){ lightState = null; }
    return lightState;
  }
  function setupChecks(fr){
    var cam = cameraInfo() || {};
    var out = [];
    var hasFace = fr && fr.lm && fr.q;
    out.push({ ok: !!hasFace, title: 'Face found', hint: hasFace ? 'Both eyes are visible.' : 'Look at the screen with your whole face in view of the camera.' });
    if(hasFace){
      var q = fr.q, ratio = q.iodPx / (cam.w || 1280);
      var dist = ratio > 0.16 ? 'close' : ratio < 0.07 ? 'far' : 'ok';
      out.push({ ok: dist === 'ok', title: 'Distance',
        hint: dist === 'close' ? 'A little too close - sit back slightly.' : dist === 'far' ? 'A little too far - move closer, about an arm\'s length away.' : 'Good - about an arm\'s length.' });
      var centred = q.cx > 0.3 && q.cx < 0.7 && q.cy > 0.2 && q.cy < 0.7;
      out.push({ ok: centred, title: 'Centred', hint: centred ? 'Your face is in the middle of the camera view.' : 'Move so your face is near the middle of the preview.' });
      var level = Math.abs(q.roll) < 0.14 && Math.abs(q.yaw) < 0.25 && Math.abs(q.pitch) < 0.3;
      out.push({ ok: level, title: 'Facing the screen', hint: level ? 'Head is level and facing forward.' : 'Face the screen straight on, head level.' });
      var L = lightingCheck(fr);
      var lightOk = !L || (L.face > 55 && L.face > 0.6*L.all);
      out.push({ ok: lightOk, title: 'Lighting',
        hint: !L ? 'Checking…' : L.face <= 55 ? 'Your face is quite dark - turn on a light in front of you.' : L.face <= 0.6*L.all ? 'Bright light behind you - face a window or lamp instead of having it behind.' : 'Your face is evenly lit.' });
    }
    var camOk = (cam.h || 0) >= 600;
    out.push({ ok: camOk, warnOnly: true, title: 'Camera ' + (cam.w ? cam.w + '×' + cam.h : ''),
      hint: camOk ? 'HD resolution - good detail around the eyes.' : 'Lower resolution than ideal; it will still work, a little less precisely.' });
    return out;
  }

  /* ======================================================================
     THE CALIBRATION SESSION
     One overlay, four screens: setup, run, fitting, results. The run is
     entirely hands-free - it advances by itself on timers and on the
     camera, with no clicking, because the person calibrating may not be
     able to click.
     ====================================================================== */
  function Session(opts){
    this.opts = opts || {};
    this.mode = this.opts.mode || 'full';
    this.screen = null; this.seq = null; this.raf = null;
    this.resolve = null; this.done = false;
    this.extra = this.opts.extraPoints || null;
  }
  Session.prototype.open = function(){
    var self = this;
    ensureStyles();
    this.ov = el('div', 'gbt-ov');
    this.ov.setAttribute('role', 'dialog');
    this.ov.setAttribute('aria-label', 'Eye tracking calibration');
    document.body.appendChild(this.ov);
    this.keyHandler = function(e){ if(e.key === 'Escape') self.finish(null); };
    document.addEventListener('keydown', this.keyHandler);
    return new Promise(function(res){ self.resolve = res; });
  };
  Session.prototype.finish = function(result){
    if(this.done) return;
    this.done = true;
    if(this.raf) cancelAnimationFrame(this.raf);
    document.removeEventListener('keydown', this.keyHandler);
    if(this.stage) this.stage.remove();
    if(this.ov) this.ov.remove();
    if(document.fullscreenElement && this.wentFullscreen && result === null){ document.exitFullscreen().catch(function(){}); }
    calib = null;
    this.resolve(result);
  };
  Session.prototype.onFrame = function(t, fr){
    if(this.screen === 'setup') this.renderSetup(fr);
    else if(this.screen === 'run' && this.seq){ this.lastView = this.seq.step(t, fr); }
  };

  // ---------------- setup screen ----------------
  Session.prototype.showSetup = function(){
    var self = this, hasSaved = !!model;
    this.screen = 'setup';
    var card = el('div', 'gbt-card');
    var modeHtml = '';
    if(this.mode === 'full' || this.mode === 'tune'){
      modeHtml = '<div class="gbt-modes">' +
        '<label><input type="radio" name="gbtMode" value="full"' + (this.mode === 'full' || !hasSaved ? ' checked' : '') + '>' +
          '<div><b>Full calibration</b><span>About 5½ minutes. Builds a model of your eyes from scratch - the most accurate option.</span></div></label>' +
        (hasSaved ? '<label><input type="radio" name="gbtMode" value="tune"' + (this.mode === 'tune' ? ' checked' : '') + '>' +
          '<div><b>Quick tune-up</b><span>About 25 seconds. Keeps your saved calibration and adjusts it to where you are sitting today.</span></div></label>' : '') +
        '</div>';
    }
    card.innerHTML =
      '<h2>' + (this.mode === 'measure' ? 'Measure accuracy' : this.mode === 'improve' ? 'Improve weak spots' : 'Set up eye tracking') + '</h2>' +
      '<p>Get these right first - they decide most of the accuracy before a single dot is shown. Everything runs on this device; no video leaves it.</p>' +
      '<div class="gbt-row"><div class="gbt-prev"><canvas width="480" height="270"></canvas></div><div class="gbt-checks"></div></div>' +
      modeHtml +
      '<details class="gbt-measure"><summary class="gbt-small">Measure my screen (optional - reports accuracy in degrees, the standard unit)</summary>' +
        '<p class="gbt-small" style="margin-top:8px">Hold any bank card flat against the screen and drag until the outline matches it exactly.</p>' +
        '<div class="gbt-cardshape"></div><input type="range" min="180" max="700" step="1" aria-label="Card size">' +
        '<p class="gbt-small gbt-ppc" style="margin:4px 0 0"></p></details>' +
      '<div class="gbt-acts"><button class="gbt-btn" type="button">Start</button>' +
        '<button class="gbt-link" type="button">Cancel</button>' +
        '<span class="gbt-small gbt-delegate"></span></div>';
    this.ov.innerHTML = ''; this.ov.appendChild(card);
    this.setupCanvas = card.querySelector('canvas');
    this.setupCtx = this.setupCanvas.getContext('2d');
    this.checksEl = card.querySelector('.gbt-checks');
    var startBtn = card.querySelectorAll('button')[0], cancelBtn = card.querySelectorAll('button')[1];
    card.querySelector('.gbt-delegate').textContent = delegate ? 'Face tracker: ' + (delegate === 'GPU' ? 'graphics card' : 'processor') : '';
    // screen measurement
    var shape = card.querySelector('.gbt-cardshape'), slider = card.querySelector('.gbt-measure input'), ppc = card.querySelector('.gbt-ppc');
    var initialW = geo.pxPerCm ? Math.round(geo.pxPerCm*8.56) : 324;
    slider.value = initialW;
    var updateCard = function(){
      var w = Number(slider.value); shape.style.width = w + 'px';
      ppc.textContent = geo.measured ? 'Measured: ' + (w/8.56).toFixed(1) + ' pixels per centimetre.' : '';
    };
    slider.addEventListener('input', function(){ geo.pxPerCm = Number(slider.value)/8.56; geo.measured = true; updateCard(); });
    updateCard();
    startBtn.addEventListener('click', function(){
      var picked = card.querySelector('input[name="gbtMode"]:checked');
      if(picked) self.mode = picked.value;
      self.beginRun();
    });
    cancelBtn.addEventListener('click', function(){ self.finish(null); });
    setTimeout(function(){ startBtn.focus(); }, 50);
  };
  Session.prototype.renderSetup = function(fr){
    if(!this.setupCtx) return;
    drawPreview(this.setupCtx, this.setupCanvas, fr, true);
    var t = performance.now();
    if(this.nextChecksT && t < this.nextChecksT) return;
    this.nextChecksT = t + 250;
    var checks = setupChecks(fr);
    this.checksEl.innerHTML = checks.map(function(c){
      return '<div class="gbt-chk ' + (c.ok ? 'ok' : 'warn') + '"><i></i><div><b>' + esc(c.title) + '</b><span>' + esc(c.hint) + '</span></div></div>';
    }).join('');
  };

  // ---------------- the run ----------------
  Session.prototype.beginRun = function(){
    var self = this;
    // Full screen: a bigger target area, and a fixed relationship between
    // the page and the physical screen while the calibration runs.
    var go = function(){
      self.screen = 'run';
      self.ov.innerHTML = '';
      self.stage = el('div', 'gbt-stage');
      self.stage.innerHTML =
        '<div class="gbt-intro" hidden><h2></h2><p></p><div class="bar"><i></i></div></div>' +
        '<div class="gbt-tgt" hidden><div class="gbt-ring"></div><div class="gbt-dot"></div>' +
          '<svg class="gbt-meter" viewBox="0 0 58 58" style="display:none"><circle cx="29" cy="29" r="26" fill="none" stroke="rgba(56,217,232,.25)" stroke-width="3"/>' +
          '<circle class="arc" cx="29" cy="29" r="26" fill="none" stroke="var(--accent,#38d9e8)" stroke-width="3" stroke-linecap="round" stroke-dasharray="163.4" stroke-dashoffset="163.4" transform="rotate(-90 29 29)"/></svg>' +
          '<div class="gbt-prompt" hidden></div></div>' +
        '<div class="gbt-prog"><i></i></div>' +
        '<button class="gbt-link gbt-esc" type="button">Stop (Esc)</button>';
      document.body.appendChild(self.stage);
      self.stage.querySelector('.gbt-esc').addEventListener('click', function(){ self.finish(null); });
      self.nodes = {
        intro: self.stage.querySelector('.gbt-intro'), introH: self.stage.querySelector('.gbt-intro h2'),
        introP: self.stage.querySelector('.gbt-intro p'), introBar: self.stage.querySelector('.gbt-intro .bar i'),
        tgt: self.stage.querySelector('.gbt-tgt'), ring: self.stage.querySelector('.gbt-ring'),
        meter: self.stage.querySelector('.gbt-meter'), arc: self.stage.querySelector('.gbt-meter .arc'),
        prompt: self.stage.querySelector('.gbt-prompt'), prog: self.stage.querySelector('.gbt-prog i')
      };
      var W = window.innerWidth, H = window.innerHeight;
      self.W = W; self.H = H;
      self.seq = new C.Sequencer({ W: W, H: H, mode: self.mode, seed: (Date.now() % 100000) + 1,
                                   getGaze: self.opts.getGaze, extraPoints: self.extra });
      self.startedAt = performance.now();
      var tick = function(){
        if(self.done) return;
        var t = performance.now();
        var view = self.seq.step(t, null);
        self.render(view);
        if(view.phase === 'done'){ self.afterRun(); return; }
        self.raf = requestAnimationFrame(tick);
      };
      self.raf = requestAnimationFrame(tick);
    };
    if(!document.fullscreenElement && document.documentElement.requestFullscreen){
      document.documentElement.requestFullscreen().then(function(){ self.wentFullscreen = true; setTimeout(go, 350); }, function(){ go(); });
    }else go();
  };
  var PROMPTS = {
    side: 'Turn your head slowly left and right',
    nod: 'Nod slowly up and down',
    lean: 'Lean slowly left and right',
    height: 'Sit up tall, then slump a little',
    depth: 'Lean closer to the screen, then back'
  };
  Session.prototype.render = function(v){
    var n = this.nodes;
    if(n.prog) n.prog.style.width = Math.round((v.progress || 0)*100) + '%';
    if(v.phase === 'intro'){
      n.intro.hidden = false; n.tgt.hidden = true;
      n.introH.textContent = v.title; n.introP.textContent = v.text;
      var total = this.introTotal || v.remain; if(v.remain > (this.introTotal || 0)) this.introTotal = total = v.remain;
      n.introBar.style.width = Math.round(100 - (v.remain/(total || 1))*100) + '%';
      return;
    }
    this.introTotal = 0;
    n.intro.hidden = true;
    if(!v.target){ n.tgt.hidden = true; return; }
    n.tgt.hidden = false;
    n.tgt.style.transform = 'translate(' + v.target.x.toFixed(1) + 'px,' + v.target.y.toFixed(1) + 'px)';
    var size = 16 + 46*Math.max(0, v.target.ring);
    n.ring.style.width = n.ring.style.height = size + 'px';
    n.ring.style.opacity = v.target.ring > 0.02 ? String(0.35 + 0.65*v.target.ring) : '0';
    n.tgt.classList.toggle('rec', !!v.target.recording);
    if(v.phase === 'head'){
      n.prompt.hidden = false; n.prompt.textContent = PROMPTS[v.prompt] || '';
      // keep the label on-screen near the edges
      n.prompt.style.marginTop = v.target.y > this.H*0.8 ? '-80px' : '40px';
      n.meter.style.display = 'block';
      n.arc.setAttribute('stroke-dashoffset', String(163.4*(1 - (v.coverage || 0))));
    }else{
      n.prompt.hidden = true; n.meter.style.display = 'none';
    }
  };

  // ---------------- fitting ----------------
  Session.prototype.afterRun = function(){
    var self = this;
    this.screen = 'fit';
    if(this.stage){ this.stage.remove(); this.stage = null; }
    var seq = this.seq;
    if(this.mode === 'measure'){ this.showMeasureResults(C.accuracyStats(seq.measure, geoNow())); return; }
    if(this.mode === 'tune'){ this.finishTune(seq); return; }

    // Enough data to trust? A grid target with too few usable frames means
    // the face was lost or the eyes were shut while it was on screen.
    var counts = {};
    seq.samples.forEach(function(s){ if(s.phase === 'grid') counts[s.g] = (counts[s.g] || 0) + 1; });
    var goodGrid = Object.keys(counts).filter(function(k){ return counts[k] >= 8; }).length;
    var needGrid = this.mode === 'improve' ? 1 : 25;
    var goodValid = (seq.valid || []).filter(function(r){ return r.pts.length >= 6; }).length;
    if(goodGrid < needGrid || (this.mode === 'full' && goodValid < 6)){
      this.showFailure(goodGrid, goodValid); return;
    }
    var card = el('div', 'gbt-card');
    card.innerHTML = '<h2>Building your model</h2>' +
      '<p>Fitting five kinds of model to your data and testing each one on targets it never saw. The one that generalises best wins.</p>' +
      '<div class="gbt-bar"><i style="width:4%"></i></div><p class="gbt-small gbt-step">Measuring how far your eyes lag behind a moving dot…</p>';
    this.ov.innerHTML = ''; this.ov.appendChild(card);
    var bar = card.querySelector('.gbt-bar i'), stepEl = card.querySelector('.gbt-step');
    var yieldUI = function(){ return new Promise(function(r){ setTimeout(r, 30); }); };

    (async function(){
      await yieldUI();
      var samples, lag = { lagMs: 0 };
      if(self.mode === 'improve' && self.opts.priorSamples){
        samples = self.opts.priorSamples.concat(seq.samples);
        lag = self.opts.priorLag || lag;
      }else{
        var ts = C.sessionTrainingSet(seq);
        samples = ts.samples; lag = ts.lag;
      }
      var plan = C.planFit(samples, {});
      for(var i=0; i<plan.count; i++){
        stepEl.textContent = 'Testing model ' + (i+1) + ' of ' + plan.count + ': ' + C.CANDIDATES[i].name + '…';
        bar.style.width = Math.round(10 + 85*i/plan.count) + '%';
        await yieldUI();
        plan.step(i);
      }
      var fitted = plan.finish();
      bar.style.width = '100%';
      var validRecs = self.mode === 'improve' ? self.opts.priorValid : seq.valid;
      var stats = C.validationStats(fitted, validRecs, geoNow());
      self.showResults({ model: fitted, stats: stats, lag: lag, samples: samples, valid: validRecs });
    })().catch(function(e){
      console.error('GazeTracker fit failed', e);
      card.innerHTML = '<h2>Something went wrong</h2><p>' + esc(e.message || e) + '</p>' +
        '<div class="gbt-acts"><button class="gbt-btn" type="button">Close</button></div>';
      card.querySelector('button').addEventListener('click', function(){ self.finish(null); });
    });
  };
  function geoNow(){ return { pxPerCm: geo.pxPerCm || 37.8, distCm: geo.distCm || 60, measured: geo.measured }; }

  // ---------------- results ----------------
  function rating(accPx){
    var d = Math.hypot(window.innerWidth, window.innerHeight), r = accPx / d;
    if(r < 0.022) return { label: 'Excellent', color: '#2f9e5b', note: 'Easily accurate enough for every key on the board.' };
    if(r < 0.038) return { label: 'Good', color: '#3b8fd6', note: 'Comfortably accurate for this keyboard.' };
    if(r < 0.06) return { label: 'Fair', color: '#d08a1c', note: 'Usable - the larger keys and the zoom will help. Better lighting or sitting a bit closer usually improves it.' };
    return { label: 'Needs work', color: '#c4513a', note: 'Check the lighting and your distance, then calibrate again.' };
  }
  function drawMap(cv, points){
    var ctx = cv.getContext('2d'), W = cv.width, H = cv.height;
    var sx = W / window.innerWidth, sy = H / window.innerHeight;
    var cs = getComputedStyle(document.documentElement);
    var accent = (cs.getPropertyValue('--accent') || '#38d9e8').trim() || '#38d9e8';
    var focus = (cs.getPropertyValue('--focus') || '#f0a93c').trim() || '#f0a93c';
    var muted = (cs.getPropertyValue('--muted') || '#93a5b0').trim() || '#93a5b0';
    ctx.clearRect(0, 0, W, H);
    ctx.strokeStyle = muted; ctx.globalAlpha = 0.35; ctx.lineWidth = 1;
    ctx.strokeRect(0.5, 0.5, W-1, H-1);
    ctx.globalAlpha = 1;
    points.forEach(function(p){
      var tx = p.tx*sx, ty = p.ty*sy, mx = p.mx*sx, my = p.my*sy;
      ctx.strokeStyle = focus; ctx.lineWidth = 1.5; ctx.globalAlpha = 0.7;
      ctx.beginPath(); ctx.moveTo(tx, ty); ctx.lineTo(mx, my); ctx.stroke();
      ctx.globalAlpha = 1;
      ctx.beginPath(); ctx.arc(tx, ty, 7, 0, Math.PI*2); ctx.strokeStyle = muted; ctx.lineWidth = 1.5; ctx.stroke();
      // scatter as a soft disc, the mean as a solid dot
      ctx.beginPath(); ctx.arc(mx, my, Math.max(3, p.sd*sx), 0, Math.PI*2); ctx.fillStyle = accent; ctx.globalAlpha = 0.18; ctx.fill();
      ctx.globalAlpha = 1;
      ctx.beginPath(); ctx.arc(mx, my, 3.5, 0, Math.PI*2); ctx.fillStyle = accent; ctx.fill();
    });
  }
  function statsHtml(stats, filteredPx){
    var r = rating(stats.accPx);
    var deg = stats.accDeg != null ? (geo.measured ? '' : '≈') + stats.accDeg.toFixed(2) + '°' : '';
    var pct = (100*stats.accPx/window.innerWidth).toFixed(1);
    return '<div><span class="gbt-big">' + Math.round(stats.accPx) + ' px</span>' +
      '<span class="gbt-badge" style="background:' + r.color + ';color:#fff">' + r.label + '</span></div>' +
      '<p style="margin-top:6px">' + esc(r.note) + '</p>' +
      '<div class="gbt-stats">' +
        '<div class="gbt-stat"><b>' + pct + '%</b><span>of screen width, average error</span></div>' +
        (deg ? '<div class="gbt-stat"><b>' + deg + '</b><span>visual angle' + (geo.measured ? '' : ' (screen not measured)') + '</span></div>' : '') +
        '<div class="gbt-stat"><b>' + Math.round(stats.precPx) + ' → ' + Math.round(filteredPx) + ' px</b><span>jitter, raw → after filtering</span></div>' +
        '<div class="gbt-stat"><b>' + Math.round(stats.worstPx) + ' px</b><span>worst single target</span></div>' +
      '</div>';
  }
  Session.prototype.showResults = function(r){
    var self = this, stats = r.stats;
    this.screen = 'results';
    // Expected precision after the window filter, from this session's own
    // noise: averaging ~20 samples divides scatter by about four.
    var filtered = stats.precPx / 4.2;
    var m = r.model;
    var cvRows = m.cv.slice().sort(function(a, b){ return a.cvErr - b.cvErr; }).map(function(c){
      return '<tr' + (c.name === m.chosen ? ' class="win"' : '') + '><td>' + esc(c.name) + (c.name === m.chosen ? ' ✓' : '') + '</td><td>' +
        c.cvErr.toFixed(0) + ' ± ' + (c.cvSE || 0).toFixed(0) + ' px</td><td>' + c.p + '</td></tr>';
    }).join('');
    var worst = stats.points.slice().sort(function(a, b){ return b.err - a.err; });
    var weak = worst.filter(function(p){ return p.err > Math.max(1.6*stats.accPx, 0.03*window.innerWidth); });
    var card = el('div', 'gbt-card');
    card.innerHTML = '<h2>Calibration finished</h2>' +
      '<p>Measured on ' + stats.points.length + ' targets the model never trained on - this is honest, not flattering.</p>' +
      statsHtml(stats, filtered) +
      '<canvas class="gbt-map" width="560" height="' + Math.round(560*window.innerHeight/window.innerWidth) + '"></canvas>' +
      '<p class="gbt-small">Rings are where the dots were. Dots are where it thought you looked; the shaded disc is the jitter.</p>' +
      '<details><summary class="gbt-small">How the model was chosen</summary>' +
        '<table class="gbt-cv"><tr><th>Model</th><th>Error on unseen targets</th><th>Terms</th></tr>' + cvRows + '</table>' +
        '<p class="gbt-small">' + (m.lowestScore && m.lowestScore !== m.chosen ? 'The lowest score was ' + esc(m.lowestScore) + ', but it was statistically tied with the simpler ' + esc(m.chosen) + ', which copes better when you move - so the simpler one was used. ' : '') +
        'Eye lag behind a moving dot: ' + Math.round(r.lag.lagMs || 0) + ' ms. Samples used: ' + m.nTrain + (m.nDropped ? ' (' + m.nDropped + ' outliers removed)' : '') + '.</p>' +
      '</details>' +
      '<div class="gbt-acts"><button class="gbt-btn" type="button" data-a="use">Start using it</button>' +
        (weak.length && this.mode === 'full' ? '<button class="gbt-btn alt" type="button" data-a="improve">Improve weak spots</button>' : '') +
        '<button class="gbt-link" type="button" data-a="again">Calibrate again</button></div>';
    this.ov.innerHTML = ''; this.ov.appendChild(card);
    drawMap(card.querySelector('.gbt-map'), stats.points);
    card.querySelector('[data-a="use"]').addEventListener('click', function(){
      self.finish({ kind: 'full', model: m, stats: stats, lag: r.lag });
    });
    var imp = card.querySelector('[data-a="improve"]');
    if(imp) imp.addEventListener('click', function(){
      // Extra targets near the worst-measured spots, then refit on
      // everything. The validation targets stay held out, so the next
      // score is still honest.
      var W = window.innerWidth, H = window.innerHeight, pts = [];
      weak.slice(0, 4).forEach(function(p){
        [[0,0],[-0.05,0],[0.05,0],[0,-0.06],[0,0.06]].forEach(function(d){
          pts.push([clamp(p.tx/W + d[0], 0.04, 0.96), clamp(p.ty/H + d[1], 0.04, 0.96)]);
        });
      });
      var next = new Session({ mode: 'improve', extraPoints: pts, priorSamples: r.samples, priorLag: r.lag, priorValid: r.valid });
      next.ov = self.ov; next.resolve = self.resolve; next.wentFullscreen = self.wentFullscreen;
      // Hand the overlay over without closing it - and move the Escape key
      // to the new session, or it would keep pointing at this finished one.
      document.removeEventListener('keydown', self.keyHandler);
      next.keyHandler = function(e){ if(e.key === 'Escape') next.finish(null); };
      document.addEventListener('keydown', next.keyHandler);
      self.done = true;
      calib = next;
      next.beginRun();
    });
    card.querySelector('[data-a="again"]').addEventListener('click', function(){ self.mode = 'full'; self.showSetup(); });
  };
  Session.prototype.finishTune = function(seq){
    var self = this;
    var pairs = seq.tune.filter(function(r){ return r.pts.length >= 6; }).map(function(r){
      var sx = 0, sy = 0;
      r.pts.forEach(function(f){ var p = model.predict(f); sx += p[0]; sy += p[1]; });
      return { px: sx/r.pts.length, py: sy/r.pts.length, tx: r.tx, ty: r.ty };
    });
    if(pairs.length < 6){ this.showFailure(pairs.length, 0); return; }
    var tu = C.fitTuneUp(pairs, window.innerWidth, window.innerHeight);
    var label = { none: 'No adjustment needed', shift: 'Shifted to match where you are sitting', affine: 'Shifted and rescaled to match where you are sitting' }[tu.kind];
    var card = el('div', 'gbt-card');
    var errNow = tu.errs[tu.kind];
    card.innerHTML = '<h2>Tune-up finished</h2>' +
      '<p>' + esc(label) + '. Each correction was tested on targets it was not fitted to, and only kept if it measurably helped.</p>' +
      '<div class="gbt-stats">' +
        '<div class="gbt-stat"><b>' + Math.round(tu.errs.none) + ' px</b><span>error before</span></div>' +
        '<div class="gbt-stat"><b>' + Math.round(errNow) + ' px</b><span>error after</span></div>' +
      '</div>' +
      '<div class="gbt-acts"><button class="gbt-btn" type="button" data-a="use">Start using it</button>' +
        '<button class="gbt-link" type="button" data-a="full">Do a full calibration instead</button></div>';
    this.ov.innerHTML = ''; this.ov.appendChild(card);
    card.querySelector('[data-a="use"]').addEventListener('click', function(){ self.finish({ kind: 'tune', aff: tu.aff, tune: tu }); });
    card.querySelector('[data-a="full"]').addEventListener('click', function(){ self.mode = 'full'; self.showSetup(); });
  };
  Session.prototype.showMeasureResults = function(stats){
    var self = this;
    var card = el('div', 'gbt-card');
    if(!stats){
      card.innerHTML = '<h2>No measurement</h2><p>No gaze data arrived while the dots were showing.</p><div class="gbt-acts"><button class="gbt-btn" type="button">Close</button></div>';
      this.ov.innerHTML = ''; this.ov.appendChild(card);
      card.querySelector('button').addEventListener('click', function(){ self.finish(null); });
      return;
    }
    card.innerHTML = '<h2>' + esc(this.opts.label || 'Accuracy') + '</h2>' +
      '<p>Measured on ' + stats.points.length + ' targets, using exactly what the keyboard sees - after all filtering.</p>' +
      statsHtml(stats, stats.precPx) +
      '<canvas class="gbt-map" width="560" height="' + Math.round(560*window.innerHeight/window.innerWidth) + '"></canvas>' +
      '<div class="gbt-acts"><button class="gbt-btn" type="button">Done</button></div>';
    this.ov.innerHTML = ''; this.ov.appendChild(card);
    drawMap(card.querySelector('.gbt-map'), stats.points);
    card.querySelector('button').addEventListener('click', function(){ self.finish({ kind: 'measure', stats: stats }); });
  };
  Session.prototype.showFailure = function(goodGrid, goodValid){
    var self = this;
    var card = el('div', 'gbt-card');
    card.innerHTML = '<h2>Not enough data</h2>' +
      '<p>Too many dots went by without a clear view of both eyes (' + goodGrid + ' usable). That usually means the camera lost your face, or the lighting made your eyes hard to see.</p>' +
      '<p>Check the setup list - especially lighting and distance - and try again.</p>' +
      '<div class="gbt-acts"><button class="gbt-btn" type="button">Back to setup</button><button class="gbt-link" type="button">Cancel</button></div>';
    this.ov.innerHTML = ''; this.ov.appendChild(card);
    card.querySelectorAll('button')[0].addEventListener('click', function(){ self.mode = self.mode === 'improve' ? 'full' : self.mode; self.showSetup(); });
    card.querySelectorAll('button')[1].addEventListener('click', function(){ self.finish(null); });
  };

  /* ======================================================================
     PUBLIC API
     ====================================================================== */
  async function start(opts){
    opts = opts || {};
    if(running) return true;
    await ensureLandmarker();
    await startCamera();
    running = true;
    lastTs = 0; lastMediaTime = -1; detectErrors = 0;
    filter.reset();
    scheduleFrame();
    setPreview(!!opts.preview);
    setStatus(model ? 'active' : 'ready', model ? 'Tracking' : 'Camera on - calibrate to begin');
    return true;
  }
  function stop(){
    running = false;
    if(video && frameHandle && video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(frameHandle);
    if(rafHandle) cancelAnimationFrame(rafHandle);
    frameHandle = rafHandle = null;
    if(calib){ calib.finish(null); }
    stopCamera();
    if(previewCanvas) previewCanvas.parentNode.hidden = true;
    setStatus('off', '');
  }

  async function calibrate(opts){
    opts = opts || {};
    if(!running) await start({});
    if(calib) return null;
    var mode = opts.mode || (model ? 'tune' : 'full');
    if(mode === 'tune' && !model) mode = 'full';
    var s = new Session({ mode: mode });
    calib = s;
    var p = s.open();
    s.showSetup();
    var result = await p;
    if(!result) return null;
    if(result.kind === 'full'){
      var noise = result.stats.precPx;
      bundle = {
        version: 2,
        model: C.serializeModel(result.model),
        aff: null,
        noisePx: noise,
        accPx: result.stats.accPx,
        accDeg: result.stats.accDeg,
        lagMs: result.lag && result.lag.lagMs,
        chosen: result.model.chosen,
        origin: viewportOrigin(),
        viewport: { w: window.innerWidth, h: window.innerHeight },
        pxPerCm: geo.pxPerCm, measured: geo.measured,
        calibratedAt: Date.now()
      };
      applyBundle(bundle);
      drift.clear();
      emit('calibrated', { bundle: bundle, stats: result.stats, kind: 'full' });
    }else if(result.kind === 'tune' && bundle){
      bundle.aff = result.aff;
      bundle.origin = viewportOrigin();
      bundle.tunedAt = Date.now();
      applyBundle(bundle);
      drift.clear();
      emit('calibrated', { bundle: bundle, kind: 'tune', tune: result.tune });
    }
    return result;
  }
  async function measure(getGaze, label){
    if(calib) return null;
    var external = !!getGaze;
    if(!external){
      if(!running) await start({});
      if(!model) return null;
    }
    var s = new Session({ mode: 'measure', external: external, label: label,
      getGaze: getGaze || function(){ var h = outHist[outHist.length-1]; return h ? [h.x, h.y] : null; } });
    calib = s;
    var p = s.open();
    // Straight into the dots: there is nothing to set up, and starting
    // inside the same click keeps the browser willing to go full screen.
    s.beginRun();
    var r = await p;
    return r && r.stats;
  }
  function applyBundle(b){
    var m = C.deserializeModel(b.model);
    if(!m) return false;
    model = m; affine = b.aff || null; bundle = b;
    // The saccade threshold is set from this person's own measured noise:
    // 2.2x the raw scatter separates a real jump from jitter in simulation
    // with about one false jump per forty fixations.
    filter = new C.FixationFilter({ threshPx: clamp(2.2*(b.noisePx || 60), 50, 260) });
    if(b.pxPerCm){ geo.pxPerCm = b.pxPerCm; geo.measured = !!b.measured; }
    return true;
  }
  function setModel(b){
    if(!b || !b.model) return false;
    try{ return applyBundle(JSON.parse(JSON.stringify(b))); }catch(e){ return false; }
  }

  window.GazeTracker = {
    start: start, stop: stop, calibrate: calibrate, measure: measure,
    setModel: setModel, getBundle: function(){ return bundle ? JSON.parse(JSON.stringify(bundle)) : null; },
    hasModel: function(){ return !!model; },
    // When a different person signs in, the previous person's calibration
    // must not quietly carry over - eyes are individual.
    clearModel: function(){ model = null; affine = null; bundle = null; drift.clear(); pendingSel = null; filter.reset(); rawHist = []; outHist = []; },
    on: on, off: off,
    noteSelection: noteSelection, confirmSelection: confirmSelection, rejectSelection: rejectSelection,
    setPreview: setPreview,
    setBlinkMs: function(ms){ blink.minMs = clamp(Number(ms) || 420, 250, 1200); },
    isRunning: function(){ return running; },
    isCalibrating: function(){ return !!calib; },
    status: function(){ return statusNow; },
    delegate: function(){ return delegate; },
    camera: cameraInfo,
    // A snapshot of the most recent frame's quality - whether a face is in
    // view, how far away, whether the eyes are open - for any part of the
    // page that wants to show tracking health.
    quality: function(){
      if(!latest) return null;
      return { face: !!latest.lm, usable: !!latest.usable, t: latest.t,
               q: latest.q ? JSON.parse(JSON.stringify(latest.q)) : null,
               featuresFinite: !!latest.f && Array.prototype.every.call(latest.f, isFinite) };
    },
    driftPoints: function(){ return drift.pairs.length; },
    version: '1.0'
  };
})();
