/* ===========================================================================
   gaze-core.js — the mathematics of the Gaze Board eye tracker
   ===========================================================================
   Pure functions and small stateful filters only: no DOM, no camera, no
   MediaPipe. Everything that turns face landmarks into a point on the
   screen lives here, so all of it can be exercised offline against a
   synthetic face (see the test suite) before a real camera ever sees it.

   Loads as a browser global (window.GazeCore) or as a Node module.

   The pipeline, per video frame:

     landmarks + blendshapes + head-pose matrix
        -> extractFeatures()      32 numbers describing where the eyes point
        -> model.predict()        a raw screen point, from a fitted regression
        -> DriftCorrector         small learned correction from confirmed key presses
        -> FixationFilter         steady during fixations, instant on saccades
        -> the keyboard

   and once, at the end of calibration:

     calibration samples -> fitModel() -> model
   =========================================================================== */
(function(root, factory){
  if(typeof module === 'object' && module.exports) module.exports = factory();
  else root.GazeCore = factory();
})(typeof self !== 'undefined' ? self : this, function(){
  'use strict';

  /* ======================================================================
     LANDMARK INDICES
     Verified against the eye and iris connection tables shipped inside
     MediaPipe Tasks Vision 1.2.3 (FaceLandmarker.FACE_LANDMARKS_LEFT_EYE
     and friends) rather than taken from memory. "Left" and "right" are the
     SUBJECT's eyes, not the viewer's.
     ====================================================================== */
  var IDX = {
    R: { a:33,  b:133, upper:[158,159,160], lower:[144,145,153], iris:[469,470,471,472] },
    L: { a:263, b:362, upper:[385,386,387], lower:[373,374,380], iris:[474,475,476,477] },
    forehead: 10,
    chin: 152
  };

  var FEATURE_NAMES = [
    'uR','vR','vLidR','openR','u2R','v2R',          // right eye  (0-5)
    'uL','vL','vLidL','openL','u2L','v2L',          // left eye   (6-11)
    'hx','hy','hroll','ox','oy','scale',            // head pose from landmarks (12-17)
    'myaw','mpitch','mroll','mtx','mty','mtz',      // head pose from the fitted 3D matrix (18-23)
    'lookInL','lookOutL','lookUpL','lookDownL',     // eye blendshapes (24-31)
    'lookInR','lookOutR','lookUpR','lookDownR'
  ];
  var NF = FEATURE_NAMES.length;

  /* The low-dimensional summary that the non-linear model families expand.
     Averaging the two eyes here halves the landmark noise going into the
     part of the model that is most sensitive to it. */
  var CORE_NAMES = ['U','V','VL','OP','BH','BV','hx','hy','scale'];
  var NC = CORE_NAMES.length;

  /* ======================================================================
     SMALL VECTOR HELPERS (3D, operating on plain arrays)
     ====================================================================== */
  function sub3(a, b){ return [a[0]-b[0], a[1]-b[1], a[2]-b[2]]; }
  function add3(a, b){ return [a[0]+b[0], a[1]+b[1], a[2]+b[2]]; }
  function mid3(a, b){ return [(a[0]+b[0])/2, (a[1]+b[1])/2, (a[2]+b[2])/2]; }
  function dot3(a, b){ return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
  function scl3(a, s){ return [a[0]*s, a[1]*s, a[2]*s]; }
  function len3(a){ return Math.sqrt(dot3(a, a)); }
  function nrm3(a){ var l = len3(a) || 1; return [a[0]/l, a[1]/l, a[2]/l]; }
  function cross3(a, b){ return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]; }
  function meanPts(pts){
    var s = [0,0,0];
    for(var i=0; i<pts.length; i++){ s[0]+=pts[i][0]; s[1]+=pts[i][1]; s[2]+=pts[i][2]; }
    return scl3(s, 1/pts.length);
  }

  /* MediaPipe hands back x and y as fractions of the image width and height,
     and z "on roughly the same scale as x". Multiplying out to pixels puts
     all three axes in one isotropic space, which matters: distances and
     rotations are meaningless in a space where one axis is stretched. */
  function px(lm, i, W, H){ var p = lm[i]; return [p.x*W, p.y*H, p.z*W]; }

  /* ======================================================================
     HEAD POSE FROM THE 4x4 TRANSFORMATION MATRIX
     MediaPipe copies the matrix out of a protobuf without transposing it,
     and that proto defaults to column-major. Rather than trust a default
     that could change, the layout is detected from the data itself: a rigid
     transform has a bottom row of (0,0,0,1), so whichever of the two
     candidate translation slots is all zeros is the wrong one.
     ====================================================================== */
  function matrixPose(d){
    if(!d || d.length < 16) return null;
    var colMajor = (Math.abs(d[12])+Math.abs(d[13])+Math.abs(d[14])) >=
                   (Math.abs(d[3])+Math.abs(d[7])+Math.abs(d[11]));
    var R = function(i, j){ return colMajor ? d[j*4+i] : d[i*4+j]; };
    var t = colMajor ? [d[12], d[13], d[14]] : [d[3], d[7], d[11]];
    // Y-X-Z Euler decomposition. Any consistent parameterisation would do -
    // these go into a regression that learns their meaning - but this one
    // stays smooth across every pose a seated person can reach.
    return {
      yaw: Math.atan2(R(0,2), R(2,2)),
      pitch: Math.asin(Math.max(-1, Math.min(1, -R(1,2)))),
      roll: Math.atan2(R(1,0), R(1,1)),
      tx: t[0], ty: t[1], tz: t[2]
    };
  }

  function blendMap(cats){
    // Categories arrive "usually sorted by descending score" - so their
    // ORDER changes frame to frame. Always look them up by name.
    var m = {};
    if(cats) for(var i=0; i<cats.length; i++) m[cats[i].categoryName] = cats[i].score;
    return m;
  }

  /* ======================================================================
     FEATURE EXTRACTION
     The single most important function in the tracker. Its job is to turn
     478 noisy points into numbers that change when the EYES move and as
     little as possible when anything else does.

     The key idea is a head-fixed coordinate frame. The face's own geometry
     defines three axes - eye to eye, forehead to chin, and their cross
     product - and every eye landmark is rotated into that frame before
     anything is measured. In that frame the eye corners stay put however
     the head turns, so the iris moving relative to them is eye rotation
     and nothing else. WebGazer has no equivalent: it reads raw pixels, so
     a head turn and an eye turn look the same to it.

     Returns { f: Float64Array(32), q: quality } or null when the face is
     unusable (too small, degenerate, eyes shut).
     ====================================================================== */
  function extractFeatures(lm, cats, matData, W, H){
    if(!lm || lm.length < 478 || !W || !H) return null;

    var ra = px(lm, IDX.R.a, W, H), rb = px(lm, IDX.R.b, W, H);
    var la = px(lm, IDX.L.a, W, H), lb = px(lm, IDX.L.b, W, H);
    var rc = mid3(ra, rb), lc = mid3(la, lb);
    var iod = len3(sub3(lc, rc));           // inter-ocular distance, pixels
    if(!(iod > 12)) return null;            // face far too small or degenerate

    // ---- the head-fixed frame ----
    var O = mid3(rc, lc);
    var ex = nrm3(sub3(lc, rc));            // image-right, along the eye line
    var fh = px(lm, IDX.forehead, W, H), ch = px(lm, IDX.chin, W, H);
    var ey0 = sub3(ch, fh);                 // forehead -> chin
    var ey = nrm3(sub3(ey0, scl3(ex, dot3(ey0, ex))));   // made exactly perpendicular to ex
    var ez = cross3(ex, ey);
    var toHead = function(p){ var q = sub3(p, O); return [dot3(q, ex), dot3(q, ey), dot3(q, ez)]; };

    // Image-plane axes for the 2D feature set: roll removed, nothing else.
    var ex2 = [ex[0], ex[1]], ex2l = Math.hypot(ex2[0], ex2[1]) || 1;
    ex2 = [ex2[0]/ex2l, ex2[1]/ex2l];
    var ey2 = [-ex2[1], ex2[0]];            // +90 degrees: points image-down

    var eye = function(E){
      var a = px(lm, E.a, W, H), b = px(lm, E.b, W, H);
      var ringPts = E.iris.map(function(i){ return px(lm, i, W, H); });
      // The iris centre is taken as the mean of its four boundary points,
      // not from a separate "centre" landmark - the ring is symmetric about
      // the centre by construction, and this avoids leaning on an index
      // convention that the bundled tables do not themselves confirm.
      var I = meanPts(ringPts);
      var up = meanPts(E.upper.map(function(i){ return px(lm, i, W, H); }));
      var lo = meanPts(E.lower.map(function(i){ return px(lm, i, W, H); }));

      // --- head frame ---
      var A = toHead(a), B = toHead(b), Ih = toHead(I), Uh = toHead(up), Lh = toHead(lo);
      var C = mid3(A, B);
      var w = Math.hypot(B[0]-A[0], B[1]-A[1]) || 1;
      // Top and bottom are decided by position rather than by which list a
      // point came from, so a mislabelled lid can never invert a feature.
      var lidTop = Math.min(Uh[1], Lh[1]), lidBot = Math.max(Uh[1], Lh[1]);
      var gap = lidBot - lidTop;

      // --- image plane, roll removed ---
      var C2 = [(a[0]+b[0])/2, (a[1]+b[1])/2];
      var w2 = Math.hypot(b[0]-a[0], b[1]-a[1]) || 1;
      var dI = [I[0]-C2[0], I[1]-C2[1]];

      var irisR = 0;
      for(var k=0; k<ringPts.length; k++) irisR += Math.hypot(ringPts[k][0]-I[0], ringPts[k][1]-I[1]);
      irisR /= ringPts.length;

      return {
        u: (Ih[0]-C[0]) / w,                // horizontal: iris along the eye line
        v: (Ih[1]-C[1]) / w,                // vertical: iris below the corner line
        vLid: gap > 1e-6 ? (Ih[1]-lidTop) / gap : 0.5,   // 0 = at upper lid, 1 = at lower
        open: gap / w,                      // aperture; widens looking up
        u2: (dI[0]*ex2[0] + dI[1]*ex2[1]) / w2,
        v2: (dI[0]*ey2[0] + dI[1]*ey2[1]) / w2,
        widthPx: w2,
        irisPx: irisR,
        gapPx: gap
      };
    };
    var R = eye(IDX.R), L = eye(IDX.L);

    var bs = blendMap(cats);
    var mp = matrixPose(matData);
    var f = new Float64Array(NF);
    f[0]=R.u;  f[1]=R.v;  f[2]=R.vLid;  f[3]=R.open;  f[4]=R.u2;  f[5]=R.v2;
    f[6]=L.u;  f[7]=L.v;  f[8]=L.vLid;  f[9]=L.open;  f[10]=L.u2; f[11]=L.v2;
    f[12]=ez[0]; f[13]=ez[1]; f[14]=Math.atan2(ex[1], ex[0]);
    f[15]=O[0]/W; f[16]=O[1]/H; f[17]=iod/W;
    if(mp){ f[18]=mp.yaw; f[19]=mp.pitch; f[20]=mp.roll; f[21]=mp.tx; f[22]=mp.ty; f[23]=mp.tz; }
    f[24]=bs.eyeLookInLeft||0;  f[25]=bs.eyeLookOutLeft||0;  f[26]=bs.eyeLookUpLeft||0;  f[27]=bs.eyeLookDownLeft||0;
    f[28]=bs.eyeLookInRight||0; f[29]=bs.eyeLookOutRight||0; f[30]=bs.eyeLookUpRight||0; f[31]=bs.eyeLookDownRight||0;

    // Guard against NaN from a degenerate frame poisoning a whole fit.
    for(var i=0; i<NF; i++) if(!isFinite(f[i])) return null;

    return {
      f: f,
      q: {
        iodPx: iod,
        eyeWidthPx: (R.widthPx + L.widthPx)/2,
        irisPx: (R.irisPx + L.irisPx)/2,
        openR: R.open, openL: L.open,
        blinkL: bs.eyeBlinkLeft, blinkR: bs.eyeBlinkRight,
        hasMatrix: !!mp,
        yaw: mp ? mp.yaw : Math.asin(Math.max(-1, Math.min(1, ez[0]))),
        pitch: mp ? mp.pitch : Math.asin(Math.max(-1, Math.min(1, ez[1]))),
        roll: f[14],
        cx: O[0]/W, cy: O[1]/H,
        distCm: mp ? Math.abs(mp.tz) : null
      }
    };
  }

  function coreOf(f, out){
    out[0] = (f[0]+f[6])/2;                          // U  - horizontal, both eyes
    out[1] = (f[1]+f[7])/2;                          // V  - vertical, both eyes
    out[2] = (f[2]+f[8])/2;                          // VL - vertical relative to the lids
    out[3] = (f[3]+f[9])/2;                          // OP - eye openness
    out[4] = (f[29]-f[28]+f[24]-f[25])/2;            // BH - blendshape horizontal (conjugate)
    out[5] = (f[26]+f[30]-f[27]-f[31])/2;            // BV - blendshape vertical
    out[6] = f[12]; out[7] = f[13]; out[8] = f[17];  // head yaw, pitch, distance
    return out;
  }

  /* ======================================================================
     DETERMINISTIC RANDOMNESS
     Fold assignment and random features are seeded, so a calibration fits
     to exactly the same model every time it is replayed - and a saved
     model can regenerate its random features from the seed alone instead
     of storing thousands of numbers.
     ====================================================================== */
  function mulberry32(a){
    return function(){
      a |= 0; a = a + 0x6D2B79F5 | 0;
      var t = Math.imul(a ^ a >>> 15, 1 | a);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
  }
  function gauss(rng){
    var u = 0; while(u === 0) u = rng();
    return Math.sqrt(-2*Math.log(u)) * Math.cos(2*Math.PI*rng());
  }

  /* ======================================================================
     LINEAR ALGEBRA
     Cholesky factorisation for symmetric positive-definite systems. Ridge
     regularisation guarantees positive definiteness, so this never needs
     pivoting; the tiny floor on the diagonal only exists so a numerically
     singular column degrades a fit instead of producing NaN.
     ====================================================================== */
  function cholSolveInPlace(A, p, B, nrhs){
    // A: p*p row-major (lower triangle used, overwritten with L)
    // B: p*nrhs row-major, overwritten with the solution
    for(var j=0; j<p; j++){
      var jp = j*p, s = A[jp+j];
      for(var k=0; k<j; k++) s -= A[jp+k]*A[jp+k];
      var d = Math.sqrt(s > 1e-12 ? s : 1e-12);
      A[jp+j] = d;
      for(var i=j+1; i<p; i++){
        var ip = i*p, t = A[ip+j];
        for(var k2=0; k2<j; k2++) t -= A[ip+k2]*A[jp+k2];
        A[ip+j] = t/d;
      }
    }
    for(var r=0; r<nrhs; r++){
      for(var i2=0; i2<p; i2++){           // forward: L z = b
        var v = B[i2*nrhs+r], ip2 = i2*p;
        for(var k3=0; k3<i2; k3++) v -= A[ip2+k3]*B[k3*nrhs+r];
        B[i2*nrhs+r] = v / A[ip2+i2];
      }
      for(var i3=p-1; i3>=0; i3--){        // backward: L^T x = z
        var v2 = B[i3*nrhs+r];
        for(var k4=i3+1; k4<p; k4++) v2 -= A[k4*p+i3]*B[k4*nrhs+r];
        B[i3*nrhs+r] = v2 / A[i3*p+i3];
      }
    }
    return B;
  }

  /* ======================================================================
     MODEL FAMILIES (basis expansions)
     Each family turns the 32 features into a longer vector, and then a
     plain ridge regression maps that vector to screen x and y. Ridge on a
     richer basis is how a linear solver fits a non-linear surface.

       lin    the standardised features themselves
       quad   + every square and pairwise product of the 9 core features
       cubic  + third-order terms in the two main gaze directions
       rff    + random Fourier features: a closed-form approximation of a
              Gaussian-kernel regression, smooth and flexible, no training
              loop and no local minima

     Which family wins is not decided here. It is decided by
     cross-validation on calibration targets the model never saw.
     ====================================================================== */
  var CANDIDATES = [
    { name:'linear',          kind:'lin' },
    { name:'quadratic',       kind:'quad' },
    { name:'cubic',           kind:'cubic' },
    { name:'kernel (wide)',   kind:'rff', D:160, sigma:3.0, seed:1013 },
    { name:'kernel (narrow)', kind:'rff', D:160, sigma:1.6, seed:2027 }
  ];

  function makeBasis(spec, st){
    var nl = st.linKeep.length;
    var core = new Float64Array(NC), cz = new Float64Array(NC);
    var W = null, b = null, D = 0;
    if(spec.kind === 'rff'){
      D = spec.D;
      var rng = mulberry32(spec.seed);
      W = new Float64Array(D*NC); b = new Float64Array(D);
      for(var i=0; i<D*NC; i++) W[i] = gauss(rng) / spec.sigma;
      for(var j=0; j<D; j++) b[j] = rng() * 2 * Math.PI;
    }
    var nQuad = (spec.kind === 'quad' || spec.kind === 'cubic') ? NC*(NC+1)/2 : 0;
    var nCub = spec.kind === 'cubic' ? 4 : 0;
    var p = nl + nQuad + nCub + D;
    var rs = Math.sqrt(2/(D || 1));
    var clampLin = !!st.linLo, clampCore = !!st.coreLo;
    function fill(f, out){
      var o = 0, i, j, z;
      for(i=0; i<nl; i++){
        var c = st.linKeep[i];
        z = (f[c]-st.linMean[c]) / st.linStd[c];
        if(clampLin){ if(z < st.linLo[c]) z = st.linLo[c]; else if(z > st.linHi[c]) z = st.linHi[c]; }
        out[o++] = z;
      }
      if(nQuad || D){
        coreOf(f, core);
        for(i=0; i<NC; i++){
          z = (core[i]-st.coreMean[i]) / st.coreStd[i];
          if(clampCore){ if(z < st.coreLo[i]) z = st.coreLo[i]; else if(z > st.coreHi[i]) z = st.coreHi[i]; }
          cz[i] = z;
        }
      }
      if(nQuad){
        for(i=0; i<NC; i++) for(j=i; j<NC; j++) out[o++] = cz[i]*cz[j];
      }
      if(nCub){
        var U = cz[0], V = cz[1];
        out[o++] = U*U*U; out[o++] = U*U*V; out[o++] = U*V*V; out[o++] = V*V*V;
      }
      if(D){
        for(i=0; i<D; i++){
          var s = b[i], wi = i*NC;
          for(j=0; j<NC; j++) s += W[wi+j]*cz[j];
          out[o++] = rs * Math.cos(s);
        }
      }
      return out;
    }
    return { p:p, fill:fill };
  }

  /* Per-feature statistics, computed once from the weighted training set.
     A feature that never varies (the head-pose matrix, if a device does
     not supply one) is dropped instead of being divided by zero. */
  function featureStats(samples){
    var sw = 0, mean = new Float64Array(NF), m2 = new Float64Array(NF);
    var cm = new Float64Array(NC), c2 = new Float64Array(NC), core = new Float64Array(NC);
    var i, k, s;
    for(i=0; i<samples.length; i++){
      s = samples[i]; sw += s.w;
      for(k=0; k<NF; k++) mean[k] += s.w*s.f[k];
      coreOf(s.f, core);
      for(k=0; k<NC; k++) cm[k] += s.w*core[k];
    }
    for(k=0; k<NF; k++) mean[k] /= sw;
    for(k=0; k<NC; k++) cm[k] /= sw;
    for(i=0; i<samples.length; i++){
      s = samples[i];
      for(k=0; k<NF; k++){ var d = s.f[k]-mean[k]; m2[k] += s.w*d*d; }
      coreOf(s.f, core);
      for(k=0; k<NC; k++){ var dc = core[k]-cm[k]; c2[k] += s.w*dc*dc; }
    }
    var std = new Float64Array(NF), keep = [];
    for(k=0; k<NF; k++){ std[k] = Math.sqrt(m2[k]/sw); if(std[k] > 1e-7) keep.push(k); else std[k] = 1; }
    var cstd = new Float64Array(NC);
    for(k=0; k<NC; k++){ cstd[k] = Math.sqrt(c2[k]/sw); if(!(cstd[k] > 1e-7)) cstd[k] = 1; }

    /* The range each standardised input actually covered during
       calibration, widened by 35% each side. Prediction clamps to it.
       A regression is only trustworthy inside the region it was fitted
       on; past that, a quadratic or kernel term can run away to
       thousands of pixels from a modest shift in posture. Clamping
       turns "wildly wrong" into "a bit off", which a tune-up or the
       drift corrector can then repair. Training samples sit inside the
       range by definition, so the fit itself is untouched. */
    var lo = new Float64Array(NF).fill(Infinity), hi = new Float64Array(NF).fill(-Infinity);
    var clo = new Float64Array(NC).fill(Infinity), chi = new Float64Array(NC).fill(-Infinity);
    for(i=0; i<samples.length; i++){
      s = samples[i];
      for(k=0; k<NF; k++){ var z = (s.f[k]-mean[k])/std[k]; if(z < lo[k]) lo[k] = z; if(z > hi[k]) hi[k] = z; }
      coreOf(s.f, core);
      for(k=0; k<NC; k++){ var zc = (core[k]-cm[k])/cstd[k]; if(zc < clo[k]) clo[k] = zc; if(zc > chi[k]) chi[k] = zc; }
    }
    var widen = function(a, b){ var m = 0.35*Math.max(b - a, 1); return [a - m, b + m]; };
    var linLo = [], linHi = [], coreLo = [], coreHi = [];
    for(k=0; k<NF; k++){ var w = widen(lo[k], hi[k]); linLo.push(w[0]); linHi.push(w[1]); }
    for(k=0; k<NC; k++){ var wc = widen(clo[k], chi[k]); coreLo.push(wc[0]); coreHi.push(wc[1]); }
    return { linKeep:keep, linMean:Array.from(mean), linStd:Array.from(std),
             coreMean:Array.from(cm), coreStd:Array.from(cstd),
             linLo:linLo, linHi:linHi, coreLo:coreLo, coreHi:coreHi };
  }

  /* ======================================================================
     SAMPLE PREPARATION
     Calibration produces thousands of strongly correlated frames, unevenly
     spread across targets - a target the person was slow to settle on
     yields fewer usable frames than one they nailed. Left alone, the fit
     would care most about whichever targets happened to produce the most
     frames. So each sample is weighted by 1/(frames in its weight group),
     giving every target - and every half-second of a sweep - an equal say,
     scaled by how trustworthy that phase's labels are.
     ====================================================================== */
  var PHASE_WEIGHT = { grid:1.0, head:0.75, pursuit:0.45, tune:1.0, implicit:0.6 };

  function prepareSamples(raw, maxN){
    maxN = maxN || 4200;
    var byWg = {}, order = [];
    for(var i=0; i<raw.length; i++){
      var s = raw[i];
      if(!byWg[s.wg]){ byWg[s.wg] = []; order.push(s.wg); }
      byWg[s.wg].push(s);
    }
    var stride = Math.max(1, Math.ceil(raw.length / maxN));
    var out = [];
    order.forEach(function(wg){
      var list = byWg[wg];
      var kept = [];
      for(var j=0; j<list.length; j+=stride) kept.push(list[j]);
      var pw = PHASE_WEIGHT[list[0].phase] != null ? PHASE_WEIGHT[list[0].phase] : 1;
      kept.forEach(function(s){
        out.push({ f:s.f, x:s.x, y:s.y, g:s.g, phase:s.phase, w: pw / kept.length });
      });
    });
    // Rescale so the weights sum to the sample count - that keeps the ridge
    // penalty on a comparable scale however much data a calibration produced.
    var sw = 0; out.forEach(function(s){ sw += s.w; });
    var k = out.length / (sw || 1);
    out.forEach(function(s){ s.w *= k; });
    return out;
  }

  /* ======================================================================
     FITTING WITH GROUP CROSS-VALIDATION
     The honest question to ask of a gaze model is not "how well does it fit
     the calibration?" - any flexible model fits that perfectly - but "how
     well does it do on a target it has never seen?". So the data is split
     by TARGET, never by frame: frames from one target are near-copies of
     each other, and letting some into training while testing on the rest
     would grade the model on what it memorised.

     For each model family and each regularisation strength, five times
     over, a fifth of the targets are held out, the model is fitted on the
     rest, and its error on the held-out fifth is recorded. The family and
     strength with the lowest held-out error win.

     The arithmetic trick that makes this affordable: every sample's
     contribution to the normal equations is accumulated into its own
     fold's sums ONCE, so a training set's sums are just "everything minus
     this fold" - a subtraction instead of a re-scan.
     ====================================================================== */
  var LAMBDA_REL = [1e-5, 1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.3];
  var K_FOLDS = 5;

  function foldOf(samples, k, seed){
    var groups = [], seen = {};
    samples.forEach(function(s){ if(!seen[s.g]){ seen[s.g] = true; groups.push(s.g); } });
    var rng = mulberry32(seed || 77);
    for(var i=groups.length-1; i>0; i--){ var j = Math.floor(rng()*(i+1)); var t = groups[i]; groups[i] = groups[j]; groups[j] = t; }
    var map = {};
    groups.forEach(function(g, i){ map[g] = i % k; });
    return { map:map, k: Math.min(k, groups.length) };
  }

  // Accumulate weighted sums of one sample into fold buffers (upper triangle).
  function accumulate(S, sx, sxy, sy, x, w, yx, yy, p){
    for(var i=0; i<p; i++){
      var wxi = w*x[i], ip = i*p;
      sx[i] += wxi;
      sxy[i*2] += wxi*yx; sxy[i*2+1] += wxi*yy;
      for(var j=i; j<p; j++) S[ip+j] += wxi*x[j];
    }
    sy[0] += w*yx; sy[1] += w*yy;
  }

  // Solve ridge from (centered) sums; returns {bx, by, ix, iy}.
  function ridgeFromSums(S, sx, sxy, sy, sw, p, lambda, work, rhs){
    for(var i=0; i<p; i++){
      var ip = i*p;
      for(var j=i; j<p; j++){
        var v = S[ip+j] - sx[i]*sx[j]/sw;
        work[ip+j] = v; work[j*p+i] = v;
      }
      work[ip+i] += lambda;
      rhs[i*2]   = sxy[i*2]   - sx[i]*sy[0]/sw;
      rhs[i*2+1] = sxy[i*2+1] - sx[i]*sy[1]/sw;
    }
    cholSolveInPlace(work, p, rhs, 2);
    var bx = new Float64Array(p), by = new Float64Array(p), ix = sy[0]/sw, iy = sy[1]/sw;
    for(var k=0; k<p; k++){ bx[k] = rhs[k*2]; by[k] = rhs[k*2+1]; ix -= bx[k]*sx[k]/sw; iy -= by[k]*sx[k]/sw; }
    return { bx:bx, by:by, ix:ix, iy:iy };
  }

  function dot(a, b, p){ var s = 0; for(var i=0; i<p; i++) s += a[i]*b[i]; return s; }

  /* Run CV for one candidate. Returns its best lambdas and held-out error. */
  function crossValidate(samples, st, spec, folds){
    var basis = makeBasis(spec, st), p = basis.p, n = samples.length, k = folds.k;
    var X = new Float64Array(n*p), xb = new Float64Array(p);
    var foldIdx = new Int32Array(n);
    var FS = [], Fsx = [], Fsxy = [], Fsy = [], Fsw = new Float64Array(k);
    for(var f=0; f<k; f++){ FS.push(new Float64Array(p*p)); Fsx.push(new Float64Array(p)); Fsxy.push(new Float64Array(p*2)); Fsy.push(new Float64Array(2)); }
    for(var i=0; i<n; i++){
      var s = samples[i];
      basis.fill(s.f, xb);
      X.set(xb, i*p);
      var fi = folds.map[s.g]; foldIdx[i] = fi;
      accumulate(FS[fi], Fsx[fi], Fsxy[fi], Fsy[fi], xb, s.w, s.x, s.y, p);
      Fsw[fi] += s.w;
    }
    var TS = new Float64Array(p*p), Tsx = new Float64Array(p), Tsxy = new Float64Array(p*2), Tsy = new Float64Array(2);
    for(f=0; f<k; f++){
      for(var a=0; a<p*p; a++) TS[a] += FS[f][a];
      for(a=0; a<p; a++) Tsx[a] += Fsx[f][a];
      for(a=0; a<p*2; a++) Tsxy[a] += Fsxy[f][a];
      Tsy[0] += Fsy[f][0]; Tsy[1] += Fsy[f][1];
    }
    var totalW = 0; for(f=0; f<k; f++) totalW += Fsw[f];
    var nl = LAMBDA_REL.length;
    var predX = new Float64Array(nl*n), predY = new Float64Array(nl*n);
    var work = new Float64Array(p*p), rhs = new Float64Array(p*2);
    var S = new Float64Array(p*p), sx = new Float64Array(p), sxy = new Float64Array(p*2), sy = new Float64Array(2);
    for(f=0; f<k; f++){
      for(a=0; a<p*p; a++) S[a] = TS[a] - FS[f][a];
      for(a=0; a<p; a++) sx[a] = Tsx[a] - Fsx[f][a];
      for(a=0; a<p*2; a++) sxy[a] = Tsxy[a] - Fsxy[f][a];
      sy[0] = Tsy[0] - Fsy[f][0]; sy[1] = Tsy[1] - Fsy[f][1];
      var sw = totalW - Fsw[f];
      if(!(sw > 0)) continue;
      for(var li=0; li<nl; li++){
        var sol = ridgeFromSums(S, sx, sxy, sy, sw, p, LAMBDA_REL[li]*sw, work, rhs);
        for(i=0; i<n; i++){
          if(foldIdx[i] !== f) continue;
          var row = X.subarray(i*p, i*p+p);
          predX[li*n+i] = sol.ix + dot(sol.bx, row, p);
          predY[li*n+i] = sol.iy + dot(sol.by, row, p);
        }
      }
    }
    // Choose the regularisation for x and y independently: the vertical
    // axis is noisier and routinely wants more shrinkage than horizontal.
    var bestLx = 0, bestLy = 0, mseX = Infinity, mseY = Infinity;
    for(li=0; li<nl; li++){
      var ex = 0, ey = 0;
      for(i=0; i<n; i++){
        var w = samples[i].w, dx = predX[li*n+i]-samples[i].x, dy = predY[li*n+i]-samples[i].y;
        ex += w*dx*dx; ey += w*dy*dy;
      }
      if(ex < mseX){ mseX = ex; bestLx = li; }
      if(ey < mseY){ mseY = ey; bestLy = li; }
    }
    var eu = 0, ww = 0, fe = new Float64Array(k), fw = new Float64Array(k);
    for(i=0; i<n; i++){
      var w2 = samples[i].w;
      var e = Math.hypot(predX[bestLx*n+i]-samples[i].x, predY[bestLy*n+i]-samples[i].y);
      eu += w2*e; ww += w2;
      fe[foldIdx[i]] += w2*e; fw[foldIdx[i]] += w2;
    }
    // Per-fold errors give the score's own uncertainty, which the
    // one-standard-error rule below needs.
    var fm = [], fsum = 0;
    for(f=0; f<k; f++) if(fw[f] > 0){ fm.push(fe[f]/fw[f]); fsum += fe[f]/fw[f]; }
    var fmean = fsum/(fm.length || 1), fv = 0;
    fm.forEach(function(v){ fv += (v - fmean)*(v - fmean); });
    var se = fm.length > 1 ? Math.sqrt(fv/(fm.length - 1)) / Math.sqrt(fm.length) : 0;
    return {
      name: spec.name, spec: spec, p: p,
      lambdaX: LAMBDA_REL[bestLx], lambdaY: LAMBDA_REL[bestLy],
      cvErr: eu/ww, cvSE: se,
      cvErrX: Math.sqrt(mseX/ww), cvErrY: Math.sqrt(mseY/ww)
    };
  }

  /* Fit a single candidate on a set of samples with fixed lambdas. */
  function fitFixed(samples, st, spec, lambdaX, lambdaY){
    var basis = makeBasis(spec, st), p = basis.p;
    var S = new Float64Array(p*p), sx = new Float64Array(p), sxy = new Float64Array(p*2), sy = new Float64Array(2);
    var xb = new Float64Array(p), sw = 0;
    samples.forEach(function(s){ basis.fill(s.f, xb); accumulate(S, sx, sxy, sy, xb, s.w, s.x, s.y, p); sw += s.w; });
    var work = new Float64Array(p*p), rhs = new Float64Array(p*2);
    var solX = ridgeFromSums(S, sx, sxy, sy, sw, p, lambdaX*sw, work, rhs);
    var solY = lambdaY === lambdaX ? solX : ridgeFromSums(S, sx, sxy, sy, sw, p, lambdaY*sw, work, rhs);
    return { bx: solX.bx, ix: solX.ix, by: solY.by, iy: solY.iy, p: p, basis: basis };
  }

  /* ======================================================================
     THE FIT, AS RESUMABLE STEPS
     Exposed as a plan so the browser can run one candidate per animation
     frame and keep a progress bar moving, instead of freezing the page for
     the few seconds the whole search takes.
     ====================================================================== */
  function planFit(rawSamples, opts){
    opts = opts || {};
    var samples = prepareSamples(rawSamples, opts.maxN);
    var st = featureStats(samples);
    var folds = foldOf(samples, K_FOLDS, opts.seed);
    var cands = (opts.candidates || CANDIDATES).slice();
    var results = [];
    return {
      samples: samples,
      count: cands.length,
      step: function(i){ var r = crossValidate(samples, st, cands[i], folds); results.push(r); return r; },
      finish: function(){
        /* THE ONE-STANDARD-ERROR RULE.
           Cross-validation measures how well a model INTERPOLATES - new
           targets, but the same posture. It cannot see how a model
           behaves when the person shifts in their seat, and that is
           exactly where flexible models fall apart: in simulation the
           quadratic family won at the calibration pose and then did twice
           as badly as the linear one after a 2.5cm move.
           So the lowest score does not automatically win. Every score
           carries its own uncertainty (the spread across folds); any
           model statistically tied with the best is treated as just as
           good, and among those the SIMPLEST is chosen. A standard rule
           from statistical learning, and the reason it exists is this
           exact situation. */
        var order = {}; cands.forEach(function(c, i){ order[c.name] = i; });
        results.sort(function(a, b){ return a.cvErr - b.cvErr; });
        var top = results[0], bar = top.cvErr + top.cvSE;
        var best = results.filter(function(r){ return r.cvErr <= bar; })
                          .sort(function(a, b){ return order[a.name] - order[b.name]; })[0] || top;
        // Fit on everything, then refit once without gross outliers - a
        // blink the gate missed, a glance away, a catch-up saccade during a
        // sweep. The cut is relative to this calibration's own typical
        // error, so a noisy session is not stripped bare and a clean one
        // still loses its genuine mistakes.
        var m = fitFixed(samples, st, best.spec, best.lambdaX, best.lambdaY);
        var xb = new Float64Array(m.p), errs = [];
        samples.forEach(function(s){
          m.basis.fill(s.f, xb);
          errs.push(Math.hypot(m.ix + dot(m.bx, xb, m.p) - s.x, m.iy + dot(m.by, xb, m.p) - s.y));
        });
        var sorted = errs.slice().sort(function(a, b){ return a-b; });
        var med = sorted[Math.floor(sorted.length/2)] || 0;
        var cut = Math.max(3.0 * 1.4826 * med, opts.minCutPx || 60);
        var kept = samples.filter(function(s, i){ return errs[i] <= cut; });
        var dropped = samples.length - kept.length;
        if(kept.length > samples.length*0.6 && dropped > 0) m = fitFixed(kept, st, best.spec, best.lambdaX, best.lambdaY);
        return hydrate({
          version: 2,
          spec: best.spec,
          stats: st,
          bx: Array.from(m.bx), by: Array.from(m.by), ix: m.ix, iy: m.iy,
          lambdaX: best.lambdaX, lambdaY: best.lambdaY,
          cv: results.map(function(r){ return { name:r.name, cvErr:r.cvErr, cvSE:r.cvSE, cvErrX:r.cvErrX, cvErrY:r.cvErrY, p:r.p }; }),
          chosen: best.name,
          lowestScore: top.name,
          nTrain: kept.length,
          nDropped: dropped,
          outlierCutPx: cut
        });
      }
    };
  }
  function fitModel(rawSamples, opts){
    var plan = planFit(rawSamples, opts);
    for(var i=0; i<plan.count; i++) plan.step(i);
    return plan.finish();
  }

  /* A saved model is plain JSON. Hydrating rebuilds the basis - including
     regenerating the random features from their seed - and attaches a fast
     predict(). */
  function hydrate(model){
    var basis = makeBasis(model.spec, model.stats);
    var bx = Float64Array.from(model.bx), by = Float64Array.from(model.by), p = basis.p;
    var buf = new Float64Array(p);
    Object.defineProperty(model, 'predict', { enumerable:false, configurable:true, value: function(f){
      basis.fill(f, buf);
      return [model.ix + dot(bx, buf, p), model.iy + dot(by, buf, p)];
    }});
    return model;
  }
  function serializeModel(model){
    var r = function(v){ return Math.round(v*1e6)/1e6; };
    var o = JSON.parse(JSON.stringify(model));
    o.bx = o.bx.map(r); o.by = o.by.map(r);
    o.stats.linMean = o.stats.linMean.map(r); o.stats.linStd = o.stats.linStd.map(r);
    o.stats.coreMean = o.stats.coreMean.map(r); o.stats.coreStd = o.stats.coreStd.map(r);
    ['linLo','linHi','coreLo','coreHi'].forEach(function(k){ if(o.stats[k]) o.stats[k] = o.stats[k].map(r); });
    return o;
  }
  function deserializeModel(o){
    if(!o || !o.spec || !o.stats || !o.bx) return null;
    try{ return hydrate(JSON.parse(JSON.stringify(o))); }catch(e){ return null; }
  }

  /* ======================================================================
     SMOOTH-PURSUIT LAG
     When the eye follows a moving target it trails behind it. Labelling a
     sweep frame with where the target is NOW would teach the model a
     consistent error in the direction of travel. The lag is not assumed -
     it varies by person and by how predictable the motion is - it is
     measured: a provisional model, fitted on the fixation targets alone,
     predicts the sweep frames, and the lag that best lines those
     predictions up with the target's recorded path is the one used.
     ====================================================================== */
  function trajAt(path, t){
    var pts = path.pts;
    if(!pts.length) return null;
    if(t <= pts[0][0]) return [pts[0][1], pts[0][2]];
    var last = pts[pts.length-1];
    if(t >= last[0]) return [last[1], last[2]];
    var lo = 0, hi = pts.length-1;
    while(hi - lo > 1){ var m = (lo+hi) >> 1; if(pts[m][0] <= t) lo = m; else hi = m; }
    var a = pts[lo], b = pts[hi], u = (t - a[0]) / ((b[0] - a[0]) || 1);
    return [a[1] + (b[1]-a[1])*u, a[2] + (b[2]-a[2])*u];
  }
  function estimatePursuitLag(model, pursuitFrames, paths, maxLagMs){
    maxLagMs = maxLagMs || 300;
    if(!pursuitFrames.length) return { lagMs: 0, table: [] };
    var preds = pursuitFrames.map(function(fr){ return model.predict(fr.f); });
    var best = 0, bestErr = Infinity, table = [];
    for(var lag=0; lag<=maxLagMs; lag+=17){
      var errs = [];
      for(var i=0; i<pursuitFrames.length; i++){
        var tp = trajAt(paths[pursuitFrames[i].path], pursuitFrames[i].t - lag);
        if(tp) errs.push(Math.hypot(preds[i][0]-tp[0], preds[i][1]-tp[1]));
      }
      errs.sort(function(a, b){ return a-b; });
      var med = errs.length ? errs[Math.floor(errs.length/2)] : Infinity;
      table.push([lag, med]);
      if(med < bestErr){ bestErr = med; best = lag; }
    }
    return { lagMs: best, table: table };
  }

  /* ======================================================================
     FIXATION FILTER
     Eyes do not move smoothly. They hold still (fixations, 200-600ms) and
     then jump (saccades, 20-80ms). A plain low-pass filter forces a choice
     between steady-but-laggy and responsive-but-jittery. This filter does
     not choose, because it knows which of the two is happening:

       inside a fixation   samples are averaged with a ~180ms time
                           constant - noise falls by roughly two thirds
       on a saccade        once two or three consecutive samples agree on
                           a new location well outside the noise band, the
                           output jumps straight there - no glide

     A single wild sample is held rather than followed, because it cannot
     find agreement from its neighbours. The noise band is not a guess: it
     is set from this person's own measured precision at validation.
     ====================================================================== */
  /* Two in-fixation estimators, chosen by `mode`:

       'window'  the mean of every sample since the fixation began, up to
                 ~0.7s. Noise falls with the square root of the sample
                 count, so the longer someone holds still the steadier the
                 point gets - exactly the shape of a dwell selection, where
                 what matters is where the cursor is at the END of a
                 700ms hold. This is the default.
       'ema'     an exponential moving average. Plateaus instead of
                 improving with time, but follows slow drift faster.

     Either way, a sustained shift to a nearby spot that never quite
     clears the saccade threshold is caught by a "drift release": when the
     last few samples consistently sit well away from the current
     estimate, the old samples are dropped and the estimate restarts from
     the new ones. */
  function FixationFilter(opts){
    opts = opts || {};
    this.mode = opts.mode || 'window';
    this.tau = opts.tauSec || 0.18;
    this.thresh = opts.threshPx || 90;
    this.maxN = opts.maxN || 22;
    this.reset();
  }
  FixationFilter.prototype.reset = function(){
    this.x = null; this.y = null; this.t = 0; this.pend = [];
    this.win = []; this.sx = 0; this.sy = 0;
  };
  FixationFilter.prototype._restart = function(pts){
    this.win = pts.slice(); this.sx = 0; this.sy = 0;
    for(var i=0; i<this.win.length; i++){ this.sx += this.win[i][0]; this.sy += this.win[i][1]; }
    this.x = this.sx/this.win.length; this.y = this.sy/this.win.length;
  };
  FixationFilter.prototype.push = function(x, y, t){
    if(this.x === null){ this.t = t; this._restart([[x, y]]); return { x:x, y:y, jump:true }; }
    var dt = Math.max(0.001, (t - this.t)/1000); this.t = t;
    var d = Math.hypot(x - this.x, y - this.y);
    if(d <= this.thresh){
      this.pend.length = 0;
      if(this.mode === 'window'){
        this.win.push([x, y]); this.sx += x; this.sy += y;
        if(this.win.length > this.maxN){ var o = this.win.shift(); this.sx -= o[0]; this.sy -= o[1]; }
        // drift release: the newest few agree with each other and all sit
        // well off the running mean -> the person has moved, restart
        var k = 5, n = this.win.length;
        if(n >= k + 4){
          var mx = 0, my = 0, i;
          for(i=n-k; i<n; i++){ mx += this.win[i][0]; my += this.win[i][1]; }
          mx /= k; my /= k;
          var off = Math.hypot(mx - this.sx/n, my - this.sy/n);
          if(off > 0.55*this.thresh){
            var allOff = true;
            for(i=n-k; i<n; i++) if(Math.hypot(this.win[i][0] - this.sx/n, this.win[i][1] - this.sy/n) < 0.3*this.thresh){ allOff = false; break; }
            if(allOff){ this._restart(this.win.slice(n-k)); return { x:this.x, y:this.y, jump:false }; }
          }
        }
        this.x = this.sx/this.win.length; this.y = this.sy/this.win.length;
        return { x:this.x, y:this.y, jump:false };
      }
      var a = 1 - Math.exp(-dt/this.tau);
      // A sample near the edge of the band pulls harder than one dead on
      // target, so slow drift and small corrective movements are followed
      // without letting centre-of-band jitter through.
      var r = d / this.thresh;
      a = Math.min(1, a * (1 + 1.6*r*r));
      this.x += (x - this.x)*a; this.y += (y - this.y)*a;
      return { x:this.x, y:this.y, jump:false };
    }
    this.pend.push([x, y]);
    if(this.pend.length > 4) this.pend.shift();
    var need = d > 2.5*this.thresh ? 2 : 3;
    if(this.pend.length >= need){
      var tail = this.pend.slice(-need), mx = 0, my = 0, i;
      for(i=0; i<need; i++){ mx += tail[i][0]; my += tail[i][1]; }
      mx /= need; my /= need;
      var spread = 0;
      for(i=0; i<need; i++) spread = Math.max(spread, Math.hypot(tail[i][0]-mx, tail[i][1]-my));
      if(spread <= this.thresh){
        // The confirming samples seed the new fixation's window, so the
        // estimate starts from three samples of evidence rather than one.
        this._restart(tail); this.pend.length = 0;
        return { x:this.x, y:this.y, jump:true };
      }
    }
    return { x:this.x, y:this.y, jump:false };
  };

  /* ======================================================================
     DRIFT CORRECTION FROM CONFIRMED KEY PRESSES
     Calibration is a snapshot. Over a session people slump, lean, and the
     light changes, and a fixed model drifts. But every key the person
     selects and does NOT take back is a free new calibration point: they
     were looking at that key. Each confirmed selection stores the gap
     between where the model thought they were looking and the key's
     centre; any new prediction is nudged by a distance- and age-weighted
     average of nearby gaps. A prior term keeps one selection from moving
     much, while many consistent ones move it decisively.
     ====================================================================== */
  function DriftCorrector(opts){
    opts = opts || {};
    this.bw = opts.bandwidthPx || 420;
    this.tau = opts.tauMs || 12*60*1000;
    this.prior = opts.prior != null ? opts.prior : 0.9;
    this.maxPx = opts.maxPx || 150;
    this.cap = opts.cap || 90;
    this.pairs = [];
  }
  DriftCorrector.prototype.add = function(mx, my, tx, ty, t){
    var rx = tx - mx, ry = ty - my;
    // A gap larger than this almost certainly means the person was not
    // looking at the key centre after all; better to learn nothing.
    if(Math.hypot(rx, ry) > this.maxPx*1.6) return false;
    this.pairs.push({ mx:mx, my:my, rx:rx, ry:ry, t:t });
    if(this.pairs.length > this.cap) this.pairs.shift();
    return true;
  };
  DriftCorrector.prototype.offset = function(x, y, t){
    var sw = 0, sx = 0, sy = 0, k2 = 2*this.bw*this.bw;
    for(var i=0; i<this.pairs.length; i++){
      var p = this.pairs[i];
      var dx = x - p.mx, dy = y - p.my;
      var w = Math.exp(-(dx*dx + dy*dy)/k2) * Math.exp(-(t - p.t)/this.tau);
      sw += w; sx += w*p.rx; sy += w*p.ry;
    }
    var ox = sx/(sw + this.prior), oy = sy/(sw + this.prior);
    var m = Math.hypot(ox, oy);
    if(m > this.maxPx){ ox *= this.maxPx/m; oy *= this.maxPx/m; }
    return [ox, oy];
  };
  DriftCorrector.prototype.clear = function(){ this.pairs = []; };

  /* ======================================================================
     BLINK DETECTION
     Needed twice over. For accuracy: while the lids are closing the iris
     landmarks are guesses, and feeding those frames to the filter would
     drag the gaze downward on every blink. And for input: a deliberate
     long blink is the most natural "click" an eye-gaze user has.

     Natural blinks last roughly 100-300ms; a deliberate one is held
     noticeably longer. The open-eye baseline is learned per person
     (people with narrower eyes rest at a higher blink score), so the
     thresholds sit relative to this person's own resting level rather
     than at fixed numbers.
     ====================================================================== */
  function BlinkDetector(opts){
    opts = opts || {};
    this.minMs = opts.minMs || 380;
    this.maxMs = opts.maxMs || 1600;
    this.buf = []; this.n = 0; this.base = 0.12;
    this.closed = false; this.t0 = 0; this.lastOpenT = -1e9;
    this.closure = 0; this.partial = false;
  }
  BlinkDetector.prototype.update = function(bl, br, t){
    var c = ((bl || 0) + (br || 0)) / 2;
    this.buf.push(c); if(this.buf.length > 300) this.buf.shift();
    if(++this.n % 20 === 0 && this.buf.length >= 30){
      var s = this.buf.slice().sort(function(a, b){ return a-b; });
      this.base = Math.min(0.5, s[Math.floor(s.length*0.2)]);
    }
    var closeThr = this.base + 0.45*(1 - this.base);
    var openThr = this.base + 0.22*(1 - this.base);
    var ev = null;
    if(!this.closed && c >= closeThr){ this.closed = true; this.t0 = t; }
    else if(this.closed && c <= openThr){
      this.closed = false; this.lastOpenT = t;
      var dur = t - this.t0;
      ev = { type: (dur >= this.minMs && dur <= this.maxMs) ? 'deliberate' : 'natural', ms: dur, t0: this.t0 };
    }
    this.closure = c;
    this.partial = c > openThr;
    return ev;
  };
  // Usable for gaze: eyes open, not mid-blink, and a couple of frames clear
  // of the last blink, while the lids are still settling.
  BlinkDetector.prototype.usable = function(t){
    return !this.closed && !this.partial && (t - this.lastOpenT) > 90;
  };

  /* ======================================================================
     ACCURACY AND PRECISION
     The two numbers eye-tracking research reports, and the two numbers
     that decide whether a keyboard is usable:

       accuracy   how far the AVERAGE estimate lands from the target
                  (systematic error - what calibration fixes)
       precision  how much the estimate scatters around its own average
                  (noise - what filtering fixes)

     Degrees of visual angle are the field's standard unit, because they
     do not depend on screen size. They need the screen's pixel density and
     the viewing distance; without a measured density this reports them as
     approximate.
     ====================================================================== */
  function accuracyStats(records, geo){
    geo = geo || {};
    var per = [], errs = [], sds2 = [];
    records.forEach(function(r){
      if(!r.pts || r.pts.length < 3) return;
      var mx = 0, my = 0;
      r.pts.forEach(function(p){ mx += p[0]; my += p[1]; });
      mx /= r.pts.length; my /= r.pts.length;
      var v = 0;
      r.pts.forEach(function(p){ v += (p[0]-mx)*(p[0]-mx) + (p[1]-my)*(p[1]-my); });
      var sd = Math.sqrt(v / r.pts.length);
      var e = Math.hypot(mx - r.tx, my - r.ty);
      per.push({ tx:r.tx, ty:r.ty, mx:mx, my:my, err:e, sd:sd, n:r.pts.length });
      errs.push(e); sds2.push(sd*sd);
    });
    if(!per.length) return null;
    var acc = errs.reduce(function(a, b){ return a+b; }, 0) / errs.length;
    var prec = Math.sqrt(sds2.reduce(function(a, b){ return a+b; }, 0) / sds2.length);
    var sorted = errs.slice().sort(function(a, b){ return a-b; });
    var toDeg = function(pxv){
      if(!geo.pxPerCm || !geo.distCm) return null;
      return Math.atan2(pxv / geo.pxPerCm, geo.distCm) * 180 / Math.PI;
    };
    return {
      points: per,
      accPx: acc, precPx: prec,
      medianPx: sorted[Math.floor(sorted.length/2)],
      worstPx: sorted[sorted.length-1],
      accDeg: toDeg(acc), precDeg: toDeg(prec),
      degMeasured: !!geo.measured
    };
  }

  /* ======================================================================
     QUICK TUNE-UP
     A full calibration captures how this person's eyes map to the screen;
     a new session mostly changes where they are sitting. Rather than redo
     six minutes of targets, a short tune-up fits a six-parameter affine
     correction - shift, scale and shear - on top of the saved model,
     pulled toward "no change" so nine targets cannot overcorrect it.
     ====================================================================== */
  function fitAffine(pairs, Wd, Hd, strength){
    // pairs: [{px,py,tx,ty}] in pixels; returns [ax,bx,cx, ay,by,cy] acting on pixels.
    var lam = strength != null ? strength : 2.0;
    var sol = [];
    for(var axis=0; axis<2; axis++){
      var A = new Float64Array(9), b = new Float64Array(3);
      pairs.forEach(function(p){
        var u = p.px/Wd, v = p.py/Hd, t = axis === 0 ? p.tx/Wd : p.ty/Hd;
        var row = [u, v, 1];
        for(var i=0; i<3; i++){ for(var j=0; j<3; j++) A[i*3+j] += row[i]*row[j]; b[i] += row[i]*t; }
      });
      var prior = axis === 0 ? [1, 0, 0] : [0, 1, 0];
      for(var d=0; d<3; d++){ A[d*3+d] += lam; b[d] += lam*prior[d]; }
      cholSolveInPlace(A, 3, b, 1);
      sol.push(b[0], b[1], b[2]);
    }
    return { m: sol, W: Wd, H: Hd };
  }
  function applyAffine(aff, x, y){
    if(!aff) return [x, y];
    var u = x/aff.W, v = y/aff.H, m = aff.m;
    return [(m[0]*u + m[1]*v + m[2]) * aff.W, (m[3]*u + m[4]*v + m[5]) * aff.H];
  }
  function fitShift(pairs, Wd, Hd){
    var dx = 0, dy = 0;
    pairs.forEach(function(p){ dx += p.tx - p.px; dy += p.ty - p.py; });
    dx /= pairs.length; dy /= pairs.length;
    return { m: [1, 0, dx/Wd, 0, 1, dy/Hd], W: Wd, H: Hd };
  }
  /* Choose the tune-up's correction by how well it predicts a target it
     was NOT fitted on. Each of the nine targets is held out in turn; a
     correction earns its place only if it improves on leaving the model
     alone. In simulation a six-parameter correction fitted blindly made
     an already-good calibration worse about half the time - nine noisy
     targets were enough to measure a shift but sometimes not enough to
     pin down a shear. Ties go to the simpler correction. */
  function fitTuneUp(pairs, Wd, Hd){
    if(pairs.length < 4) return { kind:'none', aff:null, errs:{} };
    var errOf = function(fit){
      var e = 0;
      for(var i=0; i<pairs.length; i++){
        var rest = pairs.filter(function(_, j){ return j !== i; });
        var a = fit ? fit(rest) : null;
        var q = applyAffine(a, pairs[i].px, pairs[i].py);
        e += Math.hypot(q[0] - pairs[i].tx, q[1] - pairs[i].ty);
      }
      return e / pairs.length;
    };
    var opts = [
      { kind:'none',   fit: null },
      { kind:'shift',  fit: function(ps){ return fitShift(ps, Wd, Hd); } },
      { kind:'affine', fit: function(ps){ return fitAffine(ps, Wd, Hd, 2.0); } }
    ];
    var errs = {};
    opts.forEach(function(o){ o.err = errOf(o.fit); errs[o.kind] = o.err; });
    var best = opts[0];
    // A more complex correction must beat the simpler one by 8% to be
    // used. Below that, the difference is inside the noise of a dozen
    // targets and the simpler choice is the safer bet.
    opts.forEach(function(o){ if(o.err < best.err*0.92) best = o; });
    return { kind: best.kind, aff: best.fit ? best.fit(pairs) : null, errs: errs };
  }

  /* ======================================================================
     CALIBRATION SEQUENCER
     The calibration as a timeline: which target is on screen, when it is
     recording, what the instructions say - and the bookkeeping of every
     sample. It knows nothing about the DOM. The browser calls step() on
     every animation frame and every camera frame and draws whatever state
     comes back; the test suite calls the same step() with a synthetic face.
     Same code, same timing, both places.

     Every phase exists to fix a specific source of error:

       grid     41 fixation targets in random order. Random rather than a
                tidy sweep, so slow drift during the session is spread
                across the screen instead of piling up along one edge.
                Recording waits out saccade latency and the eye's
                post-saccade settle before it starts.
       pursuit  the dot glides, and the eye follows. Dense coverage fast -
                every frame is a labelled point - including the edges and
                corners a grid cannot densely fill. The eye's lag behind
                the dot is measured afterwards, not assumed.
       head     the dot holds still while the head moves. The ONLY phase
                that teaches the model that head movement is not eye
                movement, and the simulation shows it roughly halving the
                error after someone shifts in their seat.
       valid    nine new targets, never used for training. The accuracy
                reported at the end is measured here, on data the model has
                never seen - not on the data it was fitted to.
     ====================================================================== */
  var FIX = { ringMs: 450, settleMs: 560, needMs: 950, maxMs: 1850 };

  function gridFractions(cols, rows, m){
    var out = [];
    for(var r=0; r<rows; r++) for(var c=0; c<cols; c++)
      out.push([m + (1-2*m)*c/(cols-1), m + (1-2*m)*r/(rows-1)]);
    return out;
  }
  function shuffled(rng, a){
    a = a.slice();
    for(var i=a.length-1; i>0; i--){ var j = Math.floor(rng()*(i+1)); var t = a[i]; a[i] = a[j]; a[j] = t; }
    return a;
  }
  // Twelve validation targets, placed between the training grid's points
  // so the reported accuracy includes the model's ability to interpolate.
  var VALID_FRACTIONS = [];
  [0.21, 0.53, 0.83].forEach(function(fy){ [0.11, 0.37, 0.63, 0.89].forEach(function(fx){ VALID_FRACTIONS.push([fx, fy]); }); });
  // The head-motion phase: four movements per target, three seconds each.
  var HEAD_MOVES = ['side', 'nod', 'lean', 'height', 'depth'];
  var HEAD_MOVE_MS = 3000, HEAD_SETTLE_MS = 500;

  function buildPaths(W, H, speedScale){
    var m = 0.07, speed = 0.36*(speedScale || 1)*W/1000, paths = [];
    var line = function(a, b){
      var len = Math.hypot(b[0]-a[0], b[1]-a[1]), dur = len/speed;
      return { dur: dur, pos: function(u){ return [a[0] + (b[0]-a[0])*u, a[1] + (b[1]-a[1])*u]; } };
    };
    var r, c;
    for(r=0; r<5; r++){ var y = (m + (1-2*m)*r/4)*H; paths.push(r%2 ? line([(1-m)*W, y], [m*W, y]) : line([m*W, y], [(1-m)*W, y])); }
    for(c=0; c<5; c++){ var x = (m + (1-2*m)*c/4)*W; paths.push(c%2 ? line([x, (1-m)*H], [x, m*H]) : line([x, m*H], [x, (1-m)*H])); }
    paths.push(line([m*W, m*H], [(1-m)*W, (1-m)*H]));
    paths.push(line([(1-m)*W, m*H], [m*W, (1-m)*H]));
    // a big ellipse, twice round, starting near a corner
    var ax = 0.43*W, ay = 0.41*H, circ = 2*Math.PI*Math.sqrt((ax*ax + ay*ay)/2);
    paths.push({ dur: 2*circ/speed, pos: function(u){ var th = -2.4 + u*4*Math.PI; return [W/2 + ax*Math.cos(th), H/2 + ay*Math.sin(th)]; } });
    // a 3:2 Lissajous figure - crosses the middle at every angle
    paths.push({ dur: 9000, pos: function(u){ var th = u*2*Math.PI; return [W/2 + 0.43*W*Math.sin(3*th), H/2 + 0.41*H*Math.sin(2*th)]; } });
    return paths;
  }

  function Sequencer(opts){
    var W = opts.W, H = opts.H, mode = opts.mode || 'full';
    this.W = W; this.H = H; this.mode = mode;
    this.getGaze = opts.getGaze || null;
    var rng = mulberry32(opts.seed || 12345);
    var steps = [];
    var intro = function(ms, title, text){ steps.push({ kind:'intro', ms:ms, title:title, text:text }); };
    var fixes = function(fracs, dest){
      fracs.forEach(function(p, i){ steps.push({ kind:'fix', x:p[0]*W, y:p[1]*H, gid: dest + i, dest: dest }); });
    };
    if(mode === 'full'){
      intro(3400, 'Look at each dot', 'Keep your eyes on the dot until it jumps somewhere new. Sit comfortably, keep your head roughly still, and blink whenever you like.');
      fixes(shuffled(rng, gridFractions(6,6,0.06).concat(gridFractions(5,5,0.15))), 'grid');
      intro(3000, 'Now follow it', 'The dot will start gliding around the screen. Follow it smoothly with your eyes.');
      // Two passes at different speeds. Pursuit lag grows with target
      // speed, so two speeds make the lag estimate - and the labels that
      // depend on it - harder to fool.
      var fast = buildPaths(W, H, 1), slow = buildPaths(W, H, 0.62).slice(0, 10);
      var allPaths = fast.concat(slow);
      allPaths.forEach(function(p, k){ steps.push({ kind:'path', k:k, hold:650, dur:p.dur, def:p }); });
      intro(4400, 'Move your head, not your eyes', 'Keep looking at the dot while you slowly move your head the way it asks: turn, nod, lean sideways, sit up and slump, lean in and out. Only as far as is comfortable - small movements still help.');
      [[0.5,0.5],[0.22,0.22],[0.78,0.22],[0.22,0.78],[0.78,0.78],[0.5,0.12],[0.5,0.88]].forEach(function(p, j){
        steps.push({ kind:'head', x:p[0]*W, y:p[1]*H, j:j, ms: HEAD_SETTLE_MS + HEAD_MOVES.length*HEAD_MOVE_MS });
      });
      intro(2800, 'Last part', 'A few more dots. These are never used for learning - they measure how accurate the result really is.');
      fixes(VALID_FRACTIONS, 'valid');
    }else if(mode === 'tune'){
      intro(2600, 'Quick tune-up', 'Look at each dot until it moves on. This adjusts your saved calibration to where you are sitting now.');
      fixes(shuffled(rng, gridFractions(4,3,0.12)), 'tune');
    }else if(mode === 'measure'){
      intro(2600, 'Measuring accuracy', 'Look at each dot until it moves on. Nothing is being learned - this only measures.');
      fixes(VALID_FRACTIONS, 'measure');
    }else if(mode === 'improve'){
      intro(2400, 'Improving weak spots', 'A few extra dots where accuracy was lowest.');
      fixes(opts.extraPoints || [], 'improve');
    }
    this.steps = steps;
    this.i = -1; this.t0 = 0; this.lastFrameT = 0;
    this.done = false;
    // collected
    this.samples = [];        // training samples (grid/head/tune/improve)
    this.pursuit = [];        // pursuit frames, labelled later
    this.paths = [];          // per path: { pts:[[t,x,y],...] }
    this.valid = [];          // { tx, ty, pts:[f,...] }
    this.measure = [];        // { tx, ty, pts:[[x,y],...] }
    this.tune = [];           // { tx, ty, pts:[f,...] }
    this.cur = null;
    this.headCov = null;
    var total = 0;
    steps.forEach(function(s){ total += s.kind === 'intro' ? s.ms : s.kind === 'fix' ? 1500 : s.kind === 'path' ? s.hold + s.dur : s.ms; });
    this.totalMs = total; this.elapsedPlanned = 0;
  }
  Sequencer.prototype._begin = function(t){
    this.i++;
    if(this.i >= this.steps.length){ this.done = true; this.cur = null; return; }
    var s = this.steps[this.i];
    this.t0 = t; this.usableMs = 0; this.cur = s;
    if(s.kind === 'fix'){
      s.rec = { tx: s.x, ty: s.y, pts: [] };
      if(s.dest === 'valid') this.valid.push(s.rec);
      else if(s.dest === 'tune') this.tune.push(s.rec);
      else if(s.dest === 'measure') this.measure.push(s.rec);
    }else if(s.kind === 'path'){
      // Sample the analytic path into a timestamped track the lag
      // estimator can interpolate, anchored to this step's real start.
      var pts = [], hold = s.hold, dur = s.dur, def = s.def;
      for(var ms=0; ms<=hold+dur+20; ms+=10){
        var u = ms < hold ? 0 : Math.min(1, (ms-hold)/dur);
        var p = def.pos(u); pts.push([t+ms, p[0], p[1]]);
      }
      s.pathIndex = this.paths.length;
      this.paths.push({ pts: pts });
    }else if(s.kind === 'head'){
      this.headCov = {};
      HEAD_MOVES.forEach(function(m){ this.headCov[m] = { min: Infinity, max: -Infinity }; }, this);
    }
  };
  // Which pose number each head movement should sweep, and how big a sweep
  // counts as "done" - so the on-screen meter can say "a little more".
  var HEAD_MEASURE = {
    side:  { of: function(q){ return q.yaw; },   full: 0.30 },
    nod:   { of: function(q){ return q.pitch; }, full: 0.20 },
    lean:  { of: function(q){ return q.cx; },    full: 0.10 },
    height:{ of: function(q){ return q.cy; },    full: 0.07 },
    depth: { of: function(q){ return q.iodPx; }, full: null }   // relative: 15% of resting size
  };
  Sequencer.prototype._planned = function(s){
    return s.kind === 'intro' ? s.ms : s.kind === 'fix' ? 1500 : s.kind === 'path' ? s.hold + s.dur : s.ms;
  };
  /* Advance to time t (ms). `frame` is { f, q, usable } for a camera frame,
     or null for a render-only tick. Returns the state to draw. */
  Sequencer.prototype.step = function(t, frame){
    if(this.done) return { phase:'done', progress:1 };
    if(this.i < 0) this._begin(t);
    var s = this.cur, tr = t - this.t0, finished = false;
    var frameDt = 0;
    if(frame){ frameDt = this.lastFrameT ? Math.min(70, t - this.lastFrameT) : 33; this.lastFrameT = t; }

    if(s.kind === 'intro'){
      if(tr >= s.ms) finished = true;
    }else if(s.kind === 'fix'){
      var recording = tr >= FIX.settleMs;
      if(this.mode === 'measure'){
        // Measuring some other engine's output: sample whatever it reports,
        // on every tick, for a fixed window. Nothing here is learned.
        if(recording && this.getGaze){
          var g = this.getGaze();
          if(g && isFinite(g[0]) && isFinite(g[1])) s.rec.pts.push([g[0], g[1]]);
        }
        if(tr >= FIX.settleMs + FIX.needMs) finished = true;
      }else{
        if(recording && frame && frame.usable && frame.f){
          // Time is counted in USABLE frames, so a blink mid-recording
          // extends the target rather than leaving it short of data.
          this.usableMs += frameDt;
          if(s.dest === 'grid' || s.dest === 'improve') this.samples.push({ f: frame.f, x: s.x, y: s.y, g: s.gid, wg: s.gid, phase: 'grid', t: t });
          else s.rec.pts.push(frame.f);
        }
        if((recording && this.usableMs >= FIX.needMs) || tr >= FIX.maxMs) finished = true;
      }
    }else if(s.kind === 'path'){
      if(frame && frame.usable && frame.f && tr >= s.hold + 200 && tr < s.hold + s.dur){
        var segMs = tr - s.hold;
        this.pursuit.push({ f: frame.f, t: t, path: s.pathIndex, seg: s.k, ms: segMs });
      }
      if(tr >= s.hold + s.dur) finished = true;
    }else if(s.kind === 'head'){
      var mv = headMoveAt(tr);
      if(frame && frame.q && mv){
        var cov = this.headCov[mv], val = HEAD_MEASURE[mv].of(frame.q);
        if(isFinite(val)){ cov.min = Math.min(cov.min, val); cov.max = Math.max(cov.max, val); }
      }
      if(frame && frame.usable && frame.f && tr >= HEAD_SETTLE_MS){
        this.samples.push({ f: frame.f, x: s.x, y: s.y, g: 'head'+s.j, wg: 'head'+s.j+'_'+Math.floor(tr/500), phase:'head', t: t });
      }
      if(tr >= s.ms) finished = true;
    }
    if(finished){
      this.elapsedPlanned += this._planned(s);
      this._begin(t);
      if(this.done) return { phase:'done', progress:1 };
      return this.step(t, null);
    }
    return this._view(s, tr);
  };
  Sequencer.prototype._view = function(s, tr){
    var progress = Math.min(1, (this.elapsedPlanned + Math.min(tr, this._planned(s))) / this.totalMs);
    if(s.kind === 'intro') return { phase:'intro', title:s.title, text:s.text, progress:progress, remain: Math.max(0, s.ms - tr) };
    if(s.kind === 'fix'){
      var a = Math.min(1, tr / FIX.ringMs);
      return { phase:'fix', progress:progress, dest:s.dest,
               target:{ x:s.x, y:s.y, ring: 1 - a, recording: tr >= FIX.settleMs } };
    }
    if(s.kind === 'path'){
      var u = tr < s.hold ? 0 : Math.min(1, (tr - s.hold)/s.dur);
      var p = s.def.pos(u);
      return { phase:'path', progress:progress, target:{ x:p[0], y:p[1], ring: tr < s.hold ? Math.max(0, 1 - tr/FIX.ringMs) : 0, recording: tr >= s.hold + 200 } };
    }
    var mv = headMoveAt(tr) || HEAD_MOVES[0];
    var cov = this.headCov[mv], range = isFinite(cov.max) ? cov.max - cov.min : 0;
    var full = HEAD_MEASURE[mv].full;
    var amount = full ? range / full : (isFinite(cov.max) && cov.max > 0 ? range / (0.15*cov.max) : 0);
    var moveT = Math.max(0, tr - HEAD_SETTLE_MS) % HEAD_MOVE_MS;
    return { phase:'head', progress:progress,
             target:{ x:s.x, y:s.y, ring: Math.max(0, 1 - tr/FIX.ringMs), recording: tr >= HEAD_SETTLE_MS },
             prompt: mv, promptT: moveT / HEAD_MOVE_MS,
             coverage: Math.min(1, amount) };
  };
  function headMoveAt(tr){
    if(tr < HEAD_SETTLE_MS) return null;
    var k = Math.floor((tr - HEAD_SETTLE_MS) / HEAD_MOVE_MS);
    return HEAD_MOVES[Math.min(HEAD_MOVES.length - 1, k)];
  }

  /* Turn a finished full session into a training set: measure the pursuit
     lag with a provisional model, then label every sweep frame with where
     the dot was that long ago. */
  function sessionTrainingSet(seq){
    var samples = seq.samples.slice();
    var lag = { lagMs: 0, table: [] };
    if(seq.pursuit.length && samples.length > 40){
      var prov = fitModel(samples, { candidates: [CANDIDATES[0]] });
      lag = estimatePursuitLag(prov, seq.pursuit, seq.paths, 300);
    }
    seq.pursuit.forEach(function(fr){
      var tp = trajAt(seq.paths[fr.path], fr.t - lag.lagMs);
      if(tp) samples.push({ f: fr.f, x: tp[0], y: tp[1],
        g: 'p'+fr.seg+'_'+Math.floor(fr.ms/1500), wg: 'p'+fr.seg+'_'+Math.floor(fr.ms/500), phase:'pursuit' });
    });
    return { samples: samples, lag: lag };
  }
  function validationStats(model, records, geo, transform){
    var ev = records.map(function(r){
      return { tx: r.tx, ty: r.ty, pts: r.pts.map(function(f){
        var p = model.predict(f); return transform ? transform(p) : p;
      }) };
    });
    return accuracyStats(ev, geo);
  }

  return {
    IDX: IDX, FEATURE_NAMES: FEATURE_NAMES, CORE_NAMES: CORE_NAMES, NF: NF,
    Sequencer: Sequencer, sessionTrainingSet: sessionTrainingSet, validationStats: validationStats,
    FIX_TIMING: FIX, VALID_FRACTIONS: VALID_FRACTIONS,
    CANDIDATES: CANDIDATES, LAMBDA_REL: LAMBDA_REL, PHASE_WEIGHT: PHASE_WEIGHT,
    extractFeatures: extractFeatures, matrixPose: matrixPose, coreOf: coreOf,
    planFit: planFit, fitModel: fitModel, hydrate: hydrate,
    serializeModel: serializeModel, deserializeModel: deserializeModel,
    trajAt: trajAt, estimatePursuitLag: estimatePursuitLag,
    FixationFilter: FixationFilter, DriftCorrector: DriftCorrector, BlinkDetector: BlinkDetector,
    accuracyStats: accuracyStats, fitAffine: fitAffine, applyAffine: applyAffine, fitTuneUp: fitTuneUp,
    // exposed for the test suite
    _cholSolveInPlace: cholSolveInPlace, _makeBasis: makeBasis, _featureStats: featureStats,
    _prepareSamples: prepareSamples, _mulberry32: mulberry32, _gauss: gauss
  };
});
