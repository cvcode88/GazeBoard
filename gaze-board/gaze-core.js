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
     + the camera's own pixels around the eyes
        -> measureIrises()        each iris edge, found to a fraction of a pixel
        -> applyGuard()           each eye checked against the other
        -> model.predict()        a raw screen point, from a blend of fitted regressions
        -> DriftCorrector         self-correction from what gets typed
        -> FixationFilter         steady during fixations, instant on saccades
        -> the keyboard

   and once, at the end of calibration:

     calibration samples -> fitGuard() -> cleaning -> fitModel() -> model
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
        bs: bs,                              // every blendshape by name - the app's face gestures read these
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
     THE HEAD, MEASURED FROM 327 POINTS AT ONCE
     An eye position is only as good as whatever it is measured against.
     The eye corners are four points; this fits a whole face shape - every
     landmark that does not move with the lids, mouth or jaw - to the frame
     (shift, size and roll, by least squares) and reads where the eyes'
     resting places are from that. Tested against rendered faces whose true
     pose was known, it places the head to about 0.15 of a pixel, half the
     error of the corners. The shape is an average face: a person's own
     shape works no better, so there is nothing to store.
     Units: the distance between the eyes is 1, the midpoint is the origin,
     x to image-right, y down.
     ====================================================================== */
  var HEAD_TABLE = [   // landmark, x*1000, y*1000
    1,-17,705,2,-15,785,3,-100,338,4,-16,597,5,-15,450,6,-8,82,8,-7,-197,9,-5,-340,10,-2,-871,19,-16,
    756,20,-123,743,21,-1015,-420,22,-412,97,23,-507,102,24,-603,97,25,-722,40,26,-332,80,27,-568,
    -186,28,-454,-175,29,-668,-164,30,-730,-123,31,-807,104,33,-715,-21,34,-1067,27,35,-914,34,36,
    -538,537,44,-106,702,45,-115,593,46,-862,-202,47,-311,284,48,-363,628,49,-370,565,50,-825,502,51,
    -109,457,52,-647,-309,53,-776,-272,54,-933,-593,55,-217,-222,56,-358,-132,58,-984,1008,59,-289,
    694,60,-200,731,63,-825,-338,64,-373,663,65,-465,-303,66,-484,-387,67,-566,-821,68,-878,-471,69,
    -515,-609,70,-914,-254,71,-966,-332,75,-266,712,79,-228,682,86,-159,1282,89,-369,1180,93,-1065,
    468,94,-16,775,96,-438,1126,97,-167,772,98,-342,718,99,-184,753,100,-419,336,101,-586,395,102,
    -390,604,103,-792,-729,104,-736,-565,105,-680,-390,107,-251,-361,108,-278,-615,109,-310,-864,110,
    -678,77,111,-913,170,112,-283,55,113,-818,-80,114,-238,226,115,-293,608,116,-1014,234,117,-854,
    241,118,-736,282,119,-548,276,120,-409,241,121,-306,202,122,-104,105,123,-1019,447,124,-892,-96,
    125,-71,752,126,-317,393,127,-1075,-1,128,-229,152,129,-400,601,130,-760,-16,131,-296,530,132,
    -1041,728,133,-285,21,134,-202,483,135,-812,1298,136,-789,1417,137,-1081,467,138,-927,1141,139,
    -1017,-169,141,-59,772,142,-414,461,143,-989,45,147,-1014,662,150,-650,1584,151,-5,-610,156,-954,
    -125,162,-1058,-234,164,-15,865,166,-286,683,167,-177,859,168,-7,-60,169,-682,1461,172,-894,1239,
    174,-175,274,177,-1060,703,179,-277,1236,187,-908,729,188,-169,160,189,-214,-55,190,-275,-46,192,
    -913,988,193,-131,-49,195,-12,325,196,-102,227,197,-12,210,198,-258,433,202,-599,1233,203,-481,
    676,204,-497,1385,205,-700,655,206,-573,776,207,-786,815,209,-328,479,210,-666,1330,211,-539,
    1483,212,-688,1079,213,-991,848,214,-796,1109,215,-1013,931,216,-657,890,217,-243,333,218,-259,
    662,219,-332,669,220,-208,598,221,-293,-153,222,-457,-218,223,-599,-229,224,-714,-205,225,-788,
    -156,226,-825,10,227,-1084,244,228,-755,146,229,-658,179,230,-528,182,231,-406,165,232,-313,136,
    233,-250,108,234,-1070,227,235,-333,688,236,-179,377,237,-182,681,238,-128,730,239,-184,694,240,
    -308,716,241,-108,744,242,-97,758,243,-253,26,244,-201,52,245,-172,75,247,-766,-76,248,74,338,
    250,93,744,251,1041,-418,252,409,97,253,502,103,254,599,98,255,723,40,256,328,79,257,566,-190,
    258,452,-177,259,668,-169,260,732,-128,261,808,105,263,718,-23,264,1082,33,265,920,35,266,519,
    541,274,70,702,275,83,596,276,866,-209,277,296,285,278,341,628,279,347,565,280,811,507,281,78,
    456,282,644,-320,283,777,-281,284,954,-592,285,209,-228,286,357,-133,288,983,1015,289,262,693,
    290,174,729,293,828,-347,294,352,662,295,458,-311,296,477,-395,297,569,-821,298,886,-474,299,511,
    -613,300,920,-260,301,980,-333,305,242,709,309,200,680,316,130,1277,319,340,1175,323,1084,480,
    325,408,1121,326,139,771,327,318,719,328,155,754,329,406,335,330,571,398,331,370,604,332,805,
    -730,333,739,-570,334,678,-399,336,242,-367,337,271,-616,338,308,-865,339,678,75,340,914,175,341,
    281,58,342,822,-83,343,221,226,344,265,609,345,1019,239,346,851,245,347,728,286,348,540,277,349,
    400,242,350,295,201,351,86,104,352,1015,457,353,896,-98,354,37,751,355,301,394,356,1101,5,357,
    219,151,358,380,601,359,764,-19,360,272,530,361,1053,738,362,282,24,363,174,484,364,787,1307,365,
    765,1424,366,1091,475,367,909,1148,368,1033,-166,370,28,770,371,398,463,372,998,48,376,1008,671,
    379,617,1591,383,965,-125,389,1086,-231,392,259,682,393,148,859,394,646,1465,397,881,1247,399,
    154,275,401,1062,715,403,247,1234,411,894,736,412,151,159,413,209,-57,414,272,-45,416,894,996,
    417,118,-50,419,81,228,420,237,431,422,569,1236,423,460,678,424,461,1385,425,682,662,426,554,779,
    427,765,820,429,309,479,430,630,1334,431,501,1485,432,659,1079,433,980,856,434,771,1116,435,1007,
    940,436,633,895,437,224,333,438,228,661,439,305,669,440,178,599,441,290,-155,442,453,-224,443,
    596,-233,444,713,-210,445,788,-161,446,828,9,447,1095,253,448,754,149,449,652,180,450,522,184,
    451,399,164,452,307,135,453,240,109,454,1095,236,455,308,686,456,155,376,457,149,680,458,97,730,
    459,153,695,460,285,715,461,73,743,462,66,761,463,247,27,464,193,53,465,162,76,467,771,-80
  ];
  var HEAD_N = HEAD_TABLE.length/3, HEAD_CX = 0, HEAD_CY = 0, HEAD_DD = 0;
  (function(){
    var j;
    for(j=0; j<HEAD_N; j++){ HEAD_CX += HEAD_TABLE[j*3+1]/1000/HEAD_N; HEAD_CY += HEAD_TABLE[j*3+2]/1000/HEAD_N; }
    for(j=0; j<HEAD_N; j++){ var x = HEAD_TABLE[j*3+1]/1000 - HEAD_CX, y = HEAD_TABLE[j*3+2]/1000 - HEAD_CY; HEAD_DD += x*x + y*y; }
  })();
  // -> { cx, cy: midpoint between the eyes (px); a, b: size and roll; s: size (px per eye distance) }
  function headFit(lm, W, H){
    var cx = 0, cy = 0, a = 0, b = 0, j, p, x, y, rx, ry;
    for(j=0; j<HEAD_N; j++){ p = lm[HEAD_TABLE[j*3]]; cx += p.x; cy += p.y; }
    cx = cx/HEAD_N*W; cy = cy/HEAD_N*H;
    for(j=0; j<HEAD_N; j++){
      p = lm[HEAD_TABLE[j*3]]; x = p.x*W - cx; y = p.y*H - cy;
      rx = HEAD_TABLE[j*3+1]/1000 - HEAD_CX; ry = HEAD_TABLE[j*3+2]/1000 - HEAD_CY;
      a += x*rx + y*ry; b += y*rx - x*ry;
    }
    a /= HEAD_DD; b /= HEAD_DD;
    var s = Math.sqrt(a*a + b*b);
    if(!(s > 12) || !isFinite(s)) return null;
    return { cx: cx - a*HEAD_CX + b*HEAD_CY, cy: cy - b*HEAD_CX - a*HEAD_CY, a: a, b: b, s: s };
  }

  /* ======================================================================
     THE IRIS, MEASURED IN THE CAMERA'S OWN PIXELS
     MediaPipe finds the iris from a small shrunken picture of the face, and
     one degree of eye movement is only about a third of a pixel of a 720p
     image - so its answer jitters by two or three degrees from frame to
     frame, and it barely follows the eye up and down at all. But the
     full-resolution picture is right there. This looks at it directly:

       1. From roughly where MediaPipe says the iris is, shoot rays outward
          to the sides (the lids hide the top and bottom).
       2. Along each ray, find where dark iris turns to white eye, to a
          fraction of a pixel. Keep the point only if it is inside the lids
          and the picture really does brighten straight outward there - a
          lid or a lash brightens in some other direction.
       3. Fit a circle through all those points, ignoring the ones that
          disagree with the rest. The circle's size hardly changes from
          frame to frame, so it is learned and then held.
       4. Do it from two or three starting points and keep the best.

     On rendered faces with known truth, through the real MediaPipe, the
     typical error is about 0.07 px sideways and 0.3 px up and down -
     against 0.8 and 1.2 px for MediaPipe's own iris points.
     It costs about half a millisecond a frame for both eyes.
     ====================================================================== */
  var LIDS = [
    { up: [33,246,161,160,159,158,157,173,133], lo: [33,7,163,144,145,153,154,155,133] },
    { up: [263,466,388,387,386,385,384,398,362], lo: [263,249,390,373,374,380,381,382,362] }
  ];
  var IRIS_OPT = { su: 0.62, sd: 0.60, mu: 0.10, ml: 0.06, cs: 0.80, gmin: 10, nmin: 7, rk: 1.0, iters: 5 };
  var RAYS = 72, RAY_C = [], RAY_S = [];
  for(var rk0=0; rk0<RAYS; rk0++){ RAY_C.push(Math.cos(2*Math.PI*rk0/RAYS)); RAY_S.push(Math.sin(2*Math.PI*rk0/RAYS)); }
  // img: { d: gray bytes, w, h, stride, base, x0, y0 } - a piece of the camera
  // picture whose top-left pixel is (x0, y0). Pixel centres sit at +0.5.
  function pixAt(img, x, y){
    x -= 0.5; y -= 0.5;
    var x0 = Math.floor(x), y0 = Math.floor(y);
    if(x0 < 0 || y0 < 0 || x0 >= img.w-1 || y0 >= img.h-1) return NaN;
    var fx = x - x0, fy = y - y0, o = img.base + y0*img.stride + x0, d = img.d;
    return (d[o]*(1-fx) + d[o+1]*fx)*(1-fy) + (d[o+img.stride]*(1-fx) + d[o+img.stride+1]*fx)*fy;
  }
  function lidAt(poly, x){
    for(var i=0; i<poly.length-1; i++){
      var a = poly[i], b = poly[i+1];
      if((a[0] <= x && x <= b[0]) || (b[0] <= x && x <= a[0])) return a[1] + (b[1]-a[1])*((x-a[0])/((b[0]-a[0]) || 1));
    }
    return NaN;
  }
  function irisAttempt(img, up, lo, cx, cy, rExp, O){
    var r = rExp, out = null, step = 0.5, pr = [], pts = [];
    for(var it=0; it<O.iters; it++){
      var f0 = it < 1 ? 0.55 : 0.70, f1 = it < 1 ? 1.5 : 1.3, r0 = Math.max(0.5, r*f0 - 1.5), m = Math.ceil((r*f1 + 1.5 - r0)/step) + 1;   // + the detector's own width, so a small iris is searched as fully as a big one
      var sg = (it < 1 ? 0.30 : it < 3 ? 0.18 : 0.12)*r, poss = 0, n = 0, k, j;
      for(k=0; k<RAYS; k++){
        var ct = RAY_C[k], st = RAY_S[k];
        if(st < -O.su || st > O.sd) continue;
        var xr = cx + ct*r, yr = cy + st*r;
        if(yr > lidAt(up, xr) && yr < lidAt(lo, xr)) poss++;
        for(j=0; j<m; j++) pr[j] = pixAt(img, cx + ct*(r0 + j*step), cy + st*(r0 + j*step));
        var best = 0, bi = -1, pv = 0;
        for(j=3; j<m-3; j++){
          var v = pr[j+3]*0.6 + pr[j+2] + pr[j+1]*0.9 - pr[j-1]*0.9 - pr[j-2] - pr[j-3]*0.6;
          var z = (r0 + j*step - r)/sg, w = v*Math.exp(-0.5*z*z);
          if(w > best){ best = w; bi = j; pv = v; }
        }
        if(bi < 4 || bi > m-5 || pv < O.gmin) continue;
        var va = pr[bi+2]*0.6 + pr[bi+1] + pr[bi]*0.9 - pr[bi-2]*0.9 - pr[bi-3] - pr[bi-4]*0.6;
        var vc = pr[bi+4]*0.6 + pr[bi+3] + pr[bi+2]*0.9 - pr[bi]*0.9 - pr[bi-1] - pr[bi-2]*0.6;
        var den = va - 2*pv + vc, off = 0;
        if(den < 0) off = Math.max(-0.6, Math.min(0.6, 0.5*(va - vc)/den));
        var rr = r0 + (bi + off)*step, x = cx + ct*rr, y = cy + st*rr;
        if(!(y > lidAt(up, x) + O.mu*r && y < lidAt(lo, x) - O.ml*r)) continue;
        var gx = pixAt(img, x+1, y) - pixAt(img, x-1, y), gy = pixAt(img, x, y+1) - pixAt(img, x, y-1), gl = Math.sqrt(gx*gx + gy*gy);
        if(!(gl > O.gmin*0.7) || (gx*ct + gy*st)/gl < O.cs) continue;
        pts[n*3] = x; pts[n*3+1] = y; pts[n*3+2] = Math.min(pv, 140); n++;
      }
      if(n < O.nmin) return out && it > 1 ? out : null;
      var inl = 0, gs = 0, mad = 1, i, d;
      for(var q=0; q<4; q++){
        var ab = [];
        for(i=0; i<n; i++) ab.push(Math.abs(Math.sqrt((pts[i*3]-cx)*(pts[i*3]-cx) + (pts[i*3+1]-cy)*(pts[i*3+1]-cy)) - r));
        ab.sort(function(p, s){ return p - s; });
        mad = Math.max(0.22, 1.48*ab[n >> 1]);
        var A00 = 0, A01 = 0, A02 = 0, A11 = 0, A12 = 0, A22 = 0, g0 = 0, g1 = 0, g2 = 0, sw = 0;
        inl = 0; gs = 0;
        for(i=0; i<n; i++){
          var dx = pts[i*3]-cx, dy = pts[i*3+1]-cy; d = Math.sqrt(dx*dx + dy*dy) || 1;
          var e = d - r, u = e/(3*mad); u *= u;
          if(u >= 1) continue;
          var wt = pts[i*3+2]*(1-u)*(1-u), jx = -dx/d, jy = -dy/d;
          A00 += wt*jx*jx; A01 += wt*jx*jy; A02 -= wt*jx; A11 += wt*jy*jy; A12 -= wt*jy; A22 += wt;
          g0 += wt*jx*e; g1 += wt*jy*e; g2 -= wt*e; sw += wt; inl++; gs += pts[i*3+2]*(1-u);
        }
        if(inl < O.nmin) return null;
        A22 += sw*O.rk; g2 += sw*O.rk*(r - rExp); A00 += sw*1e-3; A11 += sw*2e-3;
        var c00 = A11*A22 - A12*A12, c01 = A02*A12 - A01*A22, c02 = A01*A12 - A02*A11, det = A00*c00 + A01*c01 + A02*c02;
        if(!(Math.abs(det) > 1e-9)) return null;
        var c11 = A00*A22 - A02*A02, c12 = A01*A02 - A00*A12, c22 = A00*A11 - A01*A01;
        cx -= (c00*g0 + c01*g1 + c02*g2)/det; cy -= (c01*g0 + c11*g1 + c12*g2)/det; r -= (c02*g0 + c12*g1 + c22*g2)/det;
        r = Math.max(rExp*0.82, Math.min(rExp*1.2, r));
      }
      out = { x: cx, y: cy, r: r, n: inl, mad: mad, score: gs/Math.sqrt(poss + 4) };
    }
    return out;
  }
  // Points that happen to line up in a circle can be found in pure noise, or
  // in a closed lid. A real iris is also DARKER INSIDE than outside, nearly
  // all the way along the part that can be seen.
  function looksLikeIris(img, up, lo, q){
    var n = 0, pos = 0, sum = 0;
    for(var k=0; k<RAYS; k+=2){
      if(Math.abs(RAY_S[k]) > 0.62) continue;
      var xi = q.x + 0.86*q.r*RAY_C[k], yi = q.y + 0.86*q.r*RAY_S[k], xo = q.x + 1.26*q.r*RAY_C[k], yo = q.y + 1.26*q.r*RAY_S[k];
      if(!(yi > lidAt(up, xi) && yi < lidAt(lo, xi) && yo > lidAt(up, xo) && yo < lidAt(lo, xo))) continue;
      var d = pixAt(img, xo, yo) - pixAt(img, xi, yi);
      if(!(d === d)) continue;
      n++; sum += d; if(d > 0) pos++;
    }
    return n < 4 ? q.n >= 12 : (sum/n > 6 && pos > 0.62*n);
  }
  // c0: MediaPipe's iris centre; everything in the picture piece's own pixels.
  function findIris(img, up, lo, c0, rExp, O, prev){
    var starts = [[c0[0], c0[1]], [c0[0], c0[1] + 0.40*rExp]], best = null;
    if(prev) starts.push(prev);
    for(var i=0; i<starts.length; i++){
      var q = irisAttempt(img, up, lo, starts[i][0], starts[i][1], rExp, O);
      if(!q || !isFinite(q.x) || !isFinite(q.y)) continue;
      if(Math.abs(q.x - c0[0]) > 0.6*rExp || Math.abs(q.y - c0[1]) > 0.95*rExp) continue;
      if(!looksLikeIris(img, up, lo, q)) continue;
      if(!best || q.score > best.score) best = q;
    }
    return best;
  }
  /* The size of this person's iris, relative to the distance between their
     eyes. Learned from the first fifty or so clear views with the size left
     free, then held - which is what pins the circle down when the lids hide
     most of it. */
  function IrisSizer(r){ this.r = r || 0; this.list = []; this.frozen = !!r; }
  IrisSizer.prototype.note = function(v){
    if(this.frozen || !(v > 0.05 && v < 0.2)) return;
    this.list.push(v);
    if(this.list.length >= 50 && this.list.length % 25 === 0) this.r = medianOf(this.list);
    if(this.list.length >= 500) this.frozen = true;
  };
  /* Both irises, in the head's own frame: u and v are how far each iris sits
     from that eye's resting place, in eye-distances, with the head's roll
     taken out. eyeImg(e) hands back the picture piece for eye e, or null.
     -> { hf, R: {u,v,n,score} or null, L: ... } */
  function measureIrises(lm, W, H, eyeImg, sizer){
    var hf = headFit(lm, W, H);
    if(!hf) return null;
    var out = { hf: hf, R: null, L: null };
    for(var e=0; e<2; e++){
      var img = eyeImg(e);
      if(!img) continue;
      var loc = function(i){ return [lm[i].x*W - img.x0, lm[i].y*H - img.y0]; };
      var up = LIDS[e].up.map(loc), lo = LIDS[e].lo.map(loc), ring = (e ? IDX.L : IDX.R).iris.map(loc);
      var cx = 0, cy = 0, rm = 0, k;
      for(k=0; k<4; k++){ cx += ring[k][0]/4; cy += ring[k][1]/4; }
      for(k=0; k<4; k++) rm += Math.hypot(ring[k][0]-cx, ring[k][1]-cy)/4;
      // lids nearly touching: whatever is between them, it is not an iris to aim with
      if(!(lidAt(lo, cx) - lidAt(up, cx) > 0.62*rm)) continue;
      var known = sizer && sizer.r, O = known ? IRIS_OPT : IRIS_LOOSE;
      var q = findIris(img, up, lo, [cx, cy], known ? sizer.r*hf.s : rm, O, null);
      if(!q) continue;
      if(sizer && !known) sizer.note(q.r/hf.s);
      else if(sizer && !sizer.frozen && q.n >= 14) sizer.note(q.r/hf.s);
      var px0 = q.x + img.x0 - hf.cx, py0 = q.y + img.y0 - hf.cy, s2 = hf.s*hf.s;
      out[e ? 'L' : 'R'] = { u: (px0*hf.a + py0*hf.b)/s2 - (e ? 0.5 : -0.5), v: (py0*hf.a - px0*hf.b)/s2,
                             n: q.n, score: q.score, x: q.x + img.x0, y: q.y + img.y0, r: q.r };
    }
    return out;
  }
  var IRIS_LOOSE = { su: 0.62, sd: 0.60, mu: 0.10, ml: 0.06, cs: 0.80, gmin: 10, nmin: 8, rk: 0.05, iters: 5 };

  /* ======================================================================
     THE TWO-EYE GUARD
     Looking into a far corner tucks one iris against the corner of its eye,
     where there is little edge left to find; a lash, a glint or a lens can
     spoil one eye's fit for a moment. But the two eyes move together, so
     each can vouch for the other. From the calibration's own frames this
     learns to predict either eye from its partner (plus MediaPipe's view of
     both), and, as a last resort, from MediaPipe's view alone. Then, for
     every frame:

       both found and agreeing   use them as they are
       both found, disagreeing   the one further from what MediaPipe sees is
                                 replaced by what its partner says
       one found                 the other is filled in from it
       neither found             both are filled in from MediaPipe, and the
                                 frame counts for much less

     The result goes into the same 32 features as before, in place of
     MediaPipe's own head-frame iris positions.
     ====================================================================== */
  var GUARD_MP = [0,1,2,3,6,7,8,9,4,5,10,11,12,13,14,17,24,25,26,27,28,29,30,31];
  var GUARD_Q = { both: 1, fixed: 0.7, one: 0.7, none: 0.15 };
  function guardRow(f, other, out){
    var o = 0, k;
    for(k=0; k<GUARD_MP.length; k++) out[o++] = f[GUARD_MP[k]];
    if(other){ out[o++] = other[0]; out[o++] = other[1]; out[o++] = other[0]*other[0]; out[o++] = other[0]*other[1]; out[o++] = other[1]*other[1]; }
    return out;
  }
  function ridgeTable(X, Y, lam){
    var n = X.length, p = X[0].length, q = Y[0].length, mean = new Array(p).fill(0), sd = new Array(p).fill(0), my = new Array(q).fill(0), i, a, b;
    for(i=0; i<n; i++){ for(a=0; a<p; a++) mean[a] += X[i][a]/n; for(a=0; a<q; a++) my[a] += Y[i][a]/n; }
    for(i=0; i<n; i++) for(a=0; a<p; a++) sd[a] += (X[i][a]-mean[a])*(X[i][a]-mean[a])/n;
    for(a=0; a<p; a++) sd[a] = Math.sqrt(sd[a]) > 1e-9 ? Math.sqrt(sd[a]) : 1;
    var A = new Float64Array(p*p), B = new Float64Array(p*q), z = new Float64Array(p), lo = new Array(p).fill(Infinity), hi = new Array(p).fill(-Infinity);
    for(i=0; i<n; i++){
      for(a=0; a<p; a++){ z[a] = (X[i][a]-mean[a])/sd[a]; if(z[a] < lo[a]) lo[a] = z[a]; if(z[a] > hi[a]) hi[a] = z[a]; }
      for(a=0; a<p; a++){ for(b=0; b<=a; b++) A[a*p+b] += z[a]*z[b]; for(b=0; b<q; b++) B[a*q+b] += z[a]*(Y[i][b]-my[b]); }
    }
    for(a=0; a<p; a++) A[a*p+a] += lam*n + 1e-9;
    cholSolveInPlace(A, p, B, q);
    for(a=0; a<p; a++){ var m = 0.25*Math.max(1, hi[a]-lo[a]); lo[a] -= m; hi[a] += m; }
    return { mean: mean, sd: sd, my: my, b: Array.from(B), lo: lo, hi: hi, p: p, q: q };
  }
  function ridgeApply(t, x, out){
    var k, a;
    for(k=0; k<t.q; k++) out[k] = t.my[k];
    for(a=0; a<t.p; a++){
      var z = (x[a]-t.mean[a])/t.sd[a];
      z = z < t.lo[a] ? t.lo[a] : z > t.hi[a] ? t.hi[a] : z;
      for(k=0; k<t.q; k++) out[k] += z*t.b[a*t.q+k];
    }
    return out;
  }
  /* frames: [{ f, ir }] from the calibration. Returns null when the iris
     edge was found too rarely to be worth using (heavy glare, a very soft
     or dark camera) - the tracker then works from MediaPipe alone, as it
     always did. */
  function fitGuard(frames){
    var both = [], any = 0, n = 0;
    for(var i=0; i<frames.length; i++){
      var ir = frames[i].ir;
      n++;
      if(ir && (ir.R || ir.L)) any++;
      if(ir && ir.R && ir.L) both.push(frames[i]);
    }
    if(n < 100 || any < 0.6*n || both.length < 0.3*n || both.length < 100) return null;
    var stride = Math.max(1, Math.ceil(both.length/3000)), use = [];
    for(i=0; i<both.length; i+=stride) use.push(both[i]);
    var g = { v: 1, from: {}, alone: null, sdFrom: {}, sdAlone: null, found: both.length/n, any: any/n,
              open: medianOf(frames.map(function(q){ return (q.f[3] + q.f[9])/2; })) };
    var fitOnce = function(list){
      var XR = [], XL = [], XA = [], YR = [], YL = [], YA = [];
      list.forEach(function(s){
        var R = [s.ir.R.u, s.ir.R.v], L = [s.ir.L.u, s.ir.L.v];
        XR.push(guardRow(s.f, L, [])); YR.push(R);
        XL.push(guardRow(s.f, R, [])); YL.push(L);
        XA.push(guardRow(s.f, null, [])); YA.push([R[0], R[1], L[0], L[1]]);
      });
      g.from.R = ridgeTable(XR, YR, 1e-4); g.from.L = ridgeTable(XL, YL, 1e-4); g.alone = ridgeTable(XA, YA, 1e-4);
      var eR = [[], []], eL = [[], []], eA = [[], [], [], []], o = [];
      list.forEach(function(s, j){
        ridgeApply(g.from.R, XR[j], o); eR[0].push(Math.abs(o[0]-YR[j][0])); eR[1].push(Math.abs(o[1]-YR[j][1]));
        ridgeApply(g.from.L, XL[j], o); eL[0].push(Math.abs(o[0]-YL[j][0])); eL[1].push(Math.abs(o[1]-YL[j][1]));
        ridgeApply(g.alone, XA[j], o); for(var k=0; k<4; k++) eA[k].push(Math.abs(o[k]-YA[j][k]));
      });
      var sdOf = function(a){ return Math.max(1e-5, 1.4826*medianOf(a)); };
      g.sdFrom = { R: eR.map(sdOf), L: eL.map(sdOf) }; g.sdAlone = eA.map(sdOf);
    };
    fitOnce(use);
    // once more without the frames whose two eyes flatly disagree
    var keep = use.filter(function(s){ return guardDisagree(g, s.f, s.ir) < 4.5; });
    if(keep.length >= 100 && keep.length < use.length) fitOnce(keep);
    return g;
  }
  var gBuf = [], gOut = [];
  function guardDisagree(g, f, ir){
    ridgeApply(g.from.R, guardRow(f, [ir.L.u, ir.L.v], gBuf), gOut);
    var a = Math.max(Math.abs(gOut[0]-ir.R.u)/g.sdFrom.R[0], Math.abs(gOut[1]-ir.R.v)/g.sdFrom.R[1]);
    ridgeApply(g.from.L, guardRow(f, [ir.R.u, ir.R.v], gBuf), gOut);
    var b = Math.max(Math.abs(gOut[0]-ir.L.u)/g.sdFrom.L[0], Math.abs(gOut[1]-ir.L.v)/g.sdFrom.L[1]);
    return Math.min(a, b);
  }
  /* Neither iris could be found. Are the eyes shut, or merely hard to see?
     With the lids about as far apart as they usually are, it is a reflection
     or a blur, and MediaPipe's view is worth having. Otherwise - whatever
     the blink score says; on some faces it barely moves - they are shut. */
  function eyesLookOpen(g, f){ return !g || !(g.open > 0) || (f[3] + f[9])/2 > 0.72*g.open; }
  // -> { f: the 32 features with the best iris positions in, w: how far to trust them, src }
  function applyGuard(g, f, ir){
    if(!g) return { f: f, w: 1, src: 'mediapipe' };
    var R = ir && ir.R ? [ir.R.u, ir.R.v] : null, L = ir && ir.L ? [ir.L.u, ir.L.v] : null, w = GUARD_Q.both, src = 'both';
    if(R && L && guardDisagree(g, f, ir) > 4.5){
      ridgeApply(g.alone, guardRow(f, null, gBuf), gOut);
      var dR = Math.hypot((gOut[0]-R[0])/g.sdAlone[0], (gOut[1]-R[1])/g.sdAlone[1]);
      var dL = Math.hypot((gOut[2]-L[0])/g.sdAlone[2], (gOut[3]-L[1])/g.sdAlone[3]);
      if(dR > dL) R = null; else L = null;
      w = GUARD_Q.fixed; src = 'fixed';
    }else if(R && !L || L && !R){ w = GUARD_Q.one; src = R ? 'right' : 'left'; }
    else if(!R && !L){ w = GUARD_Q.none; src = 'neither'; }
    if(!R && !L){ ridgeApply(g.alone, guardRow(f, null, gBuf), gOut); R = [gOut[0], gOut[1]]; L = [gOut[2], gOut[3]]; }
    else if(!R){ ridgeApply(g.from.R, guardRow(f, L, gBuf), gOut); R = [gOut[0], gOut[1]]; }
    else if(!L){ ridgeApply(g.from.L, guardRow(f, R, gBuf), gOut); L = [gOut[0], gOut[1]]; }
    var out = Float64Array.from(f);
    out[0] = R[0]; out[1] = R[1]; out[6] = L[0]; out[7] = L[1];
    return { f: out, w: w, src: src };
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

       curve  the standardised features themselves, plus the squares and
              cubes of the two main gaze directions (7 extra terms). The
              eye is a ball: the iris moves with the SINE of the eye's
              angle, the gaze lands on a flat screen at the TANGENT of it,
              and the two part company toward the edges. A straight-line
              model splits the difference - a little too far out in the
              middle, well short at the corners, which is exactly what the
              first real test showed. These terms let the fit bend the way
              the geometry does, without the head-pose products that make
              the bigger families fragile when someone shifts in their seat.
       quad   + every square and pairwise product of the 9 core features
       cubic  + third-order terms in the two main gaze directions
       rff    + random Fourier features: a closed-form approximation of a
              Gaussian-kernel regression, smooth and flexible, no training
              loop and no local minima

     Which of them are used is not decided here. It is decided by
     cross-validation on calibration targets the models never saw.
     ====================================================================== */
  var CANDIDATES = [
    { name:'linear + eye curve', kind:'curve' },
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
    var nEye2 = spec.kind === 'curve' ? 3 : 0;
    var nCub = (spec.kind === 'cubic' || spec.kind === 'curve') ? 4 : 0;
    var p = nl + nQuad + nEye2 + nCub + D;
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
      if(nQuad || nCub || D){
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
      if(nEye2){
        out[o++] = cz[0]*cz[0]; out[o++] = cz[0]*cz[1]; out[o++] = cz[1]*cz[1];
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

     The fixation grid counts most: its labels are the cleanest, and it is
     the only phase that covers the whole screen evenly. The head-movement
     phase has many more frames, but all of them sit at seven spots near
     the middle; weighted equally, it pulls the fit toward the middle of
     the screen and costs accuracy at the edges. A third of the grid's
     weight kept nearly all of the accuracy sitting still while noticeably
     helping after someone shifts in their seat (rendered faces, six
     people, real MediaPipe).

     A sample can also carry its own trust q (from the two-eye guard): a
     frame where one eye had to be filled in from the other counts for a
     bit less than one where both were seen.
     ====================================================================== */
  var PHASE_WEIGHT = { grid:2.0, head:0.7, pursuit:0.6, tune:1.0, implicit:0.6 };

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
      var sq = 0;
      kept.forEach(function(s){ sq += s.q != null ? s.q : 1; });
      kept.forEach(function(s){
        out.push({ f:s.f, x:s.x, y:s.y, g:s.g, wg:s.wg, phase:s.phase, w: pw * (s.q != null ? s.q : 1) / (sq || 1) });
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

     WHY THE MODEL LEARNS FROM SHORT AVERAGES, NOT SINGLE FRAMES
     A regression fitted to noisy inputs is pulled toward the middle of the
     screen - the textbook name is regression dilution. Every frame's iris
     position is a little wrong, and the least-squares answer to "inputs I
     cannot fully trust" is to respond to them less, which is exactly the
     right thing for predicting ONE frame and exactly the wrong thing here:
     the cursor is an average of many frames, the noise averages away, and
     what is left is a consistent shortfall that grows toward the edges.
     The first real test of the tracker showed it: it did not reach the
     corners. So each target (and each half-second of a sweep or a head
     movement) is averaged into one training row before fitting - averaged
     inputs carry a fraction of the noise, so the fit stops shrinking
     toward the middle.

     And a model is graded the same way it will be used: by the error of
     its AVERAGED prediction on each held-out target, plus the jitter that
     averaging leaves behind (frame scatter / N_EFF). A model that is
     steady but systematically short loses to one that is right on
     average, which is what a dwell keyboard needs.

     The arithmetic trick that keeps this affordable: every row's
     contribution to the normal equations is accumulated into its own
     fold's sums ONCE, so a training set's sums are just "everything minus
     this fold" - a subtraction instead of a re-scan.
     ====================================================================== */
  var LAMBDA_REL = [1e-5, 1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.3];
  var K_FOLDS = 5;
  // About how many frames the fixation filter has averaged by the time a
  // dwell completes, once the frame-to-frame correlation of webcam noise
  // is allowed for. Used only to weigh leftover jitter against bias.
  var N_EFF = 10;

  function foldOf(samples, k, seed){
    var groups = [], seen = {};
    samples.forEach(function(s){ if(!seen[s.g]){ seen[s.g] = true; groups.push(s.g); } });
    var rng = mulberry32(seed || 77);
    for(var i=groups.length-1; i>0; i--){ var j = Math.floor(rng()*(i+1)); var t = groups[i]; groups[i] = groups[j]; groups[j] = t; }
    var map = {};
    groups.forEach(function(g, i){ map[g] = i % k; });
    return { map:map, k: Math.min(k, groups.length) };
  }

  // The averaging units: one per weight group (a target, or half a second
  // of a sweep or of a head movement).
  function groupsOf(samples){
    var map = {}, groups = [];
    for(var i=0; i<samples.length; i++){
      var s = samples[i], key = s.wg != null ? s.wg : s.g, gi = map[key];
      if(gi === undefined){ gi = map[key] = groups.length; groups.push({ g: s.g, idx: [], w: 0 }); }
      groups[gi].idx.push(i); groups[gi].w += s.w;
    }
    return groups;
  }

  // Every sample's basis row, plus each group's weighted mean row and label.
  function buildDesign(samples, groups, basis){
    var n = samples.length, p = basis.p, G = groups.length;
    var X = new Float64Array(n*p), xb = new Float64Array(p);
    for(var i=0; i<n; i++){ basis.fill(samples[i].f, xb); X.set(xb, i*p); }
    var GX = new Float64Array(G*p), GY = new Float64Array(G*2), GW = new Float64Array(G);
    for(var gi=0; gi<G; gi++){
      var grp = groups[gi], ws = 0, o = gi*p, c;
      for(var j=0; j<grp.idx.length; j++){
        var k = grp.idx[j], w = samples[k].w, r = k*p;
        ws += w;
        for(c=0; c<p; c++) GX[o+c] += w*X[r+c];
        GY[gi*2] += w*samples[k].x; GY[gi*2+1] += w*samples[k].y;
      }
      for(c=0; c<p; c++) GX[o+c] /= ws;
      GY[gi*2] /= ws; GY[gi*2+1] /= ws; GW[gi] = ws;
    }
    return { X:X, GX:GX, GY:GY, GW:GW, p:p, n:n, G:G };
  }

  // Accumulate weighted sums of one row into fold buffers (upper triangle).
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
  function crossValidate(samples, st, spec, folds, groups){
    groups = groups || groupsOf(samples);
    var basis = makeBasis(spec, st), D = buildDesign(samples, groups, basis), p = D.p, G = D.G, k = folds.k;
    var gFold = new Int32Array(G);
    var FS = [], Fsx = [], Fsxy = [], Fsy = [], Fsw = new Float64Array(k), f, a, gi;
    for(f=0; f<k; f++){ FS.push(new Float64Array(p*p)); Fsx.push(new Float64Array(p)); Fsxy.push(new Float64Array(p*2)); Fsy.push(new Float64Array(2)); }
    for(gi=0; gi<G; gi++){
      var fi = folds.map[groups[gi].g]; gFold[gi] = fi;
      accumulate(FS[fi], Fsx[fi], Fsxy[fi], Fsy[fi], D.GX.subarray(gi*p, gi*p+p), D.GW[gi], D.GY[gi*2], D.GY[gi*2+1], p);
      Fsw[fi] += D.GW[gi];
    }
    var TS = new Float64Array(p*p), Tsx = new Float64Array(p), Tsxy = new Float64Array(p*2), Tsy = new Float64Array(2);
    for(f=0; f<k; f++){
      for(a=0; a<p*p; a++) TS[a] += FS[f][a];
      for(a=0; a<p; a++) Tsx[a] += Fsx[f][a];
      for(a=0; a<p*2; a++) Tsxy[a] += Fsxy[f][a];
      Tsy[0] += Fsy[f][0]; Tsy[1] += Fsy[f][1];
    }
    var totalW = 0; for(f=0; f<k; f++) totalW += Fsw[f];
    var nl = LAMBDA_REL.length;
    // per group and regularisation: squared error of the averaged
    // prediction plus the jitter averaging leaves, separately per axis
    var EX = new Float64Array(nl*G), EY = new Float64Array(nl*G);
    var MRX = new Float64Array(nl*G), MRY = new Float64Array(nl*G);   // mean held-out residual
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
        for(gi=0; gi<G; gi++){
          if(gFold[gi] !== f) continue;
          var grp = groups[gi], ws = 0, mx = 0, my = 0, qx = 0, qy = 0;
          for(var j=0; j<grp.idx.length; j++){
            var si = grp.idx[j], w = samples[si].w, row = D.X.subarray(si*p, si*p+p);
            var rx = sol.ix + dot(sol.bx, row, p) - samples[si].x, ry = sol.iy + dot(sol.by, row, p) - samples[si].y;
            ws += w; mx += w*rx; my += w*ry; qx += w*rx*rx; qy += w*ry*ry;
          }
          mx /= ws; my /= ws;
          var vx = Math.max(0, qx/ws - mx*mx), vy = Math.max(0, qy/ws - my*my);
          EX[li*G+gi] = mx*mx + vx/N_EFF; EY[li*G+gi] = my*my + vy/N_EFF;
          MRX[li*G+gi] = mx; MRY[li*G+gi] = my;
        }
      }
    }
    // Choose the regularisation for x and y independently: the vertical
    // axis is noisier and routinely wants more shrinkage than horizontal.
    var bestLx = 0, bestLy = 0, mseX = Infinity, mseY = Infinity;
    for(li=0; li<nl; li++){
      var ex = 0, ey = 0;
      for(gi=0; gi<G; gi++){ ex += D.GW[gi]*EX[li*G+gi]; ey += D.GW[gi]*EY[li*G+gi]; }
      if(ex < mseX){ mseX = ex; bestLx = li; }
      if(ey < mseY){ mseY = ey; bestLy = li; }
    }
    var eu = 0, ww = 0, fe = new Float64Array(k), fw = new Float64Array(k);
    for(gi=0; gi<G; gi++){
      var w2 = D.GW[gi], e = Math.sqrt(EX[bestLx*G+gi] + EY[bestLy*G+gi]);
      eu += w2*e; ww += w2;
      fe[gFold[gi]] += w2*e; fw[gFold[gi]] += w2;
    }
    // Per-fold errors give the score's own uncertainty, which the
    // one-standard-error rule below needs.
    var fm = [], fsum = 0;
    for(f=0; f<k; f++) if(fw[f] > 0){ fm.push(fe[f]/fw[f]); fsum += fe[f]/fw[f]; }
    var fmean = fsum/(fm.length || 1), fv = 0;
    fm.forEach(function(v){ fv += (v - fmean)*(v - fmean); });
    var se = fm.length > 1 ? Math.sqrt(fv/(fm.length - 1)) / Math.sqrt(fm.length) : 0;
    // every group's held-out average prediction, for the edge correction
    var oof = [];
    for(gi=0; gi<G; gi++){
      var tx = D.GY[gi*2], ty = D.GY[gi*2+1];
      oof.push({ px: tx + MRX[bestLx*G+gi], py: ty + MRY[bestLy*G+gi], tx: tx, ty: ty, w: D.GW[gi],
                 fold: gFold[gi], phase: samples[groups[gi].idx[0]].phase });
    }
    return {
      name: spec.name, spec: spec, p: p,
      lambdaX: LAMBDA_REL[bestLx], lambdaY: LAMBDA_REL[bestLy],
      cvErr: eu/ww, cvSE: se,
      cvErrX: Math.sqrt(mseX/ww), cvErrY: Math.sqrt(mseY/ww),
      oof: oof
    };
  }

  /* Fit a single candidate on a set of samples with fixed lambdas. */
  function fitFixed(samples, st, spec, lambdaX, lambdaY){
    var groups = groupsOf(samples);
    var basis = makeBasis(spec, st), D = buildDesign(samples, groups, basis), p = D.p;
    var S = new Float64Array(p*p), sx = new Float64Array(p), sxy = new Float64Array(p*2), sy = new Float64Array(2), sw = 0;
    for(var gi=0; gi<D.G; gi++){
      accumulate(S, sx, sxy, sy, D.GX.subarray(gi*p, gi*p+p), D.GW[gi], D.GY[gi*2], D.GY[gi*2+1], p);
      sw += D.GW[gi];
    }
    var work = new Float64Array(p*p), rhs = new Float64Array(p*2);
    var solX = ridgeFromSums(S, sx, sxy, sy, sw, p, lambdaX*sw, work, rhs);
    var solY = lambdaY === lambdaX ? solX : ridgeFromSums(S, sx, sxy, sy, sw, p, lambdaY*sw, work, rhs);
    return { bx: solX.bx, ix: solX.ix, by: solY.by, iy: solY.iy, p: p, basis: basis, X: D.X };
  }

  /* ======================================================================
     EDGE CORRECTION
     Whatever family wins, its errors are not random across the screen:
     they form a smooth pattern - typically a little too far out in the
     middle and short toward the edges and corners, where the eye's
     geometry bends hardest. Commercial eye trackers finish calibration
     with a small polynomial correction of the output for exactly this.
     Here it is fitted on the HELD-OUT predictions from cross-validation -
     where the model actually landed on targets it had not trained on -
     so it learns the model's real pattern of misses rather than its
     memory of the training data. Its own strength is chosen by the same
     target-wise cross-validation, and it is only kept if it beats no
     correction at all by 3% on targets it was not fitted to.
     ====================================================================== */
  var EDGE_TERMS = 10;
  function edgeBasis(u, v, out){
    // cubic polynomial in the normalised screen position; saturates just
    // past the calibrated area so it cannot run away off-screen
    u = u < -1.15 ? -1.15 : u > 1.15 ? 1.15 : u;
    v = v < -1.15 ? -1.15 : v > 1.15 ? 1.15 : v;
    out[0] = 1; out[1] = u; out[2] = v; out[3] = u*u; out[4] = u*v; out[5] = v*v;
    out[6] = u*u*u; out[7] = u*u*v; out[8] = u*v*v; out[9] = v*v*v;
    return out;
  }
  function edgeApply(ec, x, y){
    if(!ec) return [x, y];
    var b = edgeBasis((x - ec.cx)/ec.hx, (y - ec.cy)/ec.hy, new Array(EDGE_TERMS)), dx = 0, dy = 0;
    for(var i=0; i<EDGE_TERMS; i++){ dx += ec.ax[i]*b[i]; dy += ec.ay[i]*b[i]; }
    return [x + dx, y + dy];
  }
  function fitEdgeRows(rows, ext, lam){
    var A = new Float64Array(EDGE_TERMS*EDGE_TERMS), B = new Float64Array(EDGE_TERMS*2), b = new Array(EDGE_TERMS), sw = 0;
    rows.forEach(function(r){
      edgeBasis((r.px - ext.cx)/ext.hx, (r.py - ext.cy)/ext.hy, b);
      for(var i=0; i<EDGE_TERMS; i++){
        var wb = r.w*b[i];
        for(var j=0; j<EDGE_TERMS; j++) A[i*EDGE_TERMS+j] += wb*b[j];
        B[i*2] += wb*(r.tx - r.px); B[i*2+1] += wb*(r.ty - r.py);
      }
      sw += r.w;
    });
    // ridge toward "no correction"; the constant term is left nearly free
    for(var d=0; d<EDGE_TERMS; d++) A[d*EDGE_TERMS+d] += lam*sw*(d === 0 ? 0.01 : 1);
    cholSolveInPlace(A, EDGE_TERMS, B, 2);
    var ax = [], ay = [];
    for(var k=0; k<EDGE_TERMS; k++){ ax.push(B[k*2]); ay.push(B[k*2+1]); }
    return { cx: ext.cx, cy: ext.cy, hx: ext.hx, hy: ext.hy, ax: ax, ay: ay };
  }
  function fitEdgeCorrection(oof){
    var rows = (oof || []).filter(function(r){ return (r.phase === 'grid' || r.phase === 'pursuit') && isFinite(r.px) && isFinite(r.py); });
    var gridN = rows.filter(function(r){ return r.phase === 'grid'; }).length;
    if(gridN < 20) return { ec: null, before: null, after: null };
    var x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    rows.forEach(function(r){ x0 = Math.min(x0, r.tx); x1 = Math.max(x1, r.tx); y0 = Math.min(y0, r.ty); y1 = Math.max(y1, r.ty); });
    var ext = { cx: (x0 + x1)/2, cy: (y0 + y1)/2, hx: Math.max(50, (x1 - x0)/2), hy: Math.max(50, (y1 - y0)/2) };
    var folds = {}; rows.forEach(function(r){ folds[r.fold] = true; });
    var fl = Object.keys(folds).map(Number);
    // judged on the grid targets: spread evenly over the screen, cleanest labels
    var errOf = function(lam){
      var e = 0, w = 0;
      fl.forEach(function(f){
        var train = rows.filter(function(r){ return r.fold !== f; });
        var ec = lam == null ? null : fitEdgeRows(train, ext, lam);
        rows.forEach(function(r){
          if(r.fold !== f || r.phase !== 'grid') return;
          var q = edgeApply(ec, r.px, r.py);
          e += r.w*Math.hypot(q[0] - r.tx, q[1] - r.ty); w += r.w;
        });
      });
      return e / (w || 1);
    };
    var before = errOf(null), best = null, bestErr = before;
    [0.003, 0.01, 0.03, 0.1].forEach(function(lam){
      var e = errOf(lam);
      if(e < bestErr){ bestErr = e; best = lam; }
    });
    if(best == null || bestErr > before*0.97) return { ec: null, before: before, after: before };
    return { ec: fitEdgeRows(rows, ext, best), before: before, after: bestErr, lambda: best };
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
    var groups = groupsOf(samples);
    var cands = (opts.candidates || CANDIDATES).slice();
    var results = [];
    return {
      samples: samples,
      count: cands.length,
      step: function(i){ var r = crossValidate(samples, st, cands[i], folds, groups); results.push(r); return r; },
      finish: function(){
        /* A COMMITTEE, NOT A WINNER.
           The families fail in different ways: a straight-line model is
           steady but misses bends in the surface, a quadratic follows the
           bends but overshoots when the person shifts in their seat, a
           kernel model holds back outside what it has seen. Their errors
           are only partly shared, so the average of their answers is
           better than any one of them - on rendered faces, better than the
           best of the three both sitting still and after moving, without
           having to guess beforehand which would win. One of each kind is
           used, as long as it did not do much worse than the best on
           targets it had not seen. */
        results.sort(function(a, b){ return a.cvErr - b.cvErr; });
        var top = results[0], kinds = {}, team = [];
        results.forEach(function(r){
          if(kinds[r.spec.kind] || r.cvErr > Math.max(top.cvErr*1.25, top.cvErr + top.cvSE)) return;
          kinds[r.spec.kind] = true;
          if(team.length < 3) team.push(r);
        });
        if(opts.single) team = [top];
        var best = top;
        // Fit on everything, then refit once without gross outliers - a
        // blink the gate missed, a glance away, a catch-up saccade during a
        // sweep. The cut is relative to this calibration's own typical
        // error, so a noisy session is not stripped bare and a clean one
        // still loses its genuine mistakes.
        var fitTeam = function(list){
          return team.map(function(r){
            var m = fitFixed(list, st, r.spec, r.lambdaX, r.lambdaY);
            return { spec: r.spec, bx: Array.from(m.bx), by: Array.from(m.by), ix: m.ix, iy: m.iy, lambdaX: r.lambdaX, lambdaY: r.lambdaY };
          });
        };
        var parts = fitTeam(samples), provisional = hydrate({ version: 4, stats: st, parts: parts });
        var errs = samples.map(function(s){ var p = provisional.predict(s.f); return Math.hypot(p[0] - s.x, p[1] - s.y); });
        var sorted = errs.slice().sort(function(a, b){ return a-b; });
        var med = sorted[Math.floor(sorted.length/2)] || 0;
        var cut = Math.max(3.0 * 1.4826 * med, opts.minCutPx || 60);
        var kept = samples.filter(function(s, i){ return errs[i] <= cut; });
        var dropped = samples.length - kept.length;
        if(kept.length > samples.length*0.6 && dropped > 0) parts = fitTeam(kept);
        // the committee's own held-out predictions: what the edge correction learns from
        var oof = team[0].oof.map(function(r, gi){
          var px = 0, py = 0;
          team.forEach(function(t){ px += t.oof[gi].px/team.length; py += t.oof[gi].py/team.length; });
          return { px: px, py: py, tx: r.tx, ty: r.ty, w: r.w, fold: r.fold, phase: r.phase };
        });
        var e = 0, w = 0;
        oof.forEach(function(r){ if(r.phase === 'grid'){ e += r.w*Math.hypot(r.px - r.tx, r.py - r.ty); w += r.w; } });
        var edge = opts.edge === false ? { ec: null } : fitEdgeCorrection(oof);
        return hydrate({
          version: 4,
          stats: st,
          parts: parts,
          cv: results.map(function(r){ return { name:r.name, cvErr:r.cvErr, cvSE:r.cvSE, cvErrX:r.cvErrX, cvErrY:r.cvErrY, p:r.p }; }),
          chosen: team.map(function(r){ return r.name; }).join(' + '),
          team: team.map(function(r){ return r.name; }),
          lowestScore: top.name,
          blendErr: w ? e/w : null,
          nTrain: kept.length,
          nDropped: dropped,
          outlierCutPx: cut,
          edge: edge.ec,
          edgeBefore: edge.before, edgeAfter: edge.after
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
    // one part (older saves and the provisional models) or a committee of up to three
    var list = model.parts || [{ spec: model.spec, bx: model.bx, by: model.by, ix: model.ix, iy: model.iy }];
    var parts = list.map(function(q){
      var basis = makeBasis(q.spec, model.stats);
      return { basis: basis, bx: Float64Array.from(q.bx), by: Float64Array.from(q.by), ix: q.ix, iy: q.iy, p: basis.p, buf: new Float64Array(basis.p) };
    });
    var ec = model.edge || null, k = parts.length;
    Object.defineProperty(model, 'predict', { enumerable:false, configurable:true, value: function(f){
      var x = 0, y = 0;
      for(var i=0; i<k; i++){
        var q = parts[i];
        q.basis.fill(f, q.buf);
        x += (q.ix + dot(q.bx, q.buf, q.p))/k; y += (q.iy + dot(q.by, q.buf, q.p))/k;
      }
      return ec ? edgeApply(ec, x, y) : [x, y];
    }});
    return model;
  }
  function serializeModel(model){
    var r = function(v){ return Math.round(v*1e6)/1e6; };
    var o = JSON.parse(JSON.stringify(model));
    (o.parts || [o]).forEach(function(q){ q.bx = q.bx.map(r); q.by = q.by.map(r); });
    // the statistics keep full precision: some features vary by less than
    // a thousandth, and rounding them shifts every prediction
    if(o.edge){ o.edge.ax = o.edge.ax.map(r); o.edge.ay = o.edge.ay.map(r); }
    return o;
  }
  function deserializeModel(o){
    if(!o || !o.stats || !(o.parts ? o.parts.length : (o.spec && o.bx))) return null;
    try{ return hydrate(JSON.parse(JSON.stringify(o))); }catch(e){ return null; }
  }

  /* ======================================================================
     SMOOTH-PURSUIT LAG - BEHIND OR AHEAD
     When the eye follows a moving target it usually trails behind it. But
     not always: once the path is predictable, many people run slightly
     AHEAD of the dot, guessing where it is going. Labelling a sweep frame
     with where the dot is NOW would teach the model a consistent error
     along the direction of travel either way. So the lag is not assumed -
     it is measured, and allowed to be negative: a provisional model,
     fitted on the fixation targets alone, predicts the sweep frames, and
     the shift in time that best lines those predictions up with the dot's
     recorded path is the one used. It is measured for the session as a
     whole and then for each sweep on its own (people lag more at the start
     and on faster sweeps, and lead more on the predictable curves), each
     sweep's own value pulled halfway back toward the session's.
     ====================================================================== */
  var LAG_MIN = -300, LAG_MAX = 450;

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
  function medianOf(a){
    if(!a.length) return 0;
    var s = Float64Array.from(a).sort(), m = s.length >> 1;
    return s.length % 2 ? s[m] : (s[m-1] + s[m]) / 2;
  }
  function lagSearch(preds, frames, paths, idx, minLag, maxLag){
    var best = 0, bestErr = Infinity, table = [];
    var use = idx || frames.map(function(_, i){ return i; });
    for(var lag = minLag; lag <= maxLag; lag += 10){
      var errs = [];
      for(var j=0; j<use.length; j++){
        var i = use[j], tp = trajAt(paths[frames[i].path], frames[i].t - lag);
        if(tp) errs.push(Math.hypot(preds[i][0]-tp[0], preds[i][1]-tp[1]));
      }
      // the mean of the closest 80%: robust to blinks and catch-up
      // saccades like a median, but uses the data far more efficiently
      var score = Infinity;
      if(errs.length){
        errs.sort(function(a, b){ return a - b; });
        var nk = Math.max(1, Math.floor(errs.length*0.8)), ss = 0;
        for(var q=0; q<nk; q++) ss += errs[q]*errs[q];
        score = Math.sqrt(ss/nk);
      }
      table.push([lag, score]);
      if(score < bestErr){ bestErr = score; best = lag; }
    }
    return { lagMs: best, table: table };
  }
  function estimatePursuitLag(model, pursuitFrames, paths, maxLagMs, minLagMs){
    if(!pursuitFrames.length) return { lagMs: 0, table: [] };
    var preds = pursuitFrames.map(function(fr){ return model.predict(fr.f); });
    return lagSearch(preds, pursuitFrames, paths, null, minLagMs != null ? minLagMs : LAG_MIN, maxLagMs || LAG_MAX);
  }

  /* Label the sweep frames: per-sweep lag, then drop frames nowhere near
     where the dot was (a blink the gate missed, a glance away, the eye
     still catching up). */
  function pursuitSamples(model, seq){
    var frames = seq.pursuit, paths = seq.paths;
    var preds = frames.map(function(fr){ return model.predict(fr.f); });
    var glob = lagSearch(preds, frames, paths, null, LAG_MIN, LAG_MAX);
    var byPath = {};
    frames.forEach(function(fr, i){ (byPath[fr.path] = byPath[fr.path] || []).push(i); });
    var lagOf = {};
    Object.keys(byPath).forEach(function(k){
      var idx = byPath[k];
      if(idx.length < 25){ lagOf[k] = glob.lagMs; return; }
      var own = lagSearch(preds, frames, paths, idx, LAG_MIN, LAG_MAX);
      lagOf[k] = glob.lagMs + 0.5*(own.lagMs - glob.lagMs);
    });
    var lab = [], res = [];
    frames.forEach(function(fr, i){
      var tp = trajAt(paths[fr.path], fr.t - lagOf[fr.path]);
      lab.push(tp);
      res.push(tp ? Math.hypot(preds[i][0]-tp[0], preds[i][1]-tp[1]) : Infinity);
    });
    var cut = Math.max(3.0*medianOf(res.filter(isFinite)), 120);
    var out = [];
    frames.forEach(function(fr, i){
      if(!lab[i] || !(res[i] <= cut)) return;
      out.push({ f: fr.f, q: fr.q, x: lab[i][0], y: lab[i][1],
        g: 'p'+fr.seg+'_'+Math.floor(fr.ms/1500), wg: 'p'+fr.seg+'_'+Math.floor(fr.ms/500), phase:'pursuit' });
    });
    var per = Object.keys(lagOf).map(function(k){ return lagOf[k]; });
    return { samples: out, lag: { lagMs: glob.lagMs, table: glob.table,
      minMs: per.length ? Math.min.apply(null, per) : glob.lagMs, maxMs: per.length ? Math.max.apply(null, per) : glob.lagMs } };
  }

  /* ======================================================================
     WHICH FRAMES TO BELIEVE
     A dot appearing somewhere new is not the moment the eyes arrive there.
     People take 150-500ms to react, often land short on a big jump and
     correct a moment later, and - once they have the rhythm - sometimes
     glance off just BEFORE a dot is due to move, guessing where the next
     one will be. A fixed time window cannot suit everyone: wait long
     enough for the slowest reaction and the quickest anticipators have
     already left.
     So each target's frames are kept or dropped by what the eyes actually
     did. The positions are smoothed with a 5-frame running median, an
     anchor is taken from the middle of the target's time on screen (the
     part almost everyone spends looking at it), and only the longest
     steady run of frames gathered around that anchor is kept. Late
     arrivals, early departures and stray glances all fall outside it.
     The same rule trims the training targets, the validation targets, the
     tune-up, and the accuracy measurement - for both engines.
     ====================================================================== */
  var CORE_WIN = [650, 1300];   // ms after a dot appears

  function smooth5(pts){
    var n = pts.length, out = new Array(n);
    for(var i=0; i<n; i++){
      var a = Math.max(0, i-2), b = Math.min(n-1, i+2), xs = [], ys = [];
      for(var j=a; j<=b; j++){ xs.push(pts[j][0]); ys.push(pts[j][1]); }
      out[i] = [medianOf(xs), medianOf(ys)];
    }
    return out;
  }
  function anchorOf(sm, ms){
    var core = [], i;
    for(i=0; i<sm.length; i++) if(ms[i] >= CORE_WIN[0] && ms[i] <= CORE_WIN[1]) core.push(i);
    if(core.length < 4){ core = []; for(i=Math.floor(sm.length*0.35); i<sm.length; i++) core.push(i); }
    return [medianOf(core.map(function(i){ return sm[i][0]; })), medianOf(core.map(function(i){ return sm[i][1]; }))];
  }
  // Per-axis scatter of smoothed positions around their target's anchor,
  // pooled over every target, from the core of each one's time on screen.
  function steadyScale(list){
    var d = [];
    list.forEach(function(r){
      if(!r.pts || r.pts.length < 4) return;
      var sm = smooth5(r.pts), a = anchorOf(sm, r.ms);
      for(var i=0; i<sm.length; i++) if(r.ms[i] >= CORE_WIN[0] && r.ms[i] <= CORE_WIN[1]) d.push(Math.hypot(sm[i][0]-a[0], sm[i][1]-a[1]));
    });
    // the median distance of a 2-D Gaussian is 1.1774x its per-axis sd
    return d.length ? medianOf(d) / 1.1774 : 40;
  }
  function steadyMask(pts, ms, scale){
    var n = pts.length, keep = new Array(n), i;
    for(i=0; i<n; i++) keep[i] = n < 4;
    if(n < 4) return keep;
    var sm = smooth5(pts), a = anchorOf(sm, ms);
    var R = Math.max(3.0*(scale || 40), 45);
    var near = sm.map(function(q){ return Math.hypot(q[0]-a[0], q[1]-a[1]) <= R; });
    // the longest run of steady frames, allowing up to two strays inside it
    var bestS = 0, bestE = -1, start = -1, gap = 0;
    for(i=0; i<n; i++){
      if(near[i]){
        if(start < 0) start = i;
        gap = 0;
        if(i - start > bestE - bestS){ bestS = start; bestE = i; }
      }else if(start >= 0 && ++gap > 2){ start = -1; gap = 0; }
    }
    for(i=bestS; i<=bestE; i++) keep[i] = near[i];
    return keep;
  }
  function msOf(list, getMs){
    return list.map(function(s, i){ var v = getMs(s, i); return v != null ? v : CORE_WIN[0] + i*33; });
  }
  /* Training targets: keep each target's steady run, drop a target with
     too little of one left. */
  function cleanFixations(model, samples){
    var byG = {}, order = [];
    samples.forEach(function(s){ if(!byG[s.g]){ byG[s.g] = []; order.push(s.g); } byG[s.g].push(s); });
    var recs = order.map(function(g){
      var list = byG[g];
      return { list: list, pts: list.map(function(s){ return model.predict(s.f); }), ms: msOf(list, function(s){ return s.ms; }) };
    });
    var scale = steadyScale(recs), out = [];
    recs.forEach(function(r){
      var keep = steadyMask(r.pts, r.ms, scale);
      var kept = r.list.filter(function(_, i){ return keep[i]; });
      if(kept.length >= 6) Array.prototype.push.apply(out, kept);
    });
    return out;
  }
  /* Held-out or tune-up targets: the trimmed average prediction for each. */
  function targetMeans(predict, records){
    var recs = records.filter(function(r){ return r.pts && r.pts.length >= 3; }).map(function(r){
      return { tx: r.tx, ty: r.ty, pts: r.pts.map(predict), ms: msOf(r.pts, function(_, i){ return r.ts ? r.ts[i] : null; }) };
    });
    var scale = steadyScale(recs);
    return recs.map(function(r){
      var keep = steadyMask(r.pts, r.ms, scale), sx = 0, sy = 0, n = 0;
      r.pts.forEach(function(q, i){ if(keep[i]){ sx += q[0]; sy += q[1]; n++; } });
      if(!n){ r.pts.forEach(function(q){ sx += q[0]; sy += q[1]; n++; }); }
      return { px: sx/n, py: sy/n, tx: r.tx, ty: r.ty, n: n };
    });
  }

  /* ======================================================================
     FIXATION FILTER
     Eyes do not move smoothly. They hold still (fixations, 200-600ms) and
     then jump (saccades, 20-80ms). A plain low-pass filter forces a choice
     between steady-but-laggy and responsive-but-jittery. This filter does
     not choose, because it works out which of the two is happening:

       inside a fixation   the estimate is an average of the samples
                           since the fixation began, the older ones
                           fading out over about 1.5s - so the longer
                           someone holds still the steadier it gets (the
                           shape of a dwell selection), yet a small drift
                           is still followed
       a big jump          two consecutive samples agreeing on somewhere
                           far away: the output goes straight there
       a smaller move      the newest 3, 5, 8 or 12 samples, as a group,
                           sit somewhere the rest of the fixation does not,
                           by more than noise can explain: restart there

     "More than noise can explain" is a proper statistical test, sized
     from this person's own measured scatter AND from how that scatter
     behaves over time. Webcam gaze noise is not independent frame to
     frame - it wanders, with the landmark model's own jitter and with
     every small sway of the head - and a filter that assumes otherwise
     mistakes each wander for a small eye movement, which is exactly what
     a "jumpy" cursor is. So the test is calibrated twice: once from the
     measured frame-to-frame correlation (rho), and once more empirically
     (kappa): the same test is run over the validation targets, where the
     eyes were known to be still, and its threshold scaled until it would
     have stayed quiet there. The result is set for roughly one false move
     every couple of minutes of steady looking.

     Two smaller touches: a lone wild sample is held rather than followed
     (it cannot find a partner), and samples from the first 200ms of a
     fixation - while the eye may still be landing a corrective saccade -
     count for less, fading in to full weight, so undershooting a big jump
     does not drag the estimate short.

     IT KEEPS MEASURING. The noise it was sized from was measured at
     calibration; the light, the distance, tiredness or a tremor can change
     it afterwards. So inside every steady look the filter goes on
     measuring how far the samples really scatter, and slowly resizes
     itself to match: shakier input gets more patience before anything
     counts as a move, steadier input gets a quicker, tighter cursor. It
     never strays outside 0.6 to 2.2 times what the calibration measured.
     ====================================================================== */
  var FF_KS = [3, 5, 8, 12], FF_CHI2 = 26, FF_MIN_SHIFT = 18, FF_TAU_MS = 1500;

  // Variance of the mean of k consecutive samples, as a fraction of one
  // sample's variance, for noise with lag-1 correlation rho (AR(1)).
  function arVar(k, rho){
    if(k <= 1) return 1;
    var sum = k, r = 1;
    for(var m=1; m<k; m++){ r *= rho; sum += 2*(k-m)*r; }
    return sum/(k*k);
  }
  /* kappa: how much bigger the move statistic really runs on still eyes
     than the AR(1) model predicts. lists: arrays of [x,y] from fixations
     known to be steady. */
  function moveTestKappa(lists, sigma, rho){
    var sa2 = sigma*sigma/2, ratio = 0, cnt = 0;
    if(!(sa2 > 0)) return 1;
    lists.forEach(function(pts){
      var n = pts.length;
      for(var j=7; j<=n; j++){
        for(var ki=0; ki<FF_KS.length; ki++){
          var k = FF_KS[ki];
          if(j < k + 4) break;
          var ax = 0, ay = 0, bx = 0, by = 0, i;
          for(i=j-k; i<j; i++){ ax += pts[i][0]; ay += pts[i][1]; }
          for(i=0; i<j-k; i++){ bx += pts[i][0]; by += pts[i][1]; }
          ax /= k; ay /= k; bx /= (j-k); by /= (j-k);
          ratio += ((ax-bx)*(ax-bx) + (ay-by)*(ay-by)) / (sa2*(arVar(k, rho) + arVar(j-k, rho)));
          cnt++;
        }
      }
    });
    // a 2-degree-of-freedom statistic averages 2 when the model is right
    return cnt >= 30 ? Math.max(1, Math.min(8, ratio/cnt/2)) : 1.5;
  }

  function FixationFilter(opts){
    opts = opts || {};
    // sigma: 2-D RMS scatter of single raw samples during a fixation (px)
    // rho:   correlation of that scatter between consecutive frames
    // kappa: empirical correction on top of rho (see moveTestKappa)
    this.sigma = opts.sigma || (opts.threshPx ? opts.threshPx/2.2 : 60);
    this.rho = (opts.rho != null && isFinite(opts.rho)) ? Math.max(0, Math.min(0.9, opts.rho)) : 0.3;
    this.kappa = (opts.kappa != null && isFinite(opts.kappa)) ? Math.max(1, Math.min(8, opts.kappa)) : 1.5;
    this.maxN = opts.maxN || 45;
    this.settleMs = opts.settleMs != null ? opts.settleMs : 200;
    this.chi2 = opts.chi2 || FF_CHI2;
    this.tauMs = opts.tauMs != null ? opts.tauMs : FF_TAU_MS;
    this.adapt = !!opts.adapt; this.sigma0 = this.sigma; this.s2 = this.sigma*this.sigma;
    this.vk = [1];
    for(var k=1; k<=this.maxN; k++) this.vk.push(arVar(k, this.rho));
    this.reset();
  }
  FixationFilter.prototype.reset = function(){
    this.x = null; this.y = null; this.t = 0; this.pend = []; this.win = []; this.t0 = 0;
    this.prev = null; this.restartT = -Infinity;
  };
  FixationFilter.prototype._restart = function(pts){
    // remember the fixation being left, in case it has to be taken back
    if(this.win.length) this.prev = { win: this.win, t0: this.t0 };
    this.restartT = pts[pts.length-1][2];
    this.win = pts.slice(); this.t0 = pts[0][2];
    this._estimate();
  };
  /* Take back everything since time `since`. Called when a blink begins:
     the lids start to fall a frame or two before a blink is recognised,
     and those frames drag the iris estimate downward - enough, now and
     then, to look like a real eye movement. Undoing them means a blink
     never moves the cursor. */
  FixationFilter.prototype.rewind = function(since){
    this.pend.length = 0;
    if(this.restartT >= since && this.prev){
      this.win = this.prev.win; this.t0 = this.prev.t0; this.prev = null; this.restartT = -Infinity;
    }
    var w = this.win;
    while(w.length > 1 && w[w.length-1][2] >= since) w.pop();
    if(w.length) this._estimate();
    return { x: this.x, y: this.y };
  };
  FixationFilter.prototype._estimate = function(){
    var w = this.win, n = w.length, i, sm = this.settleMs, tNow = n ? w[n-1][2] : 0, tau = this.tauMs;
    // early samples fade in: weight 0.25 at the fixation's start, 1 by
    // settleMs; and older samples fade out with a ~1.5s time constant, so
    // a small shift too subtle for the move test is still followed
    // smoothly, rather than waiting for the whole window to turn over.
    // (0.6s followed faster still, but nearly doubled the jitter.)
    var base = new Array(n), mx = 0, my = 0, sw = 0;
    for(i=0; i<n; i++){
      var age = w[i][2] - this.t0;
      base[i] = (sm > 0 ? Math.max(0.25, Math.min(1, age/sm)) : 1) * (tau > 0 ? Math.exp(-(tNow - w[i][2])/tau) : 1) * (w[i][3] || 1);
      mx += base[i]*w[i][0]; my += base[i]*w[i][1]; sw += base[i];
    }
    mx /= sw; my /= sw;
    if(n >= 5){
      // one robust step: a sample far from the rest counts for less (Huber)
      var c = 2.0*this.sigma, sx = 0, sy = 0, sw2 = 0;
      for(i=0; i<n; i++){
        var d = Math.hypot(w[i][0]-mx, w[i][1]-my), wt = base[i]*(d > c ? c/d : 1);
        sx += wt*w[i][0]; sy += wt*w[i][1]; sw2 += wt;
      }
      mx = sx/sw2; my = sy/sw2;
    }
    this.x = mx; this.y = my;
  };
  FixationFilter.prototype.push = function(x, y, t, trust){
    trust = trust > 0 ? Math.min(1, trust) : 1;
    if(this.x === null){ this._restart([[x, y, t, trust]]); return { x:x, y:y, jump:true }; }
    this.t = t;
    var big = Math.max(3.0*this.sigma, 90);
    var d = Math.hypot(x - this.x, y - this.y);
    if(d > big){
      this.pend.push([x, y, t, trust]);
      if(this.pend.length > 3) this.pend.shift();
      var np = this.pend.length;
      if(np >= 2){
        var a = this.pend[np-2], b = this.pend[np-1];
        if(Math.hypot(a[0]-b[0], a[1]-b[1]) < Math.max(3.0*this.sigma, 80)){
          this._restart([a, b]); this.pend.length = 0;
          return { x:this.x, y:this.y, jump:true };
        }
      }
      return { x:this.x, y:this.y, jump:false };
    }
    this.pend.length = 0;
    this.win.push([x, y, t, trust]);
    if(this.win.length > this.maxN) this.win.shift();
    var n = this.win.length, sa2 = this.sigma*this.sigma/2;
    for(var ki=0; ki<FF_KS.length; ki++){
      var k = FF_KS[ki];
      if(n < k + 4) break;
      var ax = 0, ay = 0, bx = 0, by = 0, i;
      for(i=n-k; i<n; i++){ ax += this.win[i][0]; ay += this.win[i][1]; }
      for(i=0; i<n-k; i++){ bx += this.win[i][0]; by += this.win[i][1]; }
      ax /= k; ay /= k; bx /= (n-k); by /= (n-k);
      var D2 = (ax-bx)*(ax-bx) + (ay-by)*(ay-by);
      var v = this.kappa*sa2*(this.vk[k] + this.vk[Math.min(n-k, this.maxN)]);
      if(D2 > this.chi2*v && D2 > FF_MIN_SHIFT*FF_MIN_SHIFT){
        this._restart(this.win.slice(n-k));
        return { x:this.x, y:this.y, jump:true };
      }
    }
    this._estimate();
    if(this.adapt && n >= 10 && trust >= 0.6){
      // this sample's distance from the settled estimate, corrected for the
      // estimate's own uncertainty; a wild one counts as three sigma at most
      var q2 = ((x-this.x)*(x-this.x) + (y-this.y)*(y-this.y))*n/(n-1), capq = 9*this.s2;
      this.s2 += 0.012*(Math.min(q2, capq) - this.s2);
      var lo = 0.6*this.sigma0, hi = 2.2*this.sigma0;
      this.s2 = Math.max(lo*lo, Math.min(hi*hi, this.s2));
      this.sigma = Math.sqrt(this.s2);
    }
    return { x:this.x, y:this.y, jump:false };
  };

  /* ======================================================================
     SELF-CORRECTION FROM WHAT GETS TYPED
     Calibration is a snapshot. Over a session people slump, lean, and the
     light changes, and a fixed model drifts. But every key the person
     selects and does NOT take back is a free new calibration point: they
     were looking at that key. So is every mistake that gets corrected: if
     a key is backspaced and a neighbour is picked straight afterwards, the
     first look was almost certainly meant for the neighbour too.

     Each lesson is the gap between where the model thought they were
     looking and where the key was. The gaps are read as a smooth pattern
     of error over the screen, in three layers - everything shifted (which
     is what a slump does), shifted more on one side or one edge (a turn or
     a lean), and small local quirks - each with its own expected size and
     its own rate of going out of date. What the next look should be
     corrected by is then worked out from all the lessons at once, weighing
     each by how near, how recent and how noisy it is (this is Gaussian
     process regression). One lesson moves things a little; several that
     agree move them decisively; one that flatly contradicts the rest is
     held back until a second one agrees with it.

     AND IT CHECKS ITSELF. There is a trap here: the correction helps decide
     which key gets selected, and the selected key then seems to confirm the
     correction. Someone gazing around at nothing in particular would teach
     it a drift that does not exist. (The first live tests did exactly that.)
     So it is judged by something it cannot influence: people who are really
     typing look near the MIDDLE of keys, people who are not land anywhere
     on them. With every lesson it works out where the look would have
     fallen on its key with the whole correction applied. Tightly around the
     middle: the correction is trusted. Spread evenly over the keys: it is
     turned down, all the way to nothing - and back up when it earns it.
     The page helps too, by not sending lessons from letters that cannot be
     what anyone was typing.
     ====================================================================== */
  function DriftCorrector(opts){
    opts = opts || {};
    this.sShift = opts.sShift || 45; this.sSlope = opts.sSlope || 30; this.sLocal = opts.sLocal || 14;
    this.bw = opts.bandwidthPx || 260; this.noise = opts.noisePx || 28; this.aim = opts.aim != null ? opts.aim : 0.20;
    this.tauShift = opts.tauMs || 5*60*1000; this.tauLocal = opts.tauLocalMs || 20*60*1000;
    this.maxPx = opts.maxPx || 260; this.cap = opts.cap || 48;
    this.cx = opts.cx || 768; this.cy = opts.cy || 432; this.rx = opts.rx || 768; this.ry = opts.ry || 432;
    this.clear();
  }
  DriftCorrector.prototype.setScreen = function(W, H){
    // sizes were tuned on a 1536x864 page; everything scales with the screen
    var k = Math.hypot(W, H)/1762;
    this.cx = W/2; this.cy = H/2; this.rx = W/2; this.ry = H/2;
    this.sShift = 45*k; this.sSlope = 30*k; this.sLocal = 14*k; this.bw = 260*k; this.noise = 28*k; this.maxPx = 260*k;
    this.dirty = true;
  };
  DriftCorrector.prototype._k = function(p, q){
    var u1 = (p.mx-this.cx)/this.rx, v1 = (p.my-this.cy)/this.ry, u2 = (q.mx-this.cx)/this.rx, v2 = (q.my-this.cy)/this.ry;
    var dt = Math.abs(p.t - q.t), dx = p.mx-q.mx, dy = p.my-q.my;
    return (this.sShift*this.sShift + this.sSlope*this.sSlope*(u1*u2 + v1*v2))*Math.exp(-dt/this.tauShift)
         + this.sLocal*this.sLocal*Math.exp(-(dx*dx + dy*dy)/(2*this.bw*this.bw) - dt/this.tauLocal);
  };
  DriftCorrector.prototype._solve = function(){
    var n = this.pairs.length, K = new Float64Array(n*n), i, j, P = this.pairs, self = this;
    for(i=0; i<n; i++) for(j=0; j<=i; j++) K[i*n+j] = this._k(P[i], P[j]);
    // sideways and up-down separately: a key's width and height differ
    var axis = function(nk, rk){
      var A = Float64Array.from(K), b = new Float64Array(n);
      for(i=0; i<n; i++){ A[i*n+i] += P[i][nk]*P[i][nk]; b[i] = P[i][rk]; }
      if(n) cholSolveInPlace(A, n, b, 1);
      return { L: A, a: b };
    };
    this.X = axis('nx', 'rx'); this.Y = axis('ny', 'ry');
    this.dirty = false;
  };
  DriftCorrector.prototype._raw = function(x, y, t){
    var n = this.pairs.length;
    if(!n) return [0, 0];
    if(this.dirty) this._solve();
    var q = { mx: x, my: y, t: t }, ox = 0, oy = 0;
    for(var i=0; i<n; i++){ var k = this._k(q, this.pairs[i]); ox += k*this.X.a[i]; oy += k*this.Y.a[i]; }
    var m = Math.hypot(ox, oy);
    if(m > this.maxPx){ ox *= this.maxPx/m; oy *= this.maxPx/m; }
    return [ox, oy];
  };
  DriftCorrector.prototype.offset = function(x, y, t){
    var o = this._raw(x, y, t);
    return [o[0]*this.trust, o[1]*this.trust];
  };
  // How unsure the correction is at a point (px, one sigma, sideways).
  DriftCorrector.prototype.sigma = function(x, y, t){
    var q = { mx: x, my: y, t: t }, n = this.pairs.length, prior = this._k(q, q);
    if(!n) return Math.sqrt(prior);
    if(this.dirty) this._solve();
    var z = new Float64Array(n), s = 0, L = this.X.L;
    for(var i=0; i<n; i++){ var v = this._k(q, this.pairs[i]); for(var j=0; j<i; j++) v -= L[i*n+j]*z[j]; z[i] = v/L[i*n+i]; s += z[i]*z[i]; }
    return Math.sqrt(Math.max(0, prior - s));
  };
  /* mx,my: where the model said (before this correction); tx,ty: the middle
     of the key. opts: w, h - the key's size; noise - how much vaguer than a
     normal lesson this one is. */
  DriftCorrector.prototype.add = function(mx, my, tx, ty, t, opts){
    var rx = tx - mx, ry = ty - my;
    if(!isFinite(rx) || !isFinite(ry) || Math.hypot(rx, ry) > this.maxPx*1.6) return false;
    opts = opts || {};
    var nz = opts.noise || 1;
    var p = { mx: mx, my: my, rx: rx, ry: ry, t: t,
              nx: nz*Math.hypot(this.noise, this.aim*(opts.w || 0)), ny: nz*Math.hypot(this.noise, this.aim*(opts.h || 0)) };
    var o = this._raw(mx, my, t);
    // Where on the key would this look have fallen, fully corrected? 0 is the
    // middle, 1 the edge; squared, an even spread averages a third, people
    // really typing about a seventh. With no key size given, nothing is judged.
    if(opts.w > 0 && opts.h > 0){
      var zx = (o[0] - rx)/(opts.w/2), zy = (o[1] - ry)/(opts.h/2);
      var z2 = (Math.min(4, zx*zx) + Math.min(4, zy*zy))/2;
      this.zS = 0.92*this.zS + z2; this.zN = 0.92*this.zN + 1;
      var q = (this.zS + 5*0.15)/(this.zN + 5);
      this.trust = Math.max(0, Math.min(1, (0.29 - q)/0.08));
    }
    var s = this.sigma(mx, my, t), gx = Math.abs(rx - o[0])/Math.hypot(s, p.nx), gy = Math.abs(ry - o[1])/Math.hypot(s, p.ny);
    if(this.pairs.length >= 3 && Math.hypot(gx, gy) > 3.2){
      // surprising: believe it only if the lesson before it was surprising the same way
      var h = this.held; this.held = p;
      if(!h || t - h.t > 60000 || Math.hypot(h.rx - rx, h.ry - ry) > 1.8*Math.max(p.nx, p.ny)) return false;
      this._push(h);
    }
    this.held = null;
    this._push(p);
    return true;
  };
  DriftCorrector.prototype._push = function(p){
    this.pairs.push(p);
    if(this.pairs.length > this.cap) this.pairs.shift();
    this.dirty = true;
  };
  DriftCorrector.prototype.clear = function(){
    this.pairs = []; this.held = null; this.dirty = true; this.zS = 0; this.zN = 0; this.trust = 1;
  };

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
    // Unsmoothed, the score can jump for a single frame. The middle of the
    // last three ignores that, so a flicker can neither start a blink nor
    // cut a deliberate one in two; everything is then one frame late, which
    // the start time below allows for.
    var c0 = c, p1 = this.c1 != null ? this.c1 : c, p2 = this.c2 != null ? this.c2 : p1;
    this.c2 = p1; this.c1 = c0;
    c = Math.max(Math.min(c0, p1), Math.min(Math.max(c0, p1), p2));
    var tp = this.tp != null && t - this.tp < 120 ? this.tp : t;
    this.tp = t;
    this.buf.push(c); if(this.buf.length > 300) this.buf.shift();
    if(++this.n % 20 === 0 && this.buf.length >= 30){
      var s = this.buf.slice().sort(function(a, b){ return a-b; });
      this.base = Math.min(0.5, s[Math.floor(s.length*0.2)]);
    }
    var closeThr = this.base + 0.45*(1 - this.base);
    var openThr = this.base + 0.22*(1 - this.base);
    var ev = null;
    if(!this.closed && c >= closeThr){ this.closed = true; this.t0 = tp; }
    else if(this.closed && c <= openThr){
      this.closed = false; this.lastOpenT = t;
      var dur = tp - this.t0;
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
  /* Records that carry timing (r.ts: ms since the dot appeared) are
     trimmed to the frames where the eyes were actually on the target - see
     WHICH FRAMES TO BELIEVE. Without that, a late reaction or a glance away
     would be scored as tracker error, and worse, inflate the measured
     scatter that the fixation filter is then tuned from. */
  function accuracyStats(records, geo){
    geo = geo || {};
    var timed = function(r){ return r.pts && r.ts && r.ts.length === r.pts.length && r.pts.length >= 4; };
    var tl = records.filter(timed);
    var scale = tl.length ? steadyScale(tl.map(function(r){ return { pts: r.pts, ms: r.ts }; })) : 0;
    var per = [], errs = [], sds2 = [], rnum = 0, rden = 0, lists = [];
    records.forEach(function(r){
      if(!r.pts || r.pts.length < 3) return;
      var pts = r.pts;
      if(timed(r)){
        var keep = steadyMask(pts, r.ts, scale);
        var kept = pts.filter(function(_, i){ return keep[i]; });
        if(kept.length >= 3) pts = kept;
      }
      var mx = 0, my = 0, i;
      pts.forEach(function(p){ mx += p[0]; my += p[1]; });
      mx /= pts.length; my /= pts.length;
      var v = 0;
      pts.forEach(function(p){ v += (p[0]-mx)*(p[0]-mx) + (p[1]-my)*(p[1]-my); });
      for(i=1; i<pts.length; i++) rnum += (pts[i][0]-mx)*(pts[i-1][0]-mx) + (pts[i][1]-my)*(pts[i-1][1]-my);
      rden += v;
      var sd = Math.sqrt(v / pts.length);
      var e = Math.hypot(mx - r.tx, my - r.ty);
      per.push({ tx:r.tx, ty:r.ty, mx:mx, my:my, err:e, sd:sd, n:pts.length });
      errs.push(e); sds2.push(sd*sd); lists.push(pts);
    });
    if(!per.length) return null;
    var acc = errs.reduce(function(a, b){ return a+b; }, 0) / errs.length;
    var prec = Math.sqrt(sds2.reduce(function(a, b){ return a+b; }, 0) / sds2.length);
    // Lag-1 correlation, corrected for the known downward bias of the
    // estimate on short records (Kendall: E[r] ~ rho - (1 + 3 rho)/n).
    var rho = 0.3;
    if(rden > 0){
      var r1 = rnum/rden, nAvg = lists.length ? lists.reduce(function(a, l){ return a + l.length; }, 0)/lists.length : 30;
      rho = Math.max(0, Math.min(0.9, r1 + (1 + 3*r1)/Math.max(8, nAvg)));
    }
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
      degMeasured: !!geo.measured,
      // how much the scatter carries over from one frame to the next, and
      // how much more the filter's move test should allow on top of that
      rho: rho,
      kappa: moveTestKappa(lists, prec, rho)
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
  /* A dot that was not looked at would ruin it, and one glance away in a
     dozen dots is normal. Whatever moved, it moved every dot by roughly the
     same amount - so a dot whose gap is wildly unlike the typical gap is set
     aside first (never more than a third of them). */
  function straysOf(pairs, Wd, Hd){
    var gx = medianOf(pairs.map(function(p){ return p.tx - p.px; })), gy = medianOf(pairs.map(function(p){ return p.ty - p.py; }));
    var d = pairs.map(function(p){ return Math.hypot(p.tx - p.px - gx, p.ty - p.py - gy); });
    var lim = Math.max(3.5*medianOf(d), 0.085*Math.hypot(Wd, Hd));
    return pairs.map(function(p, i){ return { i: i, d: d[i] }; }).filter(function(q){ return q.d > lim; })
                .sort(function(a, b){ return b.d - a.d; }).slice(0, Math.floor(pairs.length/3)).map(function(q){ return q.i; });
  }
  function fitTuneUp(all, Wd, Hd){
    var off = {}; straysOf(all, Wd, Hd).forEach(function(i){ off[i] = true; });
    var pairs = all.filter(function(_, i){ return !off[i]; });
    var r = fitTuneUpOn(pairs, Wd, Hd);
    r.ignored = all.length - pairs.length;
    return r;
  }
  function fitTuneUpOn(pairs, Wd, Hd){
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
      { kind:'affine', fit: function(ps){ return fitAffine(ps, Wd, Hd, 2.0); } },
      { kind:'affine', free: true, fit: function(ps){ return fitAffine(ps, Wd, Hd, 0.4); } }
    ];
    var errs = {};
    opts.forEach(function(o){ o.err = errOf(o.fit); errs[o.kind] = errs[o.kind] != null ? Math.min(errs[o.kind], o.err) : o.err; });
    var best = opts[0];
    // A more complex correction must beat the simpler one by 8% to be
    // used. Below that, the difference is inside the noise of a dozen
    // targets and the simpler choice is the safer bet.
    opts.forEach(function(o){ if(o.err < best.err*(o.free ? 0.97 : 0.92)) best = o; });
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

       grid     69 fixation targets in random order: a 6x6 grid whose
                outer ring sits close to the screen's edges, a 5x5 grid
                inside it, and eight more right at the corners and edge
                midpoints - so the corners are learned rather than guessed. Random rather than a tidy sweep, so
                slow drift during the session is spread across the screen
                instead of piling up along one edge. Which frames count is
                decided afterwards, from what the eyes actually did.
       pursuit  the dot glides, and the eye follows. Dense coverage fast -
                every frame is a labelled point - including the edges and
                corners a grid cannot densely fill. The eye's lag behind
                the dot is measured afterwards, not assumed.
       head     the dot holds still while the head moves. The ONLY phase
                that teaches the model that head movement is not eye
                movement, and the simulation shows it roughly halving the
                error after someone shifts in their seat.
       check    straight after the dots, the calibration checks its own work:
                a quick model is fitted, every dot is predicted from the
                others, and any dot that does not fit - a glance away, a
                late arrival, a run of blinks, too few clear frames - is
                simply shown again. What it gets the second time replaces
                what it got the first.
       valid    twelve new targets, never used for training, four of
                them near the corners. The accuracy
                reported at the end is measured here, on data the model has
                never seen - not on the data it was fitted to.
     ====================================================================== */
  var FIX = { ringMs: 450, settleMs: 450, needMs: 1050, maxMs: 2100 };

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
  // Twelve validation targets, between the training grid's points and out
  // toward the corners, so the reported accuracy covers the whole screen.
  var VALID_FRACTIONS = [];
  [0.09, 0.51, 0.91].forEach(function(fy){ [0.07, 0.36, 0.64, 0.93].forEach(function(fx){ VALID_FRACTIONS.push([fx, fy]); }); });
  // Eight extra targets at the very corners and edge midpoints - the places
  // a keyboard's outermost keys sit, and where a fit is least constrained.
  // In simulation they cut the corner error by about a sixth.
  var EDGE_EXTRA = [[0.02,0.025],[0.98,0.025],[0.02,0.975],[0.98,0.975],[0.5,0.02],[0.5,0.98],[0.015,0.5],[0.985,0.5]];
  // The head-motion phase: five movements per target, three seconds each.
  var HEAD_MOVES = ['side', 'nod', 'lean', 'height', 'depth'];
  var HEAD_MOVE_MS = 3000, HEAD_SETTLE_MS = 500, HEAD_REC_MS = 700;

  function buildPaths(W, H, speedScale){
    var m = 0.045, speed = 0.36*(speedScale || 1)*W/1000, paths = [];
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
    var ax = 0.45*W, ay = 0.44*H, circ = 2*Math.PI*Math.sqrt((ax*ax + ay*ay)/2);
    paths.push({ dur: 2*circ/speed, pos: function(u){ var th = -2.4 + u*4*Math.PI; return [W/2 + ax*Math.cos(th), H/2 + ay*Math.sin(th)]; } });
    // a 3:2 Lissajous figure - crosses the middle at every angle
    paths.push({ dur: 9000, pos: function(u){ var th = u*2*Math.PI; return [W/2 + 0.45*W*Math.sin(3*th), H/2 + 0.44*H*Math.sin(2*th)]; } });
    return paths;
  }

  function Sequencer(opts){
    var W = opts.W, H = opts.H, mode = opts.mode || 'full';
    this.W = W; this.H = H; this.mode = mode;
    this.getGaze = opts.getGaze || null;
    this.predict = opts.predict || null;   // tune-up only: a saved model's answer for a frame
    var rng = mulberry32(opts.seed || 12345);
    var steps = [];
    var intro = function(ms, title, text){ steps.push({ kind:'intro', ms:ms, title:title, text:text }); };
    var fixes = function(fracs, dest){
      fracs.forEach(function(p, i){ steps.push({ kind:'fix', x:p[0]*W, y:p[1]*H, gid: dest + i, dest: dest }); });
    };
    if(mode === 'full' || mode === 'standard'){
      var brief = mode === 'standard';
      intro(3400, 'Look at each dot', 'Keep your eyes on the dot until it jumps somewhere new. Sit comfortably, keep your head roughly still, and blink whenever you like.');
      // the standard calibration shows 50 of the 69 dots - on rendered faces
      // that costs about a pixel and a half of accuracy and saves two minutes
      fixes(shuffled(rng, brief ? gridFractions(6,5,0.035).concat(gridFractions(4,3,0.2)).concat(EDGE_EXTRA)
                                : gridFractions(6,6,0.035).concat(gridFractions(5,5,0.15)).concat(EDGE_EXTRA)), 'grid');
      steps.push({ kind:'check' });
      intro(3000, 'Now follow it', 'The dot will start gliding around the screen. Follow it smoothly with your eyes.');
      // Two passes at different speeds. Pursuit lag grows with target
      // speed, so two speeds make the lag estimate - and the labels that
      // depend on it - harder to fool.
      var fast = buildPaths(W, H, 1), slow = buildPaths(W, H, 0.62).slice(0, 10);
      var allPaths = brief ? fast.slice(0, 12) : fast.concat(slow);
      allPaths.forEach(function(p, k){ steps.push({ kind:'path', k:k, hold:650, dur:p.dur, def:p }); });
      intro(4400, 'Move your head, not your eyes', 'Keep looking at the dot while you slowly move your head the way it asks: turn, nod, lean sideways, sit up and slump, lean in and out. Only as far as is comfortable - small movements still help.');
      var spots = [[0.5,0.5],[0.22,0.22],[0.78,0.78],[0.78,0.22],[0.22,0.78],[0.5,0.12],[0.5,0.88]];
      (brief ? spots.slice(0, 5) : spots).forEach(function(p, j){
        steps.push({ kind:'head', x:p[0]*W, y:p[1]*H, j:j, ms: HEAD_SETTLE_MS + HEAD_MOVES.length*HEAD_MOVE_MS });
      });
      intro(2800, 'Last part', 'A few more dots. These are never used for learning - they measure how accurate the result really is.');
      fixes(VALID_FRACTIONS, 'valid');
      steps.push({ kind:'check', valid: true });
    }else if(mode === 'tune'){
      intro(2600, 'Quick tune-up', 'Look at each dot until it moves on. This adjusts your saved calibration to where you are sitting now.');
      fixes(shuffled(rng, gridFractions(4,3,0.12)), 'tune');
      steps.push({ kind:'check', tune: true });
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
    steps.forEach(function(s){ total += this._planned(s); }, this);
    this.totalMs = total; this.elapsedPlanned = 0;
  }
  Sequencer.prototype._begin = function(t){
    this.i++;
    if(this.i >= this.steps.length){ this.done = true; this.cur = null; this._settleRechecks(); return; }
    var s = this.steps[this.i];
    this.t0 = t; this.usableMs = 0; this.cur = s;
    if(s.kind === 'fix'){
      s.rec = { tx: s.x, ty: s.y, pts: [], ts: [] };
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
    return s.kind === 'intro' ? s.ms : s.kind === 'fix' ? 1500 : s.kind === 'path' ? s.hold + s.dur : s.kind === 'check' ? 0 : s.ms;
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
    }else if(s.kind === 'check'){
      if(s.tune) this._recheckTune(); else if(s.valid) this._recheckValid(); else this._recheck();
      finished = true;
    }else if(s.kind === 'fix'){
      var recording = tr >= FIX.settleMs;
      if(this.mode === 'measure'){
        // Measuring some other engine's output: sample whatever it reports,
        // on every tick, for a fixed window. Nothing here is learned.
        if(recording && this.getGaze){
          var g = this.getGaze();
          if(g && isFinite(g[0]) && isFinite(g[1])){ s.rec.pts.push([g[0], g[1]]); s.rec.ts.push(tr); }
        }
        if(tr >= FIX.settleMs + FIX.needMs) finished = true;
      }else{
        if(recording && frame && frame.usable && frame.f){
          // Time is counted in USABLE frames, so a blink mid-recording
          // extends the target rather than leaving it short of data.
          this.usableMs += frameDt;
          if(s.dest === 'grid' || s.dest === 'improve') this.samples.push({ f: frame.f, x: s.x, y: s.y, g: s.gid, wg: s.gid, phase: 'grid', t: t, ms: tr });
          else{ s.rec.pts.push(frame.f); s.rec.ts.push(tr); }
        }
        if((recording && this.usableMs >= FIX.needMs) || tr >= FIX.maxMs) finished = true;
      }
    }else if(s.kind === 'path'){
      // The first 350ms of motion are skipped (the eye is still catching
      // up with a dot that has just set off) and so is the last 100ms
      // (people slow down early, knowing it is about to stop).
      if(frame && frame.usable && frame.f && tr >= s.hold + 350 && tr < s.hold + s.dur - 100){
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
      if(frame && frame.usable && frame.f && tr >= HEAD_REC_MS){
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
  /* Find the dots that went wrong and line them up to be shown again. */
  Sequencer.prototype._recheck = function(){
    var bad = [];
    try{ bad = suspectTargets(this); }catch(e){ bad = []; }
    if(!bad.length) return;
    this.rechecked = bad.length;
    var add = [{ kind:'intro', ms: 2200, title: 'A few again', text: 'Checking found ' + bad.length + (bad.length === 1 ? ' dot' : ' dots') + ' that did not come out clearly. Just look at ' + (bad.length === 1 ? 'it' : 'them') + ' once more.' }];
    bad.forEach(function(b){ add.push({ kind:'fix', x: b.x, y: b.y, gid: b.gid + '_again', dest: 'grid', replaces: b.gid }); });
    var total = 0;
    add.forEach(function(q){ total += this._planned(q); }, this);
    this.totalMs += total;
    Array.prototype.splice.apply(this.steps, [this.i + 1, 0].concat(add));
  };
  // a tune-up dot that was plainly not looked at is shown again, once
  Sequencer.prototype._recheckTune = function(){
    var recs = this.tune, pairs = [], idx = [], self = this;
    if(!this.predict) return;
    recs.forEach(function(r, i){
      var p = r.pts.map(self.predict).filter(function(q){ return !!q; });
      if(p.length < 4) return;
      pairs.push({ px: medianOf(p.map(function(q){ return q[0]; })), py: medianOf(p.map(function(q){ return q[1]; })), tx: r.tx, ty: r.ty });
      idx.push(i);
    });
    var bad = pairs.length >= 5 ? straysOf(pairs, this.W, this.H).map(function(k){ return recs[idx[k]]; }) : [];
    recs.forEach(function(r){ if(r.pts.length < 5) bad.push(r); });
    bad = bad.slice(0, 4);
    if(!bad.length) return;
    var add = [];
    bad.forEach(function(r){ r.skip = true; add.push({ kind:'fix', x: r.tx, y: r.ty, gid: 'tune_again', dest: 'tune' }); });
    this.totalMs += 1500*add.length;
    Array.prototype.splice.apply(this.steps, [this.i + 1, 0].concat(add));
  };
  /* The same for the test dots, much more cautiously: re-showing the ones
     that came out badly would flatter the score. Only a dot the eyes were
     plainly nowhere near - six times further off than is typical, and a
     good tenth of the screen - is shown again, once, and whatever comes of
     the second showing is what counts. The results say how many there were. */
  Sequencer.prototype._recheckValid = function(){
    var bad = [];
    try{ bad = absentLooks(this); }catch(e){ bad = []; }
    if(!bad.length) return;
    this.recheckedValid = bad.length;
    var add = [{ kind:'intro', ms: 2000, title: 'Once more', text: 'Your eyes were somewhere else for ' + (bad.length === 1 ? 'one of those dots' : bad.length + ' of those dots') + '. Here ' + (bad.length === 1 ? 'it is' : 'they are') + ' again.' }];
    bad.forEach(function(r){ r.skip = true; add.push({ kind:'fix', x: r.tx, y: r.ty, gid: 'v_again', dest: 'valid' }); });
    var total = 0;
    add.forEach(function(q){ total += this._planned(q); }, this);
    this.totalMs += total;
    Array.prototype.splice.apply(this.steps, [this.i + 1, 0].concat(add));
  };
  // once a dot has been shown again: keep whichever showing is usable
  Sequencer.prototype._settleRechecks = function(){
    var counts = {}, drop = {};
    this.samples.forEach(function(q){ counts[q.g] = (counts[q.g] || 0) + 1; });
    this.steps.forEach(function(q){
      if(!q.replaces) return;
      if((counts[q.gid] || 0) >= 10) drop[q.replaces] = true; else drop[q.gid] = true;
    });
    this.samples = this.samples.filter(function(q){ return !drop[q.g]; });
    this.valid = this.valid.filter(function(r){ return !r.skip; });
    this.tune = this.tune.filter(function(r){ return !r.skip; });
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
      return { phase:'path', progress:progress, target:{ x:p[0], y:p[1], ring: tr < s.hold ? Math.max(0, 1 - tr/FIX.ringMs) : 0, recording: tr >= s.hold + 350 } };
    }
    var mv = headMoveAt(tr) || HEAD_MOVES[0];
    var cov = this.headCov[mv], range = isFinite(cov.max) ? cov.max - cov.min : 0;
    var full = HEAD_MEASURE[mv].full;
    var amount = full ? range / full : (isFinite(cov.max) && cov.max > 0 ? range / (0.15*cov.max) : 0);
    var moveT = Math.max(0, tr - HEAD_SETTLE_MS) % HEAD_MOVE_MS;
    return { phase:'head', progress:progress,
             target:{ x:s.x, y:s.y, ring: Math.max(0, 1 - tr/FIX.ringMs), recording: tr >= HEAD_REC_MS },
             prompt: mv, promptT: moveT / HEAD_MOVE_MS,
             coverage: Math.min(1, amount) };
  };
  function headMoveAt(tr){
    if(tr < HEAD_SETTLE_MS) return null;
    var k = Math.floor((tr - HEAD_SETTLE_MS) / HEAD_MOVE_MS);
    return HEAD_MOVES[Math.min(HEAD_MOVES.length - 1, k)];
  }

  /* Which dots look wrong? Every dot is predicted by a model fitted on the
     OTHER dots; one that lands far from where it was - compared with how
     far dots usually land in this very calibration - was probably not
     being looked at. So is one with hardly any clear, steady frames. */
  function suspectTargets(seq){
    var want = {}, order = [];
    seq.steps.forEach(function(q){ if(q.kind === 'fix' && q.dest === 'grid' && !q.replaces){ want[q.gid] = q; order.push(q.gid); } });
    var pv = provisionalFrom(seq);
    if(!pv) return [];
    var clean = pv.clean, n = {};
    clean.forEach(function(q){ n[q.g] = (n[q.g] || 0) + 1; });
    var plan = planFit(clean, { candidates: [CANDIDATES[0]], edge: false }), res = plan.step(0), groups = groupsOf(plan.samples);
    var err = {}, all = [];
    groups.forEach(function(gr, i){ var o = res.oof[i], e = Math.hypot(o.px - o.tx, o.py - o.ty); err[gr.g] = e; all.push(e); });
    var med = medianOf(all), lim = Math.max(2.8*med, 0.03*Math.hypot(seq.W, seq.H)), out = [];
    order.forEach(function(gid){
      var few = !((n[gid] || 0) >= 9), e = err[gid] || 0;
      if(few || e > lim) out.push({ gid: gid, x: want[gid].x, y: want[gid].y, score: few ? 1e6 : e });
    });
    out.sort(function(a, b){ return b.score - a.score; });
    return out.slice(0, 10);
  }
  /* The last line of defence: a dot that the model, fitted on all the OTHER
     dots, says the eyes were nowhere near is left out of the fit. Never more
     than a third of them, worst first and judged again after every round,
     since a few wild dots drag the model they are judged by. */
  function dropStrays(clean, W, H){
    var kept = clean, dropped = 0, total = {}, n0;
    clean.forEach(function(q){ total[q.g] = 1; });
    n0 = Object.keys(total).length;
    for(var round=0; round<8; round++){
      var plan = planFit(kept, { candidates: [CANDIDATES[0]], edge: false }), res = plan.step(0), groups = groupsOf(plan.samples);
      var rows = groups.map(function(gr, i){
        var o = res.oof[i], u = Math.min(o.tx, W - o.tx)/W, v = Math.min(o.ty, H - o.ty)/H;
        // a dot on the rim is predicted from one side only, so it is allowed to miss by more
        return { g: gr.g, e: Math.hypot(o.px - o.tx, o.py - o.ty)/(u < 0.06 || v < 0.06 ? 1.5 : 1) };
      });
      var med = medianOf(rows.map(function(r){ return r.e; })), lim = Math.max(3.6*med, 0.052*Math.hypot(W, H));
      var out = rows.filter(function(r){ return r.e > lim; }).sort(function(a, b){ return b.e - a.e; }).slice(0, 4);
      out = out.slice(0, Math.max(0, Math.floor(n0/3) - dropped));
      if(!out.length) break;
      var bad = {}; out.forEach(function(r){ bad[r.g] = true; });
      kept = kept.filter(function(q){ return !bad[q.g]; });
      dropped += out.length;
    }
    return { kept: kept, dropped: dropped };
  }
  // a quick model from the dots alone, with its guard
  function provisionalFrom(seq){
    var grid = seq.samples.filter(function(q){ return q.phase === 'grid'; });
    var g = fitGuard(grid.map(function(q){ return { f: q.f, ir: q.f.ir }; })), list = [];
    grid.forEach(function(q){
      var r = applyGuard(g, q.f, q.f.ir);
      if(r.src !== 'neither') list.push({ f: r.f, q: r.w, x: q.x, y: q.y, g: q.g, wg: q.wg, phase: 'grid', ms: q.ms });
    });
    if(list.length < 200) return null;
    var m = fitModel(list, { candidates: [CANDIDATES[0]], edge: false }), clean = cleanFixations(m, list);
    if(clean.length >= 200){ m = fitModel(clean, { candidates: [CANDIDATES[0]], edge: false }); }
    return { guard: g, list: list, clean: clean, model: m };
  }
  function absentLooks(seq){
    var pv = provisionalFrom(seq);
    if(!pv) return [];
    var rows = seq.valid.filter(function(r){ return r.pts.length >= 5; }).map(function(r){
      var xs = [], ys = [];
      r.pts.forEach(function(f){ var a = applyGuard(pv.guard, f, f.ir); if(a.src === 'neither') return; var p = pv.model.predict(a.f); xs.push(p[0]); ys.push(p[1]); });
      return { r: r, e: xs.length >= 4 ? Math.hypot(medianOf(xs) - r.tx, medianOf(ys) - r.ty) : 0 };
    });
    var med = medianOf(rows.map(function(q){ return q.e; })), lim = Math.max(6*med, 0.11*Math.hypot(seq.W, seq.H));
    return rows.filter(function(q){ return q.e > lim; }).sort(function(a, b){ return b.e - a.e; }).slice(0, 3).map(function(q){ return q.r; });
  }
  /* Put every frame of a finished session through the two-eye guard, so the
     model is trained and tested on exactly what it will be fed in use. A
     frame in which neither iris could be found is almost always a lid on
     its way down; it is dropped, as it is in use. */
  function guardSession(seq, guard){
    var one = function(f){
      var r = applyGuard(guard, f, f.ir);
      if(guard && r.src === 'neither') return null;
      r.f.q = r.w;
      return r.f;
    };
    var each = function(list){
      var out = [];
      list.forEach(function(q){ var f = one(q.f); if(f){ q.f = f; q.q = f.q; out.push(q); } });
      return out;
    };
    seq.samples = each(seq.samples); seq.pursuit = each(seq.pursuit);
    [seq.valid, seq.tune].forEach(function(recs){
      (recs || []).forEach(function(r){
        var pts = [], ts = [];
        r.pts.forEach(function(f, i){ var f2 = one(f); if(f2){ pts.push(f2); ts.push(r.ts[i]); } });
        r.pts = pts; r.ts = ts;
      });
    });
    return seq;
  }
  // every frame a session collected, for fitting the guard
  function sessionFrames(seq){
    var out = [];
    seq.samples.forEach(function(q){ out.push({ f: q.f, ir: q.f.ir }); });
    seq.pursuit.forEach(function(q){ out.push({ f: q.f, ir: q.f.ir }); });
    return out;
  }

  /* Turn a finished full session into a training set:
       1. a provisional model from the middle of every target's time on
          screen - the part almost everyone spends looking at it
       2. keep each target's steady run of frames (WHICH FRAMES TO BELIEVE)
       3. refit the provisional model on the cleaned targets
       4. measure the pursuit lag - behind or ahead, per sweep - with it,
          label every sweep frame, and drop the frames that were not
          following the dot */
  function sessionTrainingSet(seq){
    var grid = seq.samples.filter(function(s){ return s.phase === 'grid'; });
    var other = seq.samples.filter(function(s){ return s.phase !== 'grid'; });
    var lag = { lagMs: 0, table: [] }, info = { gridFrames: grid.length, gridKept: grid.length, pursuitFrames: seq.pursuit.length, pursuitKept: 0 };
    var cleanGrid = grid;
    if(grid.length > 40){
      var core = grid.filter(function(s){ return s.ms == null || (s.ms >= CORE_WIN[0] && s.ms <= CORE_WIN[1]); });
      var prov = fitModel(core.length >= 40 ? core : grid, { candidates: [CANDIDATES[0]] });
      var cg = cleanFixations(prov, grid);
      if(cg.length >= 40){
        var ds = dropStrays(cg, seq.W, seq.H);
        cleanGrid = ds.kept; info.strays = ds.dropped;
        prov = fitModel(cleanGrid, { candidates: [CANDIDATES[0]] });
      }
      info.gridKept = cleanGrid.length;
      if(seq.pursuit.length){
        var ps = pursuitSamples(prov, seq);
        lag = ps.lag; info.pursuitKept = ps.samples.length;
        other = other.concat(ps.samples);
      }
    }
    return { samples: cleanGrid.concat(other), lag: lag, info: info };
  }
  function validationStats(model, records, geo, transform){
    var ev = records.map(function(r){
      return { tx: r.tx, ty: r.ty, ts: r.ts, pts: r.pts.map(function(f){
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
    headFit: headFit, findIris: findIris, measureIrises: measureIrises, IrisSizer: IrisSizer, fitGuard: fitGuard, applyGuard: applyGuard, eyesLookOpen: eyesLookOpen,
    planFit: planFit, fitModel: fitModel, hydrate: hydrate,
    serializeModel: serializeModel, deserializeModel: deserializeModel,
    trajAt: trajAt, estimatePursuitLag: estimatePursuitLag,
    cleanFixations: cleanFixations, sessionFrames: sessionFrames, guardSession: guardSession, suspectTargets: suspectTargets, GUARD_V: 1, targetMeans: targetMeans, steadyMask: steadyMask, steadyScale: steadyScale,
    fitEdgeCorrection: fitEdgeCorrection, edgeApply: edgeApply,
    CORE_WIN: CORE_WIN, N_EFF: N_EFF, moveTestKappa: moveTestKappa, arVar: arVar,
    FixationFilter: FixationFilter, DriftCorrector: DriftCorrector, BlinkDetector: BlinkDetector,
    accuracyStats: accuracyStats, fitAffine: fitAffine, applyAffine: applyAffine, fitTuneUp: fitTuneUp,
    // exposed for the test suite
    _cholSolveInPlace: cholSolveInPlace, _makeBasis: makeBasis, _featureStats: featureStats,
    _prepareSamples: prepareSamples, _mulberry32: mulberry32, _gauss: gauss
  };
});
