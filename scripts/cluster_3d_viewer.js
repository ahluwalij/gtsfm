/*
 * Interactive point-cloud viewer for clusters.html, inlined by scripts/cluster_photos.py.
 *
 * Each .r3d element holds a canvas, control buttons and either an inline application/json
 * script with the export from scripts/export_cluster_3d.py or a data-src to fetch it from. Rendering uses WebGL and falls back to a 2D canvas when WebGL is
 * unavailable. No libraries and no network access beyond the optional data-src.
 *
 * Gestures: one finger or mouse drag orbits; pinch zooms and two-finger drag pans;
 * wheel zooms; right-drag or shift-drag pans; double-click resets.
 */
(function () {
  "use strict";

  var FOV = (50 * Math.PI) / 180;
  var BACKGROUND = [0.059, 0.145, 0.188];
  var CAMERA_COLOR = [1.0, 0.6, 0.15];
  var POINT_SIZES = [1, 1.5, 2, 3, 4, 5, 6, 8, 10];
  var DEFAULT_SIZE_INDEX = 3;
  var ORBIT_SPEED = 0.008;
  var SPIN_SPEED = 0.35;
  var PITCH_LIMIT = 1.45;

  // ---------- Vector and matrix helpers (4x4 matrices are column-major, as WebGL expects).

  function add(a, b) {
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  }

  function sub(a, b) {
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  }

  function mul(a, s) {
    return [a[0] * s, a[1] * s, a[2] * s];
  }

  function dot(a, b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }

  function cross(a, b) {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  }

  function length(a) {
    return Math.sqrt(dot(a, a));
  }

  function normalize(a) {
    var n = length(a);
    return n > 1e-12 ? mul(a, 1 / n) : [0, 0, 0];
  }

  function perspective(fovy, aspect, near, far) {
    var f = 1 / Math.tan(fovy / 2);
    var nf = 1 / (near - far);
    return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0];
  }

  function lookAt(eye, target, up) {
    var z = normalize(sub(eye, target));
    var x = normalize(cross(up, z));
    var y = cross(z, x);
    return [
      x[0], y[0], z[0], 0,
      x[1], y[1], z[1], 0,
      x[2], y[2], z[2], 0,
      -dot(x, eye), -dot(y, eye), -dot(z, eye), 1
    ];
  }

  function multiply(a, b) {
    var out = new Array(16);
    for (var c = 0; c < 4; c++) {
      for (var r = 0; r < 4; r++) {
        var s = 0;
        for (var k = 0; k < 4; k++) {
          s += a[k * 4 + r] * b[c * 4 + k];
        }
        out[c * 4 + r] = s;
      }
    }
    return out;
  }

  // ---------- Scene: typed arrays for points and camera frustum lines, plus a natural orbit frame.

  function buildScene(data) {
    var points = data.points || [];
    var cameras = data.cameras || [];
    var n = points.length;
    var positions = new Float32Array(n * 3);
    var colors = new Float32Array(n * 3);
    for (var i = 0; i < n; i++) {
      var p = points[i];
      positions[i * 3] = p[0];
      positions[i * 3 + 1] = p[1];
      positions[i * 3 + 2] = p[2];
      colors[i * 3] = p[3] / 255;
      colors[i * 3 + 1] = p[4] / 255;
      colors[i * 3 + 2] = p[5] / 255;
    }

    // Handheld photos are mostly upright, so the mean camera "up" is a good scene up.
    var up = [0, 0, 0];
    var forward = [0, 0, 0];
    var radius = 1;
    cameras.forEach(function (cam) {
      up = add(up, cam.up);
      forward = add(forward, cam.forward);
      radius = Math.max(radius, Math.min(3, length(cam.center)));
    });
    up = length(up) > 1e-6 ? normalize(up) : [0, 1, 0];
    var level = sub(forward, mul(up, dot(forward, up)));
    if (length(level) < 1e-6) {
      level = Math.abs(up[0]) < 0.9 ? cross(up, [1, 0, 0]) : cross(up, [0, 1, 0]);
    }
    level = normalize(level);

    var lines = [];
    var size = 0.08;
    cameras.forEach(function (cam) {
      var tanV = Math.tan(((cam.fov_deg || 55) * Math.PI) / 360);
      var tanH = cam.fov_x_deg ? Math.tan((cam.fov_x_deg * Math.PI) / 360) : tanV * (cam.aspect || 4 / 3);
      var c = cam.center;
      var ahead = add(c, mul(cam.forward, size));
      var r = mul(cam.right, size * tanH);
      var u = mul(cam.up, size * tanV);
      var tl = add(sub(ahead, r), u);
      var tr = add(add(ahead, r), u);
      var br = sub(add(ahead, r), u);
      var bl = sub(sub(ahead, r), u);
      var tip = add(add(ahead, u), mul(u, 0.6));
      lines.push(c, tl, c, tr, c, br, c, bl, tl, tr, tr, br, br, bl, bl, tl, tl, tip, tip, tr);
    });
    var lineCount = lines.length;
    var linePositions = new Float32Array(lineCount * 3);
    var lineColors = new Float32Array(lineCount * 3);
    for (var j = 0; j < lineCount; j++) {
      linePositions.set(lines[j], j * 3);
      lineColors.set(CAMERA_COLOR, j * 3);
    }

    return {
      count: n,
      positions: positions,
      colors: colors,
      lineCount: lineCount,
      linePositions: linePositions,
      lineColors: lineColors,
      up: up,
      // The orbit starts behind the cameras, looking the way they looked.
      back: mul(level, -1),
      side: normalize(cross(up, mul(level, -1))),
      radius: radius
    };
  }

  // ---------- Renderers. Both expose draw(mvp, pixelSize, showCameras, nearW).

  var VERTEX_SHADER =
    "attribute vec3 aPos;\n" +
    "attribute vec3 aColor;\n" +
    "uniform mat4 uMvp;\n" +
    "uniform float uSize;\n" +
    "varying vec3 vColor;\n" +
    "void main() {\n" +
    "  gl_Position = uMvp * vec4(aPos, 1.0);\n" +
    "  gl_PointSize = clamp(uSize / max(gl_Position.w, 1e-4), 1.0, 64.0);\n" +
    "  vColor = aColor;\n" +
    "}\n";

  var FRAGMENT_SHADER =
    "precision mediump float;\n" +
    "uniform float uRound;\n" +
    "varying vec3 vColor;\n" +
    "void main() {\n" +
    "  if (uRound > 0.5) {\n" +
    "    vec2 c = gl_PointCoord - vec2(0.5);\n" +
    "    if (dot(c, c) > 0.25) discard;\n" +
    "  }\n" +
    "  gl_FragColor = vec4(vColor, 1.0);\n" +
    "}\n";

  function compile(gl, type, source) {
    var shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(shader) || "shader compile failed");
    }
    return shader;
  }

  function webglRenderer(canvas, scene) {
    var options = { antialias: true, alpha: false, preserveDrawingBuffer: false };
    var gl = canvas.getContext("webgl", options) || canvas.getContext("experimental-webgl", options);
    if (!gl) {
      return null;
    }
    var res = null;

    function buffer(array) {
      var b = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.bufferData(gl.ARRAY_BUFFER, array, gl.STATIC_DRAW);
      return b;
    }

    function init() {
      var program = gl.createProgram();
      gl.attachShader(program, compile(gl, gl.VERTEX_SHADER, VERTEX_SHADER));
      gl.attachShader(program, compile(gl, gl.FRAGMENT_SHADER, FRAGMENT_SHADER));
      gl.linkProgram(program);
      if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
        throw new Error(gl.getProgramInfoLog(program) || "program link failed");
      }
      res = {
        program: program,
        aPos: gl.getAttribLocation(program, "aPos"),
        aColor: gl.getAttribLocation(program, "aColor"),
        uMvp: gl.getUniformLocation(program, "uMvp"),
        uSize: gl.getUniformLocation(program, "uSize"),
        uRound: gl.getUniformLocation(program, "uRound"),
        points: buffer(scene.positions),
        colors: buffer(scene.colors),
        lines: buffer(scene.linePositions),
        lineColors: buffer(scene.lineColors)
      };
    }

    function bind(positions, colors) {
      gl.bindBuffer(gl.ARRAY_BUFFER, positions);
      gl.enableVertexAttribArray(res.aPos);
      gl.vertexAttribPointer(res.aPos, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, colors);
      gl.enableVertexAttribArray(res.aColor);
      gl.vertexAttribPointer(res.aColor, 3, gl.FLOAT, false, 0, 0);
    }

    init();
    return {
      kind: "webgl",
      lost: false,
      restore: init,
      draw: function (mvp, pixelSize, showCameras) {
        if (this.lost || gl.isContextLost()) {
          return;
        }
        gl.viewport(0, 0, canvas.width, canvas.height);
        gl.clearColor(BACKGROUND[0], BACKGROUND[1], BACKGROUND[2], 1);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        gl.enable(gl.DEPTH_TEST);
        gl.useProgram(res.program);
        gl.uniformMatrix4fv(res.uMvp, false, new Float32Array(mvp));
        gl.uniform1f(res.uSize, pixelSize);
        if (scene.count) {
          gl.uniform1f(res.uRound, 1);
          bind(res.points, res.colors);
          gl.drawArrays(gl.POINTS, 0, scene.count);
        }
        if (showCameras && scene.lineCount) {
          gl.uniform1f(res.uRound, 0);
          bind(res.lines, res.lineColors);
          gl.drawArrays(gl.LINES, 0, scene.lineCount);
        }
      }
    };
  }

  function canvasRenderer(canvas, scene) {
    var ctx = canvas.getContext("2d");
    if (!ctx) {
      return null;
    }
    var n = scene.count;
    var styles = new Array(n);
    for (var i = 0; i < n; i++) {
      styles[i] =
        "rgb(" +
        Math.round(scene.colors[i * 3] * 255) + "," +
        Math.round(scene.colors[i * 3 + 1] * 255) + "," +
        Math.round(scene.colors[i * 3 + 2] * 255) + ")";
    }
    var sx = new Float32Array(n);
    var sy = new Float32Array(n);
    var sw = new Float32Array(n);
    var order = [];

    function project(m, p, k, w, h, out) {
      var x = p[k];
      var y = p[k + 1];
      var z = p[k + 2];
      var cw = m[3] * x + m[7] * y + m[11] * z + m[15];
      if (cw <= 1e-3) {
        return false;
      }
      out[0] = ((m[0] * x + m[4] * y + m[8] * z + m[12]) / cw * 0.5 + 0.5) * w;
      out[1] = (0.5 - ((m[1] * x + m[5] * y + m[9] * z + m[13]) / cw) * 0.5) * h;
      out[2] = cw;
      return true;
    }

    return {
      kind: "2d",
      draw: function (mvp, pixelSize, showCameras) {
        var w = canvas.width;
        var h = canvas.height;
        var q = [0, 0, 0];
        ctx.fillStyle = "rgb(15,37,48)";
        ctx.fillRect(0, 0, w, h);
        order.length = 0;
        for (var i = 0; i < n; i++) {
          if (project(mvp, scene.positions, i * 3, w, h, q)) {
            sx[i] = q[0];
            sy[i] = q[1];
            sw[i] = q[2];
            order.push(i);
          }
        }
        // Painter's algorithm: far points first.
        order.sort(function (a, b) {
          return sw[b] - sw[a];
        });
        for (var k = 0; k < order.length; k++) {
          var j = order[k];
          var s = Math.min(64, Math.max(1, pixelSize / sw[j]));
          ctx.fillStyle = styles[j];
          ctx.fillRect(sx[j] - s / 2, sy[j] - s / 2, s, s);
        }
        if (!showCameras) {
          return;
        }
        ctx.strokeStyle = "rgb(255,153,38)";
        ctx.lineWidth = Math.max(1, Math.round(w / 600));
        ctx.beginPath();
        var a = [0, 0, 0];
        var b = [0, 0, 0];
        for (var e = 0; e < scene.lineCount; e += 2) {
          if (project(mvp, scene.linePositions, e * 3, w, h, a) && project(mvp, scene.linePositions, e * 3 + 3, w, h, b)) {
            ctx.moveTo(a[0], a[1]);
            ctx.lineTo(b[0], b[1]);
          }
        }
        ctx.stroke();
      }
    };
  }

  // ---------- One viewer per .r3d element.

  function loadData(root) {
    var inline = root.querySelector('script[type="application/json"]');
    if (inline) {
      return Promise.resolve(JSON.parse(inline.textContent));
    }
    return fetch(root.getAttribute("data-src")).then(function (response) {
      if (!response.ok) {
        throw new Error("status " + response.status);
      }
      return response.json();
    });
  }

  function Viewer(root, data) {
    var self = this;
    var scene = buildScene(data);
    var canvas = root.querySelector("canvas");
    var message = root.querySelector(".r3d-msg");
    var renderer = null;
    try {
      renderer = webglRenderer(canvas, scene);
    } catch (err) {
      // A context exists but shaders failed; a fresh canvas can still take a 2D context.
      var fresh = canvas.cloneNode(false);
      canvas.parentNode.replaceChild(fresh, canvas);
      canvas = fresh;
      renderer = null;
    }
    if (!renderer) {
      renderer = canvasRenderer(canvas, scene);
    }
    if (!renderer) {
      message.textContent = "This browser cannot draw the 3D view.";
      return;
    }
    message.textContent = renderer.kind === "2d" ? "WebGL unavailable: simplified 2D view." : "";

    var home = { yaw: 0, pitch: 0.3, distance: (scene.radius * 1.1) / Math.sin(FOV / 2) };
    var view = { yaw: 0, pitch: 0, distance: 1, target: [0, 0, 0] };
    var sizeIndex = DEFAULT_SIZE_INDEX;
    var showCameras = true;
    var spinning = false;
    var visible = true;
    var pending = false;
    var lastTime = 0;
    var pointers = {};

    function reset() {
      view.yaw = home.yaw;
      view.pitch = home.pitch;
      view.distance = home.distance;
      view.target = [0, 0, 0];
      request();
    }

    function eye() {
      var cp = Math.cos(view.pitch);
      var dir = add(
        add(mul(scene.back, cp * Math.cos(view.yaw)), mul(scene.side, cp * Math.sin(view.yaw))),
        mul(scene.up, Math.sin(view.pitch))
      );
      return add(view.target, mul(dir, view.distance));
    }

    function resize() {
      var dpr = Math.min(window.devicePixelRatio || 1, 2);
      var w = Math.max(1, Math.round(canvas.clientWidth * dpr));
      var h = Math.max(1, Math.round(canvas.clientHeight * dpr));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      request();
    }

    function draw() {
      var aspect = canvas.width / Math.max(1, canvas.height);
      var near = Math.max(1e-3, view.distance * 0.01);
      var far = view.distance + scene.radius * 6 + 10;
      var mvp = multiply(perspective(FOV, aspect, near, far), lookAt(eye(), view.target, scene.up));
      // Point size is in CSS pixels at the home distance and grows as the view moves closer.
      var dpr = canvas.width / Math.max(1, canvas.clientWidth);
      renderer.draw(mvp, POINT_SIZES[sizeIndex] * dpr * home.distance, showCameras);
    }

    function frame(time) {
      pending = false;
      var dt = lastTime ? Math.min(0.1, (time - lastTime) / 1000) : 0;
      lastTime = time;
      if (spinning && visible && !Object.keys(pointers).length) {
        view.yaw += dt * SPIN_SPEED;
      }
      draw();
      if (spinning && visible) {
        request();
      } else {
        lastTime = 0;
      }
    }

    function request() {
      if (!pending) {
        pending = true;
        window.requestAnimationFrame(frame);
      }
    }

    function orbit(dx, dy) {
      view.yaw -= dx * ORBIT_SPEED;
      view.pitch = Math.max(-PITCH_LIMIT, Math.min(PITCH_LIMIT, view.pitch + dy * ORBIT_SPEED));
    }

    function pan(dx, dy) {
      var forward = normalize(sub(view.target, eye()));
      var right = normalize(cross(forward, scene.up));
      var up = cross(right, forward);
      var perPixel = (2 * view.distance * Math.tan(FOV / 2)) / Math.max(1, canvas.clientHeight);
      view.target = add(view.target, add(mul(right, -dx * perPixel), mul(up, dy * perPixel)));
    }

    function zoom(factor) {
      view.distance = Math.max(0.05, Math.min(50, view.distance * factor));
    }

    // Pointer events cover mouse, pen and touch in current mobile Safari and Chrome.
    canvas.addEventListener("pointerdown", function (e) {
      pointers[e.pointerId] = { x: e.clientX, y: e.clientY, pan: e.button === 1 || e.button === 2 || e.shiftKey };
      try {
        // Keeps the drag alive outside the canvas; it throws if the pointer is already gone.
        canvas.setPointerCapture(e.pointerId);
      } catch (err) {
        // The gesture still works while the pointer stays over the canvas.
      }
      e.preventDefault();
    });

    canvas.addEventListener("pointermove", function (e) {
      var p = pointers[e.pointerId];
      if (!p) {
        return;
      }
      var ids = Object.keys(pointers);
      if (ids.length === 1) {
        var dx = e.clientX - p.x;
        var dy = e.clientY - p.y;
        p.x = e.clientX;
        p.y = e.clientY;
        if (p.pan || e.shiftKey) {
          pan(dx, dy);
        } else {
          orbit(dx, dy);
        }
      } else {
        var a = pointers[ids[0]];
        var b = pointers[ids[1]];
        if (p !== a && p !== b) {
          return;
        }
        var d0 = Math.hypot(a.x - b.x, a.y - b.y);
        var mx0 = (a.x + b.x) / 2;
        var my0 = (a.y + b.y) / 2;
        p.x = e.clientX;
        p.y = e.clientY;
        var d1 = Math.hypot(a.x - b.x, a.y - b.y);
        if (d0 > 1 && d1 > 1) {
          zoom(d0 / d1);
        }
        pan((a.x + b.x) / 2 - mx0, (a.y + b.y) / 2 - my0);
      }
      e.preventDefault();
      request();
    });

    function release(e) {
      delete pointers[e.pointerId];
      request();
    }
    canvas.addEventListener("pointerup", release);
    canvas.addEventListener("pointercancel", release);
    canvas.addEventListener("lostpointercapture", release);

    canvas.addEventListener(
      "wheel",
      function (e) {
        e.preventDefault();
        var delta = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1);
        zoom(Math.exp(Math.max(-100, Math.min(100, delta)) * 0.002));
        request();
      },
      { passive: false }
    );
    canvas.addEventListener("dblclick", reset);
    canvas.addEventListener("contextmenu", function (e) {
      e.preventDefault();
    });
    // Older iOS Safari zooms the page on pinch unless its gesture events are cancelled.
    canvas.addEventListener("gesturestart", function (e) {
      e.preventDefault();
    });

    if (renderer.kind === "webgl") {
      canvas.addEventListener("webglcontextlost", function (e) {
        e.preventDefault();
        renderer.lost = true;
        message.textContent = "3D view paused: graphics context lost.";
      });
      canvas.addEventListener("webglcontextrestored", function () {
        renderer.restore();
        renderer.lost = false;
        message.textContent = "";
        request();
      });
    }

    function button(action) {
      return root.querySelector('[data-act="' + action + '"]');
    }

    function setSize(index) {
      sizeIndex = Math.max(0, Math.min(POINT_SIZES.length - 1, index));
      button("smaller").disabled = sizeIndex === 0;
      button("bigger").disabled = sizeIndex === POINT_SIZES.length - 1;
      request();
    }

    button("reset").addEventListener("click", reset);
    button("cameras").addEventListener("click", function () {
      showCameras = !showCameras;
      this.setAttribute("aria-pressed", String(showCameras));
      request();
    });
    button("smaller").addEventListener("click", function () {
      setSize(sizeIndex - 1);
    });
    button("bigger").addEventListener("click", function () {
      setSize(sizeIndex + 1);
    });
    button("spin").addEventListener("click", function () {
      spinning = !spinning;
      this.setAttribute("aria-pressed", String(spinning));
      request();
    });

    if (window.ResizeObserver) {
      new ResizeObserver(resize).observe(canvas);
    } else {
      window.addEventListener("resize", resize);
    }
    if (window.IntersectionObserver) {
      new IntersectionObserver(function (entries) {
        visible = entries[entries.length - 1].isIntersecting;
        if (visible) {
          request();
        }
      }).observe(root);
    }

    root.querySelectorAll("button").forEach(function (b) {
      b.hidden = false;
    });
    setSize(sizeIndex);
    resize();
    reset();
    self.reset = reset;
  }

  function start(root) {
    var message = root.querySelector(".r3d-msg");
    message.textContent = "Loading 3D reconstruction...";
    loadData(root)
      .then(function (data) {
        root.viewer = new Viewer(root, data);
      })
      .catch(function (err) {
        message.textContent =
          "Could not load the 3D reconstruction (" + err.message + "). " +
          "If this page was opened from disk, serve its folder with a local web server.";
      });
  }

  function startAll() {
    var roots = document.querySelectorAll(".r3d");
    Array.prototype.forEach.call(roots, function (root) {
      // Load each reconstruction only when its card comes near the screen.
      if (!window.IntersectionObserver) {
        start(root);
        return;
      }
      var observer = new IntersectionObserver(
        function (entries) {
          if (entries.some(function (entry) { return entry.isIntersecting; })) {
            observer.disconnect();
            start(root);
          }
        },
        { rootMargin: "400px 0px" }
      );
      observer.observe(root);
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", startAll);
  } else {
    startAll();
  }
})();
