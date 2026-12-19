/**
 * TrafficAugment AI — Interactive Traffic Signal Camera POV Simulation & Motion System
 * Pure HTML5 Canvas animation loop simulating an elevated intersection traffic signal camera
 * with stylized AI bounding boxes, perspective road lanes, and click-to-flow signal control.
 */

const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

document.addEventListener("DOMContentLoaded", () => {
  initCursorGlow();
  initMagneticButtons();
  initScrollReveals();
  initNavHighlight();
  initViewerZoomControls();
  initTrafficSignalPOV();
});

// =========================================================================
// 1. Subtle Cursor-Following Glow
// =========================================================================
function initCursorGlow() {
  const glow = document.getElementById("cursorGlow");
  if (!glow || prefersReducedMotion) return;

  let gx = window.innerWidth * 0.5;
  let gy = window.innerHeight * 0.3;
  let tx = gx;
  let ty = gy;

  window.addEventListener(
    "mousemove",
    (e) => {
      tx = e.clientX;
      ty = e.clientY;
    },
    { passive: true }
  );

  function tick() {
    gx += (tx - gx) * 0.08;
    gy += (ty - gy) * 0.08;
    glow.style.transform = `translate3d(${gx - 220}px, ${gy - 220}px, 0)`;
    requestAnimationFrame(tick);
  }
  tick();
}

// =========================================================================
// 2. Magnetic CTA Micro-Interaction
// =========================================================================
function initMagneticButtons() {
  if (prefersReducedMotion || window.innerWidth < 900) return;

  document.querySelectorAll(".magnetic-btn").forEach((btn) => {
    btn.addEventListener("mousemove", (e) => {
      if (btn.disabled) return;
      const rect = btn.getBoundingClientRect();
      const dx = (e.clientX - (rect.left + rect.width / 2)) * 0.16;
      const dy = (e.clientY - (rect.top + rect.height / 2)) * 0.22;
      btn.style.transform = `translate3d(${dx.toFixed(1)}px, ${dy.toFixed(1)}px, 0)`;
    });
    btn.addEventListener("mouseleave", () => {
      btn.style.transform = "";
    });
  });
}

// =========================================================================
// 3. Scroll Reveal Animations
// =========================================================================
function initScrollReveals() {
  const items = document.querySelectorAll(".reveal-on-scroll");
  if (!items.length) return;

  if (prefersReducedMotion || !("IntersectionObserver" in window)) {
    items.forEach((el) => el.classList.add("is-visible"));
    return;
  }

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("is-visible");
          observer.unobserve(entry.target);
        }
      });
    },
    { threshold: 0.12, rootMargin: "0px 0px -40px 0px" }
  );

  items.forEach((el) => observer.observe(el));
}

// =========================================================================
// 4. Active Nav Link Highlighting
// =========================================================================
function initNavHighlight() {
  const links = Array.from(document.querySelectorAll(".nav-link"));
  const sections = links
    .map((l) => document.querySelector(l.getAttribute("href")))
    .filter(Boolean);

  if (!links.length || !sections.length) return;

  window.addEventListener(
    "scroll",
    () => {
      const scrollPos = window.scrollY + 180;
      let activeIdx = 0;
      sections.forEach((sec, idx) => {
        if (sec.offsetTop <= scrollPos) activeIdx = idx;
      });
      links.forEach((l, idx) => l.classList.toggle("active", idx === activeIdx));
    },
    { passive: true }
  );
}

// =========================================================================
// 5. Viewer Zoom, Fit & Fullscreen Controls (Non-Invasive)
// =========================================================================
function initViewerZoomControls() {
  const wrapper = document.getElementById("viewerWrapper");
  const splitViewer = document.getElementById("splitViewer");
  const sideViewer = document.getElementById("sideBySideViewer");
  const btnIn = document.getElementById("btnZoomIn");
  const btnOut = document.getElementById("btnZoomOut");
  const btnFit = document.getElementById("btnZoomFit");
  const btnFull = document.getElementById("btnFullscreen");
  const readout = document.getElementById("zoomReadout");

  if (!wrapper || !btnIn || !btnOut || !btnFit) return;

  let zoom = 1;
  function applyZoom() {
    if (readout) readout.textContent = `${Math.round(zoom * 100)}%`;
    [splitViewer, sideViewer].forEach((el) => {
      if (!el) return;
      el.style.transform = zoom === 1 ? "" : `scale(${zoom})`;
      el.style.transformOrigin = "center center";
    });
  }

  btnIn.addEventListener("click", () => {
    zoom = Math.min(2.5, +(zoom + 0.25).toFixed(2));
    applyZoom();
  });
  btnOut.addEventListener("click", () => {
    zoom = Math.max(0.75, +(zoom - 0.25).toFixed(2));
    applyZoom();
  });
  btnFit.addEventListener("click", () => {
    zoom = 1;
    applyZoom();
  });
  if (btnFull && wrapper.requestFullscreen) {
    btnFull.addEventListener("click", () => {
      if (!document.fullscreenElement) {
        wrapper.requestFullscreen().catch(() => {});
      } else {
        document.exitFullscreen().catch(() => {});
      }
    });
  }
}

// =========================================================================
// 6. Traffic Signal Camera POV Simulation (Pure Vector Animation Loop)
// =========================================================================
function initTrafficSignalPOV() {
  const canvas = document.getElementById("vehicleCanvas");
  const container = document.getElementById("heroVehicleWrap");
  const hintTag = document.getElementById("signalHintTag");
  const telemetryTag = document.getElementById("camTelemetryTag");

  if (!canvas || !container) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  let width = container.clientWidth || 620;
  let height = container.clientHeight || 490;
  let dpr = Math.min(window.devicePixelRatio || 1, 2);

  function resize() {
    width = container.clientWidth || 620;
    height = container.clientHeight || 490;
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
  }
  resize();
  window.addEventListener("resize", resize);

  // Perspective Road Plane Constants (in meters)
  const Z_MIN = 8.5;
  const Z_MAX = 96.0;
  const STOP_LINE_Z = 24.5;
  const CROSSWALK_NEAR_Z = 21.0;
  const CROSSWALK_FAR_Z = 23.6;
  const INTERSECTION_NEAR_Z = 14.5;
  const TRIPWIRE_Z = 19.0;

  // Subtle PTZ camera hover offset
  let targetPanX = 0;
  let targetPanY = 0;
  let panX = 0;
  let panY = 0;

  container.addEventListener(
    "mousemove",
    (e) => {
      const rect = container.getBoundingClientRect();
      const nx = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      const ny = ((e.clientY - rect.top) / rect.height) * 2 - 1;
      targetPanX = -nx * 14;
      targetPanY = -ny * 6;
    },
    { passive: true }
  );

  container.addEventListener("mouseleave", () => {
    targetPanX = 0;
    targetPanY = 0;
  });

  // Signal State: "red" | "amber" | "green"
  let signalState = "red";
  let amberTimer = 0;
  let passedCount = 0;
  let tripwireFlash = 0;
  let frameCounter = 1042;
  let simTime = 0;

  function updateHudLabels() {
    if (hintTag) {
      hintTag.classList.remove("is-green", "is-amber");
      if (signalState === "green") {
        hintTag.textContent = "SIGNAL: GREEN · CLICK TO HOLD";
        hintTag.classList.add("is-green");
      } else if (signalState === "amber") {
        hintTag.textContent = "SIGNAL: AMBER · CLEARING";
        hintTag.classList.add("is-amber");
      } else {
        hintTag.textContent = "SIGNAL: RED · CLICK TO GO";
      }
    }
    if (telemetryTag) {
      const modeLabel =
        signalState === "green"
          ? "CONTINUOUS FLOW"
          : signalState === "amber"
          ? "PHASE TRANSITION"
          : "CROSS-FLOW / HOLD";
      telemetryTag.textContent = `LOOP: ${modeLabel} · PASSED: ${String(passedCount).padStart(3, "0")}`;
    }
  }

  function toggleSignal() {
    if (signalState === "red") {
      signalState = "green";
      amberTimer = 0;
    } else if (signalState === "green") {
      signalState = "amber";
      amberTimer = 1.05;
    } else {
      signalState = "green";
      amberTimer = 0;
    }
    updateHudLabels();
  }

  container.addEventListener("click", toggleSignal);
  container.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      toggleSignal();
    }
  });

  // Realistic Vehicle Archetypes & Automotive Paint Palettes
  const CAR_PALETTES = [
    { body: "#dc2626", dark: "#7f1d1d", hi: "#f87171", roof: "#b91c1c" }, // Metallic Crimson (Ref 1)
    { body: "#2563eb", dark: "#1e3a8a", hi: "#60a5fa", roof: "#1d4ed8" }, // Cobalt Metallic
    { body: "#cbd5e1", dark: "#475569", hi: "#f8fafc", roof: "#94a3b8" }, // Pearl Silver
    { body: "#334155", dark: "#0f172a", hi: "#64748b", roof: "#1e293b" }, // Graphite Slate
    { body: "#059669", dark: "#064e3b", hi: "#34d399", roof: "#047857" }, // Emerald Metallic
  ];

  const VAN_PALETTES = [
    { body: "#ea580c", dark: "#9a3412", hi: "#fb923c", roof: "#fed7aa", stripe: "#bae6fd" }, // Orange Camper (Ref 2)
    { body: "#e2e8f0", dark: "#64748b", hi: "#ffffff", roof: "#f8fafc", stripe: "#0284c7" }, // Sky Transit
    { body: "#d97706", dark: "#78350f", hi: "#fbbf24", roof: "#fef3c7", stripe: "#f8fafc" }, // Amber Shuttle
  ];

  const SUV_PALETTES = [
    { body: "#1d4ed8", dark: "#172554", hi: "#60a5fa", roof: "#1e40af" },
    { body: "#475569", dark: "#1e293b", hi: "#94a3b8", roof: "#334155" },
    { body: "#991b1b", dark: "#450a0a", hi: "#ef4444", roof: "#7f1d1d" },
  ];

  const TRUCK_PALETTES = [
    { body: "#e2e8f0", dark: "#64748b", hi: "#ffffff", cab: "#dc2626", cabDark: "#7f1d1d" },
    { body: "#f1f5f9", dark: "#475569", hi: "#ffffff", cab: "#2563eb", cabDark: "#1e3a8a" },
    { body: "#cbd5e1", dark: "#334155", hi: "#f8fafc", cab: "#d97706", cabDark: "#78350f" },
  ];

  const VEHICLE_TYPES = [
    { type: "CAR", w: 1.92, h: 1.32, l: 4.3, maxSpeed: 17.8, palettes: CAR_PALETTES },
    { type: "SUV", w: 2.04, h: 1.68, l: 4.6, maxSpeed: 16.0, palettes: SUV_PALETTES },
    { type: "VAN", w: 2.06, h: 2.02, l: 4.9, maxSpeed: 14.5, palettes: VAN_PALETTES },
    { type: "TRUCK", w: 2.34, h: 2.72, l: 6.4, maxSpeed: 12.6, palettes: TRUCK_PALETTES },
  ];

  // Four Main Intersection Lanes:
  // Lanes 0,1: Outbound (moving away toward horizon, left side: x = -4.8, -1.6)
  // Lanes 2,3: Inbound (approaching camera, right side: x = +1.6, +4.8)
  const LANES = [
    { id: 0, x: -4.8, dir: 1 },  // Outbound outer (+Z)
    { id: 1, x: -1.6, dir: 1 },  // Outbound inner (+Z)
    { id: 2, x: 1.6, dir: -1 },  // Inbound inner (-Z)
    { id: 3, x: 4.8, dir: -1 },  // Inbound outer (-Z)
  ];

  let nextTrackId = 1;
  const vehicles = [];
  const crossVehicles = [];

  function createVehicle(laneIdx, zPos, initialSpeed, forcedTypeIdx = null) {
    const lane = LANES[laneIdx];
    const idx = forcedTypeIdx !== null ? forcedTypeIdx : Math.floor(Math.random() * VEHICLE_TYPES.length);
    const arch = VEHICLE_TYPES[idx];
    const palette = arch.palettes[Math.floor(Math.random() * arch.palettes.length)];
    return {
      id: nextTrackId++,
      laneIdx,
      laneX: lane.x,
      dir: lane.dir,
      z: zPos,
      speed: initialSpeed,
      maxSpeed: arch.maxSpeed * (0.9 + Math.random() * 0.2),
      type: arch.type,
      w: arch.w,
      h: arch.h,
      l: arch.l,
      palette,
      wheelPhase: Math.random() * Math.PI * 2,
      conf: (95.4 + Math.random() * 4.2).toFixed(1),
      crossedTripwire: false,
      braking: initialSpeed < 1.0,
    };
  }

  // Showcase realistic Crimson Sports Car & Tangelo Van right at the front of the intersection!
  vehicles.push(createVehicle(2, 26.2, 0, 0)); // Crimson Sports Car in inner lane
  vehicles.push(createVehicle(3, 26.8, 0, 2)); // Camper Van in outer lane
  vehicles.push(createVehicle(2, 36.8, 4.0, 1)); // SUV behind
  vehicles.push(createVehicle(3, 40.0, 5.0, 3)); // Cargo Truck behind
  vehicles.push(createVehicle(0, 62.0, 0, 0));
  vehicles.push(createVehicle(1, 48.0, 0, 2));

  // Cross-street traffic (flows along X across z = 16..19m while main signal is RED)
  function spawnCrossVehicle(startX, dirX) {
    const idx = Math.floor(Math.random() * 3); // CAR, SUV, or VAN
    const arch = VEHICLE_TYPES[idx];
    const palette = arch.palettes[Math.floor(Math.random() * arch.palettes.length)];
    return {
      id: nextTrackId++,
      x: startX,
      z: dirX > 0 ? 16.4 : 19.2,
      dirX,
      speed: 8.5 + Math.random() * 3.0,
      w: arch.w,
      h: arch.h,
      l: arch.l,
      type: arch.type,
      palette,
      wheelPhase: Math.random() * Math.PI * 2,
    };
  }
  crossVehicles.push(spawnCrossVehicle(-9.0, 1));
  crossVehicles.push(spawnCrossVehicle(10.5, -1));

  // Perspective Projection helper calibrated so all 4 lanes frame cleanly edge-to-edge
  function project(wx, wy, z) {
    const horizonY = height * 0.25 + panY * 0.6;
    const vpX = width * 0.5 + panX;
    const safeZ = Math.max(1.5, z);
    const scale = Z_MIN / safeZ;
    const sx = vpX + wx * (width * 0.072) * scale;
    const sy = horizonY + (height - horizonY) * scale - wy * (height * 0.105) * scale;
    return { sx: sx * dpr, sy: sy * dpr, scale };
  }

  function stepSimulation(dt) {
    simTime += dt;
    frameCounter += 1;

    if (tripwireFlash > 0) tripwireFlash = Math.max(0, tripwireFlash - dt * 2.5);

    if (signalState === "amber") {
      amberTimer -= dt;
      if (amberTimer <= 0) {
        signalState = "red";
        amberTimer = 0;
        updateHudLabels();
      }
    }

    const canFlow = signalState === "green";

    // Update cross-street vehicles when main signal is RED
    for (let i = crossVehicles.length - 1; i >= 0; i--) {
      const cv = crossVehicles[i];
      const targetCrossSpeed = signalState === "red" ? 9.5 : 14.0;
      cv.speed += (targetCrossSpeed - cv.speed) * Math.min(1, dt * 3);
      cv.x += cv.dirX * cv.speed * dt;
      cv.wheelPhase = (cv.wheelPhase || 0) + cv.speed * dt * 2.6;
      if (cv.x > 16 || cv.x < -16) {
        if (signalState === "red") {
          cv.x = cv.dirX > 0 ? -15.5 : 15.5;
        } else {
          crossVehicles.splice(i, 1);
        }
      }
    }
    if (signalState === "red" && crossVehicles.length < 2) {
      if (Math.random() < 0.03) {
        const d = Math.random() < 0.5 ? 1 : -1;
        crossVehicles.push(spawnCrossVehicle(d > 0 ? -15.0 : 15.0, d));
      }
    }

    // Update main road vehicles lane by lane
    LANES.forEach((lane) => {
      // Collect vehicles in this lane ordered front-to-back along movement direction
      const laneCars = vehicles
        .filter((v) => v.laneIdx === lane.id)
        .sort((a, b) => (lane.dir === -1 ? a.z - b.z : b.z - a.z));

      for (let i = 0; i < laneCars.length; i++) {
        const v = laneCars[i];
        let targetSpeed = canFlow ? v.maxSpeed : 0;

        // Check if already past stop line when Amber/Red: let them clear intersection!
        if (!canFlow) {
          if (lane.dir === -1) {
            if (v.z < STOP_LINE_Z - 0.5) {
              targetSpeed = v.maxSpeed; // Clear intersection
            } else {
              const distToStop = v.z - (STOP_LINE_Z + 1.5);
              if (distToStop > 18) targetSpeed = v.maxSpeed * 0.7;
              else if (distToStop > 1.0) targetSpeed = Math.min(v.maxSpeed * 0.45, distToStop * 0.9);
              else targetSpeed = 0;
            }
          } else {
            // Outbound lane: hold if not yet in intersection, clear smoothly if already past entry
            if (v.z <= INTERSECTION_NEAR_Z - 1.2) {
              const distToEntry = (INTERSECTION_NEAR_Z - 1.5) - v.z;
              targetSpeed = distToEntry > 1.2 ? Math.min(v.maxSpeed * 0.45, distToEntry * 1.1) : 0;
            } else if (v.z < 55) {
              targetSpeed = v.maxSpeed;
            } else {
              targetSpeed = 0;
            }
          }
        }

        // Maintain safe following gap behind leading car in the same lane
        if (i > 0) {
          const leader = laneCars[i - 1];
          const gap = Math.abs(v.z - leader.z) - (v.l * 0.5 + leader.l * 0.5);
          if (gap < 4.5) {
            targetSpeed = Math.min(targetSpeed, leader.speed * 0.8);
          }
          if (gap < 2.4) {
            targetSpeed = 0;
          }
        }

        const accel = targetSpeed > v.speed ? 11.0 : 16.0;
        v.braking = targetSpeed < v.speed - 0.8 || v.speed < 0.8;
        if (v.speed < targetSpeed) v.speed = Math.min(targetSpeed, v.speed + accel * dt);
        else v.speed = Math.max(targetSpeed, v.speed - accel * dt);

        v.z += lane.dir * v.speed * dt;
        v.wheelPhase = (v.wheelPhase || 0) + v.speed * dt * 2.6;

        // Virtual AI Tripwire Check
        if (!v.crossedTripwire && lane.dir === -1 && v.z <= TRIPWIRE_Z) {
          v.crossedTripwire = true;
          passedCount += 1;
          tripwireFlash = 1.0;
          updateHudLabels();
        } else if (!v.crossedTripwire && lane.dir === 1 && v.z >= TRIPWIRE_Z && v.speed > 2) {
          v.crossedTripwire = true;
          passedCount += 1;
          tripwireFlash = 1.0;
          updateHudLabels();
        }
      }

      // Remove out-of-bounds vehicles cleanly
      for (let i = vehicles.length - 1; i >= 0; i--) {
        const v = vehicles[i];
        if (v.laneIdx !== lane.id) continue;
        if (v.z < Z_MIN - 2.0 || v.z > Z_MAX) {
          vehicles.splice(i, 1);
        }
      }

      // Continuous loop spawning when signal is GREEN (up to 4 vehicles per lane)
      if (canFlow) {
        const laneCount = laneCars.length;
        if (laneCount < 4) {
          if (lane.dir === -1) {
            const furthestZ = laneCars.reduce((mx, c) => Math.max(mx, c.z), 0);
            if (furthestZ < Z_MAX - 18) {
              vehicles.push(createVehicle(lane.id, Z_MAX - 4, 13 + Math.random() * 4));
            }
          } else {
            const nearestZ = laneCars.reduce((mn, c) => Math.min(mn, c.z), 999);
            if (nearestZ > Z_MIN + 18) {
              vehicles.push(createVehicle(lane.id, Z_MIN + 1, 13 + Math.random() * 4));
            }
          }
        }
      }
    });
  }

  function drawRoadwayAndIntersection() {
    const horizonY = (height * 0.25 + panY * 0.6) * dpr;

    // 1. Subtle Cyber Horizon & Scan Grid Backdrop
    const skyGrad = ctx.createLinearGradient(0, 0, 0, horizonY);
    skyGrad.addColorStop(0, "#070b14");
    skyGrad.addColorStop(1, "#111b2e");
    ctx.fillStyle = skyGrad;
    ctx.fillRect(0, 0, canvas.width, horizonY + 2);

    // Subtle horizon glow line
    ctx.strokeStyle = "rgba(56, 189, 248, 0.25)";
    ctx.lineWidth = 1.2 * dpr;
    ctx.beginPath();
    ctx.moveTo(0, horizonY);
    ctx.lineTo(canvas.width, horizonY);
    ctx.stroke();

    // Horizon grid verticals
    ctx.strokeStyle = "rgba(148, 163, 184, 0.06)";
    ctx.lineWidth = 1 * dpr;
    for (let x = 0; x <= canvas.width; x += 48 * dpr) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, horizonY);
      ctx.stroke();
    }

    // 2. Main Road Surface Polygon
    const roadFarL = project(-6.8, 0, Z_MAX);
    const roadFarR = project(6.8, 0, Z_MAX);
    const roadNearL = project(-6.8, 0, Z_MIN - 1.5);
    const roadNearR = project(6.8, 0, Z_MIN - 1.5);

    const roadGrad = ctx.createLinearGradient(0, horizonY, 0, canvas.height);
    roadGrad.addColorStop(0, "#0e1525");
    roadGrad.addColorStop(0.5, "#151e30");
    roadGrad.addColorStop(1, "#0f1726");
    ctx.fillStyle = roadGrad;
    ctx.beginPath();
    ctx.moveTo(roadFarL.sx, roadFarL.sy);
    ctx.lineTo(roadFarR.sx, roadFarR.sy);
    ctx.lineTo(roadNearR.sx, roadNearR.sy);
    ctx.lineTo(roadNearL.sx, roadNearL.sy);
    ctx.closePath();
    ctx.fill();

    // Road Curbs / Edges
    ctx.strokeStyle = "rgba(56, 189, 248, 0.38)";
    ctx.lineWidth = 1.8 * dpr;
    ctx.beginPath();
    ctx.moveTo(roadFarL.sx, roadFarL.sy);
    ctx.lineTo(roadNearL.sx, roadNearL.sy);
    ctx.moveTo(roadFarR.sx, roadFarR.sy);
    ctx.lineTo(roadNearR.sx, roadNearR.sy);
    ctx.stroke();

    // 3. Cross-Street Intersection Band (horizontal crossing road)
    const crossNearY = project(0, 0, INTERSECTION_NEAR_Z).sy;
    const crossFarY = project(0, 0, CROSSWALK_NEAR_Z).sy;
    ctx.fillStyle = "#182338";
    ctx.fillRect(0, crossFarY, canvas.width, crossNearY - crossFarY);

    ctx.strokeStyle = "rgba(148, 163, 184, 0.16)";
    ctx.lineWidth = 1 * dpr;
    ctx.beginPath();
    ctx.moveTo(0, crossFarY);
    ctx.lineTo(canvas.width, crossFarY);
    ctx.moveTo(0, crossNearY);
    ctx.lineTo(canvas.width, crossNearY);
    ctx.stroke();

    // 4. Double Amber Centerline (outside the intersection box)
    const centerRanges = [
      [CROSSWALK_FAR_Z + 0.5, Z_MAX],
      [Z_MIN - 1, INTERSECTION_NEAR_Z - 0.5],
    ];
    ctx.strokeStyle = "rgba(245, 158, 11, 0.72)";
    ctx.lineWidth = 1.4 * dpr;
    centerRanges.forEach(([zA, zB]) => {
      [-0.12, 0.12].forEach((offsetX) => {
        const p1 = project(offsetX, 0, zB);
        const p2 = project(offsetX, 0, zA);
        ctx.beginPath();
        ctx.moveTo(p1.sx, p1.sy);
        ctx.lineTo(p2.sx, p2.sy);
        ctx.stroke();
      });
    });

    // 5. Dashed Lane Dividers (x = -3.2 and x = +3.2)
    [-3.2, 3.2].forEach((lx) => {
      ctx.strokeStyle = "rgba(226, 232, 240, 0.35)";
      ctx.lineWidth = 1.3 * dpr;
      for (let z = CROSSWALK_FAR_Z + 2; z < Z_MAX - 4; z += 6.5) {
        const p1 = project(lx, 0, z);
        const p2 = project(lx, 0, z + 3.0);
        ctx.beginPath();
        ctx.moveTo(p1.sx, p1.sy);
        ctx.lineTo(p2.sx, p2.sy);
        ctx.stroke();
      }
    });

    // 6. Zebra Crosswalk & White STOP Bar
    for (let x = -6.1; x <= 5.8; x += 1.35) {
      const cFarL = project(x, 0, CROSSWALK_FAR_Z);
      const cFarR = project(x + 0.7, 0, CROSSWALK_FAR_Z);
      const cNearR = project(x + 0.7, 0, CROSSWALK_NEAR_Z);
      const cNearL = project(x, 0, CROSSWALK_NEAR_Z);
      ctx.fillStyle = "rgba(241, 245, 249, 0.35)";
      ctx.beginPath();
      ctx.moveTo(cFarL.sx, cFarL.sy);
      ctx.lineTo(cFarR.sx, cFarR.sy);
      ctx.lineTo(cNearR.sx, cNearR.sy);
      ctx.lineTo(cNearL.sx, cNearL.sy);
      ctx.closePath();
      ctx.fill();
    }

    // Main Stop Line (Inbound Lanes Right Half)
    const stopL = project(0.25, 0, STOP_LINE_Z);
    const stopR = project(6.5, 0, STOP_LINE_Z);
    ctx.strokeStyle = signalState === "red" ? "rgba(239, 68, 68, 0.9)" : "rgba(248, 250, 252, 0.85)";
    ctx.lineWidth = 3.0 * dpr;
    ctx.beginPath();
    ctx.moveTo(stopL.sx, stopL.sy);
    ctx.lineTo(stopR.sx, stopR.sy);
    ctx.stroke();

    // 7. Virtual AI Loop Detection Tripwire across Intersection
    const twL = project(-6.5, 0, TRIPWIRE_Z);
    const twR = project(6.5, 0, TRIPWIRE_Z);
    ctx.save();
    ctx.strokeStyle =
      tripwireFlash > 0.05
        ? `rgba(199, 255, 0, ${0.45 + tripwireFlash * 0.55})`
        : "rgba(199, 255, 0, 0.22)";
    ctx.lineWidth = (1.2 + tripwireFlash * 1.8) * dpr;
    ctx.setLineDash([6 * dpr, 5 * dpr]);
    ctx.beginPath();
    ctx.moveTo(twL.sx, twL.sy);
    ctx.lineTo(twR.sx, twR.sy);
    ctx.stroke();
    ctx.restore();
  }

  function drawTrafficSignalGantry() {
    // Cantilevered Traffic Signal Gantry extending from Right Edge in POV foreground
    const armY = 58 * dpr;
    const poleX = canvas.width - 26 * dpr;
    const armLeftX = canvas.width * 0.54;

    ctx.save();
    // Vertical Pole Silhouette on right
    ctx.fillStyle = "#1e293b";
    ctx.fillRect(poleX, armY - 6 * dpr, 12 * dpr, canvas.height * 0.16);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
    ctx.lineWidth = 1.2 * dpr;
    ctx.strokeRect(poleX, armY - 6 * dpr, 12 * dpr, canvas.height * 0.16);

    // Horizontal Mast Arm
    const gradArm = ctx.createLinearGradient(armLeftX, armY, poleX, armY);
    gradArm.addColorStop(0, "#1e293b");
    gradArm.addColorStop(1, "#334155");
    ctx.fillStyle = gradArm;
    ctx.beginPath();
    ctx.moveTo(armLeftX, armY);
    ctx.lineTo(poleX + 6 * dpr, armY - 4 * dpr);
    ctx.lineTo(poleX + 6 * dpr, armY + 6 * dpr);
    ctx.lineTo(armLeftX, armY + 4 * dpr);
    ctx.closePath();
    ctx.fill();
    ctx.strokeStyle = "rgba(199, 255, 0, 0.22)";
    ctx.stroke();

    // Two Hanging Signal Light Heads over Inbound Lanes
    const signalPositions = [canvas.width * 0.61, canvas.width * 0.77];
    signalPositions.forEach((sx) => {
      const boxW = 24 * dpr;
      const boxH = 56 * dpr;
      const bx = sx - boxW / 2;
      const by = armY + 6 * dpr;

      // Mount bracket
      ctx.fillStyle = "#334155";
      ctx.fillRect(sx - 2 * dpr, armY + 2 * dpr, 4 * dpr, 6 * dpr);

      // Housing body
      ctx.fillStyle = "#090d16";
      ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
      ctx.lineWidth = 1.2 * dpr;
      ctx.beginPath();
      ctx.roundRect(bx, by, boxW, boxH, 4 * dpr);
      ctx.fill();
      ctx.stroke();

      // 3 Lamps: Red, Amber, Green
      const lamps = [
        { key: "red", cy: by + 11 * dpr, color: "#ef4444", glow: "rgba(239, 68, 68, 0.65)" },
        { key: "amber", cy: by + 28 * dpr, color: "#f59e0b", glow: "rgba(245, 158, 11, 0.65)" },
        { key: "green", cy: by + 45 * dpr, color: "#22c55e", glow: "rgba(34, 197, 94, 0.75)" },
      ];

      lamps.forEach((lamp) => {
        const isOn = signalState === lamp.key;
        const r = 5.4 * dpr;

        if (isOn) {
          // Luminous Signal Glow Halo
          const halo = ctx.createRadialGradient(sx, lamp.cy, 1, sx, lamp.cy, r * 3.8);
          halo.addColorStop(0, lamp.glow);
          halo.addColorStop(1, "rgba(0,0,0,0)");
          ctx.fillStyle = halo;
          ctx.beginPath();
          ctx.arc(sx, lamp.cy, r * 3.8, 0, Math.PI * 2);
          ctx.fill();
        }

        ctx.beginPath();
        ctx.arc(sx, lamp.cy, r, 0, Math.PI * 2);
        ctx.fillStyle = isOn ? lamp.color : "rgba(51, 65, 85, 0.42)";
        ctx.fill();

        if (isOn) {
          ctx.beginPath();
          ctx.arc(sx - r * 0.25, lamp.cy - r * 0.25, r * 0.35, 0, Math.PI * 2);
          ctx.fillStyle = "rgba(255, 255, 255, 0.85)";
          ctx.fill();
        }
      });
    });

    // Minimalist Signal Phase Readout Plate on Mast Arm
    const badgeX = armLeftX - 8 * dpr;
    const badgeY = armY + 2 * dpr;
    const stateLabel =
      signalState === "green" ? "SIGNAL: GREEN" : signalState === "amber" ? "SIGNAL: AMBER" : "SIGNAL: RED";
    ctx.font = `700 ${9 * dpr}px "JetBrains Mono", monospace`;
    ctx.fillStyle =
      signalState === "green" ? "#c7ff00" : signalState === "amber" ? "#f59e0b" : "#ef4444";
    ctx.textAlign = "right";
    ctx.fillText(stateLabel, badgeX, badgeY);
    ctx.restore();
  }

  function fillPoly(pts, fillStyle, strokeStyle = null, lineW = 1) {
    if (!pts || pts.length < 3) return;
    ctx.beginPath();
    ctx.moveTo(pts[0].sx, pts[0].sy);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].sx, pts[i].sy);
    ctx.closePath();
    if (fillStyle) {
      ctx.fillStyle = fillStyle;
      ctx.fill();
    }
    if (strokeStyle) {
      ctx.strokeStyle = strokeStyle;
      ctx.lineWidth = lineW * dpr;
      ctx.stroke();
    }
  }

  function drawWheel3D(wx, axleZ, wheelR, wheelPhase, hasAlloyRim = true) {
    const tirePts = [];
    const rimPts = [];
    const segs = 14;
    for (let s = 0; s < segs; s++) {
      const a = (s / segs) * Math.PI * 2;
      const dy = Math.sin(a) * wheelR;
      const dz = Math.cos(a) * wheelR;
      tirePts.push(project(wx, wheelR + dy, axleZ + dz));
      rimPts.push(project(wx, wheelR + dy * 0.56, axleZ + dz * 0.56));
    }
    fillPoly(tirePts, "#090d16", "rgba(148, 163, 184, 0.35)", 0.8);
    if (hasAlloyRim) {
      fillPoly(rimPts, "#94a3b8", "#e2e8f0", 0.7);
      const center = project(wx, wheelR, axleZ);
      ctx.strokeStyle = "#1e293b";
      ctx.lineWidth = Math.max(0.8, 1.5 * center.scale) * dpr;
      for (let sp = 0; sp < 5; sp++) {
        const a = wheelPhase + (sp / 5) * Math.PI * 2;
        const tip = project(wx, wheelR + Math.sin(a) * wheelR * 0.54, axleZ + Math.cos(a) * wheelR * 0.54);
        ctx.beginPath();
        ctx.moveTo(center.sx, center.sy);
        ctx.lineTo(tip.sx, tip.sy);
        ctx.stroke();
      }
      ctx.fillStyle = "#e2e8f0";
      ctx.beginPath();
      ctx.arc(center.sx, center.sy, Math.max(1.0, 2.2 * center.scale) * dpr, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function drawVectorVehicle(v) {
    const halfW = v.w * 0.5;
    const halfL = v.l * 0.5;
    const zN = v.z - halfL; // Closer end to camera
    const zF = v.z + halfL; // Further end from camera
    const cx = v.laneX;
    const pal = v.palette || CAR_PALETTES[0];

    // Smooth fade near foreground bottom edge so HUD telemetry remains clear
    const nearAlpha = v.z < Z_MIN + 2.5 ? Math.max(0, (v.z - (Z_MIN - 0.5)) / 3.0) : 1.0;
    if (nearAlpha <= 0.02) return;

    ctx.save();
    ctx.globalAlpha = nearAlpha;

    // 1. Contact Ground Cast Shadow (anchors car cleanly on asphalt)
    const shPts = [
      project(cx - halfW * 1.12, 0.01, zN - 0.15),
      project(cx + halfW * 1.12, 0.01, zN - 0.15),
      project(cx + halfW * 1.12, 0.01, zF + 0.15),
      project(cx - halfW * 1.12, 0.01, zF + 0.15),
    ];
    fillPoly(shPts, "rgba(2, 6, 14, 0.62)");

    // Side facing camera: right lanes (+X) expose left flank (-1), left lanes (-X) expose right flank (+1)
    const sideSign = cx >= 0 ? -1 : 1;
    const visSideX = cx + sideSign * halfW;
    const farSideX = cx - sideSign * halfW;
    const isApproaching = v.dir === -1;

    // Profile dimensions per vehicle archetype
    let ySill = 0.20, yNose = 0.48, yCowl = 0.72, yRoof = v.h, yRearDeck = 0.76;
    let cabInset = 0.78, wheelR = 0.34;
    // Normalized longitudinal splits from zN (0.0) -> zF (1.0)
    let tHoodEnd = 0.32, tRoofStart = 0.50, tRoofEnd = 0.76, tRearGlassEnd = 0.90;

    if (v.type === "VAN") {
      ySill = 0.24; yNose = 0.85; yCowl = 0.95; yRoof = v.h; yRearDeck = 1.02;
      cabInset = 0.90; wheelR = 0.35;
      tHoodEnd = 0.10; tRoofStart = 0.28; tRoofEnd = 0.92; tRearGlassEnd = 0.97;
    } else if (v.type === "SUV") {
      ySill = 0.28; yNose = 0.68; yCowl = 0.92; yRoof = v.h; yRearDeck = 1.02;
      cabInset = 0.84; wheelR = 0.39;
      tHoodEnd = 0.28; tRoofStart = 0.44; tRoofEnd = 0.86; tRearGlassEnd = 0.96;
    } else if (v.type === "TRUCK") {
      ySill = 0.36; yNose = 1.05; yCowl = 1.25; yRoof = 2.25; yRearDeck = v.h;
      cabInset = 0.93; wheelR = 0.44;
      tHoodEnd = 0.14; tRoofStart = 0.24; tRoofEnd = 0.32; tRearGlassEnd = 0.34;
    }

    const cabHW = halfW * cabInset;

    // Far-side wheels peeking underneath
    const zWheelN = zN + v.l * 0.20;
    const zWheelF = zF - v.l * 0.20;
    drawWheel3D(farSideX * 0.98 + cx * 0.02, zWheelN, wheelR, v.wheelPhase, false);
    drawWheel3D(farSideX * 0.98 + cx * 0.02, zWheelF, wheelR, v.wheelPhase, false);

    // Bounding tracker accumulator
    const trackedPts = [];
    const track = (pts) => pts.forEach((p) => trackedPts.push(p));

    if (v.type === "TRUCK") {
      // Dedicated Heavy Truck: Cargo Trailer + Painted Cab drawn far-to-near
      const boxStart = isApproaching ? zN + v.l * 0.34 : zN;
      const boxEnd = isApproaching ? zF : zF - v.l * 0.34;
      const cabStart = isApproaching ? zN : zF - v.l * 0.32;
      const cabEnd = isApproaching ? zN + v.l * 0.32 : zF;

      const drawBox3D = (x1, x2, y1, y2, za, zb, mainCol, darkCol, topCol) => {
        const bFL = project(x1, y1, za), bFR = project(x2, y1, za);
        const bBL = project(x1, y1, zb), bBR = project(x2, y1, zb);
        const tFL = project(x1, y2, za), tFR = project(x2, y2, za);
        const tBL = project(x1, y2, zb), tBR = project(x2, y2, zb);
        track([bFL, bFR, bBL, bBR, tFL, tFR, tBL, tBR]);
        // Top
        fillPoly([tFL, tFR, tBR, tBL], topCol, "rgba(255,255,255,0.22)", 0.8);
        // Visible side
        const sidePts = sideSign < 0 ? [bFL, bBL, tBL, tFL] : [bFR, bBR, tBR, tFR];
        fillPoly(sidePts, darkCol, "rgba(255,255,255,0.18)", 0.8);
        // Near face (za)
        fillPoly([bFL, bFR, tFR, tFL], mainCol, "rgba(255,255,255,0.22)", 0.9);
      };

      if (isApproaching) {
        // Cargo Box behind (farther), Cab in front (closer)
        drawBox3D(cx - halfW, cx + halfW, 0.56, v.h, boxStart, boxEnd, pal.body, pal.dark, pal.hi);
        // Cargo ribs
        const ribX = visSideX;
        ctx.strokeStyle = "rgba(15,23,42,0.22)";
        ctx.lineWidth = 1 * dpr;
        for (let r = 0.25; r < 0.95; r += 0.2) {
          const rz = boxStart + (boxEnd - boxStart) * r;
          const pA = project(ribX, 0.58, rz), pB = project(ribX, v.h, rz);
          ctx.beginPath(); ctx.moveTo(pA.sx, pA.sy); ctx.lineTo(pB.sx, pB.sy); ctx.stroke();
        }
        // Cab
        drawBox3D(cx - halfW * 0.94, cx + halfW * 0.94, ySill, yRoof, cabStart, cabEnd, pal.cab, pal.cabDark, pal.cab);
        // Cab Windshield
        const ws1 = project(cx - halfW * 0.84, 1.32, cabStart - 0.02);
        const ws2 = project(cx + halfW * 0.84, 1.32, cabStart - 0.02);
        const ws3 = project(cx + halfW * 0.82, 2.08, cabStart + 0.14);
        const ws4 = project(cx - halfW * 0.82, 2.08, cabStart + 0.14);
        fillPoly([ws1, ws2, ws3, ws4], "#0f172a", "#38bdf8", 0.8);
        // Specular diagonal glint
        fillPoly([ws1, project(cx - halfW * 0.2, 1.32, cabStart - 0.02), ws4], "rgba(186, 230, 253, 0.28)");
        // Front grille & chrome bumper
        const grPts = [
          project(cx - halfW * 0.65, 0.55, cabStart - 0.03),
          project(cx + halfW * 0.65, 0.55, cabStart - 0.03),
          project(cx + halfW * 0.65, 1.10, cabStart - 0.03),
          project(cx - halfW * 0.65, 1.10, cabStart - 0.03),
        ];
        fillPoly(grPts, "#111827", "#cbd5e1", 0.9);
      } else {
        // Departing Truck: Cab farther, Cargo Box rear face closer
        drawBox3D(cx - halfW * 0.94, cx + halfW * 0.94, ySill, yRoof, cabStart, cabEnd, pal.cab, pal.cabDark, pal.cab);
        drawBox3D(cx - halfW, cx + halfW, 0.56, v.h, boxStart, boxEnd, pal.body, pal.dark, pal.hi);
        // Rear cargo door seam & bumper
        const seamB = project(cx, 0.56, boxStart);
        const seamT = project(cx, v.h, boxStart);
        ctx.strokeStyle = "rgba(15,23,42,0.45)";
        ctx.lineWidth = 1.2 * dpr;
        ctx.beginPath(); ctx.moveTo(seamB.sx, seamB.sy); ctx.lineTo(seamT.sx, seamT.sy); ctx.stroke();
      }

      // Truck visible wheels
      drawWheel3D(visSideX, zWheelN, wheelR, v.wheelPhase, true);
      drawWheel3D(visSideX, zWheelF, wheelR, v.wheelPhase, true);
    } else {
      // Sculpted CAR, SUV, or VAN
      let zA, zB, zC, zD, zE, zF_end;
      if (isApproaching) {
        zA = zN;
        zB = zN + v.l * tHoodEnd;
        zC = zN + v.l * tRoofStart;
        zD = zN + v.l * tRoofEnd;
        zE = zN + v.l * tRearGlassEnd;
        zF_end = zF;

        // Draw top surfaces back-to-front (rear -> roof -> windshield -> hood)
        // Rear Deck / Trunk
        fillPoly([
          project(cx - cabHW, yRoof * 0.96, zD), project(cx + cabHW, yRoof * 0.96, zD),
          project(cx + halfW * 0.94, yRearDeck, zE), project(cx - halfW * 0.94, yRearDeck, zE),
        ], pal.dark);
        fillPoly([
          project(cx - halfW * 0.94, yRearDeck, zE), project(cx + halfW * 0.94, yRearDeck, zE),
          project(cx + halfW * 0.96, yRearDeck * 0.94, zF_end), project(cx - halfW * 0.96, yRearDeck * 0.94, zF_end),
        ], pal.roof);

        // Roof Panel with glossy top sheen
        const r1 = project(cx - cabHW, yRoof, zC), r2 = project(cx + cabHW, yRoof, zC);
        const r3 = project(cx + cabHW, yRoof * 0.98, zD), r4 = project(cx - cabHW, yRoof * 0.98, zD);
        track([r1, r2, r3, r4]);
        fillPoly([r1, r2, r3, r4], pal.roof, "rgba(255,255,255,0.28)", 0.8);

        // Panoramic Windshield with glossy sky reflection
        const w1 = project(cx - halfW * 0.90, yCowl, zB), w2 = project(cx + halfW * 0.90, yCowl, zB);
        const w3 = project(cx + cabHW, yRoof, zC), w4 = project(cx - cabHW, yRoof, zC);
        const wsGrad = ctx.createLinearGradient(w1.sx, w4.sy, w2.sx, w1.sy);
        wsGrad.addColorStop(0, "#0f172a");
        wsGrad.addColorStop(0.45, "#1e3a5f");
        wsGrad.addColorStop(0.75, "#38bdf8");
        wsGrad.addColorStop(1, "#0f172a");
        fillPoly([w1, w2, w3, w4], wsGrad, "rgba(186, 230, 253, 0.45)", 0.9);
        // White diagonal windshield glare (like ref 1 & ref 2)
        fillPoly([
          project(cx - halfW * 0.55, yCowl + 0.04, zB),
          project(cx - halfW * 0.25, yCowl + 0.04, zB),
          project(cx - cabHW * 0.05, yRoof - 0.04, zC),
          project(cx - cabHW * 0.35, yRoof - 0.04, zC),
        ], "rgba(255, 255, 255, 0.32)");

        // Sculpted Hood with metallic specular highlight
        const h1 = project(cx - halfW * 0.96, yNose, zA), h2 = project(cx + halfW * 0.96, yNose, zA);
        const h3 = project(cx + halfW * 0.92, yCowl, zB), h4 = project(cx - halfW * 0.92, yCowl, zB);
        track([h1, h2, h3, h4]);
        const hoodGrad = ctx.createLinearGradient(h1.sx, h1.sy, h3.sx, h3.sy);
        hoodGrad.addColorStop(0, pal.body);
        hoodGrad.addColorStop(0.5, pal.hi);
        hoodGrad.addColorStop(1, pal.body);
        fillPoly([h1, h2, h3, h4], hoodGrad, "rgba(255,255,255,0.22)", 0.8);

        // Hood crease lines for sporty realism on CAR/SUV
        if (v.type !== "VAN") {
          ctx.strokeStyle = "rgba(255,255,255,0.22)";
          ctx.lineWidth = 0.8 * dpr;
          [-0.45, 0.45].forEach((f) => {
            const cA = project(cx + halfW * f, yNose + 0.02, zA);
            const cB = project(cx + halfW * f * 0.9, yCowl, zB);
            ctx.beginPath(); ctx.moveTo(cA.sx, cA.sy); ctx.lineTo(cB.sx, cB.sy); ctx.stroke();
          });
        }

        // Visible Inner Side Flank Polygon (Full Sculpted Body Side)
        const sFrontB = project(visSideX, ySill, zA);
        const sFrontT = project(visSideX * 0.98 + cx * 0.02, yNose, zA);
        const sCowl = project(visSideX * 0.96 + cx * 0.04, yCowl, zB);
        const sRoofF = project(cx + sideSign * cabHW, yRoof, zC);
        const sRoofR = project(cx + sideSign * cabHW, yRoof * 0.98, zD);
        const sRearT = project(visSideX * 0.96 + cx * 0.04, yRearDeck, zE);
        const sRearB = project(visSideX, ySill, zF_end);
        track([sFrontB, sFrontT, sCowl, sRoofF, sRoofR, sRearT, sRearB]);
        fillPoly([sFrontB, sFrontT, sCowl, sRoofF, sRoofR, sRearT, sRearB], pal.dark, "rgba(255,255,255,0.18)", 0.8);

        // Van side accent stripe (like Ref 2)
        if (v.type === "VAN" && pal.stripe) {
          fillPoly([
            project(visSideX, yNose * 0.72, zA + 0.1),
            project(visSideX, yNose * 0.72, zF_end - 0.1),
            project(visSideX, yNose * 0.88, zF_end - 0.1),
            project(visSideX, yNose * 0.88, zA + 0.1),
          ], pal.stripe);
        }

        // Visible Side Windows (Front Door + Rear Quarter Glass)
        const sw1 = project(visSideX * 0.95 + cx * 0.05, yCowl + 0.04, zB + 0.12);
        const sw2 = project(cx + sideSign * cabHW * 0.99, yRoof - 0.07, zC + 0.05);
        const sw3 = project(cx + sideSign * cabHW * 0.99, yRoof - 0.07, zD - 0.08);
        const sw4 = project(visSideX * 0.95 + cx * 0.05, yCowl + 0.07, zE - 0.10);
        fillPoly([sw1, sw2, sw3, sw4], "#0f172a", "#38bdf8", 0.7);
        // B-pillar window divider
        const bpZ = (zC + zD) * 0.52;
        const bpB = project(visSideX * 0.95 + cx * 0.05, yCowl + 0.05, bpZ);
        const bpT = project(cx + sideSign * cabHW * 0.99, yRoof - 0.06, bpZ);
        ctx.strokeStyle = pal.dark; ctx.lineWidth = Math.max(1.2, 2.5 * bpB.scale) * dpr;
        ctx.beginPath(); ctx.moveTo(bpB.sx, bpB.sy); ctx.lineTo(bpT.sx, bpT.sy); ctx.stroke();

        // Exterior Side Mirror Pod
        const mIn = project(visSideX, yCowl + 0.05, zB + 0.15);
        const mOut = project(visSideX + sideSign * 0.16, yCowl + 0.10, zB + 0.18);
        ctx.strokeStyle = pal.body; ctx.lineWidth = Math.max(1.5, 3.0 * mIn.scale) * dpr;
        ctx.beginPath(); ctx.moveTo(mIn.sx, mIn.sy); ctx.lineTo(mOut.sx, mOut.sy); ctx.stroke();

        // Visible Side Wheels (front + rear)
        drawWheel3D(visSideX, zWheelN, wheelR, v.wheelPhase, true);
        drawWheel3D(visSideX, zWheelF, wheelR, v.wheelPhase, true);

        // Front Fascia (Bumper, Air Grille, Splitter, Headlights)
        const fL = project(cx - halfW * 0.98, ySill, zA);
        const fR = project(cx + halfW * 0.98, ySill, zA);
        const fTR = project(cx + halfW * 0.96, yNose, zA);
        const fTL = project(cx - halfW * 0.96, yNose, zA);
        track([fL, fR, fTR, fTL]);
        fillPoly([fL, fR, fTR, fTL], pal.body, "rgba(255,255,255,0.22)", 0.8);

        // Dark Grille & Bumper Bar
        fillPoly([
          project(cx - halfW * 0.56, ySill + 0.04, zA - 0.02),
          project(cx + halfW * 0.56, ySill + 0.04, zA - 0.02),
          project(cx + halfW * 0.50, yNose * 0.78, zA - 0.02),
          project(cx - halfW * 0.50, yNose * 0.78, zA - 0.02),
        ], "#090d16", v.type === "VAN" ? "#cbd5e1" : "rgba(148,163,184,0.4)", 0.9);
      } else {
        // Departing Vehicle (dir === +1): Rear faces camera (zN = Rear, zF = Front)
        zA = zN;
        zB = zN + v.l * 0.14; // trunk edge
        zC = zN + v.l * 0.30; // rear glass top
        zD = zN + v.l * 0.62; // windshield top
        zE = zN + v.l * 0.76; // hood cowl
        zF_end = zF;          // nose

        // Hood & windshield (drawn furthest back first)
        fillPoly([
          project(cx - halfW * 0.92, yCowl, zE), project(cx + halfW * 0.92, yCowl, zE),
          project(cx + halfW * 0.96, yNose, zF_end), project(cx - halfW * 0.96, yNose, zF_end),
        ], pal.body);
        fillPoly([
          project(cx - cabHW, yRoof, zD), project(cx + cabHW, yRoof, zD),
          project(cx + halfW * 0.90, yCowl, zE), project(cx - halfW * 0.90, yCowl, zE),
        ], "#0f172a");

        // Roof Panel
        const r1 = project(cx - cabHW, yRoof * 0.98, zC), r2 = project(cx + cabHW, yRoof * 0.98, zC);
        const r3 = project(cx + cabHW, yRoof, zD), r4 = project(cx - cabHW, yRoof, zD);
        track([r1, r2, r3, r4]);
        fillPoly([r1, r2, r3, r4], pal.roof, "rgba(255,255,255,0.24)", 0.8);

        // Rear Windshield
        fillPoly([
          project(cx - halfW * 0.92, yRearDeck, zB), project(cx + halfW * 0.92, yRearDeck, zB),
          project(cx + cabHW, yRoof * 0.98, zC), project(cx - cabHW, yRoof * 0.98, zC),
        ], "#0f172a", "rgba(186, 230, 253, 0.35)", 0.8);

        // Visible Inner Side Flank
        const sRearB = project(visSideX, ySill, zA);
        const sRearT = project(visSideX * 0.96 + cx * 0.04, yRearDeck, zB);
        const sRoofR = project(cx + sideSign * cabHW, yRoof * 0.98, zC);
        const sRoofF = project(cx + sideSign * cabHW, yRoof, zD);
        const sCowl = project(visSideX * 0.96 + cx * 0.04, yCowl, zE);
        const sFrontT = project(visSideX * 0.98 + cx * 0.02, yNose, zF_end);
        const sFrontB = project(visSideX, ySill, zF_end);
        track([sRearB, sRearT, sRoofR, sRoofF, sCowl, sFrontT, sFrontB]);
        fillPoly([sRearB, sRearT, sRoofR, sRoofF, sCowl, sFrontT, sFrontB], pal.dark, "rgba(255,255,255,0.18)", 0.8);

        if (v.type === "VAN" && pal.stripe) {
          fillPoly([
            project(visSideX, yNose * 0.72, zA + 0.1),
            project(visSideX, yNose * 0.72, zF_end - 0.1),
            project(visSideX, yNose * 0.88, zF_end - 0.1),
            project(visSideX, yNose * 0.88, zA + 0.1),
          ], pal.stripe);
        }

        // Side Windows
        fillPoly([
          project(visSideX * 0.95 + cx * 0.05, yRearDeck + 0.05, zB + 0.10),
          project(cx + sideSign * cabHW * 0.99, yRoof - 0.07, zC + 0.06),
          project(cx + sideSign * cabHW * 0.99, yRoof - 0.07, zD - 0.06),
          project(visSideX * 0.95 + cx * 0.05, yCowl + 0.04, zE - 0.10),
        ], "#0f172a", "#38bdf8", 0.7);

        drawWheel3D(visSideX, zWheelN, wheelR, v.wheelPhase, true);
        drawWheel3D(visSideX, zWheelF, wheelR, v.wheelPhase, true);

        // Rear Fascia & Trunk Deck
        const rr1 = project(cx - halfW * 0.96, ySill, zA);
        const rr2 = project(cx + halfW * 0.96, ySill, zA);
        const rr3 = project(cx + halfW * 0.94, yRearDeck, zB);
        const rr4 = project(cx - halfW * 0.94, yRearDeck, zB);
        track([rr1, rr2, rr3, rr4]);
        fillPoly([rr1, rr2, rr3, rr4], pal.body, "rgba(255,255,255,0.2)", 0.8);
        // License plate bar
        fillPoly([
          project(cx - 0.28, ySill + 0.14, zA - 0.01),
          project(cx + 0.28, ySill + 0.14, zA - 0.01),
          project(cx + 0.28, ySill + 0.30, zA - 0.01),
          project(cx - 0.28, ySill + 0.30, zA - 0.01),
        ], "#f8fafc");
      }
    }

    // 3. Headlights / Taillights Glow
    if (isApproaching) {
      const hlY = v.type === "TRUCK" ? 0.82 : v.type === "VAN" ? 0.58 : yNose * 0.72;
      const hlL = project(cx - halfW * 0.72, hlY, zN - 0.03);
      const hlR = project(cx + halfW * 0.72, hlY, zN - 0.03);
      const r = Math.max(1.8, 4.6 * hlL.scale) * dpr;

      [hlL, hlR].forEach((hl) => {
        if (!v.braking) {
          const beam = project(cx, 0.04, zN - 5.2);
          ctx.fillStyle = "rgba(254, 240, 138, 0.15)";
          ctx.beginPath();
          ctx.moveTo(hl.sx, hl.sy);
          ctx.lineTo(beam.sx - 16 * hl.scale * dpr, beam.sy);
          ctx.lineTo(beam.sx + 16 * hl.scale * dpr, beam.sy);
          ctx.closePath();
          ctx.fill();
        }
        ctx.fillStyle = v.type === "VAN" ? "#fde047" : "#ffffff";
        ctx.beginPath();
        ctx.arc(hl.sx, hl.sy, r, 0, Math.PI * 2);
        ctx.fill();
      });
    } else {
      const tlY = v.type === "TRUCK" ? 0.72 : yRearDeck * 0.74;
      const tlL = project(cx - halfW * 0.74, tlY, zN - 0.02);
      const tlR = project(cx + halfW * 0.74, tlY, zN - 0.02);
      const r = Math.max(1.8, 4.5 * tlL.scale) * dpr;
      [tlL, tlR].forEach((tl) => {
        ctx.fillStyle = "#ef4444";
        ctx.beginPath();
        ctx.arc(tl.sx, tl.sy, r, 0, Math.PI * 2);
        ctx.fill();
      });
    }

    // 4. Compact AI Detection Bounding Bracket Overlay (unobtrusive so car details shine)
    if (trackedPts.length > 0) {
      const minX = Math.min(...trackedPts.map((p) => p.sx)) - 3 * dpr;
      const maxX = Math.max(...trackedPts.map((p) => p.sx)) + 3 * dpr;
      const minY = Math.min(...trackedPts.map((p) => p.sy)) - 3 * dpr;
      const maxY = Math.max(...trackedPts.map((p) => p.sy)) + 3 * dpr;

      if (maxX - minX > 14 * dpr) {
        const boxCol = v.braking ? "#ef4444" : "#c7ff00";
        const brk = Math.min(7 * dpr, (maxX - minX) * 0.22);

        ctx.strokeStyle = boxCol;
        ctx.lineWidth = 1.15 * dpr;
        ctx.beginPath();
        ctx.moveTo(minX, minY + brk); ctx.lineTo(minX, minY); ctx.lineTo(minX + brk, minY);
        ctx.moveTo(maxX - brk, minY); ctx.lineTo(maxX, minY); ctx.lineTo(maxX, minY + brk);
        ctx.moveTo(maxX, maxY - brk); ctx.lineTo(maxX, maxY); ctx.lineTo(maxX - brk, maxY);
        ctx.moveTo(minX + brk, maxY); ctx.lineTo(minX, maxY); ctx.lineTo(minX, maxY - brk);
        ctx.stroke();

        if (maxX - minX > 28 * dpr) {
          const kmh = Math.round(v.speed * 3.6);
          const tag = `${v.type} ${kmh > 0 ? kmh + "KM/H" : "WAIT"}`;
          ctx.font = `700 ${7.5 * dpr}px "JetBrains Mono", monospace`;
          const tw = ctx.measureText(tag).width + 6 * dpr;
          ctx.fillStyle = boxCol;
          ctx.fillRect(minX, minY - 11 * dpr, tw, 10 * dpr);
          ctx.fillStyle = "#090d16";
          ctx.fillText(tag, minX + 3 * dpr, minY - 3 * dpr);
        }
      }
    }

    ctx.restore();
  }

  function drawCrossVehicle(cv) {
    // Realistic Sculpted Horizontal 3/4 Cars & Vans crossing the intersection
    const halfL = cv.l * 0.5;
    const xBack = cv.dirX > 0 ? cv.x - halfL : cv.x + halfL;
    const xFront = cv.dirX > 0 ? cv.x + halfL : cv.x - halfL;
    const d = cv.dirX;
    const pal = cv.palette || CAR_PALETTES[0];
    const zNear = cv.z - cv.w * 0.45;
    const zTop = cv.z;

    ctx.save();

    // Ground Shadow
    fillPoly([
      project(xBack - d * 0.2, 0.01, zNear - 0.15),
      project(xFront + d * 0.2, 0.01, zNear - 0.15),
      project(xFront + d * 0.2, 0.01, zNear + cv.w + 0.15),
      project(xBack - d * 0.2, 0.01, zNear + cv.w + 0.15),
    ], "rgba(2, 6, 14, 0.58)");

    if (cv.type === "VAN") {
      // Sculpted Rounded Van silhouette (Ref 2 inspired!)
      const b1 = project(xBack, 0.22, zNear);
      const b2 = project(xFront, 0.22, zNear);
      const b3 = project(xFront - d * 0.12, 0.92, zNear);
      const b4 = project(xFront - d * 0.65, cv.h, zTop);
      const b5 = project(xBack + d * 0.25, cv.h, zTop);
      const b6 = project(xBack, 0.95, zNear);
      fillPoly([b1, b2, b3, b4, b5, b6], pal.body, "rgba(255,255,255,0.22)", 0.9);
      // Cream Roof Cap
      fillPoly([
        project(xBack + d * 0.2, cv.h * 0.88, zNear),
        project(xFront - d * 0.55, cv.h * 0.88, zNear),
        b4, b5,
      ], pal.roof || "#fed7aa");
      // Accent Stripe
      if (pal.stripe) {
        fillPoly([
          project(xBack + d * 0.05, 0.65, zNear),
          project(xFront - d * 0.08, 0.65, zNear),
          project(xFront - d * 0.10, 0.82, zNear),
          project(xBack + d * 0.05, 0.82, zNear),
        ], pal.stripe);
      }
      // 3 Cabin Side Windows
      for (let w = 0; w < 3; w++) {
        const t0 = 0.18 + w * 0.23;
        const t1 = t0 + 0.17;
        const wx0 = xBack + (xFront - xBack) * t0;
        const wx1 = xBack + (xFront - xBack) * t1;
        fillPoly([
          project(wx0, 1.02, zNear),
          project(wx1, 1.02, zNear),
          project(wx1 - d * 0.06, cv.h * 0.84, zTop),
          project(wx0, cv.h * 0.84, zTop),
        ], "#38bdf8", "#0f172a", 0.7);
      }
    } else {
      // Sleek Sports Sedan / SUV horizontal profile
      const hoodLen = cv.type === "SUV" ? 0.24 : 0.30;
      const b1 = project(xBack, 0.20, zNear);
      const b2 = project(xFront, 0.20, zNear);
      const b3 = project(xFront - d * 0.12, 0.62, zNear);
      const b4 = project(xFront - d * cv.l * hoodLen, 0.74, zNear);
      const b5 = project(xFront - d * cv.l * (hoodLen + 0.20), cv.h, zTop);
      const b6 = project(xBack + d * cv.l * 0.22, cv.h, zTop);
      const b7 = project(xBack + d * 0.10, 0.78, zNear);
      fillPoly([b1, b2, b3, b4, b5, b6, b7], pal.body, "rgba(255,255,255,0.22)", 0.9);

      // Glossy Side Glass Window
      fillPoly([
        project(xBack + d * cv.l * 0.24, 0.82, zNear),
        project(xFront - d * cv.l * (hoodLen + 0.02), 0.80, zNear),
        project(xFront - d * cv.l * (hoodLen + 0.19), cv.h * 0.90, zTop),
        project(xBack + d * cv.l * 0.26, cv.h * 0.90, zTop),
      ], "#0f172a", "#38bdf8", 0.7);
    }

    // Two Spinning Side Wheels + Alloy Rims
    const wR = cv.type === "SUV" ? 0.38 : 0.33;
    [xBack + d * cv.l * 0.22, xFront - d * cv.l * 0.22].forEach((wx) => {
      const wp = project(wx, wR, zNear);
      const rx = Math.max(3.5, 11 * wp.scale) * dpr;
      const ry = Math.max(3.5, 11 * wp.scale) * dpr;
      ctx.fillStyle = "#090d16";
      ctx.beginPath(); ctx.ellipse(wp.sx, wp.sy, rx, ry, 0, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#cbd5e1";
      ctx.beginPath(); ctx.ellipse(wp.sx, wp.sy, rx * 0.54, ry * 0.54, 0, 0, Math.PI * 2); ctx.fill();
    });

    // Headlight + Taillight
    const hlP = project(xFront - d * 0.06, 0.52, zNear);
    ctx.fillStyle = "#fde047";
    ctx.beginPath(); ctx.arc(hlP.sx, hlP.sy, Math.max(1.8, 3.8 * hlP.scale) * dpr, 0, Math.PI * 2); ctx.fill();
    const tlP = project(xBack + d * 0.04, 0.56, zNear);
    ctx.fillStyle = "#ef4444";
    ctx.beginPath(); ctx.arc(tlP.sx, tlP.sy, Math.max(1.6, 3.4 * tlP.scale) * dpr, 0, Math.PI * 2); ctx.fill();

    ctx.restore();
  }

  function drawCameraOverlayDetails() {
    // Subtle corner surveillance viewfinders & scanline
    const scanY = ((simTime * 55) % height) * dpr;
    ctx.save();
    const scanGrad = ctx.createLinearGradient(0, scanY - 12 * dpr, 0, scanY + 2 * dpr);
    scanGrad.addColorStop(0, "rgba(199, 255, 0, 0)");
    scanGrad.addColorStop(1, "rgba(199, 255, 0, 0.06)");
    ctx.fillStyle = scanGrad;
    ctx.fillRect(0, scanY - 12 * dpr, canvas.width, 14 * dpr);

    // Subtle frame telemetry top-left below HUD
    ctx.font = `500 ${9 * dpr}px "JetBrains Mono", monospace`;
    ctx.fillStyle = "rgba(148, 163, 184, 0.72)";
    ctx.fillText(`FRM ${String(frameCounter).padStart(6, "0")} // PTZ 1.0x`, 16 * dpr, 40 * dpr);
    ctx.restore();
  }

  let lastTs = performance.now();
  function renderLoop(now) {
    requestAnimationFrame(renderLoop);
    const rawDt = (now - lastTs) / 1000;
    lastTs = now;
    const dt = prefersReducedMotion ? 0 : Math.min(0.05, Math.max(0.001, rawDt));

    panX += (targetPanX - panX) * 0.08;
    panY += (targetPanY - panY) * 0.08;

    stepSimulation(dt);

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    drawRoadwayAndIntersection();

    // Sort all vehicles far-to-near (Painter's Algorithm by z) so nearer cars overlap further ones
    const sortedCross = [...crossVehicles].sort((a, b) => b.z - a.z);
    const sortedMain = [...vehicles].sort((a, b) => b.z - a.z);

    // Interleave far main cars, cross-street cars, and near main cars
    sortedMain.filter((v) => v.z >= CROSSWALK_NEAR_Z).forEach(drawVectorVehicle);
    sortedCross.forEach(drawCrossVehicle);
    sortedMain.filter((v) => v.z < CROSSWALK_NEAR_Z).forEach(drawVectorVehicle);

    drawTrafficSignalGantry();
    drawCameraOverlayDetails();
  }

  updateHudLabels();
  requestAnimationFrame(renderLoop);
}
