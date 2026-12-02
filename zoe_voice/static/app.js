(() => {
  "use strict";

  const CC_KEYS = ["excitement", "boredom", "warmth", "amusement", "irritation"];
  const STATE = {
    status: null,
    voiceMeta: {},
    genes: {},
    lastPerform: null,
    lastCymatics: null,
    lastXray: null,
    lastAudioUrl: null,
    lastModeLabel: "idle",
    activeAudio: null,
    eventSource: null,
    moodTimer: null,
    sculpt: {
      tongue_pos: 22.0,
      tongue_diam: 1.45,
      jaw: 0.55,
      lip_diam: 1.55,
      lip_round: 0.25,
      tip_pos: 36.0,
      tip_diam: 2.50,
      velum: 0.04,
      f0_hz: 224.0,
      active: false,
      dragging: false,
      inFlight: false,
    },
  };

  const $ = (id) => document.getElementById(id);

  function showError(msg) {
    const el = $("inline-error");
    if (!el) return;
    if (!msg) {
      el.textContent = "";
      el.classList.add("hidden");
      return;
    }
    el.textContent = String(msg);
    el.classList.remove("hidden");
  }

  async function apiJson(url, method = "GET", body = null) {
    const opts = { method, headers: {} };
    if (body !== null) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
    const resp = await fetch(url, opts);
    const text = await resp.text();
    let data = {};
    try {
      data = text ? JSON.parse(text) : {};
    } catch (_) {
      data = { error: text || `HTTP ${resp.status}` };
    }
    if (!resp.ok) {
      throw new Error(data.error || `Request failed (${resp.status})`);
    }
    return data;
  }

  function applyMoodSnapshot(snap) {
    if (!snap || typeof snap !== "object") return;
    const st = snap.state || snap.mood || {};
    CC_KEYS.forEach((k) => {
      if (typeof st[k] === "number") {
        const v = Math.max(0, Math.min(127, Math.round(st[k])));
        const sl = $(`cc-${k}`);
        const lbl = $(`val-${k}`);
        if (sl) sl.value = String(v);
        if (lbl) lbl.textContent = String(v);
      }
    });

    const pol = String(snap.policy || "speak");
    const badge = $("policy-badge");
    if (badge) {
      badge.textContent = `policy: ${pol}`;
      badge.className = `badge policy-${pol}`;
    }
    const reasonEl = $("policy-reason");
    if (reasonEl) {
      reasonEl.textContent = snap.reason ? String(snap.reason) : "ready";
    }
    const strikesEl = $("strikes-badge");
    if (strikesEl && typeof snap.strikes === "number") {
      strikesEl.textContent = `strikes: ${snap.strikes}`;
    }
    if (snap.honest_notice && $("honest-banner")) {
      $("honest-banner").textContent = `Honest Identity: ${snap.honest_notice}`;
    }
  }

  function populateVoices(voicesList) {
    const sel = $("voice-select");
    if (!sel || !Array.isArray(voicesList)) return;
    const prev = sel.value || "zoe-native";
    sel.innerHTML = "";
    STATE.voiceMeta = {};
    voicesList.forEach((v) => {
      const name = typeof v === "string" ? v : v.name;
      if (typeof v === "object" && v !== null) {
        STATE.voiceMeta[name] = v;
      }
      const opt = document.createElement("option");
      opt.value = name;
      opt.textContent = typeof v === "object" && v.backend ? `${name} (${v.backend})` : name;
      opt.dataset.about = (typeof v === "object" && v.about) ? v.about : "";
      sel.appendChild(opt);
    });
    const hasPrev = Array.from(sel.options).some((o) => o.value === prev);
    sel.value = hasPrev ? prev : (Array.from(sel.options).some((o) => o.value === "zoe-native") ? "zoe-native" : sel.options[0]?.value || "");
    updateVoiceInfoAndGenes();
  }

  function updateVoiceInfoAndGenes() {
    const sel = $("voice-select");
    if (!sel) return;
    const selectedOpt = sel.options[sel.selectedIndex];
    if ($("voice-about")) {
      $("voice-about").textContent = (selectedOpt && selectedOpt.dataset.about) || `Voice: ${sel.value}`;
    }
    const container = $("gene-sliders");
    if (!container || !STATE.status || !STATE.status.genes) return;
    const vmeta = (STATE.voiceMeta && STATE.voiceMeta[sel.value]) || {};
    const isDefaultHuman = sel.value === "zoe-native" || sel.value === "zoe-body";
    const isBody = vmeta.backend === "anatomy" || sel.value === "zoe-body" || sel.value.startsWith("body-animal:");
    const pool = isBody ? STATE.status.genes.body : STATE.status.genes.native;
    const keys = isBody
      ? ["fold_pitch_hz", "tract_length_cm", "speech_rate", "nasality", "piriform_vol_cm3", "flutter"]
      : ["pitch_hz", "tract", "rate", "breath"];
    const presetGenome = (vmeta && vmeta.genome && typeof vmeta.genome === "object") ? vmeta.genome : {};
    container.innerHTML = "";
    STATE.genes = {};
    keys.forEach((gk) => {
      const meta = pool && pool[gk];
      if (!meta) return;
      const presetVal = (typeof presetGenome[gk] === "number" && Number.isFinite(presetGenome[gk]))
        ? presetGenome[gk]
        : meta.default;
      const clampedVal = Math.max(meta.min, Math.min(meta.max, presetVal));
      if (isDefaultHuman) {
        STATE.genes[gk] = clampedVal;
      }
      const row = document.createElement("label");
      row.className = "slider-row";
      row.innerHTML = `
        <span class="slider-label">${gk} <strong id="gval-${gk}">${Number(clampedVal).toFixed(2)}</strong></span>
        <input id="gene-${gk}" type="range" min="${meta.min}" max="${meta.max}" step="any" value="${clampedVal}" />
      `;
      const input = row.querySelector("input");
      input.value = String(clampedVal);
      const onGeneAdjust = () => {
        const num = Number(input.value);
        STATE.genes[gk] = num;
        const gval = $(`gval-${gk}`);
        if (gval) gval.textContent = num.toFixed(2);
      };
      input.addEventListener("input", onGeneAdjust);
      input.addEventListener("change", onGeneAdjust);
      container.appendChild(row);
    });
  }

  function previewTractDiam(sc) {
    const out = new Array(44);
    for (let i = 0; i < 44; i++) {
      let d;
      if (i < 7) d = 0.68 + 0.07 * i;
      else if (i < 17) d = 1.2 + 0.55 * (1.0 - 0.15 * sc.jaw);
      else if (i < 39) d = 1.65 + 0.55 * sc.jaw;
      else d = sc.lip_diam;
      const distT = Math.abs(i - sc.tongue_pos);
      if (distT < 11.0) {
        const w = 0.5 * (1.0 + Math.cos((Math.PI * distT) / 11.0));
        d = d * (1.0 - w) + sc.tongue_diam * w;
      }
      const distC = Math.abs(i - sc.tip_pos);
      if (sc.tip_diam < 2.2 && distC < 4.5) {
        const wc = 0.5 * (1.0 + Math.cos((Math.PI * distC) / 4.5));
        d = Math.min(d, d * (1.0 - wc) + sc.tip_diam * wc);
      }
      if (i >= 39) {
        const wl = (i - 38) / 5.0;
        d = d * (1.0 - wl) + Math.max(0.12, sc.lip_diam * (1.0 - 0.35 * sc.lip_round)) * wl;
      }
      out[i] = Math.max(0.08, Math.min(2.8, d));
    }
    return out;
  }

  function renderXrayCanvas(xray, labelText = "idle") {
    const canvas = $("xray-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const w = canvas.width;
    const h = canvas.height;
    ctx.fillStyle = "#040811";
    ctx.fillRect(0, 0, w, h);

    // Subtle reference grid
    ctx.strokeStyle = "#17253f";
    ctx.lineWidth = 1;
    for (let x = 32; x < w; x += 48) {
      ctx.beginPath();
      ctx.moveTo(x, 10);
      ctx.lineTo(x, h - 18);
      ctx.stroke();
    }
    for (let y = 26; y < h - 18; y += 36) {
      ctx.beginPath();
      ctx.moveTo(16, y);
      ctx.lineTo(w - 16, y);
      ctx.stroke();
    }

    const hasBody = xray && Array.isArray(xray.diam_oral) && xray.diam_oral.length > 0;
    const midIdx = hasBody ? Math.floor(xray.diam_oral.length / 2) : 0;
    const diam = hasBody
      ? xray.diam_oral[midIdx]
      : (STATE.sculpt.active
          ? previewTractDiam(STATE.sculpt)
          : Array.from({ length: 44 }, (_, i) => {
              const t = i / 43.0;
              const exc = Number($("cc-excitement")?.value || 45) / 127.0;
              const phase = labelText.length * 0.37;
              return 1.3 + 0.7 * Math.sin(t * 5.2 + phase) + 0.35 * exc * Math.cos(t * 9.0);
            }));

    const tractLeft = 36;
    const tractRight = w - 135;
    const midY = h * 0.52;
    const scaleY = 18.0;

    // Anatomical landmarks: Piriform Fossa (seg 5) & Velum (seg 17)
    const drawMarker = (seg, tag, col) => {
      const mx = tractLeft + (seg / 43.0) * (tractRight - tractLeft);
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = col;
      ctx.beginPath();
      ctx.moveTo(mx, 26);
      ctx.lineTo(mx, h - 18);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = col;
      ctx.font = "9px ui-monospace, monospace";
      ctx.fillText(tag, mx + 3, h - 8);
      ctx.restore();
    };
    drawMarker(5, "PIRI", "rgba(242, 198, 94, 0.55)");
    drawMarker(17, "VELM", "rgba(240, 163, 223, 0.55)");

    ctx.beginPath();
    for (let i = 0; i < diam.length; i++) {
      const px = tractLeft + (i / Math.max(1, diam.length - 1)) * (tractRight - tractLeft);
      const half = Math.max(2, Number(diam[i]) * scaleY);
      if (i === 0) ctx.moveTo(px, midY - half);
      else ctx.lineTo(px, midY - half);
    }
    for (let i = diam.length - 1; i >= 0; i--) {
      const px = tractLeft + (i / Math.max(1, diam.length - 1)) * (tractRight - tractLeft);
      const half = Math.max(2, Number(diam[i]) * scaleY);
      ctx.lineTo(px, midY + half);
    }
    ctx.closePath();
    ctx.fillStyle = (hasBody || STATE.sculpt.active) ? "rgba(92, 225, 230, 0.22)" : "rgba(240, 163, 223, 0.18)";
    ctx.fill();
    ctx.strokeStyle = (hasBody || STATE.sculpt.active) ? "#5ce1e6" : "#f0a3df";
    ctx.lineWidth = 2;
    ctx.stroke();

    // Interactive Pink-Trombone reticle markers
    if (STATE.sculpt.active || $("chk-live-sculpt")?.checked) {
      const tx = tractLeft + (STATE.sculpt.tongue_pos / 43.0) * (tractRight - tractLeft);
      const ty = midY - Math.max(2, STATE.sculpt.tongue_diam * scaleY);
      ctx.beginPath();
      ctx.arc(tx, ty, 6, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(92, 225, 230, 0.35)";
      ctx.fill();
      ctx.strokeStyle = "#5ce1e6";
      ctx.lineWidth = 1.5;
      ctx.stroke();

      if (STATE.sculpt.tip_diam < 2.1) {
        const cx = tractLeft + (STATE.sculpt.tip_pos / 43.0) * (tractRight - tractLeft);
        const cy = midY - Math.max(2, STATE.sculpt.tip_diam * scaleY);
        ctx.beginPath();
        ctx.arc(cx, cy, 5, 0, Math.PI * 2);
        ctx.fillStyle = STATE.sculpt.tip_diam < 0.44 ? "rgba(239, 68, 90, 0.55)" : "rgba(242, 198, 94, 0.45)";
        ctx.fill();
        ctx.strokeStyle = STATE.sculpt.tip_diam < 0.44 ? "#ef445a" : "#f2c65e";
        ctx.stroke();
      }
    }

    // Gauges on right side
    const gx = tractRight + 18;
    const lungVal = hasBody ? Number(xray.end_lung_l || 2.1) / Math.max(0.5, Number(xray.lung_cap_l || 2.6)) : 0.72;
    const velVal = hasBody && Array.isArray(xray.velum) ? Number(xray.velum[midIdx] || 0.04) : STATE.sculpt.velum;
    const pSubVal = hasBody && Array.isArray(xray.p_sub) ? Number(xray.p_sub[midIdx] || 0.5) : 0.45;

    const bars = [
      { name: "LUNG", val: Math.max(0, Math.min(1, lungVal)), color: "#86efac" },
      { name: "VELM", val: Math.max(0, Math.min(1, velVal * 2.5)), color: "#f0a3df" },
      { name: "PSUB", val: Math.max(0, Math.min(1, pSubVal)), color: "#f2c65e" },
    ];
    bars.forEach((b, idx) => {
      const by = 28 + idx * 54;
      ctx.fillStyle = "#132038";
      ctx.fillRect(gx, by, 96, 14);
      ctx.fillStyle = b.color;
      ctx.fillRect(gx, by, Math.round(96 * b.val), 14);
      ctx.fillStyle = "#94a8c4";
      ctx.font = "11px ui-monospace, monospace";
      ctx.fillText(`${b.name} ${Math.round(b.val * 100)}%`, gx, by + 28);
    });

    const formants = (hasBody && Array.isArray(xray.formants_hz) && xray.formants_hz.length)
      ? xray.formants_hz.slice(0, 3).map((f) => Math.round(f)).join("/")
      : "F1..F3 synth";
    ctx.fillStyle = "#e8eef7";
    ctx.font = "11px ui-monospace, monospace";
    ctx.fillText(`TRACT 44-SEG [${labelText.slice(0, 22)}] | F=${formants}`, 16, 20);
    if ($("xray-readout")) {
      $("xray-readout").textContent = hasBody ? `breaths=${xray.breaths_taken || 0} F=${formants} Hz` : labelText;
    }
  }

  function renderChladniCanvas(cym) {
    const canvas = $("chladni-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const w = canvas.width;
    const h = canvas.height;
    const gemMode = Boolean($("chk-gem")?.checked);

    const modes = (cym && Array.isArray(cym.modes) && cym.modes.length === 4) ? cym.modes : [2, 5, 2, 6];
    const [n1, m1, n2, m2] = modes.map((x) => Number(x));
    const plate = cym && Array.isArray(cym.plate) && cym.plate.length ? cym.plate : null;
    const img = ctx.createImageData(w, h);
    const data = img.data;

    for (let py = 0; py < h; py++) {
      const y = (2.0 * py) / Math.max(1, h - 1) - 1.0;
      const gi = plate ? Math.min(plate.length - 1, Math.floor((py / h) * plate.length)) : 0;
      for (let px = 0; px < w; px++) {
        const x = (2.0 * px) / Math.max(1, w - 1) - 1.0;
        let s;
        if (plate) {
          const gj = Math.min(plate[gi].length - 1, Math.floor((px / w) * plate[gi].length));
          s = Number(plate[gi][gj]);
        } else {
          const z1 = Math.cos(n1 * Math.PI * x) * Math.cos(m1 * Math.PI * y) - Math.cos(m1 * Math.PI * x) * Math.cos(n1 * Math.PI * y);
          const z2 = Math.cos(n2 * Math.PI * x) * Math.cos(m2 * Math.PI * y) + Math.cos(m2 * Math.PI * x) * Math.cos(n2 * Math.PI * y);
          const z = 0.65 * z1 + 0.35 * z2;
          s = Math.exp(-(z * z) / (0.22 * 0.22));
        }

        const idx = (py * w + px) * 4;
        if (gemMode) {
          const dist = Math.abs(x) + Math.abs(y);
          const diamond = dist < 0.85 && (((px + py) % 6 === 0) || ((px - py + 300) % 8 === 0));
          if (s > 0.72) {
            data[idx] = 242; data[idx + 1] = 198; data[idx + 2] = 94; data[idx + 3] = 255;
          } else if (s > 0.45 && diamond) {
            data[idx] = 239; data[idx + 1] = 68; data[idx + 2] = 90; data[idx + 3] = 255;
          } else if (s > 0.25) {
            data[idx] = 30; data[idx + 1] = 130; data[idx + 2] = 168; data[idx + 3] = 255;
          } else {
            data[idx] = 7; data[idx + 1] = 13; data[idx + 2] = 24; data[idx + 3] = 255;
          }
        } else {
          data[idx] = Math.min(255, Math.round(7 + s * 235));
          data[idx + 1] = Math.min(255, Math.round(13 + s * 190));
          data[idx + 2] = Math.min(255, Math.round(24 + s * 210));
          data[idx + 3] = 255;
        }
      }
    }
    ctx.putImageData(img, 0, 0);

    if ($("cym-phoneme")) $("cym-phoneme").textContent = (cym && cym.phoneme) || "IY";
    if ($("cym-modes")) $("cym-modes").textContent = `(${n1}, ${m1}, ${n2}, ${m2})`;
    if ($("cym-atau")) $("cym-atau").textContent = String((cym && cym.kloster_a_tau) ?? 0);
    if ($("cym-h2")) $("cym-h2").textContent = Number((cym && cym.kloster_h2) ?? 0).toFixed(3);
  }

  function renderWaterfallCanvas(wf, labelText = "spectrum") {
    const canvas = $("waterfall-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const w = canvas.width;
    const h = canvas.height;
    ctx.fillStyle = "#040811";
    ctx.fillRect(0, 0, w, h);

    const mat = wf && Array.isArray(wf.db_matrix) && wf.db_matrix.length ? wf.db_matrix : null;
    if (mat) {
      const nFrames = mat.length;
      const nBins = mat[0].length || 1;
      const cellW = w / Math.max(1, nFrames);
      const cellH = (h - 22) / Math.max(1, nBins);
      for (let ti = 0; ti < nFrames; ti++) {
        const row = mat[ti];
        for (let fi = 0; fi < nBins; fi++) {
          const db = Number(row[fi]);
          const norm = Math.max(0, Math.min(1, (db + 85.0) / 75.0));
          if (norm <= 0.05) continue;
          const r = Math.round(14 + norm * 228);
          const g = Math.round(23 + norm * 165);
          const b = Math.round(45 + norm * 185);
          ctx.fillStyle = `rgb(${r},${g},${b})`;
          const px = Math.floor(ti * cellW);
          const py = Math.floor(h - 20 - (fi + 1) * cellH);
          ctx.fillRect(px, Math.max(0, py), Math.ceil(cellW) + 1, Math.ceil(cellH) + 1);
        }
      }
    } else {
      // Idle harmonic comb preview
      ctx.strokeStyle = "#223454";
      ctx.lineWidth = 1;
      for (let y = 24; y < h - 20; y += 28) {
        ctx.beginPath();
        ctx.moveTo(12, y);
        ctx.lineTo(w - 12, y);
        ctx.stroke();
      }
      ctx.strokeStyle = "#5ce1e6";
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let x = 0; x < w; x += 4) {
        const y = h * 0.55 - Math.sin(x * 0.045) * 24 - Math.cos(x * 0.11) * 12;
        if (x === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }

    ctx.fillStyle = "#94a8c4";
    ctx.font = "11px ui-monospace, monospace";
    ctx.fillText(`0 Hz — 4200 Hz | ${labelText}`, 10, h - 6);
    if ($("waterfall-readout")) {
      $("waterfall-readout").textContent = labelText;
    }
  }

  function playAudioAndSetLinks(res) {
    const audioUrl = res.audio_url || res.wav_url || null;
    const midiUrl = res.midi_url || null;
    const player = $("audio-player");
    if (player && audioUrl) {
      player.src = audioUrl;
      try {
        const p = player.play();
        if (p && typeof p.catch === "function") p.catch(() => {});
      } catch (_) {}
    }
    const wavLink = $("link-wav");
    if (wavLink) {
      if (audioUrl) {
        wavLink.href = audioUrl;
        wavLink.classList.remove("disabled");
      } else {
        wavLink.href = "#";
        wavLink.classList.add("disabled");
      }
    }
    const midLink = $("link-mid");
    if (midLink) {
      if (midiUrl) {
        midLink.href = midiUrl;
        midLink.classList.remove("disabled");
      } else {
        midLink.href = "#";
        midLink.classList.add("disabled");
      }
    }
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (AC && !window._zoeStudioAC) {
        window._zoeStudioAC = new AC();
      }
    } catch (_) {}
  }

  function updateVisualsFromResult(res, label) {
    STATE.lastCymatics = res.cymatics || null;
    STATE.lastXray = res.body_xray || null;
    STATE.lastModeLabel = label;
    renderXrayCanvas(STATE.lastXray, label);
    renderChladniCanvas(STATE.lastCymatics);
    renderWaterfallCanvas(res.waterfall || (res.cymatics && res.cymatics.waterfall), label);
    if (res.tracker && $("tracker-view")) {
      $("tracker-view").textContent = res.tracker;
    }
  }

  async function onPerform() {
    showError("");
    const voice = $("voice-select")?.value || "zoe-native";
    const text = $("score-input")?.value || "";
    const respond = Boolean($("chk-respond")?.checked);
    const spatial_3d = Boolean($("chk-spatial")?.checked);
    const payload = {
      voice,
      text,
      respond,
      spatial_3d,
    };
    if (Object.keys(STATE.genes).length > 0) {
      payload.genes = STATE.genes;
    }
    try {
      const res = await apiJson("/api/perform", "POST", payload);
      applyMoodSnapshot(res);
      playAudioAndSetLinks(res);
      updateVisualsFromResult(res, `${res.voice} (${res.duration_s}s)`);
      if ($("perf-meta")) $("perf-meta").textContent = `${res.voice} · ${res.duration_s}s`;
    } catch (err) {
      showError(err.message || err);
    }
  }

  async function onSing() {
    showError("");
    const songSel = $("song-select")?.value || "zoe";
    const song = songSel === "custom" ? ($("score-input")?.value || "zoe") : songSel;
    const voice = $("voice-select")?.value || "zoe-native";
    const vmeta = (STATE.voiceMeta && STATE.voiceMeta[voice]) || {};
    const backend = (vmeta.backend === "anatomy" || voice === "zoe-body" || voice.startsWith("body-animal:")) ? "anatomy" : "native";
    const spatial_3d = Boolean($("chk-spatial")?.checked);
    const harmony = Boolean($("chk-harmony")?.checked);
    const payload = {
      song,
      voice,
      backend,
      spatial_3d,
      harmony,
    };
    if (Object.keys(STATE.genes).length > 0) {
      payload.genes = STATE.genes;
    }
    try {
      const res = await apiJson("/api/sing", "POST", payload);
      applyMoodSnapshot(res);
      playAudioAndSetLinks(res);
      updateVisualsFromResult(res, `sing:${res.song_id} (${res.duration_s}s)`);
      if ($("perf-meta")) $("perf-meta").textContent = `sing:${res.song_id} · ${res.duration_s}s`;
    } catch (err) {
      showError(err.message || err);
    }
  }

  async function onVocalPad(vocal) {
    showError("");
    const velocity = Number($("vocal-velocity")?.value || 92);
    const voice = $("voice-select")?.value || "zoe-native";
    try {
      const res = await apiJson("/api/vocal", "POST", { vocal, velocity, voice });
      applyMoodSnapshot(res);
      playAudioAndSetLinks(res);
      updateVisualsFromResult(res, `vocal:${vocal} (${velocity})`);
    } catch (err) {
      showError(err.message || err);
    }
  }

  async function onExportMidi() {
    showError("");
    const score = $("score-input")?.value || "";
    const fmt = Number($("midi-fmt")?.value || 0);
    const tpb = Number($("midi-tpb")?.value || 192);
    const voice = $("voice-select")?.value || "zoe-native";
    try {
      const res = await apiJson("/api/export-midi", "POST", { score, fmt, tpb, voice });
      const midLink = $("link-mid");
      if (midLink && res.midi_url) {
        midLink.href = res.midi_url;
        midLink.classList.remove("disabled");
      }
      if ($("tracker-view")) {
        const aciaLine = res.acia
          ? `\nACIA ${res.acia.acia_baud} baud: ${res.acia.wire_bytes} bytes, peak_lag=${res.acia.peak_lag_ms}ms, bw=${res.acia.bandwidth_pct}%`
          : "";
        $("tracker-view").textContent = `${res.tracker || ""}\n\nMIDI Inspect: fmt=${res.inspect?.format} tpb=${res.inspect?.tpb} notes=${res.inspect?.note_count}${aciaLine}`;
      }
    } catch (err) {
      showError(err.message || err);
    }
  }

  async function onAtariGroove() {
    showError("");
    const tpb = Number($("midi-tpb")?.value || 192);
    try {
      const res = await apiJson("/api/atari-groove", "POST", { bars: 2, bpm: 118, tpb });
      applyMoodSnapshot(res);
      playAudioAndSetLinks(res);
      updateVisualsFromResult(res, `atari-groove (${res.duration_s}s)`);
      if ($("tracker-view") && res.tracker) {
        $("tracker-view").textContent = res.tracker;
      }
      if ($("perf-meta")) $("perf-meta").textContent = `atari-groove · ${res.duration_s}s`;
    } catch (err) {
      showError(err.message || err);
    }
  }

  async function synthesizeLivePosture() {
    if (STATE.sculpt.inFlight) return;
    STATE.sculpt.inFlight = true;
    showError("");
    const sc = STATE.sculpt;
    const payload = {
      tongue_pos: sc.tongue_pos,
      tongue_diam: sc.tongue_diam,
      jaw: sc.jaw,
      lip_diam: sc.lip_diam,
      lip_round: sc.lip_round,
      tip_pos: sc.tip_pos,
      tip_diam: sc.tip_diam,
      velum: sc.velum,
      f0_hz: sc.f0_hz,
      dur_s: 0.42,
    };
    const sel = $("voice-select")?.value || "";
    const vmeta = (STATE.voiceMeta && STATE.voiceMeta[sel]) || {};
    if ((vmeta.backend === "anatomy" || sel === "zoe-body") && Object.keys(STATE.genes).length > 0) {
      payload.genes = { ...STATE.genes };
    }
    try {
      const res = await apiJson("/api/tract-live", "POST", payload);
      applyMoodSnapshot(res);
      playAudioAndSetLinks(res);
      const tag = sc.tip_diam < 0.44 ? `pinch@${sc.tip_pos.toFixed(0)}` : `sculpt@${sc.tongue_pos.toFixed(0)}`;
      updateVisualsFromResult(res, tag);
      if ($("sculpt-readout") && Array.isArray(res.formants_hz)) {
        const ftxt = res.formants_hz.slice(0, 3).map((x) => Math.round(x)).join("/");
        $("sculpt-readout").textContent = `pos=${sc.tongue_pos.toFixed(1)} d=${sc.tongue_diam.toFixed(2)}cm · F=${ftxt} Hz`;
      }
    } catch (err) {
      showError(err.message || err);
    } finally {
      STATE.sculpt.inFlight = false;
    }
  }

  function updateSculptFromPointer(ev) {
    const canvas = $("xray-canvas");
    if (!canvas) return false;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return false;
    const x = ((ev.clientX - rect.left) / rect.width) * canvas.width;
    const y = ((ev.clientY - rect.top) / rect.height) * canvas.height;
    const tractLeft = 36;
    const tractRight = canvas.width - 135;
    if (x < tractLeft - 8 || x > tractRight + 8) return false;

    const u = Math.max(0, Math.min(1, (x - tractLeft) / (tractRight - tractLeft)));
    const midY = canvas.height * 0.52;
    const dist = Math.abs(y - midY);
    const diam = Math.max(0.12, Math.min(2.35, dist / 18.0));

    STATE.sculpt.active = true;
    if (ev.shiftKey) {
      STATE.sculpt.tip_pos = Math.max(20.0, Math.min(42.0, u * 43.0));
      STATE.sculpt.tip_diam = Math.max(0.10, Math.min(2.40, diam));
    } else {
      STATE.sculpt.tongue_pos = Math.max(9.0, Math.min(35.0, u * 43.0));
      STATE.sculpt.tongue_diam = Math.max(0.22, Math.min(2.35, diam));
      STATE.sculpt.tip_diam = 2.50;
      STATE.sculpt.lip_round = STATE.sculpt.tongue_pos < 18.0 ? 0.62 : 0.18;
      STATE.sculpt.lip_diam = STATE.sculpt.tongue_pos < 18.0 ? 1.10 : 1.65;
    }
    const modeTag = STATE.sculpt.tip_diam < 0.44
      ? `PINCH HISS seg=${STATE.sculpt.tip_pos.toFixed(1)} d=${STATE.sculpt.tip_diam.toFixed(2)}cm`
      : `TONGUE seg=${STATE.sculpt.tongue_pos.toFixed(1)} d=${STATE.sculpt.tongue_diam.toFixed(2)}cm`;
    if ($("sculpt-readout")) $("sculpt-readout").textContent = modeTag;
    renderXrayCanvas(null, modeTag);
    return true;
  }

  async function onImportMidi(file) {
    if (!file) return;
    showError("");
    try {
      const buf = await file.arrayBuffer();
      const bytes = new Uint8Array(buf);
      let bin = "";
      for (let i = 0; i < bytes.length; i++) {
        bin += String.fromCharCode(bytes[i]);
      }
      const midi_b64 = btoa(bin);
      const res = await apiJson("/api/import-midi", "POST", { midi_b64 });
      if ($("score-input") && res.markup) {
        $("score-input").value = res.markup;
      }
      if ($("tracker-view")) {
        const aciaLine = res.acia
          ? ` | ACIA peak_lag=${res.acia.peak_lag_ms}ms (${res.acia.bandwidth_pct}%)`
          : "";
        $("tracker-view").textContent = `Imported MIDI -> ${res.markup}\nNotes: ${res.inspect?.note_count} | TPB: ${res.inspect?.tpb}${aciaLine}`;
      }
    } catch (err) {
      showError(err.message || err);
    }
  }

  function scheduleMoodPush() {
    if (STATE.moodTimer) clearTimeout(STATE.moodTimer);
    STATE.moodTimer = setTimeout(async () => {
      const payload = {};
      CC_KEYS.forEach((k) => {
        const sl = $(`cc-${k}`);
        if (sl) payload[k] = Number(sl.value);
      });
      try {
        const res = await apiJson("/api/mood", "POST", payload);
        applyMoodSnapshot(res);
      } catch (_) {}
    }, 80);
  }

  function connectSSE() {
    if (typeof EventSource === "undefined") return;
    try {
      const es = new EventSource("/api/events");
      es.addEventListener("state", (ev) => {
        try {
          applyMoodSnapshot(JSON.parse(ev.data));
        } catch (_) {}
      });
      es.onmessage = (ev) => {
        try {
          applyMoodSnapshot(JSON.parse(ev.data));
        } catch (_) {}
      };
      es.onerror = () => {};
      STATE.eventSource = es;
    } catch (_) {}
  }

  function bindEvents() {
    CC_KEYS.forEach((k) => {
      const sl = $(`cc-${k}`);
      if (!sl) return;
      sl.addEventListener("input", () => {
        const lbl = $(`val-${k}`);
        if (lbl) lbl.textContent = sl.value;
        scheduleMoodPush();
      });
      sl.addEventListener("change", () => {
        const lbl = $(`val-${k}`);
        if (lbl) lbl.textContent = sl.value;
        scheduleMoodPush();
      });
    });

    $("btn-mood-reset")?.addEventListener("click", async () => {
      showError("");
      try {
        const res = await apiJson("/api/mood", "POST", { reset: true });
        applyMoodSnapshot(res);
      } catch (err) {
        showError(err.message || err);
      }
    });

    $("btn-appraise")?.addEventListener("click", async () => {
      showError("");
      const txt = $("appraise-input")?.value || "";
      if (!txt.trim()) return;
      try {
        const res = await apiJson("/api/mood", "POST", { appraise: txt });
        applyMoodSnapshot(res);
      } catch (err) {
        showError(err.message || err);
      }
    });

    $("vocal-velocity")?.addEventListener("input", () => {
      if ($("val-vocal-vel")) $("val-vocal-vel").textContent = $("vocal-velocity").value;
    });

    document.querySelectorAll(".pad-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const vocal = btn.getAttribute("data-vocal");
        if (vocal) onVocalPad(vocal);
      });
    });

    $("voice-select")?.addEventListener("change", updateVoiceInfoAndGenes);
    $("btn-genes-reset")?.addEventListener("click", updateVoiceInfoAndGenes);
    $("btn-perform")?.addEventListener("click", onPerform);
    $("btn-sing")?.addEventListener("click", onSing);
    $("btn-export-midi")?.addEventListener("click", onExportMidi);
    $("btn-atari-groove")?.addEventListener("click", onAtariGroove);
    $("chk-gem")?.addEventListener("change", () => renderChladniCanvas(STATE.lastCymatics));
    $("midi-import-file")?.addEventListener("change", (ev) => {
      const f = ev.target && ev.target.files && ev.target.files[0];
      if (f) onImportMidi(f);
    });

    // Interactive Pink-Trombone Live Vocal-Tract Sculpting on #xray-canvas
    const xrayCanvas = $("xray-canvas");
    const syncSculptCursor = () => {
      if (xrayCanvas) {
        xrayCanvas.classList.toggle("sculpt-ready", Boolean($("chk-live-sculpt")?.checked));
      }
    };
    syncSculptCursor();
    $("chk-live-sculpt")?.addEventListener("change", () => {
      syncSculptCursor();
      renderXrayCanvas(STATE.lastXray, STATE.lastModeLabel);
    });
    $("sculpt-f0")?.addEventListener("input", () => {
      STATE.sculpt.f0_hz = Number($("sculpt-f0").value);
      if ($("val-sculpt-f0")) $("val-sculpt-f0").textContent = String(Math.round(STATE.sculpt.f0_hz));
    });
    $("sculpt-velum")?.addEventListener("input", () => {
      STATE.sculpt.velum = Number($("sculpt-velum").value);
      if ($("val-sculpt-velum")) $("val-sculpt-velum").textContent = STATE.sculpt.velum.toFixed(2);
      if (STATE.sculpt.active) renderXrayCanvas(null, "sculpt");
    });
    $("btn-sculpt-play")?.addEventListener("click", () => {
      STATE.sculpt.active = true;
      synthesizeLivePosture();
    });
    if (xrayCanvas) {
      xrayCanvas.addEventListener("pointerdown", (ev) => {
        if (!$("chk-live-sculpt")?.checked) return;
        if (updateSculptFromPointer(ev)) {
          STATE.sculpt.dragging = true;
          try { xrayCanvas.setPointerCapture(ev.pointerId); } catch (_) {}
        }
      });
      xrayCanvas.addEventListener("pointermove", (ev) => {
        if (!STATE.sculpt.dragging) return;
        updateSculptFromPointer(ev);
      });
      const finishDrag = () => {
        if (!STATE.sculpt.dragging) return;
        STATE.sculpt.dragging = false;
        synthesizeLivePosture();
      };
      xrayCanvas.addEventListener("pointerup", finishDrag);
      xrayCanvas.addEventListener("pointercancel", finishDrag);
    }
  }

  async function init() {
    bindEvents();
    renderXrayCanvas(null, "idle");
    renderChladniCanvas(null);
    renderWaterfallCanvas(null, "idle");

    try {
      const st = await apiJson("/api/status", "GET");
      STATE.status = st;
      applyMoodSnapshot(st);
      populateVoices(st.voices);
      if ($("midi-ports-badge") && Array.isArray(st.midi_ports)) {
        $("midi-ports-badge").textContent = `ports: ${st.midi_ports.length}`;
      }
      if ($("consent-badge") && st.consent) {
        const blocked = st.consent.amanda_askell_audio_blocked ? "Amanda_Askell_Audio hash-blocked" : "checked";
        $("consent-badge").textContent = `Consent Gate: ${blocked}`;
      }
    } catch (err) {
      showError(err.message || err);
    }

    connectSSE();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
