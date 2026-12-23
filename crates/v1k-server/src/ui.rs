pub const MONITOR_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>V1k Monitor</title>
<style>
  :root { --bg:#0b0e14; --card:#131822; --border:#232b3b; --accent:#4ade80; --cyan:#38bdf8; --amber:#fbbf24; --text:#e5e7eb; --muted:#9ca3af; }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background:var(--bg); color:var(--text); padding:24px; max-width:1280px; margin:0 auto; }
  header { display:flex; align-items:center; justify-content:space-between; margin-bottom:20px; border-bottom:1px solid var(--border); padding-bottom:14px; }
  .brand { display:flex; align-items:baseline; gap:12px; }
  .brand h1 { font-size:1.6rem; font-weight:800; letter-spacing:-0.02em; background:linear-gradient(90deg,var(--accent),var(--cyan)); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
  .brand span { color:var(--muted); font-size:0.9rem; }
  .pill { padding:4px 12px; border-radius:999px; font-size:0.8rem; font-weight:600; background:#1a2433; border:1px solid var(--border); color:var(--accent); }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:14px; margin-bottom:18px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
  .card h2 { font-size:0.85rem; text-transform:uppercase; letter-spacing:0.06em; color:var(--muted); margin-bottom:10px; }
  .bar-bg { width:100%; height:10px; background:#0b0e14; border-radius:6px; overflow:hidden; margin:8px 0; border:1px solid #1f2735; }
  .bar-fill { height:100%; background:linear-gradient(90deg,var(--cyan),var(--accent)); transition:width 0.25s ease; }
  .row { display:flex; justify-content:space-between; font-size:0.88rem; margin:4px 0; }
  .val { font-variant-numeric:tabular-nums; font-weight:600; }
  .controls { display:flex; gap:10px; flex-wrap:wrap; align-items:center; }
  select, button { background:#1a2232; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:8px 14px; font-size:0.88rem; cursor:pointer; }
  button:hover { border-color:var(--accent); color:var(--accent); }
  table { width:100%; border-collapse:collapse; font-size:0.85rem; font-variant-numeric:tabular-nums; }
  th, td { text-align:left; padding:8px 10px; border-bottom:1px solid var(--border); }
  th { color:var(--muted); font-weight:600; font-size:0.78rem; text-transform:uppercase; }
  .ok { color:var(--accent); } .warn { color:var(--amber); } .cyan { color:var(--cyan); }
  .speed-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:14px; margin-bottom:16px; }
  .speed-card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px 18px; }
  .speed-head { display:flex; align-items:center; justify-content:space-between; margin-bottom:6px; }
  .speed-num { font-size:2.0rem; font-weight:800; font-variant-numeric:tabular-nums; letter-spacing:-0.02em; line-height:1.15; }
  .speed-unit { font-size:0.95rem; font-weight:600; color:var(--muted); margin-left:6px; }
  .speed-sub { font-size:0.84rem; color:var(--muted); margin-top:6px; font-variant-numeric:tabular-nums; }
  .badge { padding:2px 8px; border-radius:999px; font-size:0.72rem; font-weight:700; letter-spacing:0.05em; background:#1a2433; border:1px solid var(--border); color:var(--muted); }
  .badge-live-pp { color:var(--cyan); border-color:#1e4d6b; background:#0e2536; }
  .badge-live-dec { color:var(--accent); border-color:#1c5132; background:#0e281a; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>V1k</h1>
    <span>Native Rust Multi-GPU V100 Inference Engine</span>
  </div>
  <div class="pill" id="status-pill">connecting...</div>
</header>

<div class="card" style="margin-bottom:16px">
  <h2>Engine Control</h2>
  <div class="controls">
    <span style="color:var(--muted);font-size:0.88rem">Active Model: <strong id="active-model" style="color:var(--text)">-</strong></span>
    <span style="color:var(--muted);font-size:0.88rem">Context: <strong id="max-ctx" class="cyan">-</strong></span>
    <span style="color:var(--muted);font-size:0.88rem">Active Requests: <strong id="active-reqs" class="ok">0</strong></span>
    <div style="margin-left:auto;display:flex;gap:8px">
      <select id="profile-select"></select>
      <button onclick="switchProfile()">Load Profile</button>
    </div>
  </div>
</div>

<div class="speed-grid">
  <div class="speed-card">
    <div class="speed-head">
      <h2 style="margin-bottom:0">Prefill Speed</h2>
      <span class="badge" id="pp-badge">IDLE</span>
    </div>
    <div class="speed-num cyan"><span id="pp-val">-</span><span class="speed-unit">tok/s</span></div>
    <div class="bar-bg" style="margin:8px 0 4px"><div class="bar-fill" id="prefill-bar" style="width:0%"></div></div>
    <div class="speed-sub" id="prefill-text">Waiting for prompt...</div>
  </div>
  <div class="speed-card">
    <div class="speed-head">
      <h2 style="margin-bottom:0">Decode Speed</h2>
      <span class="badge" id="dec-badge">IDLE</span>
    </div>
    <div class="speed-num ok"><span id="dec-val">-</span><span class="speed-unit">tok/s</span></div>
    <div class="speed-sub" id="decode-text" style="margin-top:16px">Waiting for generation...</div>
  </div>
</div>

<div class="grid" id="gpu-grid"></div>

<div class="card">
  <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:12px">
    <h2 style="margin-bottom:0">Conversation Cache</h2>
    <span style="color:var(--muted);font-size:0.85rem">
      Parked RAM: <strong id="cc-ram" class="cyan">0.00 / 0.0 GiB</strong> ·
      Parked: <strong id="cc-count" class="ok">0</strong> ·
      Live Clones: <strong id="cc-clones" class="amber">0</strong>
    </span>
  </div>
  <div class="bar-bg" style="margin-bottom:14px"><div class="bar-fill" id="cc-bar" style="width:0%"></div></div>
  <div class="grid" id="slot-grid" style="margin-bottom:14px"></div>
  <div style="overflow-x:auto">
    <table>
      <thead>
        <tr><th>Event</th><th>Tokens</th><th>Latency</th><th>Detail</th></tr>
      </thead>
      <tbody id="cc-events"><tr><td colspan="4" style="color:var(--muted)">No cached conversations yet.</td></tr></tbody>
    </table>
  </div>
</div>

<div class="card">
  <h2>Recent Requests</h2>
  <div style="overflow-x:auto">
    <table>
      <thead>
        <tr>
          <th>Model</th><th>Prompt (Reused)</th><th>Prefill</th><th>Generated</th><th>Decode</th><th>MTP Drafts</th><th>Finish</th>
        </tr>
      </thead>
      <tbody id="req-body"><tr><td colspan="7" style="color:var(--muted)">No requests yet.</td></tr></tbody>
    </table>
  </div>
</div>

<script>
let profilesLoaded = false;
async function poll() {
  try {
    const r = await fetch('/api/status');
    const d = await r.json();
    document.getElementById('status-pill').textContent = d.status || 'ready';
    document.getElementById('active-model').textContent = d.active_display_name || d.active_profile || 'none';
    document.getElementById('max-ctx').textContent = d.max_context ? d.max_context.toLocaleString() : '-';
    document.getElementById('active-reqs').textContent = d.active_requests ?? 0;

    if (!profilesLoaded && d.profiles) {
      const sel = document.getElementById('profile-select');
      sel.innerHTML = d.profiles.map(p => `<option value="${p}" ${p===d.active_profile?'selected':''}>${p}</option>`).join('');
      profilesLoaded = true;
    }

    const lastReq = (d.recent_requests && d.recent_requests.length) ? d.recent_requests[0] : null;
    const ppBadge = document.getElementById('pp-badge');
    const ppVal = document.getElementById('pp-val');
    const ppBar = document.getElementById('prefill-bar');
    const ppText = document.getElementById('prefill-text');
    if (d.prefill && d.prefill.total > 0) {
      const pct = Math.min(100, (d.prefill.done / d.prefill.total) * 100);
      ppBadge.textContent = 'LIVE';
      ppBadge.className = 'badge badge-live-pp';
      ppVal.textContent = d.prefill.tok_s > 0 ? Math.round(d.prefill.tok_s).toLocaleString() : '...';
      ppBar.style.width = pct.toFixed(1) + '%';
      ppText.textContent = `${d.prefill.done.toLocaleString()} / ${d.prefill.total.toLocaleString()} tok (${pct.toFixed(0)}%)`;
    } else if (lastReq && lastReq.prefill_tok_s > 0) {
      ppBadge.textContent = 'LAST';
      ppBadge.className = 'badge';
      ppVal.textContent = Math.round(lastReq.prefill_tok_s).toLocaleString();
      ppBar.style.width = '100%';
      ppText.textContent = `Last: ${lastReq.prompt_tokens.toLocaleString()} tok (${lastReq.reused_tokens.toLocaleString()} reused) in ${(lastReq.prefill_ms / 1000).toFixed(2)}s`;
    } else {
      ppBadge.textContent = 'IDLE';
      ppBadge.className = 'badge';
      ppVal.textContent = '-';
      ppBar.style.width = '0%';
      ppText.textContent = 'Waiting for prompt...';
    }

    const decBadge = document.getElementById('dec-badge');
    const decVal = document.getElementById('dec-val');
    const decText = document.getElementById('decode-text');
    if (d.decode && d.decode.active && d.decode.tok_s > 0) {
      decBadge.textContent = 'LIVE';
      decBadge.className = 'badge badge-live-dec';
      decVal.textContent = d.decode.tok_s.toFixed(1);
      const slLabel = d.decode.active_slots === 1 ? '1 active slot' : `${d.decode.active_slots} active slots`;
      decText.textContent = `${slLabel} · ${d.decode.tokens.toLocaleString()} tok in last 2s`;
    } else if (lastReq && lastReq.decode_tok_s > 0) {
      decBadge.textContent = 'LAST';
      decBadge.className = 'badge';
      decVal.textContent = lastReq.decode_tok_s.toFixed(1);
      decText.textContent = `Last: ${lastReq.completion_tokens.toLocaleString()} tok in ${(lastReq.decode_ms / 1000).toFixed(2)}s`;
    } else {
      decBadge.textContent = 'IDLE';
      decBadge.className = 'badge';
      decVal.textContent = '-';
      decText.textContent = 'Waiting for generation...';
    }

    const ggrid = document.getElementById('gpu-grid');
    ggrid.innerHTML = (d.gpus || []).map(g => {
      const pct = g.vram_total_mib ? (g.vram_used_mib / g.vram_total_mib) * 100 : 0;
      return `<div class="card">
        <h2>GPU ${g.index} · ${g.name}</h2>
        <div class="row"><span>VRAM</span><span class="val">${(g.vram_used_mib/1024).toFixed(2)} / ${(g.vram_total_mib/1024).toFixed(1)} GiB</span></div>
        <div class="bar-bg"><div class="bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
        <div class="row"><span>Temp / Power</span><span class="val">${g.temp_c}°C · ${g.power_w.toFixed(0)} / ${g.power_limit_w.toFixed(0)} W</span></div>
        <div class="row"><span>SM / HBM2 Clocks</span><span class="val">${g.sm_clock_mhz} / ${g.mem_clock_mhz} MHz</span></div>
        <div class="row"><span>GPU Util</span><span class="val cyan">${g.util_gpu_pct}%</span></div>
      </div>`;
    }).join('');

    const cc = d.conversation_cache || {};
    const budMib = cc.budget_mib || 0;
    const usedGib = (cc.parked_bytes || 0) / (1024 * 1024 * 1024);
    const budGib = budMib / 1024;
    const ccPct = budGib > 0 ? Math.min(100, (usedGib / budGib) * 100) : 0;
    document.getElementById('cc-ram').textContent = budGib > 0 ? `${usedGib.toFixed(2)} / ${budGib.toFixed(1)} GiB` : `${usedGib.toFixed(2)} GiB`;
    document.getElementById('cc-count').textContent = cc.parked_count ?? 0;
    document.getElementById('cc-clones').textContent = cc.total_clones ?? 0;
    document.getElementById('cc-bar').style.width = ccPct.toFixed(1) + '%';

    const maxCtx = d.max_context || 131072;
    const sgrid = document.getElementById('slot-grid');
    sgrid.innerHTML = (cc.slots || []).map(sl => {
      const pct = Math.min(100, (sl.tokens / maxCtx) * 100);
      const badge = sl.active ? '<span class="ok">ACTIVE</span>' : (sl.tokens > 0 ? '<span class="cyan">WARM</span>' : '<span style="color:var(--muted)">IDLE</span>');
      return `<div style="background:#0f141d;border:1px solid var(--border);border-radius:8px;padding:10px 12px">
        <div class="row" style="margin-bottom:4px"><strong>Slot ${sl.slot}</strong>${badge}</div>
        <div class="row"><span>Prefix Cached</span><span class="val">${sl.tokens.toLocaleString()} tok</span></div>
        <div class="bar-bg"><div class="bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
      </div>`;
    }).join('');

    const cbody = document.getElementById('cc-events');
    if (cc.recent_events && cc.recent_events.length) {
      cbody.innerHTML = cc.recent_events.map(ev => {
        const cls = ev.kind === 'clone' ? 'ok' : (ev.kind === 'root' ? 'cyan' : 'amber');
        return `<tr>
          <td><strong class="${cls}">${ev.kind.toUpperCase()}</strong></td>
          <td>${ev.tokens ? ev.tokens.toLocaleString() : '-'}</td>
          <td>${ev.elapsed_ms > 0 ? ev.elapsed_ms.toFixed(0) + ' ms' : '-'}</td>
          <td style="color:var(--muted)">${ev.detail}</td>
        </tr>`;
      }).join('');
    }

    const tbody = document.getElementById('req-body');
    if (d.recent_requests && d.recent_requests.length) {
      tbody.innerHTML = d.recent_requests.slice(0, 25).map(x => {
        const acc = x.drafts_tried > 0 ? ((x.drafts_accepted / x.drafts_tried) * 100).toFixed(0) + '%' : '-';
        return `<tr>
          <td>${x.model}</td>
          <td>${x.prompt_tokens.toLocaleString()} <span style="color:var(--muted)">(${x.reused_tokens.toLocaleString()})</span></td>
          <td class="cyan">${x.prefill_tok_s > 0 ? Math.round(x.prefill_tok_s).toLocaleString() + ' tok/s' : '-'}</td>
          <td>${x.completion_tokens}</td>
          <td class="ok"><strong>${x.decode_tok_s.toFixed(1)} tok/s</strong></td>
          <td>${x.drafts_accepted}/${x.drafts_tried} (${acc})</td>
          <td>${x.finish_reason}</td>
        </tr>`;
      }).join('');
    }
  } catch (e) {
    document.getElementById('status-pill').textContent = 'offline';
  }
}
async function switchProfile() {
  const name = document.getElementById('profile-select').value;
  document.getElementById('status-pill').textContent = 'loading ' + name + '...';
  await fetch('/api/load', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({profile:name}) });
  poll();
}
poll();
setInterval(poll, 500);
</script>
</body>
</html>
"#;
