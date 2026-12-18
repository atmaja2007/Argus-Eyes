/* Argus Eyes Investigation Dashboard — Interactive Graph & AML Forensic UI */

const state = {
  overview: null,
  graph: { nodes: [], edges: [] },
  selectedAccountId: null,
  selectedDetail: null,
  highlightNodes: new Set(),
  highlightEdges: [], // [{source, target}]
  highlightLabel: "",
  simNodes: [],
  simEdges: [],
  nodeMap: new Map(),
  camera: { x: 0, y: 0, zoom: 1 },
  drag: { active: false, node: null, pan: false, startX: 0, startY: 0, moved: false },
  hoverNode: null,
  animTick: 0,
  simAlpha: 1.0,
};

const COMM_COLORS = [
  "#38bdf8", "#f43f5e", "#a855f7", "#f59e0b", "#10b981",
  "#ec4899", "#6366f1", "#14b8a6", "#eab308", "#fb7185",
];

const $ = (id) => document.getElementById(id);

function fmtUsd(v) {
  return "$" + Number(v || 0).toLocaleString("en-US", { maximumFractionDigits: 0 });
}

function riskColor(score) {
  if (score >= 0.72) return "#f43f5e";
  if (score >= 0.55) return "#f97316";
  if (score >= 0.35) return "#eab308";
  return "#22c55e";
}

function commColor(cid) {
  return COMM_COLORS[(Math.abs(cid || 1) - 1) % COMM_COLORS.length];
}

async function apiJson(url, opts = {}) {
  const res = await fetch(url, opts);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      msg = err.detail || msg;
    } catch {}
    throw new Error(msg);
  }
  return res.json();
}

/* ==================== Initialization & Data Loading ==================== */

async function loadAll(preserveView = false) {
  const overview = await apiJson("/api/overview");
  state.overview = overview;
  renderTopbarAndKpis(overview);
  populateCommunitySelect(overview.communities);
  renderCommunities(overview.communities);
  renderCyclesList(overview.cycles);
  renderChainsList(overview.multihop_chains);
  await loadAccountsTable();
  if (!preserveView) {
    await loadGraphView();
  } else {
    await loadGraphView(true);
  }
  if (state.selectedAccountId) {
    await selectAccount(state.selectedAccountId, false);
  }
}

function renderTopbarAndKpis(ov) {
  $("datasetName").textContent = ov.dataset_name;
  const k = ov.kpis;
  $("kpiAccounts").textContent = k.total_accounts.toLocaleString();
  $("kpiTxns").textContent = `${k.total_transactions.toLocaleString()} txns • ${k.total_edges.toLocaleString()} edges`;
  $("kpiSuspicious").textContent = k.suspicious_accounts;
  $("kpiCritical").textContent = `${k.critical_accounts} critical • ${k.propagated_only_flags} via propagation`;
  $("kpiRings").textContent = k.suspicious_rings;
  $("kpiCommsTotal").textContent = `${k.communities_total} Louvain clusters`;
  $("kpiCycles").textContent = k.circular_loops_detected;
  $("kpiChains").textContent = k.multihop_chains_detected;
  $("kpiSuspVol").textContent = fmtUsd(k.suspicious_volume_usd);
  $("kpiTotalVol").textContent = `of ${fmtUsd(k.total_volume_usd)} total`;

  const seedCount = Object.keys(ov.manual_seeds || {}).length;
  if (seedCount > 0) {
    $("seedStatusPill").classList.remove("hidden");
    $("seedStatusText").textContent = `${seedCount} Active Fraud Seed${seedCount > 1 ? "s" : ""}`;
  } else {
    $("seedStatusPill").classList.add("hidden");
  }
}

function populateCommunitySelect(communities) {
  const sel = $("graphCommunitySelect");
  const cur = sel.value;
  sel.innerHTML = communities
    .map(
      (c) =>
        `<option value="${c.community_id}">C${c.community_id}: ${c.suspected_typology} (${c.size} accts, risk ${c.community_risk_score.toFixed(2)})</option>`
    )
    .join("");
  if (cur) sel.value = cur;
}

/* ==================== Graph Loading & Force Simulation ==================== */

async function loadGraphView(keepPositions = false) {
  const mode = $("graphModeSelect").value;
  const params = new URLSearchParams({ mode, max_nodes: "180" });
  if (mode === "community") {
    params.set("community_id", $("graphCommunitySelect").value || "1");
  } else if (mode === "ego" && state.selectedAccountId) {
    params.set("account_id", state.selectedAccountId);
  } else if (mode === "ego" && !state.selectedAccountId) {
    params.set("mode", "suspicious");
    $("graphModeSelect").value = "suspicious";
  }

  const data = await apiJson(`/api/graph?${params.toString()}`);
  state.graph = data;

  const oldPos = new Map();
  if (keepPositions) {
    for (const n of state.simNodes) {
      oldPos.set(n.id, { x: n.x, y: n.y });
    }
  }

  // Group nodes by community for neat initial circular cluster seeding
  const commIds = [...new Set(data.nodes.map((n) => n.community_id))];
  const commCenter = new Map();
  commIds.forEach((cid, idx) => {
    const angle = (idx / Math.max(1, commIds.length)) * Math.PI * 2;
    const rad = commIds.length > 1 ? 220 : 0;
    commCenter.set(cid, { x: Math.cos(angle) * rad, y: Math.sin(angle) * rad });
  });

  state.simNodes = data.nodes.map((n, i) => {
    const prev = oldPos.get(n.id);
    const center = commCenter.get(n.community_id) || { x: 0, y: 0 };
    const jitterAngle = (i * 2.39996) % (Math.PI * 2);
    const jitterR = 25 + ((i * 19) % 90);
    return {
      ...n,
      x: prev ? prev.x : center.x + Math.cos(jitterAngle) * jitterR,
      y: prev ? prev.y : center.y + Math.sin(jitterAngle) * jitterR,
      vx: 0,
      vy: 0,
      radius: 6 + n.final_risk * 11,
    };
  });

  state.nodeMap = new Map(state.simNodes.map((n) => [n.id, n]));
  state.simEdges = data.edges
    .map((e) => ({
      ...e,
      srcNode: state.nodeMap.get(e.source),
      dstNode: state.nodeMap.get(e.target),
    }))
    .filter((e) => e.srcNode && e.dstNode);

  state.simAlpha = keepPositions ? 0.25 : 1.0;
  if (!keepPositions) {
    resetCamera();
  }
}

function resetCamera() {
  state.camera = { x: 0, y: 0, zoom: 1.0 };
}

function stepSimulation() {
  if (state.simAlpha < 0.015 || state.simNodes.length === 0) return;

  const nodes = state.simNodes;
  const edges = state.simEdges;
  const nLen = nodes.length;
  const alpha = state.simAlpha;

  // Repulsion
  const repStrength = nLen > 100 ? 1850 : 2600;
  for (let i = 0; i < nLen; i++) {
    const a = nodes[i];
    for (let j = i + 1; j < nLen; j++) {
      const b = nodes[j];
      let dx = b.x - a.x;
      let dy = b.y - a.y;
      let d2 = dx * dx + dy * dy + 0.1;
      if (d2 > 90000) continue;
      const dist = Math.sqrt(d2);
      // Stronger separation across different communities
      const commMult = a.community_id === b.community_id ? 0.85 : 1.45;
      const f = (repStrength * commMult * alpha) / d2;
      const fx = (dx / dist) * f;
      const fy = (dy / dist) * f;
      a.vx -= fx;
      a.vy -= fy;
      b.vx += fx;
      b.vy += fy;
    }
  }

  // Edge springs
  for (const e of edges) {
    const a = e.srcNode;
    const b = e.dstNode;
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const dist = Math.sqrt(dx * dx + dy * dy) || 1;
    const targetLen = a.community_id === b.community_id ? 82 : 155;
    const force = (dist - targetLen) * 0.032 * alpha;
    const fx = (dx / dist) * force;
    const fy = (dy / dist) * force;
    a.vx += fx;
    a.vy += fy;
    b.vx -= fx;
    b.vy -= fy;
  }

  // Gentle centering pull
  for (const n of nodes) {
    if (state.drag.node === n) continue;
    n.vx -= n.x * 0.008 * alpha;
    n.vy -= n.y * 0.008 * alpha;
    n.vx *= 0.80;
    n.vy *= 0.80;
    n.x += n.vx;
    n.y += n.vy;
  }

  state.simAlpha *= 0.985;
}

function drawGraph() {
  const canvas = $("networkCanvas");
  const rect = canvas.parentElement.getBoundingClientRect();
  if (canvas.width !== Math.floor(rect.width) || canvas.height !== Math.floor(rect.height)) {
    canvas.width = Math.max(300, Math.floor(rect.width));
    canvas.height = Math.max(240, Math.floor(rect.height));
  }
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;

  ctx.clearRect(0, 0, w, h);
  stepSimulation();
  state.animTick += 1;

  ctx.save();
  ctx.translate(w / 2 + state.camera.x, h / 2 + state.camera.y);
  ctx.scale(state.camera.zoom, state.camera.zoom);

  const showHulls = $("toggleHulls").checked;
  const showLabels = $("toggleLabels").checked;
  const hasHighlight = state.highlightNodes.size > 0;

  // 1. Draw soft community bounding halos
  if (showHulls && state.simNodes.length > 0) {
    const groups = new Map();
    for (const n of state.simNodes) {
      if (!groups.has(n.community_id)) groups.set(n.community_id, []);
      groups.get(n.community_id).push(n);
    }
    for (const [cid, grp] of groups.entries()) {
      if (grp.length < 3) continue;
      let cx = 0, cy = 0;
      for (const n of grp) { cx += n.x; cy += n.y; }
      cx /= grp.length;
      cy /= grp.length;
      let maxR = 40;
      for (const n of grp) {
        const d = Math.hypot(n.x - cx, n.y - cy) + n.radius + 18;
        if (d > maxR) maxR = d;
      }
      const col = commColor(cid);
      ctx.beginPath();
      ctx.arc(cx, cy, maxR, 0, Math.PI * 2);
      ctx.fillStyle = col + "10";
      ctx.fill();
      ctx.lineWidth = 1 / state.camera.zoom;
      ctx.strokeStyle = col + "40";
      ctx.setLineDash([5, 5]);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }

  // Build quick highlight edge lookup
  const hlEdgeSet = new Set(state.highlightEdges.map((e) => `${e.source}->${e.target}`));

  // 2. Draw directed edges
  for (const e of state.simEdges) {
    const a = e.srcNode;
    const b = e.dstNode;
    const isHl = hlEdgeSet.has(`${e.source}->${e.target}`);
    const dim = hasHighlight && !isHl;

    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const dist = Math.hypot(dx, dy) || 1;
    const ux = dx / dist;
    const uy = dy / dist;
    const startX = a.x + ux * (a.radius + 2);
    const startY = a.y + uy * (a.radius + 2);
    const endX = b.x - ux * (b.radius + 5);
    const endY = b.y - uy * (b.radius + 5);

    ctx.beginPath();
    ctx.moveTo(startX, startY);
    ctx.lineTo(endX, endY);
    if (isHl) {
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2.8;
    } else {
      ctx.strokeStyle = dim ? "rgba(100,116,139,0.12)" : "rgba(148,163,184,0.34)";
      ctx.lineWidth = Math.min(3.0, 0.7 + Math.log10(e.total_amount + 10) * 0.35);
    }
    ctx.stroke();

    // Arrowhead
    if (!dim || isHl) {
      const arrowLen = isHl ? 8 : 5;
      const angle = Math.atan2(dy, dx);
      ctx.beginPath();
      ctx.moveTo(endX, endY);
      ctx.lineTo(endX - arrowLen * Math.cos(angle - 0.42), endY - arrowLen * Math.sin(angle - 0.42));
      ctx.lineTo(endX - arrowLen * Math.cos(angle + 0.42), endY - arrowLen * Math.sin(angle + 0.42));
      ctx.closePath();
      ctx.fillStyle = isHl ? "#38bdf8" : "rgba(148,163,184,0.5)";
      ctx.fill();
    }

    // Animated particle on traced cycle/multi-hop edges
    if (isHl) {
      const t = ((state.animTick * 0.022) % 1);
      const px = startX + (endX - startX) * t;
      const py = startY + (endY - startY) * t;
      ctx.beginPath();
      ctx.arc(px, py, 3.6, 0, Math.PI * 2);
      ctx.fillStyle = "#f43f5e";
      ctx.fill();
    }
  }

  // 3. Draw nodes
  for (const n of state.simNodes) {
    const isSel = state.selectedAccountId === n.id;
    const isHlNode = state.highlightNodes.has(n.id);
    const dim = hasHighlight && !isHlNode;
    const col = n.is_seeded ? "#c084fc" : riskColor(n.final_risk);

    if (n.final_risk >= 0.55 && !dim) {
      ctx.beginPath();
      ctx.arc(n.x, n.y, n.radius + 5, 0, Math.PI * 2);
      ctx.fillStyle = col + "28";
      ctx.fill();
    }

    ctx.beginPath();
    ctx.arc(n.x, n.y, n.radius, 0, Math.PI * 2);
    ctx.fillStyle = dim ? "#1e293b" : col;
    ctx.fill();

    ctx.lineWidth = isSel || isHlNode ? 2.6 : 1.3;
    ctx.strokeStyle = isSel ? "#ffffff" : (n.is_seeded ? "#f5d0fe" : commColor(n.community_id));
    ctx.stroke();

    if (showLabels && (!dim) && (n.final_risk >= 0.48 || isSel || isHlNode || state.camera.zoom > 1.35)) {
      ctx.font = "600 10px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillStyle = "#e2e8f0";
      ctx.fillText(n.id, n.x, n.y - n.radius - 5);
    }
  }

  ctx.restore();
  requestAnimationFrame(drawGraph);
}

/* Canvas Interaction (Pan, Zoom, Drag, Hover, Click) */
function screenToWorld(clientX, clientY) {
  const canvas = $("networkCanvas");
  const rect = canvas.getBoundingClientRect();
  const sx = clientX - rect.left;
  const sy = clientY - rect.top;
  return {
    wx: (sx - canvas.width / 2 - state.camera.x) / state.camera.zoom,
    wy: (sy - canvas.height / 2 - state.camera.y) / state.camera.zoom,
    sx,
    sy,
  };
}

function findNodeAt(wx, wy) {
  for (let i = state.simNodes.length - 1; i >= 0; i--) {
    const n = state.simNodes[i];
    if (Math.hypot(n.x - wx, n.y - wy) <= n.radius + 4) return n;
  }
  return null;
}

function initCanvasEvents() {
  const canvas = $("networkCanvas");

  canvas.addEventListener("mousedown", (e) => {
    const { wx, wy } = screenToWorld(e.clientX, e.clientY);
    const hit = findNodeAt(wx, wy);
    state.drag = {
      active: true,
      node: hit,
      pan: !hit,
      startX: e.clientX,
      startY: e.clientY,
      moved: false,
    };
  });

  window.addEventListener("mousemove", (e) => {
    if (state.drag.active) {
      const dx = e.clientX - state.drag.startX;
      const dy = e.clientY - state.drag.startY;
      if (Math.hypot(dx, dy) > 3) state.drag.moved = true;

      if (state.drag.node) {
        state.drag.node.x += dx / state.camera.zoom;
        state.drag.node.y += dy / state.camera.zoom;
        state.simAlpha = Math.max(state.simAlpha, 0.12);
      } else if (state.drag.pan) {
        state.camera.x += dx;
        state.camera.y += dy;
      }
      state.drag.startX = e.clientX;
      state.drag.startY = e.clientY;
      $("graphTooltip").classList.add("hidden");
      return;
    }

    if (e.target === canvas) {
      const { wx, wy, sx, sy } = screenToWorld(e.clientX, e.clientY);
      const hit = findNodeAt(wx, wy);
      state.hoverNode = hit;
      const tip = $("graphTooltip");
      if (hit) {
        tip.innerHTML = `
          <div><strong>${hit.id}</strong> (${hit.label})</div>
          <div style="color:#94a3b8">${hit.predicted_role} &bull; Comm C${hit.community_id}</div>
          <div>Final Risk: <strong>${hit.final_risk.toFixed(2)}</strong> (Intrinsic ${hit.intrinsic_risk.toFixed(2)})</div>
          <div>In: ${fmtUsd(hit.total_in)} | Out: ${fmtUsd(hit.total_out)}</div>
        `;
        tip.style.left = `${sx + 14}px`;
        tip.style.top = `${sy + 14}px`;
        tip.classList.remove("hidden");
      } else {
        tip.classList.add("hidden");
      }
    }
  });

  window.addEventListener("mouseup", (e) => {
    if (!state.drag.active) return;
    if (!state.drag.moved && state.drag.node) {
      selectAccount(state.drag.node.id);
    }
    state.drag.active = false;
    state.drag.node = null;
  });

  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.12 : 0.89;
    state.camera.zoom = Math.max(0.25, Math.min(3.5, state.camera.zoom * factor));
  }, { passive: false });
}

/* ==================== Accounts, Communities, Cycles & Multi-Hop Views ==================== */

async function loadAccountsTable() {
  const search = $("accSearchInput").value;
  const tier = $("accTierFilter").value;
  const onlySusp = $("accOnlySusp").checked;
  const params = new URLSearchParams({ search, tier, only_suspicious: String(onlySusp), limit: "200" });
  const data = await apiJson(`/api/accounts?${params.toString()}`);

  const tbody = $("accountsTableBody");
  tbody.innerHTML = data.accounts
    .map(
      (a) => `
      <tr onclick="selectAccount('${a.account_id}')">
        <td>
          <div class="mono"><strong>${a.account_id}</strong></div>
          <div style="color:#94a3b8;font-size:11px">${a.account_name} (${a.country} &bull; ${a.kyc_tier})</div>
        </td>
        <td><span class="role-chip">${a.predicted_role}</span></td>
        <td><span class="risk-pill tier-${a.risk_tier}">${a.final_risk_score.toFixed(2)}</span></td>
        <td class="mono">${a.intrinsic_risk_score.toFixed(2)}</td>
        <td class="mono" style="color:${a.network_uplift > 0.05 ? '#fb7185' : '#94a3b8'}">+${a.network_uplift.toFixed(2)}</td>
        <td class="mono">C${a.community_id}</td>
        <td class="mono">${(a.pass_through_ratio * 100).toFixed(0)}%</td>
        <td class="mono">${a.min_dwell_mins < 9000 ? a.min_dwell_mins.toFixed(0) + "m" : "—"}</td>
        <td class="mono">${fmtUsd(a.total_in)} / ${fmtUsd(a.total_out)}</td>
        <td><button class="btn btn-sm btn-ghost" onclick="event.stopPropagation(); focusAccountInGraph('${a.account_id}')">Locate</button></td>
      </tr>
    `
    )
    .join("");
}

function renderCommunities(communities) {
  const grid = $("communitiesGrid");
  grid.innerHTML = communities
    .map((c) => {
      const isAlert = c.community_risk_score >= 0.42 || c.suspicious_member_count >= 2;
      return `
        <div class="comm-card ${isAlert ? "comm-alert" : ""}">
          <div class="comm-head">
            <div>
              <div class="mono" style="color:${commColor(c.community_id)};font-weight:700">Community C${c.community_id}</div>
              <div style="font-weight:600;font-size:13px">${c.suspected_typology}</div>
            </div>
            <span class="risk-pill ${c.community_risk_score >= 0.72 ? "tier-Critical" : c.community_risk_score >= 0.42 ? "tier-High" : "tier-Low"}">
              ${c.community_risk_score.toFixed(2)}
            </span>
          </div>
          <div class="comm-stats">
            <div><span>Members</span><strong>${c.size} (${c.suspicious_member_count} susp.)</strong></div>
            <div><span>Internal Vol.</span><strong>${fmtUsd(c.internal_volume)}</strong></div>
            <div><span>Insularity</span><strong>${(c.insularity_ratio * 100).toFixed(0)}%</strong></div>
            <div><span>Wash Loops</span><strong>${c.cycle_count}</strong></div>
            <div><span>Multi-Hop</span><strong>${c.multihop_count}</strong></div>
            <div><span>Shared Dev</span><strong>${c.shared_device_nodes} accts</strong></div>
          </div>
          <div style="display:flex;justify-content:flex-end;gap:8px">
            <button class="btn btn-sm btn-primary" onclick="inspectCommunity(${c.community_id})">Inspect Ring in Graph</button>
          </div>
        </div>
      `;
    })
    .join("");
}

function renderCyclesList(cycles) {
  const list = $("cyclesList");
  if (!cycles.length) {
    list.innerHTML = `<div class="empty-state">No temporal circular loops detected in current dataset.</div>`;
    return;
  }
  list.innerHTML = cycles
    .map(
      (c, i) => `
      <div class="list-item" onclick="showCycleDetail(${i}, this)">
        <div style="display:flex;justify-content:space-between;align-items:center">
          <strong class="mono">${c.cycle_id} (${c.length}-Hop Cycle)</strong>
          <span class="risk-pill tier-Critical">${c.suspicion_score.toFixed(2)}</span>
        </div>
        <div style="font-size:11px;color:#94a3b8;margin-top:3px">
          Vol: ${fmtUsd(c.total_volume)} &bull; Conservation: ${(c.conservation_ratio * 100).toFixed(0)}% &bull; ${c.duration_hours}h
        </div>
        <div class="mono" style="font-size:10px;color:#cbd5e1;margin-top:4px">${c.nodes.join(" → ")} → ${c.nodes[0]}</div>
      </div>
    `
    )
    .join("");
}

function showCycleDetail(idx, el) {
  document.querySelectorAll("#cyclesList .list-item").forEach((x) => x.classList.remove("active"));
  if (el) el.classList.add("active");
  const c = state.overview.cycles[idx];
  const pane = $("cycleDetailPane");
  pane.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px">
      <div>
        <h3>${c.cycle_id}: ${c.length}-Account Circular Fund Loop</h3>
        <div style="color:#94a3b8;font-size:12px">Total cycled: ${fmtUsd(c.total_volume)} &bull; Conservation: ${(c.conservation_ratio * 100).toFixed(1)}% &bull; Window: ${c.duration_hours} hours</div>
      </div>
      <button class="btn btn-primary" onclick="traceCycleOnGraph(${idx})">Animate Loop on Graph</button>
    </div>
    <div class="hop-timeline">
      ${c.hops
        .map(
          (h, i) => `
          <div class="hop-card">
            <div>
              <div class="mono"><strong>Hop ${i + 1}:</strong> ${h.source_account} → ${h.target_account}</div>
              <div style="font-size:11px;color:#94a3b8">${h.timestamp} &bull; ${h.channel} &bull; ${h.tx_id}</div>
            </div>
            <div class="mono" style="font-weight:700;color:#38bdf8">${fmtUsd(h.amount)}</div>
          </div>
        `
        )
        .join("")}
    </div>
  `;
}

function renderChainsList(chains) {
  const list = $("chainsList");
  if (!chains.length) {
    list.innerHTML = `<div class="empty-state">No rapid multi-hop layering cascades detected.</div>`;
    return;
  }
  list.innerHTML = chains
    .map(
      (c, i) => `
      <div class="list-item" onclick="showChainDetail(${i}, this)">
        <div style="display:flex;justify-content:space-between;align-items:center">
          <strong class="mono">${c.chain_id} (${c.hop_count}-Hop Layering)</strong>
          <span class="risk-pill tier-High">${c.layering_score.toFixed(2)}</span>
        </div>
        <div style="font-size:11px;color:#94a3b8;margin-top:3px">
          ${fmtUsd(c.initial_amount)} → ${fmtUsd(c.final_amount)} (${(c.retention_ratio * 100).toFixed(0)}% retained) &bull; ${c.elapsed_hours}h
        </div>
        <div class="mono" style="font-size:10px;color:#cbd5e1;margin-top:4px">${c.source_account} → ... → ${c.exit_account}</div>
      </div>
    `
    )
    .join("");
}

function showChainDetail(idx, el) {
  document.querySelectorAll("#chainsList .list-item").forEach((x) => x.classList.remove("active"));
  if (el) el.classList.add("active");
  const c = state.overview.multihop_chains[idx];
  const pane = $("chainDetailPane");
  pane.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px">
      <div>
        <h3>${c.chain_id}: ${c.hop_count}-Hop Rapid Layering Cascade</h3>
        <div style="color:#94a3b8;font-size:12px">Elapsed: ${c.elapsed_hours}h &bull; Median Hop Dwell: ${c.median_hop_dwell_mins}m &bull; Channel Switches: ${c.channel_switches}</div>
      </div>
      <button class="btn btn-primary" onclick="traceChainOnGraph(${idx})">Trace Trail on Graph</button>
    </div>
    <div class="hop-timeline">
      ${c.hops
        .map(
          (h) => `
          <div class="hop-card">
            <div>
              <div class="mono"><strong>Hop ${h.hop_index}:</strong> ${h.source_account} → ${h.target_account}</div>
              <div style="font-size:11px;color:#94a3b8">${h.timestamp} &bull; ${h.channel} &bull; Dwell: ${h.dwell_from_prev_mins} min</div>
            </div>
            <div class="mono" style="font-weight:700;color:#f97316">${fmtUsd(h.amount)}</div>
          </div>
        `
        )
        .join("")}
    </div>
  `;
}

/* ==================== Interactive Graph Actions & Dossier ==================== */

async function selectAccount(accountId, reloadGraphIfMissing = true) {
  state.selectedAccountId = accountId;
  const detail = await apiJson(`/api/accounts/${encodeURIComponent(accountId)}`);
  state.selectedDetail = detail;
  renderDossier(detail);

  if (reloadGraphIfMissing && !state.nodeMap.has(accountId)) {
    $("graphModeSelect").value = "ego";
    await loadGraphView();
  }
}

function renderDossier(detail) {
  const p = detail.profile;
  $("dossierEmpty").classList.add("hidden");
  $("dossierBody").classList.remove("hidden");

  $("dossierTitle").textContent = p.account_id;
  $("dossierSub").textContent = `${p.account_name} • ${p.account_type} • ${p.country} (${p.kyc_tier})`;

  const badge = $("dossierRiskBadge");
  badge.textContent = p.final_risk_score.toFixed(2);
  badge.className = `risk-badge tier-${p.risk_tier}`;

  $("dFinalRisk").textContent = p.final_risk_score.toFixed(3);
  $("dIntrinsicRisk").textContent = p.intrinsic_risk_score.toFixed(3);
  $("dUplift").textContent = `+${p.network_uplift.toFixed(3)}`;
  $("barFinal").style.width = `${Math.min(100, p.final_risk_score * 100)}%`;
  $("barIntrinsic").style.width = `${Math.min(100, p.intrinsic_risk_score * 100)}%`;

  const seedBtn = $("btnSeedNode");
  if (detail.is_seeded) {
    seedBtn.textContent = "Remove Fraud Seed";
    seedBtn.classList.remove("btn-danger");
  } else {
    seedBtn.textContent = "Seed Confirmed Fraud (1.0)";
    seedBtn.classList.add("btn-danger");
  }

  $("dMetaGrid").innerHTML = `
    <div class="meta-cell"><span>Predicted Role</span><strong>${p.predicted_role}</strong></div>
    <div class="meta-cell"><span>Community Cluster</span><strong>C${p.community_id}</strong></div>
    <div class="meta-cell"><span>Pass-Through Ratio</span><strong>${(p.pass_through_ratio * 100).toFixed(1)}%</strong></div>
    <div class="meta-cell"><span>Min / Med Dwell</span><strong>${p.min_dwell_mins < 9000 ? p.min_dwell_mins.toFixed(0) + "m" : "—"} / ${p.median_dwell_mins < 9000 ? p.median_dwell_mins.toFixed(0) + "m" : "—"}</strong></div>
    <div class="meta-cell"><span>Inflow / Outflow</span><strong>${fmtUsd(p.total_in)} / ${fmtUsd(p.total_out)}</strong></div>
    <div class="meta-cell"><span>Account Age / Shared Dev</span><strong>${p.account_age_days}d / ${p.shared_device_peers} peers</strong></div>
  `;

  $("dDrivers").innerHTML = (p.risk_drivers || []).map((d) => `<li>${d}</li>`).join("");

  const props = p.propagation_sources || [];
  $("dPropSources").innerHTML = props.length
    ? props
        .map(
          (s) => `
        <div class="mini-row clickable" onclick="selectAccount('${s.neighbor_id}')">
          <div>
            <div class="mono"><strong>${s.neighbor_id}</strong></div>
            <div style="color:#94a3b8">${s.direction === "inflow_from" ? "Inflow source" : "Outflow target"} (${(s.flow_share * 100).toFixed(0)}% share)</div>
          </div>
          <div class="mono" style="color:#fb7185">+${s.risk_contribution.toFixed(2)}</div>
        </div>
      `
        )
        .join("")
    : `<div style="color:#94a3b8;font-size:11px">No major neighbor risk spillover.</div>`;

  $("dNeighbors").innerHTML = (detail.neighbors || [])
    .slice(0, 8)
    .map(
      (nb) => `
      <div class="mini-row clickable" onclick="selectAccount('${nb.account_id}')">
        <div>
          <span class="mono"><strong>${nb.account_id}</strong></span>
          <span style="color:#94a3b8"> (${nb.direction}, ${nb.tx_count} tx)</span>
        </div>
        <span class="mono">${fmtUsd(nb.total_amount)} &bull; <strong style="color:${riskColor(nb.risk_score)}">${nb.risk_score.toFixed(2)}</strong></span>
      </div>
    `
    )
    .join("");

  $("dRecentTx").innerHTML = (detail.recent_transactions || [])
    .slice(0, 10)
    .map(
      (t) => `
      <div class="mini-row">
        <div>
          <div class="mono">${t.source_account} → ${t.target_account}</div>
          <div style="color:#94a3b8">${t.timestamp} &bull; ${t.channel}</div>
        </div>
        <div class="mono"><strong>${fmtUsd(t.amount)}</strong></div>
      </div>
    `
    )
    .join("");
}

window.selectAccount = selectAccount;

window.focusAccountInGraph = async (accountId) => {
  await selectAccount(accountId, false);
  switchTab("graph");
  $("graphModeSelect").value = "ego";
  await loadGraphView();
};

window.inspectCommunity = async (cid) => {
  switchTab("graph");
  $("graphModeSelect").value = "community";
  $("graphCommunitySelect").classList.remove("hidden");
  $("graphCommunitySelect").value = String(cid);
  clearPathTrace();
  await loadGraphView();
};

window.traceCycleOnGraph = async (idx) => {
  const cyc = state.overview.cycles[idx];
  switchTab("graph");
  $("graphModeSelect").value = "suspicious";
  $("graphCommunitySelect").classList.add("hidden");
  await loadGraphView();
  state.highlightNodes = new Set(cyc.nodes);
  state.highlightEdges = cyc.hops.map((h) => ({ source: h.source_account, target: h.target_account }));
  showPathBanner(`Tracing ${cyc.cycle_id}: ${cyc.nodes.join(" → ")} → ${cyc.nodes[0]}`);
};

window.traceChainOnGraph = async (idx) => {
  const ch = state.overview.multihop_chains[idx];
  switchTab("graph");
  $("graphModeSelect").value = "suspicious";
  $("graphCommunitySelect").classList.add("hidden");
  await loadGraphView();
  state.highlightNodes = new Set(ch.nodes);
  state.highlightEdges = ch.hops.map((h) => ({ source: h.source_account, target: h.target_account }));
  showPathBanner(`Tracing ${ch.chain_id}: ${ch.nodes.join(" → ")}`);
};

function showPathBanner(text) {
  $("pathBannerText").textContent = text;
  $("pathBanner").classList.remove("hidden");
  $("btnClearHighlight").classList.remove("hidden");
}

function clearPathTrace() {
  state.highlightNodes = new Set();
  state.highlightEdges = [];
  $("pathBanner").classList.add("hidden");
  $("btnClearHighlight").classList.add("hidden");
}

function switchTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
  document.querySelectorAll(".tab-content").forEach((s) => s.classList.toggle("active", s.id === `tab-${tabName}`));
}

/* ==================== Event Bindings & Modals ==================== */

function bindEvents() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  $("graphModeSelect").addEventListener("change", async (e) => {
    $("graphCommunitySelect").classList.toggle("hidden", e.target.value !== "community");
    await loadGraphView();
  });

  $("graphCommunitySelect").addEventListener("change", () => loadGraphView());
  $("btnResetGraphView").addEventListener("click", resetCamera);
  $("btnClearHighlight").addEventListener("click", clearPathTrace);
  $("btnStopTrace").addEventListener("click", clearPathTrace);

  $("accSearchInput").addEventListener("input", () => loadAccountsTable());
  $("accTierFilter").addEventListener("change", () => loadAccountsTable());
  $("accOnlySusp").addEventListener("change", () => loadAccountsTable());

  $("btnFocusEgo").addEventListener("click", async () => {
    if (!state.selectedAccountId) return;
    switchTab("graph");
    $("graphModeSelect").value = "ego";
    $("graphCommunitySelect").classList.add("hidden");
    await loadGraphView();
  });

  $("btnSeedNode").addEventListener("click", async () => {
    if (!state.selectedAccountId || !state.selectedDetail) return;
    const action = state.selectedDetail.is_seeded ? "remove" : "set";
    await apiJson("/api/propagate/seed", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ account_id: state.selectedAccountId, seed_risk: 1.0, action }),
    });
    await loadAll(true);
  });

  $("clearSeedsBtn").addEventListener("click", async () => {
    await apiJson("/api/propagate/seed", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "clear" }),
    });
    await loadAll(true);
  });

  // Upload CSV Modal
  $("btnOpenUpload").addEventListener("click", () => $("uploadModal").classList.remove("hidden"));
  $("closeUploadModal").addEventListener("click", () => $("uploadModal").classList.add("hidden"));
  $("uploadForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const txFile = $("txFileInput").files[0];
    if (!txFile) return;
    const fd = new FormData();
    fd.append("transactions_file", txFile);
    const accFile = $("accFileInput").files[0];
    if (accFile) fd.append("accounts_file", accFile);

    $("uploadStatus").textContent = "Running graph construction & AI detection...";
    try {
      await apiJson("/api/dataset/upload", { method: "POST", body: fd });
      $("uploadModal").classList.add("hidden");
      $("uploadStatus").textContent = "";
      state.selectedAccountId = null;
      clearPathTrace();
      await loadAll(false);
    } catch (err) {
      $("uploadStatus").textContent = `Error: ${err.message}`;
    }
  });

  // Regenerate Modal
  $("btnRegenerate").addEventListener("click", () => $("regenModal").classList.remove("hidden"));
  $("closeRegenModal").addEventListener("click", () => $("regenModal").classList.add("hidden"));
  $("cancelRegenBtn").addEventListener("click", () => $("regenModal").classList.add("hidden"));
  $("confirmRegenBtn").addEventListener("click", async () => {
    const seed = parseInt($("regenSeed").value || "42", 10);
    const num_normal_accounts = parseInt($("regenNormalCount").value || "390", 10);
    $("confirmRegenBtn").textContent = "Generating...";
    try {
      await apiJson("/api/dataset/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ seed, num_normal_accounts }),
      });
      $("regenModal").classList.add("hidden");
      state.selectedAccountId = null;
      clearPathTrace();
      await loadAll(false);
    } finally {
      $("confirmRegenBtn").textContent = "Generate & Analyze";
    }
  });

  // Methodology / Docs Modal
  $("btnMethodology").addEventListener("click", async () => {
    $("docsModal").classList.remove("hidden");
    const docs = await apiJson("/api/methodology");
    $("docsBody").innerHTML = `
      <h4>Detection Pipeline Architecture</h4>
      <ul>${docs.pipeline_stages.map((s) => `<li><strong>${s.stage}:</strong> ${s.summary}</li>`).join("")}</ul>
      <h4>Key Assumptions</h4>
      <ul>${docs.assumptions.map((a) => `<li>${a}</li>`).join("")}</ul>
      <h4>Known Prototype Limitations</h4>
      <ul>${docs.limitations.map((l) => `<li>${l}</li>`).join("")}</ul>
    `;
  });
  $("closeDocsModal").addEventListener("click", () => $("docsModal").classList.add("hidden"));
}

window.addEventListener("DOMContentLoaded", async () => {
  bindEvents();
  initCanvasEvents();
  await loadAll(false);
  requestAnimationFrame(drawGraph);
});
