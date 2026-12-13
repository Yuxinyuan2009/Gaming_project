"use strict";

const get = id => document.getElementById(id);
const fmt = n => n.toLocaleString("zh-CN");
const percent = new Intl.NumberFormat("zh-CN", {style: "percent", maximumFractionDigits: 4});
const QUALITY = {
  red: "红", gold: "金", purple: "紫",
  blue: "蓝", green: "绿", white: "白",
};
const FIELD = {quality: "品质", shape: "轮廓", category: "类别", identity: "名称", value: "价值"};
const TILE_PROPERTIES = {quality: ["quality"], shape: ["w", "h"], category: ["category"], identity: ["id"], value: ["value"]};
const RANK = Object.keys(QUALITY);
const SCOPE = {public: "公开", private: "私人"};
const ORDER = new Intl.Collator("zh-CN");
const anchor = item => item.x + "," + item.y;
const SESSION_KEY = "auction-seat";
const drawChoices = [
  {id: "preset", name: "按预设概率随机"},
  {id: "uniform", name: "均匀随机"},
];
let session;
try {
  session = JSON.parse(sessionStorage.getItem(SESSION_KEY) || "null");
} catch {
  session = null;
}
let state = null;
let options, catalog = [], catalogByPrice = [], byItem = new Map(), byInstrument = new Map();
let catalogWeight = 0;
let inFlight = false, polling = false, revision = 0;
let referenceView = "packs", clueFilter = "all", selectedClue = null;
let selectedTool = null;
let boardDrag = null;

function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}

function message(text = "") {
  get("message").textContent = text;
  get("message").hidden = !text;
}

async function api(path, body) {
  const headers = session ? {Authorization: "Bearer " + session.token} : {};
  const config = {headers};
  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    config.method = "POST";
    config.body = JSON.stringify(body);
  }
  const response = await fetch(path, config);
  const result = await response.json();
  if (!response.ok) throw Object.assign(new Error(result.error || "请求失败。"), {status: response.status});
  return result;
}

async function once(work) {
  if (inFlight) return;
  inFlight = true;
  revision++;
  message();
  try {
    await work();
  } catch (error) {
    message(error.message);
  } finally {
    inFlight = false;
  }
}

function forgetSeat() {
  session = null;
  sessionStorage.removeItem(SESSION_KEY);
  render(null);
}

async function enter(joining) {
  const path = joining ? "/api/rooms/" + encodeURIComponent(get("join-code").value.trim()) + "/join" : "/api/rooms";
  const result = await api(path, {
    name: get("name").value, bots: Number(get("bots").value),
    save_records: !joining && get("save-room-records").checked,
  });
  session = {code: result.state.code, token: result.token};
  sessionStorage.setItem(SESSION_KEY, JSON.stringify(session));
  render(result.state);
}

async function action(name, body = {}) {
  const updated = await api("/api/rooms/" + session.code + "/" + name,
    {...body, round: state.round, match: state.match});
  render(updated);
}

async function leave() {
  try {
    await api("/api/rooms/" + session.code + "/leave", {});
  } catch (error) {
    if (![403, 404].includes(error.status)) throw error;
  }
  forgetSeat();
}

async function downloadRoomRecords() {
  const records = await api("/api/rooms/" + session.code + "/records");
  const url = URL.createObjectURL(new Blob([JSON.stringify(records, null, 2) + "\n"], {type: "application/json"}));
  const link = node("a");
  link.href = url;
  link.download = "room-" + records.room + "-matches.json";
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function poll() {
  if (!session || polling || inFlight) return;
  polling = true;
  const requested = revision;
  try {
    const response = await api("/api/rooms/" + session.code);
    if (requested === revision) render(response);
  } catch (error) {
    if (requested !== revision) return;
    if ([403, 404].includes(error.status)) forgetSeat();
    else message("连接中断，正在尝试重新连接。");
  } finally {
    polling = false;
  }
}

function render(next) {
  if (state && JSON.stringify(state) === JSON.stringify(next)) return;
  const old = state;
  state = next;
  if (!state || old?.code !== state.code || old?.match !== state.match || old?.round !== state.round) {
    selectedTool = null;
  }
  get("lobby").hidden = Boolean(state);
  get("waiting").hidden = !state?.waiting;
  get("reference").hidden = Boolean(state && !state.waiting);
  get("match").hidden = !state || !!state.waiting;
  get("leave").hidden = !state;
  get("room-label").textContent = state ? "房间 " + state.code : "";
  const records = get("room-records");
  const recordCount = state?.record_count ?? 0;
  records.hidden = !state;
  records.disabled = !recordCount;
  records.textContent = "下载对局记录" + (recordCount ? "（" + recordCount + "）" : "");
  get("room-record-error").hidden = !state?.records_save_failed;
  const failures = state?.failed_bots || [];
  get("room-model-error").hidden = !failures.length;
  get("room-model-error").textContent = failures.join("、") + " 决策失败，本局已弃权。详细错误见房主电脑日志。";
  if (!old || !state || old.code !== state.code || old.match !== state.match || state.waiting) {
    clearBoardDrag();
    get("selection-status").hidden = true;
    selectedClue = null;
    clueFilter = "all";
    get("candidate-dialog").close();
    get("grid-scroll").scrollTop = 0;
  }
  if (!state) return;
  if (state.waiting) {
    renderWaiting(old);
    return;
  }
  renderMatchHeader();
  renderControls(old);
  renderClues();
  renderBoard();
}

function renderWaiting(old) {
  const {role, kit, ready} = state.setup;
  if (!old?.waiting || old.code !== state.code || old.setup.role !== role || old.setup.kit !== kit) {
    get("role").value = role;
    get("kit").value = kit;
    setupDetails();
    if (referenceView === "packs") renderReference();
  }
  if (!old?.waiting || old.code !== state.code) get("copy-code").textContent = "复制房间码";
  const prepared = state.roster.filter(player => player.ready).length;
  get("waiting-text").textContent = "已入座 " + state.roster.length + " / " + state.required
    + " 人 · 已准备 " + prepared + " / " + state.required + " 人";
  get("ready-roster").replaceChildren(...state.roster.map((seat, index) => {
    const line = node("li");
    const status = node("span", seat.ready ? "已准备" : "未准备");
    status.dataset.ready = String(seat.ready);
    line.append(node("span", seat.name + (index === state.you ? "（你）" : "")), status);
    return line;
  }));
  get("role").disabled = get("kit").disabled = ready;
  renderBotChoices(old);
  get("room-ready").textContent = ready ? "取消准备" : "准备";
}

function renderBotChoices(old) {
  const {bot_modes: modes, host, setup} = state;
  const seats = get("bot-strategies");
  get("bot-strategy-panel").hidden = !modes.length;
  if (!old?.waiting || old.code !== state.code || old.host !== host || old.bot_modes.join() !== modes.join()) {
    seats.replaceChildren(...modes.map((mode, index) => {
      const title = "Bot " + (index + 1);
      const strategy = options.bot_modes.find(entry => entry.id === mode)
        || {id: mode, name: "策略已下架", detail: "请房主重新选择 Bot。"};
      const description = node("small", strategy.detail);
      const seat = node("div");
      if (host) {
        const label = node("label", title);
        const select = node("select");
        optionList(select, options.bot_modes.includes(strategy) ? options.bot_modes : [strategy, ...options.bot_modes]);
        select.value = mode;
        description.id = "bot-strategy-detail-" + (index + 1);
        select.setAttribute("aria-describedby", description.id);
        select.onchange = () => {
          description.textContent = (options.bot_modes.find(entry => entry.id === select.value) || strategy).detail;
        };
        label.append(select);
        seat.append(label);
      } else {
        seat.append(node("strong", title + " · " + strategy.name));
      }
      seat.append(description);
      return seat;
    }));
  }
  seats.querySelectorAll("select").forEach(select => { select.disabled = setup.ready; });
}

function renderMatchHeader() {
  const ended = Boolean(state.result);
  get("turn").textContent = ended ? "本局结算" : state.round === 6 ? "第 6 轮 · 加赛" : "第 " + state.round + " 轮";
  const ratio = [2, 1.6, 1.3, 1.1][state.round - 1];
  get("rule").textContent = ended ? "" : ratio
    ? "最高报价须严格超过第二高价的 " + ratio + " 倍。"
    : state.round === 5 ? "最高价成交，最高价并列进入加赛。" : "并列最高者可加赛，报价须达到上轮金额。";
  renderUsedTools();
  renderHistory(ended);
}

function renderUsedTools() {
  const last = state.history.findLast(entry => entry.round <= 5);
  get("used-tools-title").textContent = last ? "第 " + last.round + " 轮已用仪器" : "已用仪器";
  if (!last) {
    get("used-tools").replaceChildren(node("p", "第一轮结束后显示。", "muted"));
    return;
  }
  get("used-tools").replaceChildren(...state.players.map((seat, index) => {
    const entry = node("div", undefined, "used-tool-entry");
    const instrument = last.instruments[index];
    entry.append(node("span", seat.name, "used-tool-seat"));
    if (instrument) {
      const button = node("button", undefined, "used-tool-button");
      button.append(instrumentIcon(instrument), node("span", instrument));
      button.onclick = () => openDetail(instrument, byInstrument.get(instrument)?.detail || "");
      entry.append(button);
    } else {
      entry.append(node("span", "未使用", "used-tool-none muted"));
    }
    return entry;
  }));
}

function openDetail(title, text) {
  get("detail-title").textContent = title;
  get("detail-text").textContent = text;
  get("detail-dialog").showModal();
}

function renderControls(old) {
  const ended = Boolean(state.result);
  get("controls").hidden = ended;
  get("result").hidden = !ended;
  if (ended) {
    const result = state.result;
    const winner = result.winner === null ? "流拍" : state.players[result.winner].name + " 竞得";
    const details = [
      node("h2", winner),
      node("p", result.winner === null ? "无人获得货仓" : "成交价 " + fmt(result.price)),
      node("p", "整仓货值 " + fmt(result.value) + " · " + result.count + " 件 / " + result.area + " 格", "muted"),
      node("strong", fmt(result.net[state.you]), "result-value"),
      node("p", "你的净收益 · 仪器费 " + fmt(state.cost), "muted"),
      node("small", "对局种子 " + state.seed),
    ];
    if (state.host) {
      const button = node("button", "准备下一局", "primary");
      button.onclick = () => once(() => action("again"));
      details.push(button);
    }
    get("result").replaceChildren(...details);
    return;
  }
  for (const key of ["bid", "submit-bid", "pass"]) get(key).disabled = !state.ready;
  if (old?.match !== state.match || old?.round !== state.round || old?.code !== state.code) get("bid").value = "";
  get("bid").placeholder = state.round === 6 && state.ready ? "最低 " + fmt(state.minimum) : "输入整数报价";
  const you = state.players[state.you];
  get("my-kit").textContent = options.packs.find(pack => pack.id === state.kit)?.name || "我的仪器";
  get("bid-status").textContent = state.ready ? "待报价" : you.active ? "已锁价" : "观战";
  get("cost").textContent = "已支出 " + fmt(state.cost);
  get("tools").replaceChildren(...(state.tools.length ? state.tools.map(tool => {
    const button = node("button", undefined, "tool-action");
    button.dataset.slot = tool.slot;
    button.title = tool.label + " · " + tool.detail;
    button.disabled = !tool.enabled;
    button.append(instrumentIcon(tool.label), node("strong", tool.label),
      node("span", tool.used ? "已用" : fmt(tool.fee), "tool-price"));
    button.onclick = () => {
      if (inFlight) return;
      selectedTool = selectedTool === tool.slot ? null : tool.slot;
      renderToolSelection();
    };
    return button;
  }) : [node("p", "本局未携带仪器。", "muted")]));
  renderToolSelection();
}

function renderToolSelection() {
  const tool = state.tools.find(tool => tool.slot === selectedTool && tool.enabled);
  if (!tool) selectedTool = null;
  get("tools").querySelectorAll("[data-slot]").forEach(button => {
    button.setAttribute("aria-pressed", String(tool?.slot === Number(button.dataset.slot)));
  });
  get("tool-confirmation").hidden = !state.tools.some(tool => tool.enabled);
  get("tool-selection").textContent = tool ? tool.label + " · " + fmt(tool.fee) + " 金贝铢" : "请选择仪器";
  get("tool-detail").hidden = !tool;
  get("tool-detail").textContent = tool?.detail || "";
  get("confirm-tool").disabled = !tool;
}

function scopeBadge(scope, suffix = "") {
  return node("span", SCOPE[scope] + suffix, "scope-tag " + scope);
}

function renderClues() {
  const rounds = new Map();
  for (const clue of state.clues) {
    if (clueFilter !== "all" && clue.scope !== clueFilter) continue;
    if (!rounds.has(clue.round)) rounds.set(clue.round, []);
    rounds.get(clue.round).push(clue);
  }
  get("clue-panel").querySelectorAll("[data-scope]").forEach(button => {
    button.setAttribute("aria-pressed", String(button.dataset.scope === clueFilter));
  });
  get("clear-highlight").hidden = selectedClue === null;
  const content = [...rounds.entries()].reverse().map(([round, clues]) => {
    const section = node("div", undefined, "clue-round");
    section.append(node("h3", "第 " + round + " 轮"));
    for (const clue of clues) {
      const row = node(clue.targets.length ? "button" : "div", undefined, "clue");
      const detail = node("span", undefined, "clue-detail");
      if (clue.instrument) detail.append(instrumentIcon(clue.instrument));
      detail.append(node("span", clue.text));
      row.append(scopeBadge(clue.scope), detail);
      if (clue.targets.length) {
        row.dataset.clue = clue.id;
        row.setAttribute("aria-pressed", String(selectedClue === clue.id));
        row.onclick = () => selectClue(selectedClue === clue.id ? null : clue.id, true);
      }
      section.append(row);
    }
    return section;
  });
  get("clues").replaceChildren(...(content.length ? content : [node("p", "当前没有这类提示。", "muted")]));
}

function selectClue(id, scroll = false) {
  selectedClue = id;
  renderClues();
  renderBoard();
  const selected = get("grid").querySelector("[data-highlight]");
  if (scroll && selected) {
    selected.scrollIntoView({block: "nearest", inline: "nearest"});
  }
}

function clueFocus(target) {
  return target.fields.includes("identity") ? ["identity"] : target.fields;
}

function clueTile(item, target, scope) {
  const tile = {x: target.x, y: target.y, key: item.key, point_marker: target.point_marker,
    public_fields: [], private_fields: []};
  for (const field of target.fields) {
    for (const property of TILE_PROPERTIES[field]) tile[property] = item[property];
  }
  tile[scope + "_fields"] = target.fields;
  return tile;
}

function categoryScans(clues) {
  return clues.filter(clue => clue.scanned_category).map(clue => ({
    id: clue.id, category: clue.scanned_category, keys: new Set(clue.targets.map(target => target.key)),
  }));
}

function excludedCategories(item, scans) {
  return new Set(scans.filter(scan => !scan.keys.has(item.key)).map(scan => scan.category));
}

function renderBoard() {
  get("grid-title").textContent = state.result ? "完整货仓" : "货仓情报";
  const scans = categoryScans(state.clues);
  const total = state.visible.reduce((sum, item) => sum + minimumKnownPrice(item, state.visible, excludedCategories(item, scans)), 0);
  get("known-value").textContent = fmt(total);
  const clue = state.clues.find(clue => clue.id === selectedClue);
  const historicalScans = clue ? scans.filter(scan => scan.id <= clue.id) : scans;
  const targets = new Map(clue?.targets.map(target => [target.key, target]) || []);
  const preview = new Map(state.visible.flatMap(item => {
    const target = targets.get(item.key);
    return target ? [[item.key, clueTile(item, target, clue.scope)]] : [];
  }));
  get("board-note").hidden = !clue;
  if (clue) {
    const counts = new Map();
    for (const target of clue.targets) {
      const fields = clueFocus(target);
      const paired = fields.includes("category") && (fields.includes("shape") ? "shape" : fields.includes("quality") && "quality");
      const labels = paired
        ? ["类别＋" + FIELD[paired], ...fields.filter(field => field !== paired && field !== "category").map(field => FIELD[field])]
        : fields.map(field => field === "identity" ? "藏品" : FIELD[field]);
      for (const label of labels) counts.set(label, (counts.get(label) || 0) + 1);
    }
    const label = [...counts].map(([label, count]) => label + " " + count).join(" · ");
    get("board-note").replaceChildren(scopeBadge(clue.scope), node("span", " 标注 " + targets.size + " 个格位 · " + label));
  }
  get("grid").classList.toggle("highlighting", Boolean(clue));
  get("grid").replaceChildren(...state.visible.map(known => {
    const target = targets.get(known.key);
    const item = preview.get(known.key) || known;
    const identified = byItem.get(item.id);
    const label = identified?.name || [item.quality && QUALITY[item.quality], item.category,
      item.value !== undefined && fmt(item.value)].filter(Boolean).join(" · ");
    const tile = node("button", undefined, "tile" + (item.quality ? " rarity-" + item.quality : "") + (item.w ? "" : " partial"));
    tile.dataset.position = anchor(item);
    tile.dataset.key = item.key;
    placeOnGrid(tile, item);
    if (identified?.art) {
      tile.classList.add("illustrated");
      tile.append(artwork(identified.art));
    }
    const dimensions = target?.fields.includes("category") && target.fields.includes("shape") && !identified
      ? item.w + " × " + item.h : "";
    if (label) {
      const caption = node("span", label, "tile-caption");
      if (dimensions) caption.append(node("small", dimensions, "tile-dimensions"));
      tile.append(caption);
    }
    if (target) {
      tile.dataset.highlight = clue.scope;
      tile.dataset.badge = clue.scope === "public" ? "公" : "私";
      tile.dataset.focus = clueFocus(target).join(" ");
    }
    tile.setAttribute("aria-label", ["第 " + (item.y + 1) + " 行第 " + (item.x + 1) + " 列", label || "轮廓", dimensions].filter(Boolean).join(" · "));
    tile.onclick = () => {
      get("selection-status").hidden = true;
      const excluded = excludedCategories(item, target ? historicalScans : scans);
      openCandidates(item, target ? preview.values() : state.visible, Boolean(target), excluded);
    };
    return tile;
  }));
  if (boardDrag?.rectangle) get("grid").append(boardDrag.overlay);
}

function placeOnGrid(element, {x, y, w = 1, h = 1}) {
  element.style.gridColumn = (x + 1) + " / span " + w;
  element.style.gridRow = (y + 1) + " / span " + h;
}

function boardCell(event) {
  const bounds = get("grid").getBoundingClientRect();
  const viewport = get("grid-scroll").getBoundingClientRect();
  const x = Math.min(event.clientX, viewport.right - 1) - bounds.left;
  const y = Math.min(event.clientY, viewport.bottom - 1) - bounds.top;
  return {x: Math.max(0, Math.min(9, Math.floor(x * 10 / bounds.width))),
    y: Math.max(0, Math.min(24, Math.floor(y * 25 / bounds.height)))};
}

function clearBoardDrag() {
  if (!boardDrag) return;
  const {pointerId, overlay} = boardDrag;
  boardDrag = null;
  overlay.remove();
  if (get("grid").hasPointerCapture(pointerId)) get("grid").releasePointerCapture(pointerId);
}

function selectedCandidates(rectangle) {
  const intersecting = state.visible.filter(item => overlaps(rectangle, item));
  if (intersecting.length > 1) return false;
  const known = intersecting[0];
  // An outline must match the entire selection. A point must lie within it.
  if (known && !known.point_marker && (known.x !== rectangle.x || known.y !== rectangle.y)) return false;
  if (known?.w && (known.w !== rectangle.w || known.h !== rectangle.h)) return false;
  const clue = {...known, ...rectangle, point_marker: false,
    public_fields: known?.public_fields || [], private_fields: known?.private_fields || []};
  const excluded = excludedCategories(clue, categoryScans(state.clues));
  return openCandidates(clue, state.visible, false, excluded, true);
}

get("grid").addEventListener("pointerdown", event => {
  if (event.pointerType !== "mouse" || event.button !== 0 || !state || state.waiting || state.result) return;
  clearBoardDrag();
  const overlay = node("div", undefined, "board-selection");
  overlay.setAttribute("aria-hidden", "true");
  boardDrag = {pointerId: event.pointerId, first: boardCell(event), clientX: event.clientX,
    clientY: event.clientY, overlay};
});

get("grid").addEventListener("pointermove", event => {
  if (boardDrag?.pointerId !== event.pointerId) return;
  if (!(event.buttons & 1)) {
    clearBoardDrag();
    return;
  }
  const {first, clientX, clientY, overlay} = boardDrag;
  const last = boardCell(event);
  if (!boardDrag.rectangle) {
    const nearStart = Math.hypot(event.clientX - clientX, event.clientY - clientY) < 6;
    if (nearStart && first.x === last.x && first.y === last.y) return;
    get("grid").setPointerCapture(event.pointerId);
    get("selection-status").hidden = true;
    if (selectedClue !== null) selectClue(null);
  }
  const rectangle = {x: Math.min(first.x, last.x), y: Math.min(first.y, last.y),
    w: Math.abs(first.x - last.x) + 1, h: Math.abs(first.y - last.y) + 1};
  boardDrag.rectangle = rectangle;
  placeOnGrid(overlay, rectangle);
  if (!overlay.isConnected) get("grid").append(overlay);
});

get("grid").addEventListener("pointerup", event => {
  if (boardDrag?.pointerId !== event.pointerId) return;
  const {rectangle} = boardDrag;
  clearBoardDrag();
  if (!rectangle || state?.result) return;
  if (!selectedCandidates(rectangle)) {
    const status = get("selection-status");
    status.textContent = "框选区域与当前情报不符，找不到能单独占据该矩形的藏品。";
    status.hidden = false;
  }
});

for (const event of ["pointercancel", "lostpointercapture"]) {
  get("grid").addEventListener(event, clearBoardDrag);
}

function renderHistory(ended) {
  const table = node("table");
  table.setAttribute("aria-label", "逐轮报价及仪器");
  table.createCaption().textContent = "回合结束后公开所用仪器和报价";
  const tr = table.createTHead().insertRow();
  const rounds = Array.from({length: Math.max(5, state.round)}, (_, i) => i + 1);
  const history = new Map(state.history.map(entry => [entry.round, entry]));
  const latest = state.history.at(-1)?.round;
  tr.append(node("th", "席位", "ledger-seat"));
  for (const round of rounds) {
    const label = node("th", round === 6 ? "加赛" : "第 " + round + " 轮");
    label.scope = "col";
    if (round === latest) label.classList.add("latest");
    if (round === state.round && !ended) label.classList.add("current");
    tr.append(label);
  }
  const body = table.createTBody();
  for (const [index, seat] of state.players.entries()) {
    const row = body.insertRow();
    const name = node("th", undefined, "ledger-seat");
    name.scope = "row";
    const button = node("button", undefined, "player");
    if (index === state.you) button.setAttribute("aria-current", "true");
    button.append(node("strong", seat.name + (index === state.you ? "（你）" : ""), "player-name"),
      node("small", seat.role + (seat.left ? " · 已退出" : "")));
    button.onclick = () => openDetail(seat.role + " · " + seat.skill, seat.detail);
    name.append(button);
    row.append(name);
    for (const round of rounds) {
      const entry = history.get(round);
      const current = !ended && round === state.round;
      const cell = node("td", undefined, "ledger-slot");
      if (round === latest) cell.classList.add("latest");
      if (current) cell.classList.add("current");
      cell.dataset.round = round;
      const instrument = entry?.instruments[index];
      if (instrument) {
        const show = node("button", undefined, "ledger-instrument");
        const label = instrument.replace(/仪器$/, "");
        show.title = instrument;
        show.setAttribute("aria-label", instrument);
        show.append(instrumentIcon(instrument), node("span", label, "ledger-instrument-name"));
        show.onclick = () => openDetail(instrument, byInstrument.get(instrument)?.detail || "");
        cell.append(show);
      }
      const bid = entry?.bids[index];
      const status = entry ? bid === null ? "观战" : bid === 0 ? "弃权" : fmt(bid)
        : current && seat.active ? seat.locked ? "已锁价" : "待出价" : "—";
      cell.append(node("span", status, "ledger-bid" + (bid > 0 ? "" : " muted")));
      row.append(cell);
    }
  }
  get("history").replaceChildren(table);
}

function matchesCandidate(item, clue, layout, excluded) {
  if (clue.id !== undefined) return item.id === clue.id;
  if (excluded.has(item.category)) return false;
  const sameAttributes = (clue.quality === undefined || item.quality === clue.quality)
    && (clue.w === undefined || item.w === clue.w && item.h === clue.h)
    && (clue.category === undefined || item.category === clue.category)
    && (clue.value === undefined || item.value === clue.value);
  if (!sameAttributes) return false;
  const minX = clue.point_marker ? Math.max(0, clue.x - item.w + 1) : clue.x;
  const minY = clue.point_marker ? Math.max(0, clue.y - item.h + 1) : clue.y;
  for (let y = minY; y <= Math.min(clue.y, 25 - item.h); y++) {
    for (let x = minX; x <= Math.min(clue.x, 10 - item.w); x++) {
      if (!layout.some(other => other.key !== clue.key && overlaps({x, y, w: item.w, h: item.h}, other))) return true;
    }
  }
  return false;
}

function overlaps(a, b) {
  return a.x < b.x + (b.w || 1) && b.x < a.x + (a.w || 1)
    && a.y < b.y + (b.h || 1) && b.y < a.y + (a.h || 1);
}

function minimumKnownPrice(item, layout, excluded) {
  return item.value ?? catalogByPrice.find(candidate => matchesCandidate(candidate, item, layout, excluded))?.value ?? 0;
}

function artwork(art) {
  const picture = node("span", undefined, "item-art");
  picture.setAttribute("aria-hidden", "true");
  picture.style.setProperty("--art-ratio", art.ratio);
  picture.style.backgroundImage = "url(" + art.src + ")";
  picture.style.backgroundSize = art.size.map(value => value + "%").join(" ");
  picture.style.backgroundPosition = art.position.map(value => value + "%").join(" ");
  return picture;
}

function instrumentIcon(name) {
  const icon = node("span", undefined, "tool-icon");
  icon.setAttribute("aria-hidden", "true");
  const art = byInstrument.get(name)?.art;
  if (art) icon.append(artwork(art));
  else icon.textContent = "仪";
  return icon;
}

function formatProbability(probability) {
  return probability > 0 && probability < 0.000001 ? "<0.0001%" : percent.format(probability);
}

function itemCard(item, candidateWeight) {
  const card = node("article", undefined, "item-card rarity-" + item.quality);
  card.dataset.quality = item.quality;
  card.dataset.value = item.value;
  if (item.art) card.append(artwork(item.art));
  const info = node("div", undefined, "item-info");
  info.append(node("h3", item.name), node("p", QUALITY[item.quality] + "品 · " + fmt(item.value)),
    node("small", item.category + " · " + item.w + " × " + item.h));
  if (candidateWeight !== undefined) {
    const initial = node("p", "初始概率 " + formatProbability(item.weight / catalogWeight), "candidate-prior");
    initial.title = "该藏品的掉率权重 ÷ 全部藏品的掉率权重之和";
    const normalized = candidateWeight ? formatProbability(item.weight / candidateWeight) : "—";
    const chance = node("p", "归一化概率 " + normalized, "candidate-probability");
    chance.title = "该藏品的掉率权重 ÷ 当前所有候选的掉率权重之和";
    info.append(initial, chance);
  }
  if (item.reference_url) {
    const link = node("a", "查看原图 ↗", "item-reference");
    link.href = item.reference_url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.setAttribute("aria-label", "在外部图鉴查看 " + item.name + " 的原图");
    info.append(link);
  }
  card.append(info);
  return card;
}

function openCandidates(clue, knownTiles, previewing, excluded, requireMatch = false) {
  const layout = Array.from(knownTiles);
  const possible = catalog.filter(item => matchesCandidate(item, clue, layout, excluded));
  if (requireMatch && !possible.length) return false;
  const candidateWeight = possible.reduce((sum, item) => sum + item.weight, 0);
  get("candidate-title").textContent = byItem.get(clue.id)?.name || "候选藏品";
  const properties = [clue.quality && QUALITY[clue.quality] + "品",
    clue.w && clue.w + " × " + clue.h, clue.category, clue.value !== undefined && "价值 " + fmt(clue.value)].filter(Boolean);
  get("candidate-summary").textContent = ["第 " + (clue.y + 1) + " 行第 " + (clue.x + 1) + " 列",
    ...properties, excluded.size && "排除 " + [...excluded].join("、"), "共 " + possible.length + " 件"].filter(Boolean).join(" · ");
  const sources = [];
  if (!state.result || previewing) {
    if (clue.public_fields.length) sources.push(scopeBadge("public", " · " + clue.public_fields.map(field => FIELD[field]).join("、")));
    if (clue.private_fields.length) sources.push(scopeBadge("private", " · " + clue.private_fields.map(field => FIELD[field]).join("、")));
  }
  get("candidate-source").replaceChildren(...sources);
  get("candidate-source").hidden = !sources.length;
  const cards = possible.map(item => itemCard(item, candidateWeight));
  get("candidate-items").replaceChildren(...(cards.length ? cards : [node("p", "没有符合当前线索的藏品。", "muted")]));
  const dialog = get("candidate-dialog");
  dialog.showModal();
  dialog.scrollTop = 0;
  return true;
}

function optionList(select, entries) {
  select.replaceChildren(...entries.map(row => {
    const choice = node("option", row.name);
    choice.value = row.id;
    return choice;
  }));
}

function drawDescription(mode, choices, weights) {
  const pool = choices.filter(choice => weights[choice.id] > 0);
  if (mode === "uniform") return "开局时从 " + pool.length + " 个选项中等概率抽取。";
  return "开局抽取 · " + pool.map(choice => choice.name + " " + weights[choice.id] + "%").join("、");
}

function setupDetails() {
  const role = options.roles.find(role => role.id === get("role").value);
  const pack = options.packs.find(pack => pack.id === get("kit").value);
  get("role-skill").textContent = role?.skill || "随机竞拍帮手";
  get("role-detail").textContent = role?.detail
    || drawDescription(get("role").value, options.roles, options.battle_presets.role);
  if (!pack) {
    get("pack-detail").textContent = drawDescription(get("kit").value, options.packs, options.battle_presets.kit);
  } else {
    get("pack-detail").textContent = pack.tools.length
      ? pack.tools.length + " 件仪器 · 全部用完 " + fmt(pack.fee) + " 金贝铢 · 按实际使用扣费"
      : "不携带仪器，仪器费用为 0。";
  }
}

function renderReference() {
  get("reference-tabs").querySelectorAll("button").forEach(button => {
    button.setAttribute("aria-pressed", String(button.dataset.view === referenceView));
  });
  const container = get("reference-content");
  if (referenceView === "catalog") {
    const search = node("input", undefined, "item-search");
    search.type = "search";
    search.placeholder = "按名称、品质、类别或尺寸搜索";
    search.setAttribute("aria-label", search.placeholder);
    const list = node("div", undefined, "item-grid");
    const filter = () => {
      const query = search.value.trim().toLowerCase().replaceAll("×", "x").replaceAll(" ", "");
      const found = catalog.filter(item => [item.name, QUALITY[item.quality] + "品", item.category, item.w + "x" + item.h]
        .some(value => value.toLowerCase().includes(query)));
      list.replaceChildren(...(found.length ? found.map(item => itemCard(item)) : [node("p", "没有匹配的藏品。", "muted")]));
    };
    search.oninput = filter;
    container.replaceChildren(search, list);
    filter();
    return;
  }
  const grid = node("div", undefined, "book-grid");
  if (referenceView === "roles") {
    for (const role of options.roles) {
      const profile = node("article");
      profile.append(node("h3", role.name + " · " + role.skill), node("p", role.detail));
      grid.append(profile);
    }
  } else {
    for (const pack of options.packs.filter(pack => pack.tools.length)) {
      const entry = node("details");
      entry.open = (get("kit").value === "none" && pack.id === "general") || pack.id === get("kit").value;
      entry.append(node("summary", pack.name + " · " + fmt(pack.fee) + " 金贝铢"));
      for (const tool of pack.tools) {
        const row = node("div", undefined, "tool-info");
        row.append(instrumentIcon(tool.label), node("strong", tool.label), node("span", fmt(tool.fee), "tool-price"), node("small", tool.detail));
        entry.append(row);
      }
      grid.append(entry);
    }
  }
  container.replaceChildren(grid);
}

get("create").onclick = () => once(() => enter(false));
get("room-records").onclick = () => once(downloadRoomRecords);
get("join").onsubmit = event => { event.preventDefault(); once(() => enter(true)); };
get("room-ready").onclick = () => once(() => {
  const ready = !state.setup.ready;
  const body = {ready, role: get("role").value, kit: get("kit").value};
  if (ready && state.host) {
    body.bot_modes = Array.from(get("bot-strategies").querySelectorAll("select"), select => select.value);
  }
  return action("ready", body);
});
get("bid-form").onsubmit = event => {
  event.preventDefault();
  once(() => action("bid", {amount: get("bid").valueAsNumber}));
};
get("pass").onclick = () => once(() => action("bid", {amount: 0}));
get("confirm-tool").onclick = () => {
  if (selectedTool !== null) once(() => action("instrument", {slot: selectedTool}));
};
get("leave").onclick = () => {
  if (!state?.waiting && !state?.result && state?.players[state.you]?.active) {
    get("leave-dialog").returnValue = "";
    get("leave-dialog").showModal();
  } else {
    once(leave);
  }
};
get("leave-dialog").addEventListener("close", () => {
  if (get("leave-dialog").returnValue === "leave") once(leave);
});
get("copy-code").onclick = () => once(async () => {
  if (navigator.clipboard) {
    await navigator.clipboard.writeText(state.code);
    get("copy-code").textContent = "已复制 " + state.code;
  } else {
    const selection = window.getSelection();
    const range = new Range();
    const label = get("room-label").lastChild;
    range.setStart(label, label.length - state.code.length);
    range.setEnd(label, label.length);
    selection.removeAllRanges();
    selection.addRange(range);
    get("copy-code").textContent = "已选中房间码";
  }
});
get("clear-highlight").onclick = () => selectClue(null);
get("clue-panel").querySelectorAll("[data-scope]").forEach(button => {
  button.onclick = () => {
    clueFilter = button.dataset.scope;
    const selected = state.clues.find(clue => clue.id === selectedClue);
    if (selected && clueFilter !== "all" && selected.scope !== clueFilter) selectClue(null);
    else renderClues();
  };
});
get("reference-tabs").querySelectorAll("button").forEach(button => {
  button.onclick = () => {
    if (!options) return;
    referenceView = button.dataset.view;
    renderReference();
  };
});
get("role").onchange = setupDetails;
get("bot-versions-button").onclick = () => {
  const dialog = get("bot-versions-dialog");
  dialog.showModal();
  dialog.scrollTop = 0;
};
get("kit").onchange = () => {
  setupDetails();
  if (referenceView === "packs") renderReference();
};
Promise.all([api("/api/options"), api("/api/catalog")]).then(([loaded, items]) => {
  options = loaded;
  get("bot-versions-list").replaceChildren(...options.bot_modes.map(({name, detail}) => {
    const entry = node("div");
    entry.append(node("dt", name), node("dd", detail, "muted"));
    return entry;
  }));
  get("bot-versions-button").disabled = false;
  byInstrument = new Map(options.packs.flatMap(pack => pack.tools.map(tool => [tool.label, tool])));
  catalog = items.sort((a, b) => RANK.indexOf(a.quality) - RANK.indexOf(b.quality)
    || b.value - a.value || ORDER.compare(a.name, b.name));
  catalogWeight = catalog.reduce((sum, item) => sum + item.weight, 0);
  catalogByPrice = [...catalog].sort((a, b) => a.value - b.value);
  byItem = new Map(catalog.map(item => [item.id, item]));
  optionList(get("role"), [...options.roles, ...drawChoices]);
  optionList(get("kit"), [...options.packs, ...drawChoices]);
  setupDetails();
  renderReference();
  get("create").disabled = get("join-button").disabled = false;
  poll();
  setInterval(poll, 850);
}).catch(error => message(error.message));
