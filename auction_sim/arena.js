"use strict";

const get = id => document.getElementById(id);
const task = get("task-form");
const weights = get("weights");
const evolve = get("evolve-form");
const kinds = {train: "全池训练", solo: "单独强化", evaluate: "评估", robust: "鲁棒性测试", rollback: "回溯训练"};
const pools = {active: "正式池", lab: "实验池", retired: "废弃池"};
const initModes = {random: "随机初始化", weights: "导入预训练权重", resume: "导入完整训练状态", preset: "原版固定参数"};
const statuses = {running: "运行中", queued: "排队中", paused: "已暂停", cancelled: "已取消", failed: "失败", completed: "已完成"};
const groups = {role: "角色", kit: "仪器组", combo: "角色 × 仪器组", area: "货仓占格", value: "货仓总价值",
  concentration: "价值集中度", reds: "红品件数", top: "最高单件占比", top3: "前三件占比", maxValue: "最高单件价值",
  opponent: "在场对手", round: "结束回合"};
const decimal = new Intl.NumberFormat("zh-CN", {maximumFractionDigits: 2});
const percent = new Intl.NumberFormat("zh-CN", {style: "percent", maximumFractionDigits: 2});
const compact = new Intl.NumberFormat("zh-CN", {notation: "compact", maximumFractionDigits: 1});
const num = x => Number.isFinite(x) ? decimal.format(x) : "—";
const pct = x => Number.isFinite(x) ? percent.format(x) : "—";
const color = x => x > 0 ? "positive" : x < 0 ? "negative" : "";
const poolBots = pool => state.bots.filter(b => b.pool === pool);
const author = model => state.authors[model.split("-")[0]];
const evalPool = () => get("eval-pool").value;
const pending = () => state.jobs.filter(j => ["running", "paused", "queued"].includes(j.status));
const chartsTraining = job => ["train", "solo", "rollback"].includes(job.kind);
const chartDefault = () => Number(localStorage.getItem("arena-chart-interval")) || 100000;
const chartInterval = job => job.config.chartInterval ?? 100000;
const userKey = "auction-arena-key";
let key = sessionStorage.getItem(userKey) || "";
let state, toastTimer, confirming;
let page = "", pool = "active", series = "means";
let busy = false, requestId = 0, weightsEdited = false;
const hiddenLines = new Set();

function node(tag, text, className) {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (className) el.className = className;
  return el;
}

function row(...items) {
  const wrap = node("div", undefined, "inline");
  wrap.append(...items);
  return wrap;
}

function button(text, action, style = "", edit = false) {
  const btn = node("button", text, style);
  btn.type = "button";
  btn.onclick = action;
  if (edit) btn.disabled = !state.editable || busy;
  return btn;
}

function botLink(id) {
  return button(id, () => showProfile(id), "text");
}

function money(value) {
  return node("span", num(value), color(value));
}

function table(target, headings, rows, empty = "暂无数据") {
  const container = typeof target === "string" ? get(target) : target;
  if (!rows.length) {
    container.replaceChildren(node("p", empty, "empty"));
    return;
  }
  const grid = node("table");
  const head = grid.createTHead().insertRow();
  for (const name of headings) head.append(node("th", name));
  const body = grid.createTBody();
  for (const items of rows) {
    const tr = body.insertRow();
    for (const item of items) tr.insertCell().append(item ?? "—");
  }
  container.replaceChildren(grid);
}

function facts(pairs) {
  const result = node("dl", undefined, "facts");
  for (const [title, value] of pairs) {
    const item = node("div");
    item.append(node("dt", title), node("dd", value ?? "—"));
    result.append(item);
  }
  return result;
}

function notify(message, error = false) {
  const toast = get("toast");
  clearTimeout(toastTimer);
  toast.textContent = message;
  toast.hidden = false;
  toast.className = error ? "error" : "";
  toastTimer = setTimeout(() => { toast.hidden = true; }, error ? 6500 : 3500);
}

function dialogError(dialog, message) {
  dialog.querySelector(":scope > .error")?.remove();
  if (message) {
    const error = node("p", message, "error");
    error.role = "alert";
    dialog.append(error);
    error.scrollIntoView({block: "nearest"});
  }
}

function openDialog(name) {
  const dialog = get(name);
  dialogError(dialog);
  if (name === "evolve") updatePreview();
  if (name === "upload" || name === "restore") dialog.querySelector("form").reset();
  if (name === "upload") {
    const field = get("upload-form").elements.owner;
    field.replaceChildren(new Option("选择原作者", ""));
    for (const [id, name] of Object.entries(state.authors)) {
      if (id !== "0") field.add(new Option(id + " · " + name, id));
    }
    configureUpload();
  }
  dialog.showModal();
  dialog.scrollTop = 0;
}

async function api(path, data, password = key) {
  const headers = {};
  if (password) headers["X-Arena-Key"] = password;
  const options = {headers, cache: "no-store"};
  if (data !== undefined) {
    const file = data instanceof Blob;
    headers["Content-Type"] = file ? (path === "upload" ? "application/octet-stream" : "application/zip") : "application/json";
    options.method = "POST";
    options.body = file ? data : JSON.stringify(data);
  }
  const response = await fetch("/api/arena/" + path, options);
  if ((path === "export" || path.startsWith("bot-export?")) && response.ok) return response.blob();
  const result = await response.json().catch(() => { throw new Error("服务器返回异常（" + response.status + "）。"); });
  if (!response.ok || result.error) throw new Error(result.error || "操作失败。");
  return result;
}

async function submit(dialog, operation, message, destination) {
  if (busy) return;
  busy = true;
  requestId++;
  if (dialog) dialogError(dialog);
  const submitters = [...document.querySelectorAll("dialog[open] form button")];
  for (const btn of submitters) btn.disabled = true;
  try {
    await operation();
    dialog?.close();
    if (destination) location.hash = destination;
    if (message) notify(message);
  } catch (err) {
    if (dialog?.open) dialogError(dialog, err.message);
    else notify(err.message, true);
  } finally {
    busy = false;
    for (const btn of submitters) btn.disabled = false;
    await refresh();
  }
}

function confirmAction(title, info, action, feedback, danger = false) {
  get("confirm-title").textContent = title;
  get("confirm-info").textContent = info;
  get("confirm-button").className = danger ? "danger" : "primary";
  confirming = () => submit(get("confirm"), action, feedback);
  openDialog("confirm");
}

function render() {
  get("generation").hidden = false;
  get("generation").textContent = "第 " + state.generation + " 代";
  get("access-btn").hidden = state.editable;
  get("readonly").hidden = state.editable;
  for (const btn of document.querySelectorAll("[data-write]")) btn.disabled = !state.editable;
  const waiting = pending();
  const running = waiting.find(j => j.status === "running");
  const selectedJob = state.jobs.find(j => j.id === get("job").dataset.id);
  if (get("job").open && selectedJob) showJob(selectedJob);
  get("pending").textContent = waiting.length || "";
  get("upload-form").querySelector("button").disabled = !state.editable || waiting.length > 0;
  const poolHold = "修改模型池前，请先完成或取消未结束的任务。";
  for (const btn of document.querySelectorAll('[data-dialog="upload"]')) {
    btn.disabled = !state.editable || waiting.length > 0;
    btn.title = waiting.length ? poolHold : "";
  }
  if (page === "overview") {
    const games = state.trainingGames ?? state.chart.at(-1)?.games ?? 0;
    const counts = [["累计训练局数", num(games)], ["正式 Bot", num(poolBots("active").length)],
      ["实验 Bot", num(poolBots("lab").length)], ["已淘汰", num(poolBots("retired").length)],
      ["运行速度（局 / 秒）", running ? num(running.speed) : "—"], ["剩余时间", remaining(running)]];
    get("counts").replaceChildren(...counts.map(([label, value]) => {
      const cell = node("div");
      cell.append(node("span", label), node("b", value));
      return cell;
    }));
    renderJob(get("active-job"), running || waiting[0]);
    renderQueue("recent-jobs", state.jobs.slice(0, 4));
    renderLeaders();
    renderGraph();
  } else if (page === "pool") renderPool();
  else if (page === "queue") renderQueue("job-list", state.jobs);
  else if (page === "evaluation") renderEvaluation();
  else if (page === "transfer") {
    const local = state.local && state.editable;
    for (const btn of document.querySelectorAll("[data-transfer]")) btn.disabled = !local || !!running;
    get("server-info").textContent = "当前服务器 " + location.host + " · " +
      (!local ? "请在服务器本机打开此页进行迁移。" : running ? "正在执行任务，请先暂停。" : "可以迁移。");
    renderJob(get("transfer-jobs"), running || waiting[0]);
  }
}

function remaining(job) {
  if (!job?.speed || job.status !== "running") return "—";
  const seconds = Math.ceil((job.total - job.done) / job.speed);
  if (seconds > 3600) return Math.floor(seconds / 3600) + " 时 " + Math.floor(seconds % 3600 / 60) + " 分";
  if (seconds > 60) return Math.floor(seconds / 60) + " 分 " + seconds % 60 + " 秒";
  return seconds + " 秒";
}

function status(job) {
  const requested = job.status === "running" && job.request;
  const el = node("span", requested ? (requested === "pause" ? "保存中" : "正在取消") : statuses[job.status], "status");
  el.dataset.status = job.status;
  return el;
}

function controls(job) {
  const buttons = row();
  if (!state.editable || (job.status === "running" && job.request)) return buttons;
  const choices = {running: ["pause", "cancel"], queued: ["pause", "cancel"], paused: ["resume", "cancel"]};
  if (choices[job.status] && chartsTraining(job)) {
    buttons.append(button("折线图间隔", () => editChart(job), "text", true));
  }
  for (const action of choices[job.status] || []) {
    const label = {pause: "保存并暂停", resume: "继续", cancel: "取消任务"}[action];
    const control = () => api("control", {id: job.id, action});
    buttons.append(button(label, () => {
      if (action === "cancel") confirmAction(label, "取消此任务后将无法继续该进度。", control, "已请求取消任务。", true);
      else submit(null, control, action === "pause" ? "暂停请求已提交，等待进度保存。" : "已请求继续任务。");
    }, "", true));
  }
  return buttons;
}

function renderJob(container, job) {
  container.hidden = !job;
  if (!job) return;
  const title = row(node("h2", kinds[job.kind]), status(job), node("small", pools[job.pool]));
  const header = row(title, controls(job));
  header.className = "section-head";
  const meter = node("progress");
  meter.max = job.total || 1;
  meter.value = job.done;
  meter.setAttribute("aria-label", "任务进度");
  const ratio = job.total ? pct(job.done / job.total) : "—";
  const caption = node("div", num(job.done) + " / " + num(job.total) + " 局 · " + ratio, "caption");
  container.replaceChildren(header, meter, caption);
}

function showJob(job) {
  const cfg = job.config;
  const fields = [["类型", kinds[job.kind]], ["参与池", pools[job.pool]], ["状态", statuses[job.status]],
    ["进度（局）", num(job.done) + " / " + num(job.total)]];
  if (["train", "evaluate"].includes(job.kind)) {
    fields.push(["匹配", cfg.mode === "all" ? "全组合" : cfg.totalGames ? "完全随机" : "随机（旧版）"]);
    if (cfg.mode === "random" && cfg.group) fields.push(["同组连续局数", num(cfg.group)], ["每批参与 Bot", cfg.participants || "全池"]);
  }
  if (cfg.target) fields.push(["目标 Bot", cfg.target === "all" ? "全部" : cfg.target]);
  if (job.kind === "robust") fields.push(["挑战者", cfg.challenger === "auto" ? "自动" : cfg.challenger],
    ["初始权重", cfg.init === "copy" ? "复制" : "随机"], ["严格对照", cfg.strict ? "是" : "否"]);
  if (job.kind === "rollback") fields.push(["起始代", cfg.start]);
  if (chartsTraining(job)) fields.push(["折线图记录间隔", cfg.chartInterval ? num(cfg.chartInterval) + " 局" : "旧版 · 约 10 万局"]);
  if (cfg.autoEval) fields.push(["完成后", cfg.evalGames ? "随机评估 " + num(cfg.evalGames) + " 局" : "全组合评估（旧版）"]);
  if (["rollback", "robust"].includes(job.kind)) fields.push(["测试局数", num(cfg.testGames)]);
  fields.push(["每组或每批局数", num(cfg.c)], ["轮数或批次数", num(cfg.k)], ["并行房间", num(cfg.parallel)],
    ["CPU 线程", num(cfg.threads)], ["设备", cfg.device], ["随机种子", cfg.seed], ["任务 ID", job.id],
    ["提交时间", new Date(job.created).toLocaleString("zh-CN")]);
  get("job-body").replaceChildren(facts(fields));
  if (job.attempts?.length) {
    const results = node("div", undefined, "scroll");
    table(results, ["历史代", "对照 Bot", "门槛收益", "目标收益", "结果"], job.attempts.map(item =>
      [item.generation, item.gate, money(item.threshold), money(item.mean), item.passed ? "晋级" : "淘汰"]));
    get("job-body").append(node("h3", "回溯结果"), results);
  }
  if (job.error) get("job-body").append(node("p", job.error, "error"));
  get("job").dataset.id = job.id;
  if (!get("job").open) openDialog("job");
}

function renderQueue(target, jobs) {
  table(target, ["任务", "参与池", "状态", "已完成 / 总局数", "速度（局 / 秒）", "剩余时间", "操作"],
    jobs.map(j => [button(kinds[j.kind] + (j.config.target && j.config.target !== "all" ? " · " + j.config.target : ""),
      () => showJob(j), "text"), pools[j.pool], status(j),
      num(j.done) + " / " + num(j.total), num(j.speed), remaining(j),
      j.error ? button("查看错误", () => showJob(j), "danger") : controls(j)]),
    "暂无任务。点击「新建任务」开始训练或评估。");
}

// Model registration order is independent of rankings and individual Bot copies.
const palette = [
  "#6de1d6", "#f0c485", "#d9a7fd", "#81bcff", "#ef8fa5", "#aed77b", "#ff9d72", "#bbbcff",
  "#42bfef", "#f682dc", "#f5ed8c", "#66c48e", "#b4c9da", "#9c8aff", "#ff655f", "#29e9a6",
];
const profitMin = -50000, profitMax = 250000;
const profitTick = value => (value < 0 ? "−" : value > 0 ? "+" : "") + compact.format(Math.abs(value));
const windowField = get("chart-window");
const windowKey = "arena-chart-window";
const savedWindow = Number(localStorage.getItem(windowKey));
let windowGames = Number.isSafeInteger(savedWindow) && savedWindow > 0 ? savedWindow : 0;
windowField.value = windowGames || "";
let legends = [];
let hovered = null;
let hoverGame = null;
let graphView = null;

function profitLabel(value) {
  if (value > profitMax) return "≥ " + profitTick(profitMax);
  if (value < profitMin) return "≤ " + profitTick(profitMin);
  return num(value);
}

// Points are spaced by completed games, including partial batches and pauses.
function lowerBound(points, games) {
  let lo = 0, hi = points.length;
  while (lo < hi) {
    const mid = Math.floor((lo + hi) / 2);
    if (points[mid].games < games) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function chartWindow(history, size) {
  const last = history.at(-1)?.games || 0;
  const first = size ? Math.max(0, last - size) : 0;
  const points = first ? history.slice(lowerBound(history, first)) : history;
  return {first, last, points};
}

windowField.oninput = () => {
  if (!windowField.validity.valid) {
    renderGraph();
    return;
  }
  windowGames = windowField.valueAsNumber || 0;
  localStorage.setItem(windowKey, String(windowGames));
  hoverGame = null;
  renderGraph();
};
get("window-all").onclick = () => {
  windowField.value = "";
  windowField.oninput();
};

function renderLeaders() {
  const latest = state.chart.at(-1)?.[series] || {};
  const modelColors = new Map(state.models.map((model, i) => [
    model.id, palette[i] || "hsl(" + (137.51 * i % 360) + " 70% 70%)",
  ]));
  legends = state.bots.map(b => ({
    id: b.id, name: b.name, value: latest[b.id] ?? null,
    stroke: modelColors.get(b.model),
  })).sort((a, b) => (b.value ?? -Infinity) - (a.value ?? -Infinity));
  const list = get("leader-list");
  list.replaceChildren(...legends.map(item => {
    const entry = node("div", undefined, "leader");
    const checkbox = node("input");
    checkbox.type = "checkbox";
    checkbox.checked = !hiddenLines.has(item.id);
    entry.style.setProperty("--swatch", item.stroke);
    checkbox.setAttribute("aria-label", "显示 " + item.id + " 的训练曲线");
    checkbox.onchange = () => {
      if (checkbox.checked) hiddenLines.delete(item.id);
      else hiddenLines.add(item.id);
      renderGraph();
    };
    entry.onpointerenter = () => { hovered = item.id; renderGraph(); };
    entry.onpointerleave = () => { hovered = null; renderGraph(); };
    const title = node("div");
    title.append(botLink(item.id), node("small", item.name));
    entry.append(checkbox, title, node("b", profitLabel(item.value), color(item.value)));
    return entry;
  }));
  if (!legends.length) list.append(node("p", "上传模型后可在这里查看 Bot 排名。", "empty"));
}

function renderGraph() {
  if (!state || page !== "overview") return;
  const {first, last, points} = chartWindow(state.chart, windowGames);
  const lines = legends.filter(line => !hiddenLines.has(line.id));
  get("all-lines").textContent = lines.length ? "隐藏全部" : "显示全部";
  const canvas = get("curve");
  const tip = get("chart-tip");
  const empty = get("empty-graph");
  const {width, height} = canvas.getBoundingClientRect();
  if (width < 1 || height < 1) return;
  canvas.width = Math.round(width * devicePixelRatio);
  canvas.height = Math.round(height * devicePixelRatio);
  const ctx = canvas.getContext("2d");
  ctx.scale(devicePixelRatio, devicePixelRatio);
  const startX = 61, endX = width - 13, startY = 12, endY = height - 26;
  const span = Math.max(1, last - first);
  const x = games => startX + (games - first) / span * (endX - startX);
  const hasData = points.some(point => lines.some(l => Number.isFinite(point[series]?.[l.id])));
  graphView = hasData ? {first, span, points, startX, endX} : null;
  const info = get("window-info");
  info.classList.toggle("error-text", !windowField.validity.valid);
  info.textContent = !windowField.validity.valid ? "请填写正整数，留空显示全部"
    : points.length ? "第 " + num(first) + " – " + num(last) + " 局 · " + num(points.length) + " 个点" : "";
  const latest = points.at(-1)?.[series] || {};
  const above = lines.filter(l => latest[l.id] > profitMax).length;
  const below = lines.filter(l => latest[l.id] < profitMin).length;
  get("chart-limits").textContent = above || below
    ? "最新点 · " + above + " 个超上限，" + below + " 个低于下限"
    : "显示范围 " + profitTick(profitMin) + " 至 " + profitTick(profitMax);
  tip.hidden = true;
  empty.hidden = hasData;
  const current = pending().find(j => chartsTraining(j) && j.status === "running");
  const edit = get("chart-edit");
  edit.hidden = !state.editable;
  edit.textContent = current ? "调整间隔" : "设置默认间隔";
  edit.onclick = () => editChart(current);
  get("refresh-info").textContent = current
    ? "本区间 " + num(current.chartProgress ?? 0) + " / " + num(chartInterval(current)) + " 局，满额后在批末显示"
    : "新任务默认每 " + num(chartDefault()) + " 局记一点";
  if (!hasData) {
    if (!lines.length && legends.length) empty.textContent = "勾选排行中的 Bot 查看曲线。";
    else if (points.length) empty.textContent = "选中的 Bot 暂无对应收益数据。";
    else if (pending().some(chartsTraining) || state.chartTail) {
      empty.textContent = "完成首个记录间隔后显示收益曲线。暂停或结束时保留未满区间的进度。";
    } else {
      const frozen = !state.bots.some(b => b.pool !== "retired" && !b.frozen);
      const prompt = frozen ? "上传可训练模型后可在此查看实时收益。内置 Bot 可直接评估。" : "训练任务完成首段对局后，曲线将在这里更新。";
      empty.replaceChildren(node("strong", "暂无训练记录"), node("span", prompt));
      if (state.editable) {
        if (frozen) empty.append(button("新建评估 →", () => openTask("evaluate"), "text"));
        else empty.append(button("创建训练任务 →", () => openTask("train"), "text"));
      }
    }
    return;
  }
  const scaleY = (endY - startY) / (profitMax - profitMin);
  const y = value => startY + (profitMax - Math.max(profitMin, Math.min(profitMax, value))) * scaleY;
  function line(x1, y1, x2, y2, stroke) {
    ctx.strokeStyle = stroke;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  }
  ctx.fillStyle = "#a9bbca";
  ctx.font = "12px system-ui, sans-serif";
  ctx.textAlign = "right";
  for (let value = profitMin; value <= profitMax; value += 50000) {
    const position = y(value);
    line(startX, position, endX, position, value === 0 ? "#658299" : "#263d50");
    ctx.fillText(profitTick(value), startX - 8, position + 4, startX - 10);
  }
  const tickWidth = Math.max(86, ctx.measureText(num(last)).width + 22);
  const ticks = Math.max(1, Math.min(span, Math.floor((endX - startX) / tickWidth)));
  for (let i = 0; i <= ticks; i++) {
    const value = first + Math.round(span * (i / ticks));
    ctx.textAlign = !i ? "left" : i === ticks ? "right" : "center";
    ctx.fillText(num(value), x(value), height - 3, (endX - startX) / (ticks + 1));
  }
  const selected = hoverGame === null ? null : points.find(p => p.games === hoverGame);
  if (selected) {
    const xPos = x(selected.games);
    line(xPos, startY, xPos, endY, "#90aabb");
    tip.hidden = false;
    tip.replaceChildren(node("strong", num(selected.games) + " 局"));
    const entries = lines.filter(l => Number.isFinite(selected[series]?.[l.id]));
    const limit = Math.floor((height - 62) / 19);
    for (const l of entries.slice(0, limit)) {
      const entry = row(node("span", l.id), node("span", profitLabel(selected[series][l.id])));
      entry.style.color = l.stroke;
      tip.append(entry);
    }
    if (entries.length > limit) tip.append(node("small", "另有 " + (entries.length - limit) + " 个 Bot"));
    tip.style.top = "0";
    tip.style.left = Math.max(0, xPos + tip.offsetWidth + 8 > width ? xPos - tip.offsetWidth - 8 : xPos + 8) + "px";
  }
  for (const l of lines) {
    ctx.globalAlpha = hovered && hovered !== l.id ? .18 : 1;
    ctx.strokeStyle = l.stroke;
    ctx.lineWidth = hovered === l.id ? 3 : 1.8;
    ctx.beginPath();
    let drawn = false;
    let marker = null;
    for (const point of points) {
      const value = point[series]?.[l.id];
      if (!Number.isFinite(value)) { drawn = false; continue; }
      const px = x(point.games), py = y(value);
      if (drawn) ctx.lineTo(px, py);
      else ctx.moveTo(px, py);
      drawn = true;
      if (!selected || point === selected) marker = [px, py];
    }
    ctx.stroke();
    if (marker) {
      ctx.fillStyle = l.stroke;
      ctx.beginPath();
      ctx.arc(marker[0], marker[1], 3.2, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  ctx.globalAlpha = 1;
}

get("curve").onpointermove = e => {
  if (!graphView) return;
  const {first, span, points, startX, endX} = graphView;
  const games = first + span * (e.offsetX - startX) / Math.max(1, endX - startX);
  const i = lowerBound(points, games);
  const left = points[i - 1], right = points[i];
  const nearest = !left || (right && right.games - games < games - left.games) ? right : left;
  if (nearest.games === hoverGame) return;
  hoverGame = nearest.games;
  renderGraph();
};
get("curve").onpointerleave = () => { hoverGame = null; renderGraph(); };
get("all-lines").onclick = () => {
  if (legends.some(l => !hiddenLines.has(l.id))) legends.forEach(l => hiddenLines.add(l.id));
  else hiddenLines.clear();
  hovered = null;
  renderLeaders();
  renderGraph();
};
new ResizeObserver(renderGraph).observe(get("curve"));

function botAction(b, action, title) {
  const change = () => api("bot", {id: b.id, action});
  const warning = action === "delete" ? "永久删除 " + b.id + " 的模型参数和独立记录，不进入废弃池。此操作无法撤销。" : "";
  const btn = button(title, () => {
    if (warning) confirmAction("删除 " + b.id, warning, change, "已删除 " + b.id, true);
    else submit(null, change, b.id + " 已更新。");
  }, warning ? "danger" : "", true);
  if (pending().length) {
    btn.disabled = true;
    btn.title = "请先完成或取消未结束的任务。";
  }
  return btn;
}

function actions(b) {
  const options = row();
  if (!state.editable) return options;
  if (!b.builtin) {
    if (b.pool !== "retired" && !b.frozen) options.append(button("单训", () => openTask("solo", b)));
    if (!b.singleton) options.append(botAction(b, b.frozen ? "unfreeze" : "freeze", b.frozen ? "解冻" : "冻结"));
    options.append(button("导出 Bot", () => downloadZip("bot-export?id=" + encodeURIComponent(b.id), "bot-" + b.id)));
  }
  if (b.pool === "lab") options.append(botAction(b, "promote", "转正式"));
  else if (!b.frozen && state.generation > 0) options.append(button("回溯", () => openTask("rollback", b)));
  options.append(botAction(b, "delete", "删除"));
  return options;
}

function renderPool() {
  const search = get("find-bot").value.trim().toLowerCase();
  const bots = poolBots(pool).filter(b => [b.id, b.name, author(b.model)].join(" ").toLowerCase().includes(search));
  const note = {active: "编号末位为 0 的是固定策略。临时冻结的可训练 Bot 保留原编号和权重。", lab: "实验 Bot 可与正式池对战，正式池作为冻结陪练。",
    retired: "此处保留出生与淘汰代数。回溯训练可能使淘汰代早于出生代。"};
  const notice = bots.some(b => ["2-0", "2-999"].includes(b.model))
    ? " 神秘bot 与更加神秘bot 仅作黑箱评测，请勿尝试解析或公开内部原理。" : "";
  get("pool-window").textContent = `最近 ${num(state.windowGames)} 局训练 · 每个 Bot 只统计实际参赛的对局，滚动保留约 200 万局。`;
  get("pool-note").textContent = note[pool] + notice + (pending().length ? " 修改池成员前请先完成或取消未结束的任务。" : "");
  table("pool-list", ["Bot", "模型", "原作者", "参数", "出生代", "淘汰代", "亲本", "近期参赛", "近期局均净收益", "累计更新", "操作"],
    bots.map(b => [botLink(b.id), node("span", b.name, "ellip"), author(b.model), b.singleton ? "冻结 · 唯一" : b.frozen ? "冻结" : "可训练",
      b.birth, b.death, b.parent, num(b.recent.n), money(b.recent.mean), num(b.updates), actions(b)]),
    search ? "没有找到匹配的 Bot。" : pools[pool] + "暂无 Bot。");
  table("model-list", ["模型编号", "模型名", "原作者", "正式", "实验", "已淘汰"], state.models.map(m => [
    m.id, node("span", m.name, "ellip"), author(m.id), ...Object.keys(pools).map(p => poolBots(p).filter(b => b.model === m.id).length),
  ]));
}

function showStats(container, detail) {
  if (!detail?.overall?.n) {
    container.replaceChildren(node("p", "暂无该类统计。", "empty"));
    return;
  }
  const groupSelect = node("select");
  groupSelect.setAttribute("aria-label", "分组统计维度");
  for (const [id, label] of Object.entries(groups)) groupSelect.add(new Option(label, id));
  const all = detail.overall;
  const headers = ["局数", "局均净收益", "拍得率", "盈利率", "平均轮数", "局均仪器费", "收益标准差",
    "拍得后净收益", "拍得后亏损率", "超价率", "平均超价额", "弃权率", "平均末次出价（弃权计 0）", "最差 5% 均值（约）"];
  const values = s => [num(s.n), num(s.mean), pct(s.winRate), pct(s.profitRate), num(s.rounds), num(s.fees), num(s.sd),
    num(s.winMean), pct(s.lossOnWin), pct(s.overRate), num(s.overpay), pct(s.passRate), num(s.avgBid), num(s.tail)];
  const totals = values(all);
  const grid = node("div", undefined, "scroll");
  groupSelect.onchange = () => {
    const id = groupSelect.value;
    table(grid, [groups[id], ...headers.slice(0, -2)], Object.entries(detail.groups[id] || {}).map(([name, stats]) => [name, ...values(stats).slice(0, -2)]));
    grid.scrollTop = grid.scrollLeft = 0;
  };
  const heading = row(node("h3", "分组表现"), groupSelect);
  heading.className = "section-head";
  container.replaceChildren(facts(headers.map((h, i) => [h, totals[i]])), heading, grid);
  groupSelect.onchange();
}

function showUsage(container, bot, windowGames) {
  const source = node("select");
  const kit = node("select");
  const basis = node("select");
  source.add(new Option(`近期训练 · ${num(windowGames)} 局`, ""));
  const jobs = state.jobs.filter(j => j.kind === "evaluate" && j.status === "completed" && j.roster.includes(bot.id));
  for (const j of jobs) {
    const date = new Date(j.created).toLocaleString("zh-CN", {hour12: false});
    source.add(new Option(`${pools[j.pool]}评估 · ${date} · ${num(j.done)} 局 · ${j.id}`, j.id));
  }
  if (page === "evaluation") source.value = jobs.find(j => j.pool === evalPool())?.id || "";
  basis.add(new Option("当轮仍在场", "active"));
  basis.add(new Option("持有该组的全部对局", "all"));
  const controls = node("div", undefined, "usage-controls");
  for (const [label, field] of [["统计范围", source], ["仪器组", kit], ["概率分母", basis]]) {
    const wrap = node("label", label);
    wrap.append(field);
    controls.append(wrap);
  }
  const summary = node("p", "", "caption");
  summary.setAttribute("aria-live", "polite");
  const grid = node("div", undefined, "scroll usage-table");
  const note = node("p", "", "caption");
  container.replaceChildren(controls, summary, grid, note);
  let data, request = 0;
  function draw() {
    const group = data.kits[kit.selectedIndex];
    const all = basis.value === "all";
    function cell(count, n, rate) {
      if (!n) return "—";
      const box = node("span", count && rate < 0.00005 ? "<0.01%" : pct(rate), count ? "usage-rate" : "usage-rate zero");
      box.style.setProperty("--intensity", String(0.47 * rate));
      box.append(node("small", num(count) + " 次"));
      box.title = num(count) + " / " + num(n);
      return box;
    }
    const rows = group.choices.map((label, i) => [label, ...group.rounds.map(r =>
      all ? cell(r.counts[i], group.games, r.counts[i] / group.games) : cell(r.counts[i], r.n, r.rates[i]))]);
    rows.push(rows.shift());
    if (all) rows.push(["未进入该轮", ...group.rounds.map(r =>
      cell(group.games - r.n, group.games, (group.games - r.n) / group.games))]);
    rows.unshift(["当轮在场局数", ...group.rounds.map(r => num(r.n))]);
    table(grid, ["仪器", ...group.rounds.map((_, i) => `第 ${i + 1} 轮`)], rows);
    note.textContent = (all ? "每列以持有该组的全部对局为分母，提前结束或退出计入“未进入该轮”。"
      : "每列只统计进入该轮的对局，提前结束或退出不计入分母。")
      + " “未使用”含主动跳过和无可用仪器。第六轮无仪器阶段。横线表示没有样本。";
  }
  source.onchange = async () => {
    const ticket = ++request;
    const lastKit = kit.value;
    kit.disabled = basis.disabled = true;
    grid.replaceChildren();
    note.textContent = "";
    summary.textContent = "读取仪器使用统计…";
    try {
      const query = new URLSearchParams({id: bot.id, job: source.value});
      const result = await api("usage?" + query);
      if (ticket !== request || !controls.isConnected) return;
      data = result;
      kit.replaceChildren();
      if (!data.covered) {
        kit.add(new Option("暂无记录", ""));
        summary.textContent = data.n === 0 ? "该 Bot 在此范围内没有参赛。"
          : "此范围没有逐轮仪器记录。旧版只保存了总费用，无法还原。请选择升级后的训练或评估。";
        return;
      }
      summary.textContent = `本 Bot 参赛 ${num(data.n)} 局，其中 ${num(data.covered)} 局有仪器记录。`
        + (data.covered < data.n ? " 缺失记录不计入概率。" : "");
      for (const g of data.kits) {
        const option = new Option(`${g.name} · ${num(g.games)} 局`, g.id);
        option.disabled = !g.games;
        kit.add(option);
      }
      kit.value = data.kits.find(g => g.id === lastKit && g.games)?.id || data.kits.find(g => g.games).id;
      kit.disabled = basis.disabled = false;
      draw();
    } catch (err) {
      if (ticket === request) summary.textContent = err.message;
    }
  };
  kit.onchange = basis.onchange = draw;
  source.onchange();
}

let profileRequest = 0;
async function showProfile(id) {
  const current = ++profileRequest;
  get("profile-title").textContent = id;
  const body = get("profile-body");
  body.replaceChildren(node("p", "读取统计…", "caption"));
  openDialog("profile");
  try {
    const poolArg = page === "evaluation" ? "&pool=" + evalPool() : "";
    const result = await api("bot?id=" + encodeURIComponent(id) + poolArg);
    if (current !== profileRequest) return;
    const b = result.bot;
    get("profile-title").textContent = b.id + " · " + b.name;
    const tabs = row();
    tabs.className = "segments";
    const details = node("div");
    const initial = page !== "pool" && result.evaluation ? "evaluation" : "training";
    function showTab(type) {
      if (type === "usage") return showUsage(details, b, result.windowGames);
      if (type === "evaluation") return showStats(details, result.evaluation);
      details.replaceChildren(node("p", `最近 ${num(result.windowGames)} 局训练中，本 Bot 参与 ${num(b.recent.n)} 局。`, "caption"));
      if (!b.recent.n) return;
      if (result.detailGames < result.windowGames) {
        details.append(facts([["近期参赛局数", num(b.recent.n)], ["近期局均净收益", num(b.recent.mean)]]));
        const coverage = result.detailGames
          ? `以下明细仅覆盖升级后的 ${num(result.detailGames)} 局训练。`
          : "从下一次训练开始记录分组明细。";
        details.append(node("p", "旧检查点仅能还原近期参赛局数和净收益。" + coverage, "caption"));
        if (!result.detailGames) return;
      }
      const stats = node("div");
      details.append(stats);
      showStats(stats, result.training);
    }
    for (const [type, label] of [["training", "近期训练"], ["evaluation", "独立评估"], ["usage", "仪器使用"]]) {
      const tab = button(label, () => {
        for (const child of tabs.children) child.setAttribute("aria-pressed", String(child === tab));
        showTab(type);
      });
      tab.setAttribute("aria-pressed", String(type === initial));
      tabs.append(tab);
    }
    body.replaceChildren(facts([["所属池", pools[b.pool]], ["出生代", b.birth], ["淘汰代", b.death], ["最高生存代", b.survived],
      ["亲本", b.parent], ["累计参赛", num(b.games)], ["累计更新", num(b.updates)]]), tabs, details);
    if (b.pretraining) {
      const {games4, games5} = b.pretraining;
      body.prepend(node("div", `离线训练 · 第五轮 ${num(games5)} 局 · 第四轮 ${num(games4)} 局。下方单独统计竞技场训练。`, "caption"));
    }
    body.prepend(node("div", "原作者 · " + author(b.model) + (b.initMode ? "　 初始参数来源 · " + initModes[b.initMode] : ""), "caption"));
    if (["2-0", "2-999"].includes(b.model)) body.prepend(node("div",
      `黑箱评测 · 请组员和协作 Agent 通过公开接口评测${b.name}，请勿尝试解析或披露其内部原理。`, "caption"));
    showTab(initial);
    if (result.robust?.length) {
      const tests = node("div", undefined, "scroll");
      table(tests, ["挑战者", "参与池", "模式", "基准收益", "针对后收益", "收益降幅"], result.robust.map(r =>
        [r.challenger, pools[r.pool], r.mode === "strict" ? "严格对照" : "快速测试", money(r.before), money(r.after), num(r.drop)]));
      body.append(node("h3", "鲁棒性测试"), tests);
    }
  } catch (err) { body.textContent = err.message; }
}

function ranked(selected) {
  return poolBots(selected).sort((a, b) => (b.evaluation?.score ?? -Infinity) - (a.evaluation?.score ?? -Infinity)
    || (a.id < b.id ? -1 : 1));
}

let matrixVersion;
function renderEvaluation() {
  const selected = evalPool();
  const list = ranked(selected);
  const fresh = list.length !== 0 && list.every(b => b.evaluation?.fresh);
  const incomplete = state.weights.robustness > 0 && list.some(b => b.evaluation?.drop == null);
  if (!weightsEdited) {
    for (const label of ["stability", "robustness"]) weights.elements[label].value = state.weights[label];
  }
  for (const input of weights.querySelectorAll("input")) input.disabled = !state.editable;
  table("scores", ["Bot", "模型", "局数", "局均净收益", "拍得率", "对手标准差", "收益降幅", "综合得分", "评估状态"],
    list.map(b => {
      const e = b.evaluation;
      return [botLink(b.id), node("span", b.name, "ellip"), num(e?.n), money(e?.mean), pct(e?.winRate),
        num(e?.spread), num(e?.drop), money(e?.score), e ? e.fresh ? "有效" : "需重新评估" : "待评估"];
    }), pools[selected] + "暂无 Bot。");
  const note = get("evolve-note");
  if (selected === "lab") note.textContent = "实验池用于对比模型，转入正式池后可参与进化。";
  else if (!fresh) note.textContent = "淘汰与复制需要最新评估。请先完成正式池评估。";
  else if (incomplete) note.textContent = "当前启用鲁棒性权重，请先完成全员鲁棒性测试。";
  else if (pending().length) note.textContent = "进化前请先完成或取消未结束的任务。";
  else note.textContent = "按当前综合排名执行一次进化，代数加一。";
  get("evolve-btn").disabled = !state.editable || !fresh || incomplete || selected !== "active" || pending().length > 0;
  const names = ids => ids.length ? ids.join("、") : "—";
  const methods = {copy: "继承权重", random: "随机初始化", mutate: "继承并扰动"};
  table("history", ["代数", "复制方式", "淘汰", "新增"], state.history.slice().reverse().map(h =>
    [h.generation + " → " + (h.generation + 1), methods[h.mode], names(h.retired), names(h.born)]),
    "完成首次进化后显示历史。");

  const version = JSON.stringify([selected, state.poolVersion, list.map(b => [b.id, b.evaluation?.job])]);
  if (version !== matrixVersion) {
    matrixVersion = version;
    loadMatrix(selected, version);
  }
}

async function loadMatrix(selected, version) {
  const matrix = get("matrix");
  matrix.textContent = "读取矩阵…";
  try {
    const {ids, rows} = await api("matrix?pool=" + selected);
    if (matrixVersion !== version) return;
    const values = Object.values(rows).flatMap(r => Object.values(r)).filter(Number.isFinite);
    if (!values.length) {
      matrix.replaceChildren(node("p", "评估完成后可查看对手矩阵。", "empty"));
      return;
    }
    const high = values.reduce((x, y) => Math.max(x, y));
    const low = values.reduce((x, y) => Math.min(x, y));
    table(matrix, ["本方 / 对手", ...ids], ids.map(id => [botLink(id), ...ids.map(other => num(rows[id]?.[other]))]));
    const body = matrix.querySelector("tbody");
    ids.forEach((id, i) => ids.forEach((opponent, j) => {
      const value = rows[id]?.[opponent];
      if (!Number.isFinite(value)) return;
      const alpha = .04 + .47 * (value - low) / (high - low || 1);
      body.rows[i].cells[j + 1].style.backgroundColor = "rgb(44 178 164 / " + alpha + ")";
    }));
  } catch (err) {
    if (matrixVersion === version) { matrix.textContent = err.message; matrixVersion = null; }
  }
}

function updatePreview() {
  const field = evolve.elements;
  const list = ranked("active");
  const count = field.top.valueAsNumber * field.copies.valueAsNumber;
  const removes = field.remove.valueAsNumber;
  const eligible = list.slice(0, Math.max(0, list.length - removes)).filter(b => !b.singleton);
  const parents = eligible.slice(0, count ? field.top.valueAsNumber : 0).map(b => b.id).join("、");
  const discarded = list.slice(Math.max(0, list.length - removes)).map(b => b.id).join("、");
  get("noise-field").hidden = field.mode.value !== "mutate";
  field.noise.disabled = get("noise-field").hidden;
  field.noise.required = !field.noise.disabled;
  get("evolve-preview").textContent = "第 " + (state.generation + 1) + " 代预计 " + num(list.length - removes + count)
    + " 个 Bot。淘汰 " + (discarded || "0 个") + "，亲本 " + (parents || "0 个") + "，新增 " + num(count) + " 个。";
  if (count && field.top.valueAsNumber > eligible.length) {
    get("evolve-preview").textContent += " 可复制的幸存 Bot 不足。";
  } else if (count && field.mode.value !== "copy" && eligible.slice(0, field.top.valueAsNumber).some(b => b.builtin)) {
    get("evolve-preview").textContent += " 内置策略只支持直接复制。";
  }
}

function payload(form) {
  const data = {};
  for (const input of form.elements) {
    if (!input.name || input.disabled || input.type === "file") continue;
    if (input.type === "checkbox") data[input.name] = input.checked;
    else if (input.type === "number") data[input.name] = input.valueAsNumber;
    else if (input.name === "owner" || input.name === "start") data[input.name] = Number(input.value);
    else data[input.name] = input.value.trim();
  }
  return data;
}

function showField(wrapper, visible) {
  wrapper.hidden = !visible;
  for (const el of wrapper.querySelectorAll("input,select")) el.disabled = !visible;
}

function choices(select, bots, first = null) {
  const previous = select.value;
  const options = bots.map(b => new Option(b.id + " · " + b.name, b.id));
  if (first) options.unshift(first);
  if (!options.length) options.push(new Option("暂无符合条件的 Bot", ""));
  select.replaceChildren(...options);
  if (options.some(o => o.value === previous)) select.value = previous;
}

function configureTask() {
  const field = task.elements;
  const kind = field.kind.value;
  const selected = kind === "rollback" ? "active" : field.pool.value;
  const scheduled = kind === "train" || kind === "evaluate";
  const random = scheduled && field.mode.value === "random";
  for (const el of task.querySelectorAll("[data-kind]")) showField(el, el.dataset.kind.split(" ").includes(kind));
  for (const el of task.querySelectorAll("[data-except]")) showField(el, el.dataset.except !== kind);
  for (const el of task.querySelectorAll("[data-random]")) showField(el, random);
  showField(get("k-field"), !random && kind !== "evaluate");
  showField(get("eval-games-field"), !field.autoEval.disabled && field.autoEval.checked);
  get("total-label").textContent = kind === "evaluate" ? "评估总局数" : "训练总局数";
  get("c-label").textContent = scheduled && !random ? "每个四人组合的局数"
    : random && kind === "train" ? "参数更新间隔（全池局数）" : "每批局数";
  get("k-label").textContent = kind === "rollback" ? "每代训练批次数"
    : scheduled && !random ? "全组合训练轮数" : "训练批次数";
  const targets = state.bots.filter(b => {
    if (kind === "rollback") return b.pool !== "lab" && !b.builtin && !b.frozen;
    if (kind === "robust") return b.pool === selected;
    return b.pool === selected && !b.frozen;
  });
  choices(field.target, targets, kind === "robust" ? new Option("全部目标", "all") : null);
  const candidates = state.bots.filter(b => b.id !== field.target.value && !b.builtin && !b.singleton &&
    (b.pool === selected || b.pool === "active"));
  choices(field.challenger, candidates, new Option("自动选取", "auto"));
  const prev = field.start.value;
  const starts = state.history.map(h => new Option("第 " + h.generation + " 代", h.generation));
  field.start.replaceChildren(...(starts.length ? starts : [new Option("暂无历史快照", "")]));
  if (prev && starts.some(o => o.value === prev)) field.start.value = prev;
  estimateTask();
}

function combinations(n) {
  return n * (n - 1) * (n - 2) * (n - 3) / 24;
}

function estimateTask() {
  const cfg = payload(task);
  const selected = cfg.pool || "active";
  const members = poolBots(selected);
  const n = members.length + (selected === "lab" ? poolBots("active").length : 0);
  const count = combinations(n);
  const evaluation = cfg.kind === "evaluate";
  const rounds = cfg.k || 1;
  let total = cfg.c * rounds;
  let rollbackGames;
  let note = "";
  let issue = "";
  if (cfg.kind === "train" || evaluation) {
    if (cfg.mode === "all") {
      total *= count;
      note = num(n) + " 个 Bot，共 " + num(count) + " 种四人组合。";
      note += evaluation ? "每个组合评估一次，全程冻结参数。" : "每轮打乱组合顺序，每组打完后更新参赛模型。";
    } else {
      total = cfg.totalGames;
      if (!Number.isSafeInteger(total) || total < 1) issue = "请填写有效的总局数。";
      note = "每局从 " + num(n) + " 个 Bot 中独立抽取 4 个，出场次数可不同。";
      if (cfg.c > 0 && total > 0) {
        const batches = Math.ceil(total / cfg.c);
        note += "共 " + num(batches) + " 批，末批 " + num(total % cfg.c || cfg.c) + " 局。";
        note += evaluation ? "评估全程冻结参数。" : "每批结束时，仅更新参赛且有训练样本的可训练 Bot。";
      }
    }
    if (!evaluation && !members.some(b => !b.frozen)) issue = "请先上传可训练模型或解除冻结。";
  } else if (cfg.kind === "solo") {
    note = "每批抽取 3 个对手，仅目标 Bot 更新参数。";
    if (!cfg.target) issue = "请先上传可训练模型或解除冻结。";
  } else if (cfg.kind === "robust") {
    total = (cfg.target === "all" ? members.length : 1) * (total * (cfg.strict ? 2 : 1) + cfg.testGames * 2);
    note = "临时挑战者以提高自身收益为目标训练，比较同条件下目标 Bot 的收益变化。";
    if (cfg.target === "all") note += "测试挑战者本身时会自动换用另一个 Bot。";
    const sourceCount = task.elements.challenger.options.length - 1;
    if (!sourceCount || (cfg.target === "all" && sourceCount < 2 && selected === "active")) issue = "每个目标都需要另一个上传模型的 Bot 作为挑战者。";
  } else {
    const generations = state.history.filter(h => h.generation >= Number(cfg.start)).length;
    rollbackGames = total * generations;
    total = (total + cfg.testGames * 2) * generations;
    note = "从历史快照逐代训练，对照最后一名幸存者。淘汰代记为最高生存代加一。";
    if (!cfg.target || !generations) issue = "需有进化快照和可回溯的正式或已淘汰 Bot。";
  }
  if (selected === "lab") note += " 正式池作为冻结陪练。";
  if (!members.length) issue = pools[selected] + "暂无 Bot。";
  if (n < 4) issue = "至少需要四个不同的 Bot。";
  if (!Number.isInteger(cfg.c) || cfg.c < 1 || cfg.c > 10000000) issue = "每批或每组局数应为 1 至 10,000,000 的整数。";
  if (chartsTraining(cfg)) {
    if (!Number.isSafeInteger(cfg.chartInterval) || cfg.chartInterval < 1) issue = "折线图记录间隔应为正整数。";
    else {
      const tail = state.chartTail;
      const carry = tail && !pending().some(chartsTraining) && tail.kind === cfg.kind && tail.pool === selected
        && tail.target === (cfg.target ?? null) && tail.interval === cfg.chartInterval ? tail.progress : 0;
      const points = Math.floor(((rollbackGames ?? total) + carry) / cfg.chartInterval);
      if (carry) note += " 接续上次未满区间的 " + num(carry) + " 局。";
      note += " 折线图预计记录 " + num(points) + " 个点，只显示完整区间。";
      if (points > 10000) note += " 点数较多，建议调大记录间隔以减少存储和绘图开销。";
    }
  }
  const training = total;
  if (cfg.autoEval) {
    if (!Number.isSafeInteger(cfg.evalGames) || cfg.evalGames < 1) issue = "请填写有效的追加评估局数。";
    total += cfg.evalGames;
  }
  if (total > Number.MAX_SAFE_INTEGER) issue = "总局数超出可显示范围，请调小参数。";
  get("job-explanation").textContent = note;
  get("estimate").textContent = issue || (cfg.autoEval
    ? "训练 " + num(training) + " 局 + 随机评估 " + num(cfg.evalGames) + " 局，共 " + num(total) + " 局"
    : "共 " + num(total) + " 局");
  task.querySelector("button").disabled = !state.editable || !!issue;
}

function openTask(kind, bot = null) {
  const field = task.elements;
  task.reset();
  field.chartInterval.value = chartDefault();
  field.kind.value = kind;
  let selected = "active";
  if (page === "pool" && pool === "lab") selected = "lab";
  if (page === "evaluation") selected = evalPool();
  if (bot && bot.pool !== "retired") selected = bot.pool;
  if (kind === "train" && !poolBots("active").some(b => !b.frozen) && poolBots("lab").some(b => !b.frozen)) selected = "lab";
  if (kind === "robust") field.target.selectedIndex = -1;
  field.pool.value = selected;
  field.seed.value = crypto.getRandomValues(new Uint32Array(1))[0];
  configureTask();
  if (bot) {
    field.target.value = bot.id;
    configureTask();
  }
  openDialog("task");
}

function onSubmit(id, action) {
  get(id).onsubmit = event => {
    event.preventDefault();
    action(event.currentTarget);
  };
}

function editChart(job) {
  const form = get("chart-form");
  form.dataset.job = job?.id || "";
  form.elements.chartInterval.value = job ? chartInterval(job) : chartDefault();
  get("chart-title").textContent = job ? "调整折线图间隔" : "新任务的默认折线图间隔";
  get("chart-hint").textContent = job
    ? kinds[job.kind] + " · " + pools[job.pool] + " · " + job.id + "。修改后从下一批重新计数，未满区间不记点。已有记录和参数更新间隔不变。"
    : "保存到当前浏览器，供之后新建的训练任务使用。已创建的任务保持原设置。";
  openDialog("chart-settings");
}

onSubmit("chart-form", form => {
  const id = form.dataset.job;
  const interval = form.elements.chartInterval.valueAsNumber;
  submit(get("chart-settings"), () => {
    if (id) return api("control", {id, action: "chartInterval", chartInterval: interval});
    localStorage.setItem("arena-chart-interval", String(interval));
    renderGraph();
  }, id ? "已保存折线图间隔，从下一批开始生效。" : "已保存新任务的默认折线图间隔。");
});
onSubmit("task-form", form => submit(get("task"), () => api("jobs", payload(form)), "已加入任务队列。", "overview"));
onSubmit("weights", form => submit(null, async () => {
  await api("weights", payload(form));
  weightsEdited = false;
}, "权重已应用。"));
onSubmit("evolve-form", form => submit(get("evolve"), () => api("evolve", payload(form)), "进化完成。"));
onSubmit("confirm-form", () => confirming());
onSubmit("restore-form", form => submit(get("restore"), async () => {
  await api("import", form.elements.snapshot.files[0]);
  weightsEdited = false;
  matrixVersion = null;
}, "已载入检查点。", "queue"));
onSubmit("access-form", form => submit(get("access"), async () => {
  const password = form.elements.key.value;
  if (!(await api("state", undefined, password)).editable) throw new Error("管理口令无效。");
  key = password;
  sessionStorage.setItem(userKey, password);
  form.reset();
}, "已取得管理权限。"));
function configureUpload() {
  const field = get("upload-form").elements;
  const mode = field.mode.value;
  const importing = mode !== "random";
  showField(get("checkpoint-field"), importing);
  const bundled = importing && field.checkpoint.files[0]?.name.toLowerCase().endsWith(".zip");
  const file = bundled && field.checkpoint.files[0];
  const entry = file && /^2-999-([0-3])(?:[-_].*)?\.zip$/i.exec(file.name);
  for (const [input, value] of [[field.name, "更加神秘bot"], [field.count, "1"]]) {
    if (entry) {
      if (!input.readOnly) input.dataset.beforeRelease = input.value;
      input.value = value;
      input.readOnly = true;
    } else if (input.readOnly) {
      if (input.value === value) input.value = input.dataset.beforeRelease ?? input.defaultValue;
      delete input.dataset.beforeRelease;
      input.readOnly = false;
    }
  }
  const owner = field.owner;
  if (owner.disabled) owner.value = "";
  owner.disabled = false;
  if (file) {
    // Only read the ZIP comment. Model code and weights remain opaque in the browser.
    const tag = "auction-arena-author=";
    file.slice(-tag.length - 1).text().then(tail => {
      if (field.checkpoint.files[0] !== file || field.mode.value === "random") return;
      if (tail.startsWith(tag) && /^[1-4]$/.test(tail.slice(tag.length))) {
        owner.value = tail.slice(tag.length);
        owner.disabled = true;
      }
    }).catch(() => {}); // Older archives use the manual author selector.
  }
  showField(get("source-field"), !bundled);
  const hint = {
    random: "每个 Bot 独立创建模型，按各自的种子初始化。",
    weights: "加载模型参数，重新创建优化器。可直接评估或开始新训练。",
    resume: "恢复模型和优化器，包括学习率与动量。需要含优化器的检查点。"
  };
  get("upload-hint").textContent = hint[mode]
    + (entry ? ` 该包单独导入一次，预计席位 2-999-${entry[1]}（${entry[1] === "0" ? "冻结" : "可训练"}）。最终以包内编号为准。` : "")
    + (importing ? (bundled ? " 带原作者标记的 ZIP 会沿用原作者编号。" : " 参数文件上限 512 MiB。") : "")
    + (importing && field.count.valueAsNumber > 1 ? " 新 Bot 从同一份参数出发，各自独立训练。" : "");
  get("upload-submit").textContent = importing ? "导入并创建 Bot" : "上传并初始化";
}
get("upload-form").onchange = configureUpload;
get("upload-form").elements.count.oninput = configureUpload;

onSubmit("upload-form", form => submit(get("upload"), async () => {
  const data = payload(form);
  const field = form.elements;
  const checkpoint = field.checkpoint.disabled ? null : field.checkpoint.files[0];
  data.files = {};
  if (!field.files.disabled) {
    for (const file of field.files.files) {
      if (!["model.py", "config.json"].includes(file.name) || Object.hasOwn(data.files, file.name)) {
        throw new Error("请上传一个 model.py 和可选的一个 config.json。");
      }
      if (file.size > 2 * 1024 ** 2) throw new Error("源码和配置上限为 2 MiB。");
      data.files[file.name] = await file.text();
    }
    if (!data.files["model.py"]) throw new Error("请选择非空的 model.py。");
  }
  if (checkpoint) {
    const zip = checkpoint.name.toLowerCase().endsWith(".zip");
    if (!/\.(pt|pth|zip)$/i.test(checkpoint.name) || !checkpoint.size) throw new Error("请选择有效的 .pt、.pth 或单 Bot ZIP。");
    if (checkpoint.size > 512 * 1024 ** 2 + (zip ? 2 * 1024 ** 2 + 4096 : 0)) throw new Error("权重文件上限为 512 MiB。");
    data.checkpointName = checkpoint.name;
  }
  const header = new Blob([JSON.stringify(data)]);
  if (header.size > 2 * 1024 ** 2) throw new Error("源码和配置等上传信息合计上限为 2 MiB。");
  const btn = get("upload-submit");
  btn.textContent = "正在上传并校验…";
  try {
    await api("upload", checkpoint ? new Blob([header, "\n", checkpoint]) : data);
  } finally {
    configureUpload();
  }
  get("find-bot").value = "";
  choosePool(data.pool);
}, initModes[form.elements.mode.value] + "成功。", "pool"));

for (const btn of document.querySelectorAll("[data-close]")) btn.onclick = () => btn.closest("dialog").close();
for (const btn of document.querySelectorAll("[data-dialog]")) btn.onclick = () => openDialog(btn.dataset.dialog);
for (const btn of document.querySelectorAll("[data-job]")) btn.onclick = () => openTask(btn.dataset.job);
for (const btn of document.querySelectorAll("[data-sync]")) {
  btn.onclick = () => {
    const action = btn.dataset.sync;
    const push = action === "push";
    const info = push ? "把本机当前检查点上传到 GitHub，供其他电脑恢复训练。"
      : "从 GitHub 恢复检查点将替换本机竞技场数据。";
    confirmAction(btn.textContent, info, async () => {
      await api("sync", {action});
      matrixVersion = null;
      weightsEdited = false;
    }, push ? "已上传检查点。" : "已恢复检查点。", !push);
  };
}
function downloadZip(path, name) {
  return submit(null, async () => {
    const link = node("a");
    link.href = URL.createObjectURL(await api(path));
    link.download = name + ".zip";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 60000);
  });
}
get("download").onclick = () => downloadZip("export", "arena-generation-" + state.generation);

function press(group, btn) {
  for (const item of group.children) item.setAttribute("aria-pressed", String(item === btn));
}

function choosePool(next) {
  pool = next;
  const tabs = get("pool-tabs");
  press(tabs, tabs.querySelector('[data-pool="' + next + '"]'));
  if (state) renderPool();
}

for (const btn of get("pool-tabs").children) btn.onclick = () => choosePool(btn.dataset.pool);
for (const btn of get("series").children) btn.onclick = () => {
  if (!state) return;
  series = btn.dataset.series;
  press(get("series"), btn);
  renderLeaders();
  renderGraph();
};
get("find-bot").oninput = () => { if (state) renderPool(); };
get("eval-pool").onchange = () => { if (state) renderEvaluation(); };
task.oninput = e => {
  if (e.target.name === "kind") task.elements.target.selectedIndex = -1;
  if (["kind", "pool", "mode", "target", "autoEval"].includes(e.target.name)) configureTask();
  else estimateTask();
};
task.addEventListener("invalid", e => {
  const details = e.target.closest("details");
  if (details) details.open = true;
}, true);
evolve.oninput = updatePreview;
weights.oninput = () => { weightsEdited = true; };

function navigate() {
  const nav = [...document.querySelectorAll("nav a")];
  page = (nav.find(a => a.hash === location.hash) || nav[0]).hash.slice(1);
  for (const a of nav) {
    if (a.hash === "#" + page) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  for (const section of document.querySelectorAll(".page")) section.hidden = section.id !== page;
  if (state) render();
  window.scrollTo(0, 0);
}

async function refresh() {
  if (busy) return;
  const id = ++requestId;
  try {
    const update = await api("state");
    if (id !== requestId) return;
    get("connection").hidden = true;
    if (JSON.stringify(update) === JSON.stringify(state)) return;
    state = update;
    render();
    if (get("task").open) estimateTask();
  } catch (err) {
    if (id !== requestId) return;
    get("connection").hidden = false;
    get("connection").textContent = "读取竞技场失败，稍后自动重试。" + err.message;
  }
}

async function poll() {
  if (!document.hidden) await refresh();
  const active = state?.jobs.some(j => j.status === "running" || j.status === "queued");
  setTimeout(poll, active ? 1600 : 5000);
}

document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
window.addEventListener("hashchange", navigate);
navigate();
poll();
