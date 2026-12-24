"use strict";

const get = id => document.getElementById(id);
const number = new Intl.NumberFormat("zh-CN", {maximumFractionDigits: 2});
const percent = new Intl.NumberFormat("zh-CN", {style: "percent", maximumFractionDigits: 2});
const sessionKey = "auction-bot-battle";
const apiPath = "/api/bot-battles";
const bots = [];
const seatEditors = [];
let jobId = null;
let report = null;
let group = "by_role";
let roleNames, kitNames, strategyNames;

function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}

function options(select, entries) {
  select.replaceChildren(...entries.map(({id, name}) => new Option(name, id)));
  return select;
}

function labeled(title, input) {
  const label = node("label", title);
  label.append(input);
  return label;
}

function message(text = "") {
  get("battle-message").textContent = text;
  get("battle-message").hidden = !text;
}

async function api(path, body) {
  const response = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) throw Object.assign(new Error(data.error || "请求失败。"), {status: response.status});
  return data;
}

function distributionEditor(title, choices, preset) {
  const editor = node("fieldset", undefined, "battle-distribution");
  const mode = options(node("select"), [
    {id: "preset", name: "预设分布"}, {id: "fixed", name: "固定选择"}, {id: "custom", name: "自定义概率"},
  ]);
  const choice = options(node("select"), choices);
  const fixed = labeled("固定" + title, choice);
  const preview = node("details", undefined, "battle-probabilities");
  const weights = node("dl", undefined, "battle-preset");
  for (const {id, name} of choices) weights.append(node("dt", name), node("dd", preset[id] + "%"));
  preview.append(node("summary", "查看预设概率"), weights);

  const custom = node("div", undefined, "battle-custom");
  const inputGrid = node("div", undefined, "battle-weights");
  const totalText = node("p", undefined, "battle-weight-total");
  const inputs = choices.map(({id, name}) => {
    const input = node("input");
    input.type = "number";
    input.min = "0";
    input.max = "100";
    input.step = "any";
    input.value = preset[id];
    inputGrid.append(labeled(name, input));
    return [id, input];
  });
  const values = () => Object.fromEntries(inputs.map(([id, input]) => [
    id, input.value !== "" || input.validity.badInput ? input.valueAsNumber : 0,
  ]));
  const weightTotal = weights => Object.values(weights).reduce((sum, weight) => sum + weight, 0);
  const isValid = weights => Object.values(weights).every(weight => weight >= 0 && weight <= 100)
    && Math.abs(weightTotal(weights) - 100) <= 1e-7;
  const updateTotal = () => {
    const weights = values();
    const total = weightTotal(weights);
    totalText.textContent = Number.isFinite(total) ? "合计 " + number.format(total) + "% / 100%" : "请输入有效的百分比";
    totalText.dataset.valid = String(isValid(weights));
  };
  custom.append(node("small", "按百分比填写，合计须为 100%。"), inputGrid, totalText);
  custom.addEventListener("input", updateTotal);
  mode.onchange = () => {
    fixed.hidden = mode.value !== "fixed";
    preview.hidden = mode.value !== "preset";
    custom.hidden = mode.value !== "custom";
    if (mode.value === "custom") updateTotal();
  };
  editor.append(node("legend", title), labeled("抽取方式", mode), fixed, preview, custom);
  mode.onchange();

  return {
    editor,
    validate(data) {
      if (data?.mode === "preset") return;
      if (data?.mode === "fixed" && choices.some(item => item.id === data.choice)) return;
      if (data?.mode === "custom" && data.weights &&
          Object.keys(data.weights).length === inputs.length &&
          inputs.every(([id]) => Number.isFinite(data.weights[id])) && isValid(data.weights)) return;
      throw Error(title + "设置与本机选项不匹配，或概率合计不为 100%。");
    },
    apply(data) {
      mode.value = data.mode;
      if (data.mode === "fixed") choice.value = data.choice;
      if (data.mode === "custom") {
        for (const [id, input] of inputs) input.value = data.weights[id];
      }
      mode.onchange();
    },
    read() {
      if (mode.value === "fixed") return {mode: "fixed", choice: choice.value};
      if (mode.value === "preset") return {mode: "preset"};
      const weights = values();
      if (!isValid(weights)) throw new Error(title + "的自定义概率须在 0%–100% 之间，合计为 100%。");
      return {mode: "custom", weights};
    },
  };
}

function setup({roles, packs, battle_modes: strategies, battle_presets: presets}) {
  const kits = [...packs.filter(pack => pack.id !== "none"), packs.find(pack => pack.id === "none")];
  const names = entries => new Map(entries.map(entry => [entry.id, entry.name]));
  roleNames = names(roles);
  kitNames = names(kits);
  strategyNames = names(strategies);
  const seats = [];
  for (let index = 1; index <= 4; index++) {
    const label = "Bot " + index;
    seats.push({id: String(index - 1), name: label});
    const card = node("fieldset", undefined, "battle-bot-card");
    const strategy = options(node("select"), strategies);
    const detail = node("small", undefined, "battle-strategy-detail");
    strategy.onchange = () => { detail.textContent = strategies.find(entry => entry.id === strategy.value).detail; };
    strategy.onchange();
    const role = distributionEditor("角色", roles, presets.role);
    const kit = distributionEditor("仪器组", kits, presets.kit);
    card.append(node("legend", label), labeled("竞价策略", strategy), detail, role.editor, kit.editor);
    get("battle-bots").append(card);
    seatEditors.push({strategy, role, kit});
    bots.push(() => {
      try {
        return {strategy: strategy.value, role: role.read(), kit: kit.read()};
      } catch (error) {
        throw new Error(label + " 的" + error.message);
      }
    });
  }
  options(get("battle-seat"), seats);
  options(get("battle-filter-role"), [{id: "", name: "全部角色"}, ...roles]);
  options(get("battle-filter-kit"), [{id: "", name: "全部仪器组"}, ...kits]);
}

const matchesInput = get("battle-matches");

function readConfig() {
  const matches = matchesInput.valueAsNumber;
  const seedInput = get("battle-seed");
  const seed = seedInput.valueAsNumber;
  if (!Number.isSafeInteger(matches) || matches < 1) throw new Error("对局数须为正整数。");
  if (seedInput.validity.badInput || (seedInput.value && (!Number.isInteger(seed) || seed < 0 || seed > 4294967295))) {
    throw new Error("随机种子须为 0 至 4,294,967,295 的整数。");
  }
  return {matches, seed: seedInput.value ? seed : null, bots: bots.map(read => read()),
    save_report: get("battle-save-report").checked};
}

function statsTable(target, label, rows) {
  if (!rows.length) {
    target.replaceChildren(node("p", "这个分组没有对局样本。", "muted battle-no-samples"));
    return;
  }
  const scroll = node("div", undefined, "battle-table-scroll");
  scroll.tabIndex = 0;
  scroll.setAttribute("role", "region");
  scroll.setAttribute("aria-label", label);
  const table = node("table", undefined, "battle-table");
  const headings = table.createTHead().insertRow();
  for (const name of [label, "样本局数", "局均净收益", "拍得率", "盈利率", "局均仪器费"]) {
    const header = node("th", name);
    header.scope = "col";
    headings.append(header);
  }
  const body = table.createTBody();
  for (const [name, stats] of rows) {
    const row = body.insertRow();
    const header = node("th", name);
    header.scope = "row";
    const avgNet = node("td", number.format(stats.net / stats.games));
    avgNet.dataset.sign = Math.sign(stats.net);
    row.append(header, node("td", number.format(stats.games)), avgNet, node("td", percent.format(stats.wins / stats.games)),
      node("td", percent.format(stats.profitable / stats.games)), node("td", number.format(stats.fees / stats.games)));
  }
  scroll.append(table);
  target.replaceChildren(scroll);
}

function renderGroups() {
  if (!report) return;
  const rows = report.bots[Number(get("battle-seat").value)][group];
  const combo = group === "by_combo";
  get("battle-filters").hidden = !combo;
  const roleFilter = get("battle-filter-role").value;
  const kitFilter = get("battle-filter-kit").value;
  const groups = rows.filter(row => !combo || ((!roleFilter || row.role === roleFilter)
    && (!kitFilter || row.kit === kitFilter)));
  const label = {by_role: "角色", by_kit: "仪器组", by_combo: "角色与仪器组"}[group];
  statsTable(get("battle-groups"), label, groups.map(row => [
    [roleNames.get(row.role), kitNames.get(row.kit)].filter(Boolean).join(" · "), row,
  ]));
}

function renderReport(snapshot) {
  report = snapshot.report;
  get("battle-summary").textContent = [
    "已完成 " + number.format(report.completed) + " 局",
    "成交 " + number.format(report.sold) + " 局",
    "局均 " + number.format(report.rounds / report.completed) + " 轮",
    "种子 " + snapshot.seed,
  ].join(" · ");
  statsTable(get("battle-overview"), "席位", report.bots.map((bot, index) => [
    "Bot " + (index + 1) + " · " + strategyNames.get(bot.strategy), bot.overall,
  ]));
  renderGroups();
  get("battle-report").hidden = false;
}

bindTestSettings("4 Bot 对战", readConfig, config => {
  const {matches, seed, bots: seats, save_report} = config;
  if (!Number.isSafeInteger(matches) || matches < 1 ||
      (seed !== null && (!Number.isInteger(seed) || seed < 0 || seed > 4294967295)) ||
      typeof save_report !== "boolean" || !Array.isArray(seats) || seats.length !== 4) {
    throw Error("请检查对局数、种子、报告选项和四个席位。");
  }
  const missing = seats.filter(seat => !strategyNames.has(seat?.strategy));
  if (missing.length) throw Error("本机缺少策略 " + missing.map(seat => seat?.strategy).join("、"));
  seats.forEach((seat, i) => {
    seatEditors[i].role.validate(seat.role);
    seatEditors[i].kit.validate(seat.kit);
  });
  matchesInput.value = matches;
  get("battle-seed").value = seed ?? "";
  get("battle-save-report").checked = save_report;
  seats.forEach((seat, i) => {
    const {strategy, role, kit} = seatEditors[i];
    strategy.value = seat.strategy;
    strategy.onchange();
    role.apply(seat.role);
    kit.apply(seat.kit);
  });
  message();
});

function setBusy(busy) {
  get("battle-config").disabled = busy;
  get("battle-start").disabled = busy;
  get("battle-cancel").hidden = !busy || jobId === null;
}

function remember(id) {
  try {
    if (id) sessionStorage.setItem(sessionKey, id);
    else sessionStorage.removeItem(sessionKey);
  } catch {
    // The current page can still follow the job when browser storage is disabled.
  }
}

function renderJob(snapshot) {
  const {status, completed, matches, engine, elapsed} = snapshot;
  const download = get("battle-download");
  download.hidden = !snapshot.report_ready;
  if (snapshot.report_ready) download.href = apiPath + "/" + encodeURIComponent(jobId) + "/report";
  setBusy(status === "running");
  get("battle-progress").hidden = false;
  get("battle-meter").max = matches;
  get("battle-meter").value = completed;
  const labels = {running: "对战中", complete: "对战完成", cancelled: "已停止", failed: "对战中断"};
  const engines = {cpp: "C++ 引擎", python: "Python 引擎"};
  const speed = completed > 0 && elapsed > 0 ? number.format(Math.round(completed / elapsed)) + " 局/秒" : "";
  get("battle-status").textContent = [labels[status], number.format(completed) + " / " + number.format(matches) + " 局",
    engines[engine] || (status === "running" ? "正在准备引擎" : ""), speed].filter(Boolean).join(" · ");
  if (status === "failed") message("对战执行失败，请重试。");
  if (snapshot.report?.completed) renderReport(snapshot);
}

async function pollJob() {
  const id = jobId;
  try {
    const snapshot = await api(apiPath + "/" + encodeURIComponent(id));
    if (jobId !== id) return;
    renderJob(snapshot);
    if (snapshot.status !== "running") return;
  } catch (error) {
    if (jobId !== id) return;
    if (error.status === 404) {
      remember(null);
      jobId = null;
      get("battle-progress").hidden = true;
      setBusy(false);
      message(error.message);
      return;
    }
    get("battle-status").textContent = "连接中断，正在尝试重新连接。";
  }
  setTimeout(pollJob, 650);
}

get("battle-form").onsubmit = async event => {
  event.preventDefault();
  if (get("battle-start").disabled) return;
  message();
  try {
    const config = readConfig();
    setBusy(true);
    get("battle-cancel").hidden = true;
    const snapshot = await api(apiPath, config);
    jobId = snapshot.id;
    remember(jobId);
    get("battle-cancel").disabled = false;
    get("battle-report").hidden = true;
    renderJob(snapshot);
    if (snapshot.status === "running") pollJob();
  } catch (error) {
    setBusy(false);
    message(error.message);
  }
};

get("battle-cancel").onclick = async () => {
  const id = jobId;
  get("battle-cancel").disabled = true;
  try {
    await api(apiPath + "/" + encodeURIComponent(id) + "/cancel", {});
  } catch (error) {
    if (id === jobId) {
      get("battle-cancel").disabled = false;
      message(error.message);
    }
  }
};

get("battle-group-tabs").onclick = event => {
  const selected = event.target.closest("button[data-group]");
  if (!selected) return;
  group = selected.dataset.group;
  for (const button of get("battle-group-tabs").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button === selected));
  }
  renderGroups();
};
for (const id of ["battle-seat", "battle-filter-role", "battle-filter-kit"]) get(id).onchange = renderGroups;

api("/api/options").then(data => {
  setup(data);
  try {
    jobId = sessionStorage.getItem(sessionKey);
  } catch {
    jobId = null;
  }
  setBusy(Boolean(jobId));
  if (jobId) pollJob();
}).catch(error => message(error.message));
