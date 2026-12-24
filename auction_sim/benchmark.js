"use strict";
const $ = id => document.getElementById(id);
const statuses = {idle:"等待开赛",running:"对战中",pausing:"正在暂停",paused:"已暂停",stopping:"正在结算",stopped:"已终止",completed:"已完成",failed:"评测失败"};
const metrics = [
  ["score","综合分"],["mean","局均净收益"],["winRate","拍得率"],
  ["profitRate","盈利率"],["n","出场局数"],["spread","对手标准差"],["sd","收益标准差"],
  ["tail","最差 5% 均值≈"],["net","累计净收益"],["wins","拍得局数"],["winMean","拍得局均收益"],
  ["lossOnWin","拍得后亏损率"],["fees","局均费用"],["rounds","平均轮数"],["avgBid","局均报价"],
  ["overRate","溢价率"],["overpay","平均溢价额"],["passRate","弃权率"]
];
const fmt = (x,digits=0) => x.toLocaleString("zh-CN",{maximumFractionDigits:digits});
const percent = new Intl.NumberFormat("zh-CN",{style:"percent",maximumFractionDigits:2});
let state = {status:"idle",done:0,rows:[]};
let models = [], pending = false;
const boxes = () => Array.from($("models").querySelectorAll("input"));
const selected = () => boxes().filter(el=>el.checked).map(el=>el.value);
const busy = () => ["running","paused","pausing","stopping"].includes(state.status);
const wan = () => Math.round($("games").valueAsNumber*10000);
const modeName = mode => mode==="all" ? "全组合轮座" : "完全随机";

async function request(route, data) {
  const res = await fetch("/api/arena/"+route, data ? {
    method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(data)
  } : {cache:"no-store"});
  const value = await res.json();
  if (!res.ok || value.error && !value.status) throw Error(value.error || "请求失败");
  return value;
}

function choose(predicate) {
  for(const el of boxes()) el.checked=predicate(el);
  estimate();
}

function filterModels(){
  const query=$("query").value.trim().toLowerCase();
  for(const el of boxes()) el.parentNode.hidden=!el.dataset.search.includes(query);
  for(const group of $("models").children){
    group.hidden=!group.querySelector("label:not([hidden])");
    if(query) group.open=true;
  }
}

function catalog(){
  const groups=new Map();
  $("models").replaceChildren();
  for(const model of models){
    if(!groups.has(model.group)){
      const group=document.createElement("details");
      group.open=true;
      group.append(document.createElement("summary"));
      groups.set(model.group,group);
      $("models").append(group);
    }
    const group=groups.get(model.group);
    const label=document.createElement("label");
    label.className="item";
    const box=document.createElement("input");
    box.type="checkbox";
    box.value=model.id;
    box.dataset.group=model.group;
    box.dataset.search=[model.id,model.group,model.name].join(" ").toLowerCase();
    box.checked=(state.config?.roster.includes(model.id) ?? model.group==="组员模型");
    label.append(box,model.name);
    group.append(label);
    group.firstChild.textContent=model.group+" · "+(group.childElementCount-1);
  }
  filterModels();
}

function estimate(){
  const n=selected().length, games=wan(), groups=n*(n-1)*(n-2)*(n-3)/24;
  const all=$("mode").value==="all";
  const per=groups ? 4*Math.floor(games/(4*groups)) : 0;
  $("count").textContent="已选 "+n+" / "+models.length;
  $("estimate").textContent=n<4 ? "至少选择四个 Bot。" :
    !$("games").validity.valid ? "请输入整数局数，最少 0.0001 万局。" :
    all ? (per ? fmt(groups)+" 组 × "+fmt(per)+" 局，实际 "+fmt(groups*per)+" 局。"
               : "预算不足，至少需要 "+fmt(4*groups)+" 局。") :
    "共 "+fmt(games)+" 局，每个 Bot 预计出场 "+fmt(games*4/n,1)+" 局。";
  $("seed").disabled=$("source").value==="random";
  $("start").disabled=!models.length || n<4 || (all && !per);
}

function describe(s){
  const c=s.config;
  return [statuses[s.status],modeName(c.mode),c.roster.length+" 个模型",
          fmt(s.done)+" / "+fmt(c.totalGames)+" 局",(c.randomSeed?"系统随机":"指定")+"种子 "+c.seed].join("　·　");
}

function detail(row){
  $("subject").textContent=row.name+" · 同桌局均净收益";
  $("pairs").replaceChildren();
  for(const [id,mean] of Object.entries(row.opponents).sort((a,b)=>b[1]-a[1])){
    const p=document.createElement("p");
    p.textContent=state.names[id]+"　"+fmt(mean,2);
    $("pairs").append(p);
  }
  $("detail").showModal();
}

const metricNames = new Map(metrics);
const switches = new Map();
const defaultView = {key:"score",direction:"desc",visible:[...metricNames.keys()]};

function viewSettings(){
  const visible=metrics.filter(([key])=>switches.get(key).checked).map(([key])=>key);
  return {key:$("sort-key").value,direction:$("direction").value,visible};
}

function applyView(view=defaultView){
  if(!metricNames.has(view?.key) || !["asc","desc"].includes(view.direction) ||
     !Array.isArray(view.visible) || view.visible.some(key=>!metricNames.has(key))){
    throw Error("排名依据、方向或统计项无效。");
  }
  $("sort-key").value=view.key;
  $("direction").value=view.direction;
  for(const [key,box] of switches){
    box.disabled=key===view.key;
    box.checked=box.disabled || view.visible.includes(key);
  }
  drawTable();
}

function setupView(){
  for(const [key,title] of metrics){
    $("sort-key").add(new Option(title,key));
    const label=document.createElement("label");
    const box=document.createElement("input");
    box.type="checkbox";
    box.onchange=drawTable;
    switches.set(key,box);
    label.append(box,title);
    $("metrics").append(label);
  }
  $("sort-key").onchange=()=>applyView(viewSettings());
  $("direction").onchange=drawTable;
  applyView();
}

function visibleColumns(){
  return [["name","参赛编号 / 模型名称"],["rank","排名"],...metrics.filter(([key])=>switches.get(key).checked)];
}

function rankedRows(){
  const {key,direction}=viewSettings();
  const factor=direction==="asc"?1:-1;
  return [...state.rows].sort((a,b)=>{
    const played=Number(Boolean(b.n))-Number(Boolean(a.n));
    const difference=a.n && b.n ? factor*(a[key]-b[key]) : 0;
    return played || difference || (a.id<b.id?-1:a.id>b.id?1:0);
  }).map((row,i)=>({...row,rank:row.n?i+1:null}));
}

function identity(row){
  return row.id===row.name ? row.name : row.id+" / "+row.name;
}

function sortDescription(){
  return metricNames.get($("sort-key").value)+" · "+$("direction").selectedOptions[0].text;
}

function timing(s){
  if(s.elapsed==null || !s.config) return "";
  return "有效用时 "+s.elapsed.toFixed(2)+" 秒　平均 "+fmt(s.gamesPerSecond,2)+" 局/秒";
}

function display(row,key){
  if(key==="name") return identity(row);
  if(row[key]==null || (!row.n && !["name","id","n"].includes(key))) return "—";
  if(typeof row[key]==="string") return row[key];
  return key.endsWith("Rate") || key==="lossOnWin" ? percent.format(row[key]) : fmt(row[key],2);
}

let packaging=false;

function draw(){
  const active=busy();
  $("status").textContent=state.config ? describe(state)+(state.status==="running" && !state.done?"　·　正在准备首批对局":"") : "勾选参赛模型并开始评测，首批结算后显示实时榜单。";
  $("progress").max=state.config?.totalGames || 1;
  $("progress").value=state.done;
  $("fields").disabled=active;
  $("settings-load").disabled=active || !models.length;
  $("settings-save").disabled=!models.length;
  for(const el of [...boxes(),$("all"),$("clear"),$("preset")]) el.disabled=active;
  $("start").hidden=!models.length || active;
  $("pause").hidden=state.status!=="running";
  $("resume").hidden=state.status!=="paused";
  $("stop").hidden=!["running","paused","pausing"].includes(state.status);
  for(const id of ["csv","json","svg"]) $(id).disabled=active || !state.config || (id==="svg" && !state.rows.length);
  $("zip").disabled=packaging || $("svg").disabled;
  if(state.error) $("error").textContent=state.error;
  estimate();
  $("timing").textContent=timing(state);
  drawTable();
}

function drawTable(){
  const columns=visibleColumns();
  const table=document.createElement("table");
  const header=table.createTHead().insertRow();
  for(const [key,label] of columns){
    const th=document.createElement("th");
    const sorting=key===$("sort-key").value;
    const asc=$("direction").value==="asc";
    th.textContent=label+(sorting?(asc?" ↑":" ↓"):"");
    if(sorting) th.setAttribute("aria-sort",asc?"ascending":"descending");
    header.append(th);
  }
  const body=table.createTBody();
  for(const row of rankedRows()){
    const tr=body.insertRow();
    for(const [key] of columns){
      const cell=tr.insertCell();
      if(key===$("sort-key").value) cell.className="ranked";
      if(key==="name"){
        const button=document.createElement("button");
        button.textContent=row.name;
        if(row.id!==row.name){
          const id=document.createElement("small");
          id.textContent=row.id;
          button.append(id);
        }
        button.onclick=()=>detail(row);
        cell.append(button);
      }else cell.textContent=display(row,key);
    }
  }
  $("table").replaceChildren(table);
}

async function refresh(action){
  if(pending){
    if(action) setTimeout(()=>refresh(action),120);
    return;
  }
  pending=true;
  try{
    const payload=action==="start" ? {action,...currentSettings()} : action ? {action} : null;
    const next=await request("benchmark",payload);
    $("timing").textContent=timing(next);
    const changed=next.started!==state.started;
    if(!action && !changed && state.status===next.status && state.done===next.done && !$("error").textContent) return;
    state=next;
    if(changed && state.config){
      $("games").value=state.config.budget/10000;
      $("seed").value=state.config.seed;
      $("mode").value=state.config.mode;
      $("source").value=state.config.randomSeed?"random":"fixed";
      catalog();
    }
    $("error").textContent="";
    draw();
  }catch(err){$("error").textContent=err.message}
  finally{pending=false}
}

function download(type,content,mime,snapshot=state){
  const link=document.createElement("a");
  link.href=URL.createObjectURL(new Blob([content],{type:mime}));
  link.download="暗拍排行榜-"+snapshot.status+"-"+snapshot.config.seed+"-"+snapshot.done+"局."+type;
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),3000);
}
function csv(){
  const fields=[...visibleColumns(),["sort","排名方式"],["elapsed","有效用时（秒）"],["gamesPerSecond","平均局数/秒"],["status","状态"],["mode","赛程"],["seed","实际种子"],["done","结算局数"],["fingerprint","模型摘要"]];
  const lines=[fields.map(x=>x[1])];
  for(const row of state.rows.length?rankedRows():state.config.roster.map(id=>({id,name:state.names[id]}))){
    const record={...row,name:identity(row),sort:sortDescription(),elapsed:state.elapsed,
                  gamesPerSecond:state.gamesPerSecond,status:statuses[state.status],mode:modeName(state.config.mode),seed:state.config.seed,
                  done:state.done,fingerprint:state.hashes?.[row.id]};
    lines.push(fields.map(([key])=>record[key]??""));
  }
  function quote(x){
    const v=typeof x==="string" && /^[=+@\-\t\r]/.test(x) ? "'"+x : String(x);
    return '"'+v.replaceAll('"','""')+'"';
  }
  return "\uFEFF"+lines.map(line=>line.map(quote).join(",")).join("\r\n");
}

function poster(){
  const columns=visibleColumns();
  const rows=rankedRows();
  const height=232+rows.length*54;
  const width=Math.max(1600,700+(columns.length-2)*205);
  const parts=['<svg xmlns="http://www.w3.org/2000/svg" width="'+width+'" height="'+height+'" font-family="Microsoft YaHei, sans-serif">',
    '<rect width="100%" height="100%" fill="#ffffff"/>','<rect width="100%" height="126" fill="#112d40"/>'];
  function label(x,y,value,size=22,color="#182e3d",anchor="end",bold=false){
    const safe=String(value).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
    parts.push(`<text x="${x}" y="${y}" fill="${color}" font-size="${size}" text-anchor="${anchor}" font-weight="${bold?700:400}">${safe}</text>`);
  }
  label(34,55,"四人暗拍排行榜",36,"white","start",true);
  label(34,100,describe(state),22,"#bce6e0","start");
  label(width-34,55,timing(state),21,"white");
  label(width-34,100,sortDescription(),21,"#bce6e0");
  const spacing=(width-700)/(columns.length-2);
  function line(values,y,heading){
    values.forEach((value,i)=>{
      const x=i===0?34:i===1?660:660+(i-1)*spacing;
      const units=Array.from(value).reduce((sum,ch)=>sum+(ch.charCodeAt(0)>127?1:.62),0);
      const size=Math.min(22,(i===0?525:180)/Math.max(1,units));
      const sorted=columns[i][0]===$("sort-key").value;
      label(x,y,value,size,heading?"#476175":sorted?"#006e64":"#182e3d",i===0?"start":"end",sorted||heading);
    });
  }
  line(columns.map(([,title])=>title),165,true);
  rows.forEach((row,i)=>{
    const y=180+i*54;
    const color=i===0?"#fff1ca":i%2?"#edf4f8":"#ffffff";
    parts.push('<rect y="'+y+'" width="100%" height="54" fill="'+color+'"/>');
    line(columns.map(([key])=>display(row,key)),y+36,false);
  });
  const note=switches.get("score").checked?"综合分 = 局均净收益 − 0.5 × 对手标准差　｜　":"";
  label(34,height-17,note+"统计覆盖已结算对局",19,"#476175","start");
  return parts.join("")+"</svg>";
}

function currentSettings(){
  const ids=selected().sort();
  const mode=$("mode").value;
  const games=wan();
  const seed=$("source").value==="random" ? null : $("seed").valueAsNumber;
  return {ids,mode,games,seed,view:viewSettings()};
}

function validateSettings({ids,mode,games,seed}){
  if(!Array.isArray(ids) || ids.length<4 || ids.some(id=>typeof id!=="string") || new Set(ids).size!==ids.length)
    throw Error("请至少选择四个不同的模型。");
  const available=new Set(models.map(model=>model.id));
  const missing=ids.filter(id=>!available.has(id));
  if(missing.length) throw Error("本机缺少模型 "+missing.join("、"));
  if(!["random","all"].includes(mode) || !Number.isInteger(games) || games<1 || games>1e9 ||
     (seed!==null && (!Number.isInteger(seed) || seed<0 || seed>1e9)))
    throw Error("请检查赛程、对战预算和种子。");
  const n=ids.length;
  if(mode==="all" && games<n*(n-1)*(n-2)*(n-3)/6) throw Error("预算不足以完成全组合轮座。");
}

bindTestSettings("本地排行榜", ()=>{
  if(!$("form").checkValidity()) throw Error("请检查对战预算和种子。");
  const config=currentSettings();
  validateSettings(config);
  return config;
}, config=>{
  validateSettings(config);
  applyView(config.view);
  $("games").value=config.games/10000;
  $("mode").value=config.mode;
  $("source").value=config.seed===null?"random":"fixed";
  $("seed").value=config.seed??42;
  $("query").value="";
  filterModels();
  choose(el=>config.ids.includes(el.value));
  $("error").textContent="";
});

$("form").onsubmit=event=>{event.preventDefault();refresh("start")};
for(const action of ["pause","resume","stop"]) $(action).onclick=()=>refresh(action);
$("models").onchange=estimate;
$("fields").oninput=estimate;
$("query").oninput=filterModels;
$("preset").onclick=()=>choose(el=>el.dataset.group==="组员模型");
$("all").onclick=()=>choose(el=>el.checked||!el.parentNode.hidden);
$("clear").onclick=()=>choose(()=>false);
$("close").onclick=()=>$("detail").close();
function rankingJson(){
  const view=viewSettings();
  const rows=rankedRows().map(({id,name,rank,...stats})=>({
    id,name,rank,...Object.fromEntries(view.visible.map(key=>[key,stats[key]]))
  }));
  const result={...state,config:{...state.config,view},rows};
  return JSON.stringify(result,null,2);
}

$("csv").onclick=()=>download("csv",csv(),"text/csv;charset=utf-8");
$("json").onclick=()=>download("json",rankingJson(),"application/json");
$("svg").onclick=()=>download("svg",poster(),"image/svg+xml;charset=utf-8");
$("zip").onclick=async ()=>{
  const snapshot=state;
  const {roster,mode,budget,seed}=snapshot.config;
  packaging=true;
  $("zip").disabled=true;
  $("zip-error").textContent="";
  try{
    const settings=serializeSettings("本地排行榜",{
      ids:roster,mode,games:budget,seed,view:viewSettings()
    });
    const response=await fetch("/api/arena/benchmark-zip",{
      method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({csv:csv(),json:rankingJson(),svg:poster(),settings})
    });
    if(!response.ok) throw Error((await response.json()).error || "打包失败");
    download("zip",await response.blob(),"application/zip",snapshot);
  }catch(error){
    $("zip-error").textContent="导出 ZIP 失败，请重试。"+error.message;
  }finally{
    packaging=false;
    $("zip").disabled=$("svg").disabled;
  }
};
async function init(){
  setupView();
  draw();
  try{
    models=(await request("catalog")).models;
    catalog();
    draw();
    await refresh();
    setInterval(()=>{if(!pending) refresh()},1500);
  }catch(err){$("error").textContent=err.message}
}
init();
