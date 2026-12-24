"use strict";

function serializeSettings(kind, config) {
  return JSON.stringify({kind, version: 1, config}, null, 2);
}

function bindTestSettings(kind, read, apply) {
  const picker = document.getElementById("settings-file");
  const status = document.getElementById("settings-status");
  const load = document.getElementById("settings-load");
  const save = document.getElementById("settings-save");
  load.onclick = () => picker.click();
  save.onclick = () => {
    try {
      const settings = serializeSettings(kind, read());
      const file = new Blob([settings], {type: "application/json"});
      const link = document.createElement("a");
      link.href = URL.createObjectURL(file);
      link.download = kind + "-测试设置.json";
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 3000);
      status.textContent = "已导出当前设置。";
    } catch (error) {
      status.textContent = error.message;
    }
  };
  picker.onchange = async () => {
    const file = picker.files[0];
    if (!file) return;
    picker.value = "";
    try {
      const data = JSON.parse((await file.text()).replace(/^\uFEFF/, ""));
      if (load.matches(":disabled")) throw Error("请先结束当前测试再导入。");
      if (data?.version !== 1 || data.kind !== kind || !data.config) {
        throw Error("请选择本页面导出的测试设置文件。");
      }
      apply(data.config);
      status.textContent = "已导入设置，请核对后开始测试。";
    } catch (error) {
      status.textContent = error instanceof SyntaxError ? "文件不是有效的 JSON。" : error.message;
    }
  };
}
