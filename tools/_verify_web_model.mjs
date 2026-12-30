// Node 对拍：验证浏览器端推理（tools/web_model.js）与 Python 模型输出一致。
// 用法：node tools/_verify_web_model.mjs
import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const web = JSON.parse(fs.readFileSync(path.join(root, "reports/tables/web_model.json"), "utf-8"));
const check = JSON.parse(fs.readFileSync(path.join(root, "reports/tables/web_model_check.json"), "utf-8"));
const mod = await import("./web_model.js");
const { predict } = mod.default || mod;

let maxDiff = 0;
const base = predict(web, check.base_raw || {});
maxDiff = Math.max(maxDiff, Math.abs(base - check.base_prob));
check.rows.forEach((r, i) => {
  const p = predict(web, r.raw);
  const d = Math.abs(p - r.py_prob);
  maxDiff = Math.max(maxDiff, d);
  console.log(`row ${i}: js=${p.toFixed(8)} py=${r.py_prob.toFixed(8)} diff=${d.toExponential(3)}`);
});
console.log(`base: js=${base.toFixed(8)} py=${check.base_prob.toFixed(8)}`);
console.log(`max |diff| = ${maxDiff.toExponential(3)}`);
if (maxDiff > 1e-6) {
  console.error("FAIL: JS 与 Python 推理不一致");
  process.exit(1);
}
// 测试台 30 条真实样本：JS 推理 vs Python 概率
const tbPath = path.join(root, "reports/tables/web_test_cases.json");
if (fs.existsSync(tbPath)) {
  const tb = JSON.parse(fs.readFileSync(tbPath, "utf-8"));
  let tbMax = 0;
  tb.cases.forEach((c, i) => {
    const p = predict(web, c.raw);
    const d = Math.abs(p - c.py_prob);
    tbMax = Math.max(tbMax, d);
    if (d > 1e-6) console.log(`case ${i} (y=${c.y}): js=${p.toFixed(8)} py=${c.py_prob.toFixed(8)} diff=${d.toExponential(3)}`);
  });
  console.log(`test bench: ${tb.n} cases (pos=${tb.n_pos}, neg=${tb.n_neg}) max |diff| = ${tbMax.toExponential(3)}`);
  if (tbMax > 1e-6) {
    console.error("FAIL: 测试台样本 JS 与 Python 推理不一致");
    process.exit(1);
  }
}
console.log("OK: JS 推理与 Python 模型一致");
