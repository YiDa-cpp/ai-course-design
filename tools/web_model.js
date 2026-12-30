/* 真实 XGBoost 最终模型离线推理（与 src/feature_engineering.py、src/ensemble.py 同逻辑）。
 * 用法：predict(MODEL, {x_001: 1.0, ...})，缺失字段自动取训练集中位数；数值可为 null 表示缺失。
 * 浏览器与 Node（tools/_verify_web_model.mjs）共用同一份实现，保证展示页推理与 Python 模型一致。 */
(function (global) {
  function isNum(v) {
    return v !== null && v !== undefined && typeof v === "number" && !Number.isNaN(v);
  }

  function buildFeatures(M, rawInput) {
    const raw = {};
    for (const c of M.raw_columns) {
      raw[c] = c in rawInput ? rawInput[c] : M.raw_medians[c];
    }
    const fe = {};
    let miss = 0;
    for (const c of M.raw_columns) if (!isNum(raw[c])) miss++;
    fe.fe_missing_cnt = miss;

    for (const [name, cols] of M.fe.sums) {
      let s = 0, cnt = 0;
      for (const c of cols) {
        const v = raw[c];
        if (isNum(v)) { s += v; cnt++; }
      }
      fe[name] = cnt > 0 ? s : null;
    }
    if (isNum(fe.fe_bank_cards_total)) {
      let mx = null;
      for (const c of M.fe.banks) {
        const v = raw[c];
        if (isNum(v)) mx = mx === null ? v : Math.max(mx, v);
      }
      fe.fe_bank_card_conc = mx === null || fe.fe_bank_cards_total === 0 ? null : mx / fe.fe_bank_cards_total;
    } else {
      fe.fe_bank_card_conc = null;
    }

    for (const [name, num, den] of M.fe.ratios) {
      const a = raw[num], b = raw[den];
      fe[name] = isNum(a) && isNum(b) && b !== 0 ? a / b : null;
      if (name === "fe_repay_amt_per_success_180") {
        for (const [tname, x, y] of M.fe.trends) {
          fe[tname] = isNum(fe[x]) && isNum(fe[y]) ? fe[x] - fe[y] : null;
        }
      }
    }

    const vals = M.features.map((c) => {
      if (c in raw) return raw[c];
      if (c in fe) return fe[c];
      return null;
    });
    return { raw, fe, vals };
  }

  function evaluate(M, rawInput) {
    const { raw, fe, vals } = buildFeatures(M, rawInput);
    let prob = 0;
    for (const m of M.members) {
      let score = m.base_logit;
      for (const nodes of m.trees) {
        let j = 0;
        for (;;) {
          const nd = nodes[j];
          const f = nd[0];
          if (f < 0) { score += nd[1]; break; }
          const v = vals[f];
          if (!isNum(v)) j = nd[4] ? nd[2] : nd[3];
          else if (nd[5] === 1) j = Math.fround(v) < Math.fround(nd[1]) ? nd[2] : nd[3];
          else j = v <= nd[1] ? nd[2] : nd[3];
        }
      }
      prob += m.weight / (1 + Math.exp(-score));
    }
    return { prob, raw, fe };
  }

  function predict(M, rawInput) {
    return evaluate(M, rawInput).prob;
  }

  global.WebModel = { predict, evaluate, buildFeatures };
  if (typeof module !== "undefined") module.exports = global.WebModel;
})(typeof window !== "undefined" ? window : globalThis);
