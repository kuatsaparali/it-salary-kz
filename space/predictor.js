// Browser version of src/features.py, src/textclean.py and src/predictor.py.
// The rules and the trees come from model.json (src/build_space.py), so nothing is copied by hand.
const decodeHtml = s => { const t = document.createElement("textarea"); t.innerHTML = s; return t.value; };

export function load(model, decode = decodeHtml) {
  const rx = (p, flags = "iu") => new RegExp(p, flags), R = model.rules;
  const levels = R.levels.map(([name, p, first]) => [name, rx(p), rx(first)]);
  const skills = Object.entries(R.skills).map(([k, p]) => [k, rx(p)]);
  const cefr = R.cefr.map(([name, p]) => [name, rx(p, "u")]);
  const money = rx(R.money, "giu"), currency = rx(R.currency, "giu"), space = rx(R.space, "gu");
  const eng = rx(R.english, "giu"), fluent = rx(R.fluent), hybrid = rx(R.hybrid);

  const clean = s => decode(s.replace(/<[^>]+>/g, " ")).replace(space, " ").trim();
  const mask = s => s.replace(money, " [NUM] ").replace(currency, " ");

  function level(title, text) {
    for (const [name, p] of levels) if (p.test(title)) return name;
    const found = levels.slice(2, 5).filter(([, , first]) => first.test(text));
    return found.length === 1 ? found[0][0] : "unknown";
  }
  function english(text) {
    const after = [...text.matchAll(eng)].map(m => [...text.slice(m.index + m[0].length, m.index + m[0].length + 120)].slice(0, 60).join("").toLowerCase());
    if (!after.length) return "none";
    if (fluent.test(text)) return "C";
    return cefr.find(([, p]) => after.some(w => p.test(w)))?.[0] ?? "mentioned";
  }

  function features(v) {
    const text = mask(`${v.title}. ${clean(v.description)}`);
    const f = { role: v.role, city: v.city, experience: v.experience, employment: v.employment, gross: "False", month: model.last_month,
      level: level(v.title, text), english: english(text), format: hybrid.test(text) ? "hybrid" : v.schedule === "remote" ? "remote" : "onsite" };
    f.n_skills = 0;
    for (const [k, p] of skills) f.n_skills += f[`sk_${k}`] = +p.test(text);
    return f;
  }

  // Exact TreeSHAP (Lundberg et al., 2018, algorithm 2), the same values as xgboost pred_contribs.
  function shap([left, right, feature, threshold, cover, value], x, phi) {
    const extend = (path, zero, one, d) => {
      const p = path.map(e => ({ ...e })), l = p.length;
      p.push({ d, zero, one, w: l ? 0 : 1 });
      for (let i = l - 1; i >= 0; i--) { p[i + 1].w += one * p[i].w * (i + 1) / (l + 1); p[i].w = zero * p[i].w * (l - i) / (l + 1); }
      return p;
    };
    const unwind = (path, i) => {
      const p = path.map(e => ({ ...e })), l = p.length - 1, { zero, one } = p[i];
      let next = p[l].w;
      for (let j = l - 1; j >= 0; j--) {
        if (one) { const t = p[j].w; p[j].w = next * (l + 1) / ((j + 1) * one); next = t - p[j].w * zero * (l - j) / (l + 1); }
        else p[j].w = p[j].w * (l + 1) / (zero * (l - j));
      }
      for (let j = i; j < l; j++) { p[j].d = p[j + 1].d; p[j].zero = p[j + 1].zero; p[j].one = p[j + 1].one; }
      p.pop(); return p;
    };
    const walk = (n, path, zero, one, d) => {
      path = extend(path, zero, one, d);
      if (left[n] < 0) {
        for (let i = 1; i < path.length; i++) phi[path[i].d] += unwind(path, i).reduce((s, e) => s + e.w, 0) * (path[i].one - path[i].zero) * value[n];
        return value[n];
      }
      const f = feature[n], hot = x[f] < threshold[n] ? left[n] : right[n], cold = hot === left[n] ? right[n] : left[n];
      const k = path.findIndex((e, i) => i > 0 && e.d === f);
      let iz = 1, io = 1;
      if (k > 0) { iz = path[k].zero; io = path[k].one; path = unwind(path, k); }
      return (walk(hot, path, iz * cover[hot] / cover[n], io, f) * cover[hot] + walk(cold, path, iz * cover[cold] / cover[n], 0, f) * cover[cold]) / cover[n];
    };
    return walk(0, [], 1, 1, -1);   // average output of the tree
  }

  function predict(v) {
    const f = features(v), x = new Float64Array(model.n_onehot + model.numeric.length), owner = [];
    for (const [c, cols] of Object.entries(model.onehot)) {
      for (const j of Object.values(cols)) owner[j] = c;
      if (Object.hasOwn(cols, f[c])) x[cols[f[c]]] = 1;
    }
    model.numeric.forEach((c, i) => { owner[model.n_onehot + i] = c; x[model.n_onehot + i] = f[c]; });
    const phi = new Float64Array(x.length);
    const average = model.trees.reduce((s, t) => s + shap(t, x, phi), model.base);
    const y = phi.reduce((s, p) => s + p, average), [lo, hi] = model.interval_log, effect = {};
    phi.forEach((p, j) => { effect[owner[j]] = (effect[owner[j]] || 0) + p; });
    const pct = p => Math.round((Math.exp(p) - 1) * 1000) / 10, isSkill = k => k.startsWith("sk_");
    const factors = Object.entries(effect).filter(([k]) => !isSkill(k) || f[k]).map(([k, p]) => ({ key: k, value: isSkill(k) ? null : f[k], effect_pct: pct(p) }));
    factors.push({ key: "absent_skills", value: null, effect_pct: pct(Object.entries(effect).reduce((s, [k, p]) => s + (isSkill(k) && !f[k] ? p : 0), 0)) });
    return { salary: Math.exp(y), low: Math.exp(y + lo), high: Math.exp(y + hi), average: Math.exp(average),
      factors: factors.sort((a, b) => Math.abs(b.effect_pct) - Math.abs(a.effect_pct)), skills: Object.keys(f).filter(k => isSkill(k) && f[k]).map(k => k.slice(3)),
      level: f.level, english: f.english, format: f.format };
  }
  return { predict };
}
