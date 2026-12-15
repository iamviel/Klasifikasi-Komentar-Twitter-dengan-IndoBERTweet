export const names = {Anger: "Marah", Fear: "Takut", Joy: "Senang", Love: "Cinta", Neutral: "Netral", Sad: "Sedih"};
export const labels = Object.keys(names);
export function textRecords(value) {
  const records = [];
  value.split(/\r\n|\n|\r/).forEach((text, index) => {
    if (text.trim()) records.push({line: index + 1, values: [text]});
  });
  return records;
}

export function summarize(rows) {
  const counts = Object.fromEntries(labels.map(key => [key, 0]));
  let classified = 0;
  for (const {prediction} of rows) {
    if (prediction.label) {
      counts[prediction.label] += 1;
      classified += 1;
    }
  }
  return {counts, classified, skipped: rows.length - classified};
}

export function selectRows(rows, filter, sort) {
  const filtered = rows.filter(({prediction}) => filter === "all" ||
    (filter === "skipped" ? Boolean(prediction.error) : prediction.label === filter));
  if (sort === "confidence") filtered.sort((a, b) => (a.prediction.score ?? Infinity) - (b.prediction.score ?? Infinity) || a.no - b.no);
  return filtered;
}

export function csvResult(run) {
  const additions = ["baris_sumber", "prediksi", "keyakinan_model", "emosi_kedua", "selisih_poin_persentase", ...labels.map(key => "skor_" + key.toLowerCase()),
    "token_digunakan", "teks_dipotong", "status_klasifikasi", "eksperimen", "seed", "epoch_checkpoint"];
  const taken = new Set(run.columns.map(name => name.toLowerCase()));
  const headers = additions.map(name => {
    let unique = name;
    while (taken.has(unique.toLowerCase())) unique += "_model";
    taken.add(unique.toLowerCase());
    return unique;
  });
  function field(value) {
    let text = String(value ?? "");
    if (/^\s*[=+@-]|^[\t\r\n]/.test(text)) text = "'" + text;
    return '"' + text.replaceAll('"', '""') + '"';
  }
  const lines = [[...run.columns, ...headers].map(field).join(",")];
  for (const {line, values, prediction: p} of run.rows) {
    const scores = Object.fromEntries((p.scores ?? []).map(s => [s.label, s.score]));
    const marginPoints = p.margin == null ? "" : p.margin * 100;
    const row = [...values, line, p.label, p.score, p.runner_up?.label, marginPoints, ...labels.map(key => scores[key]),
      p.used_tokens, p.label ? (p.truncated ? "ya" : "tidak") : "", p.error ?? "selesai", run.model.experiment, run.model.seed, run.model.checkpoint_epoch];
    lines.push(row.map(field).join(","));
  }
  return "\uFEFF" + lines.join("\r\n") + "\r\n";
}
