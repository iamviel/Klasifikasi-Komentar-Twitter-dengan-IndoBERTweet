import {labels, names, textRecords, summarize, selectRows, csvResult} from "./batch.mjs";

const $ = id => document.getElementById(id);
const number = (value, digits = 0) => value.toLocaleString("id-ID", {minimumFractionDigits: digits, maximumFractionDigits: digits});
const pct = (value, digits = 1) => number(value * 100, digits) + "%";
const pageSize = 25;
let model = null, mode = "text", file = null, imported = null, importRevision = 0, parsing = false, fileError = "";
let busy = false, pending = null, run = null, page = 0, evaluationLoaded = false;
let history = [], historyTotal = 0;

function element(tag, value, className) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  if (className) node.className = className;
  return node;
}

function message(text = "") {
  $("error").textContent = text;
  $("error").hidden = !text;
}

async function request(url, options) {
  let response;
  try { response = await fetch(url, options); }
  catch { throw Error("Server lokal tidak dapat dihubungi. Periksa terminal aplikasi."); }
  const data = await response.json();
  if (!response.ok) throw Error(data.error || "Permintaan tidak dapat diproses.");
  return data;
}

function modelName(info) {
  return info.experiment + " · seed " + info.seed + " · epoch " + info.checkpoint_epoch;
}

async function loadModelInfo() {
  if (!model) model = await request("/api/status");
  $("active-model").textContent = "Data asli · " + modelName(model);
  return model;
}

function bar(key, title, value, description) {
  const row = element("div", undefined, "distribution-row");
  const name = element("span", title, "emotion-name");
  const dot = element("i");
  dot.style.background = "var(--" + key.toLowerCase() + ")";
  dot.setAttribute("aria-hidden", "true");
  name.prepend(dot);
  const track = element("div", undefined, "bar-track");
  track.setAttribute("aria-hidden", "true");
  const fill = element("div", undefined, "bar-fill");
  fill.style.background = dot.style.background;
  fill.style.width = Math.min(100, Math.max(0, value * 100)) + "%";
  track.append(fill);
  row.append(name, track, element("span", description, "bar-value"));
  return row;
}

function renderDistribution(stats) {
  const total = stats?.classified ?? 0;
  $("distribution-total").textContent = number(total) + " terklasifikasi";
  const sorted = [...labels].sort((a, b) => (stats?.counts[b] ?? 0) - (stats?.counts[a] ?? 0));
  $("distribution-bars").replaceChildren(...sorted.map(key => {
    const count = stats?.counts[key] ?? 0, share = total ? count / total : 0;
    return bar(key, names[key], share, total ? number(count) + " · " + pct(share) : "—");
  }));
  const leaders = total ? sorted.filter(key => stats.counts[key] === stats.counts[sorted[0]]) : [];
  $("dominant").textContent = leaders.length ? leaders.map(key => names[key]).join(", ") : "—";
}

function setButtons() {
  const reading = mode === "file" && parsing;
  $("classify-button").disabled = busy || reading;
  $("classify-button").textContent = busy ? "Memproses…" : pending?.done ? "Lanjutkan klasifikasi" : "Klasifikasikan";
  $("clear-input").disabled = busy || !(mode === "text" ? $("text-input").value.length : file);
  $("text-input").readOnly = busy;
  document.querySelectorAll('input[name="mode"], #file-input').forEach(node => { node.disabled = busy; });
  $("prediction-form").setAttribute("aria-busy", String(busy || reading));
}

function edited() {
  pending = null;
  $("progress-box").hidden = true;
  message();
  setButtons();
}

function updateText() {
  const rows = textRecords($("text-input").value).length;
  $("text-count").textContent = number(rows) + " komentar";
  edited();
}

function selectMode(value) {
  mode = value;
  $("text-pane").hidden = mode !== "text";
  $("file-pane").hidden = mode !== "file";
  edited();
  if (mode === "file" && fileError) message(fileError);
}

async function readFile() {
  const revision = ++importRevision;
  imported = null;
  parsing = false;
  fileError = "";
  edited();
  const kind = file?.name.split(".").pop().toLowerCase();
  const tabular = kind === "csv" || kind === "tsv";
  $("file-title").textContent = file?.name || "Pilih atau letakkan file di sini";
  $("file-count").textContent = "";
  if (!file) return;
  parsing = true;
  setButtons();
  try {
    if (!tabular && kind !== "txt") throw Error("Pilih file CSV, TSV, atau TXT.");
    const info = await loadModelInfo();
    if (revision !== importRevision) return;
    if (!file.size) throw Error("File kosong.");
    if (file.size > info.limits.file_bytes) throw Error("Ukuran file maksimum 5 MB.");
    $("file-count").textContent = "Membaca file…";
    const params = new URLSearchParams({format: kind, mode: "comments"});
    const data = await request("/api/import?" + params, {method: "POST", headers: {"Content-Type": "application/octet-stream"}, body: file});
    if (revision !== importRevision) return;
    if (data.columns.length !== 1) throw Error("Gunakan satu kolom yang berisi komentar.");
    imported = data;
    $("file-count").textContent = number(data.records.length) + " komentar";
  } catch (error) {
    if (revision === importRevision) {
      fileError = error.message;
      $("file-count").textContent = "";
      if (mode === "file") message(fileError);
    }
  } finally {
    if (revision === importRevision) { parsing = false; setButtons(); }
  }
}

function createRun(info) {
  const manual = mode === "text";
  if (!manual && !imported) throw Error(fileError || "Pilih file komentar terlebih dahulu.");
  const records = manual ? textRecords($("text-input").value) : imported.records;
  if (!records.length) throw Error("Masukkan setidaknya satu komentar.");
  if (records.length > info.limits.rows) throw Error("Maksimum " + number(info.limits.rows) + " komentar per klasifikasi.");
  const rows = records.map(({line, values}, i) => ({no: i + 1, line, values, text: values[0], prediction: null}));
  return {source: manual ? "Input teks" : file.name, columns: ["Komentar"], rows, model: info, done: 0};
}

async function classify(event) {
  event.preventDefault();
  if (busy || (parsing && mode === "file")) return;
  message(); busy = true; setButtons();
  try {
    const info = await loadModelInfo();
    pending ??= createRun(info);
    const job = pending;
    const progress = $("progress");
    progress.max = job.rows.length;
    $("progress-box").hidden = false;
    while (job.done < job.rows.length) {
      progress.value = job.done;
      $("progress-text").textContent = "Memproses " + number(job.done) + " dari " + number(job.rows.length) + " komentar…";
      const chunk = job.rows.slice(job.done, job.done + info.limits.batch);
      const valid = [];
      for (const row of chunk) {
        if (row.text.length > info.limits.characters && [...row.text].length > info.limits.characters) {
          row.prediction = {error: "Teks melebihi 4.000 karakter."};
        } else valid.push(row);
      }
      if (valid.length) {
        const response = await request("/api/predict-batch", {method: "POST", headers: {"Content-Type": "application/json"},
          body: JSON.stringify({texts: valid.map(row => row.text)})});
        if (response.results.length !== valid.length || response.model.run_tag !== job.model.run_tag) throw Error("Hasil batch tidak sesuai dengan model atau jumlah komentar.");
        valid.forEach((row, i) => { row.prediction = response.results[i]; });
        job.model = response.model;
      }
      job.done += chunk.length;
    }
    run = job; pending = null;
    run.stats = summarize(run.rows);
    renderRun();
    updateHistory(run);
    $("progress-box").hidden = true;
  } catch (error) {
    $("progress-box").hidden = !pending?.done;
    if (pending?.done) $("progress-text").textContent = number(pending.done) + " dari " + number(pending.rows.length) + " baris selesai.";
    message(error.message);
  } finally { busy = false; setButtons(); }
}

function metric(title, value, detail) {
  const card = element("div", undefined, "metric-card");
  card.append(element("p", title), element("strong", value));
  if (detail) card.append(element("small", detail));
  return card;
}

function details(row) {
  const p = row.prediction;
  if (p.error) return;
  $("detail-title").textContent = "Rincian komentar " + number(row.no);
  $("detail-text").textContent = row.text;
  $("detail-label").textContent = p.label_id + " · " + pct(p.score, 2);
  $("detail-runner").textContent = p.runner_up.name + " · " + pct(p.runner_up.score, 2);
  $("detail-margin").textContent = number(p.margin * 100, 2) + " poin";
  $("detail-bars").replaceChildren(...p.scores.map(s => bar(s.label, s.name, s.score, pct(s.score, 2))));
  const truncation = p.truncated ? " Teks dipotong dari " + number(p.token_count) + " menjadi " + p.used_tokens + " token." : "";
  $("detail-note").textContent = "Keyakinan model adalah skor softmax untuk emosi terpilih. Selisih kecil berarti dua emosi mendapat skor yang berdekatan." + truncation;
  $("detail-dialog").showModal();
}

function tag(p) {
  const el = element("span", p.label_id || "Dilewati", "tag");
  if (p.label) {
    el.style.setProperty("--tag-color", "var(--" + p.label.toLowerCase() + ")");
    el.style.setProperty("--tag-ink", "var(--" + p.label.toLowerCase() + "-ink)");
  }
  return el;
}

function renderTable() {
  const selected = selectRows(run.rows, $("result-filter").value, $("result-sort").value);
  const totalPages = Math.max(1, Math.ceil(selected.length / pageSize));
  page = Math.min(page, totalPages - 1);
  const body = $("results-body");
  body.replaceChildren(...selected.slice(page * pageSize, (page + 1) * pageSize).map(row => {
    const p = row.prediction;
    const tr = element("tr");
    const textCell = element("td", undefined, "comment-cell");
    const text = element(p.error ? "span" : "button", row.text || "(kosong)", p.error ? "" : "comment-link");
    if (!p.error) {
      text.type = "button"; text.title = "Lihat skor enam kelas";
      text.addEventListener("click", () => details(row));
    }
    textCell.append(text);
    if (p.error) textCell.append(element("small", p.error, "row-error"));
    tr.append(element("td", number(row.no), "row-number"), textCell);
    const predicted = element("td", undefined, "prediction-cell"); predicted.append(tag(p));
    tr.append(predicted, element("td", p.label ? pct(p.score, 2) : "—", "numeric score-cell"));
    return tr;
  }));
  $("empty-results").hidden = selected.length > 0;
  $("empty-results").textContent = "Tidak ada komentar yang sesuai dengan filter.";
  $("pager").hidden = totalPages < 2;
  $("page-info").textContent = number(page + 1) + " / " + number(totalPages);
  $("previous").disabled = page === 0;
  $("next").disabled = page === totalPages - 1;
}

function renderRun() {
  const s = run.stats;
  const count = number(s.classified) + " terklasifikasi" + (s.skipped ? " · " + number(s.skipped) + " dilewati" : "");
  $("run-caption").textContent = run.source + " · " + count;
  $("exports").hidden = false; $("table-foot").hidden = false; $("result-toolbar").hidden = false;
  const options = [new Option("Semua hasil", "all"), ...labels.map(key => new Option(names[key] + " (" + number(s.counts[key]) + ")", key))];
  if (s.skipped) options.push(new Option("Dilewati (" + number(s.skipped) + ")", "skipped"));
  $("result-filter").replaceChildren(...options);
  $("result-sort").value = "input"; page = 0;
  renderTable(); renderDistribution(s);
}

function updateHistory(job) {
  if (job) {
    historyTotal += job.stats.classified;
    const latest = job.rows.filter(row => row.prediction.label).slice(-20).reverse();
    history = latest.concat(history).slice(0, 20);
  }
  $("history").hidden = history.length === 0;
  $("history-caption").textContent = number(historyTotal) + " terklasifikasi dalam sesi · " + history.length + " komentar terakhir";
  $("history-list").replaceChildren(...history.map(row => {
    const li = element("li"), link = element("button", row.text, "comment-link");
    link.type = "button"; link.addEventListener("click", () => details(row));
    li.append(link, tag(row.prediction)); return li;
  }));
}

function download(format) {
  if (!run) return;
  const csv = format === "csv";
  const content = csv ? csvResult(run) : JSON.stringify({source: run.source, model: run.model, columns: run.columns,
    summary: run.stats, rows: run.rows}, null, 2);
  const url = URL.createObjectURL(new Blob([content], {type: csv ? "text/csv;charset=utf-8" : "application/json"}));
  const link = element("a");
  link.href = url; link.download = "hasil-klasifikasi-" + run.model.experiment + "-seed" + run.model.seed + "." + format;
  document.body.append(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

async function loadEvaluation() {
  if (evaluationLoaded) return;
  $("evaluation-error").hidden = true;
  try {
    const data = await request("/api/evaluation");
    const m = data.model, rows = data.split_rows;
    $("eval-description").textContent = modelName(m) + " · data asli";
    $("test-metrics").replaceChildren(
      metric("Macro F1 validasi", pct(data.validation.macro_f1, 2), number(rows.validation_original) + " komentar"),
      metric("Macro F1 uji", pct(data.test.macro_f1, 2), number(rows.test_original) + " komentar"),
      metric("Akurasi uji", pct(data.test.accuracy, 2), number(rows.test_original) + " komentar"),
      metric("F1 Netral uji", pct(data.class_report.Neutral["f1-score"], 2), number(data.class_report.Neutral.support) + " komentar netral")
    );
    $("grid-caption").textContent = "Macro F1 validasi · seed " + data.grid_seed;
    const hasSmote = data.experiments.some(exp => exp.smote_macro_f1 != null);
    $("smote-heading").hidden = !hasSmote;
    $("experiment-rows").replaceChildren(...data.experiments.map(exp => {
      const row = element("tr");
      if (exp.id === m.experiment) row.className = "selected-row";
      row.append(element("td", exp.id), element("td", exp.learning_rate.toExponential(0)), element("td", exp.epochs),
        element("td", exp.best_epoch), element("td", pct(exp.macro_f1, 2), "numeric"));
      if (hasSmote) row.append(element("td", exp.smote_macro_f1 == null ? "—" : pct(exp.smote_macro_f1, 2), "numeric"));
      return row;
    }));
    $("class-bars").replaceChildren(...labels.map(key => {
      const f1 = data.class_report[key]["f1-score"];
      return bar(key, names[key], f1, pct(f1, 2));
    }));
    $("split-description").textContent = number(rows.train_original) + " latih · " + number(rows.validation_original) + " validasi · " + number(rows.test_original) + " uji";
    $("selection-description").textContent = modelName(m) + " · learning rate " + m.learning_rate.toExponential(0) + " · maksimum " + m.epoch_budget + " epoch.";
    $("limitations").textContent = data.limitations;
    evaluationLoaded = true;
  } catch (error) { $("evaluation-error").textContent = error.message; $("evaluation-error").hidden = false; }
}

function setTab(evaluation) {
  $("detect-view").hidden = evaluation; $("evaluate-view").hidden = !evaluation;
  for (const [id, selected] of [["tab-detect", !evaluation], ["tab-evaluate", evaluation]]) {
    $(id).setAttribute("aria-selected", String(selected)); $(id).tabIndex = selected ? 0 : -1;
  }
  if (evaluation) loadEvaluation();
}

document.querySelectorAll('input[name="mode"]').forEach(radio => radio.addEventListener("change", () => selectMode(radio.value)));
$("file-input").addEventListener("change", event => { file = event.target.files[0] || null; readFile(); });
const drop = $("drop-zone");
drop.addEventListener("dragover", event => { event.preventDefault(); if (!busy) drop.classList.add("dragging"); });
drop.addEventListener("dragleave", () => drop.classList.remove("dragging"));
drop.addEventListener("drop", event => {
  event.preventDefault(); drop.classList.remove("dragging"); if (busy) return;
  if (event.dataTransfer.files.length !== 1) { message("Pilih satu file per klasifikasi."); return; }
  $("file-input").value = ""; file = event.dataTransfer.files[0]; readFile();
});
$("clear-input").addEventListener("click", () => {
  if (mode === "text") { $("text-input").value = ""; updateText(); $("text-input").focus(); }
  else { $("file-input").value = ""; file = null; readFile(); }
});
$("text-input").addEventListener("input", updateText);
$("text-input").addEventListener("keydown", event => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") { event.preventDefault(); $("prediction-form").requestSubmit(); }
});
$("prediction-form").addEventListener("submit", classify);
for (const id of ["result-filter", "result-sort"]) $(id).addEventListener("change", () => { page = 0; renderTable(); });
$("previous").addEventListener("click", () => { page--; renderTable(); });
$("next").addEventListener("click", () => { page++; renderTable(); });
$("download-csv").addEventListener("click", () => download("csv"));
$("download-json").addEventListener("click", () => download("json"));
$("clear-history").addEventListener("click", () => { history = []; historyTotal = 0; updateHistory(); });
$("tab-detect").addEventListener("click", () => setTab(false));
$("tab-evaluate").addEventListener("click", () => setTab(true));
document.querySelector(".tabs").addEventListener("keydown", event => {
  if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
  event.preventDefault();
  const evaluation = event.key === "End" || (event.key !== "Home" && $("tab-detect").getAttribute("aria-selected") === "true");
  setTab(evaluation); $(evaluation ? "tab-evaluate" : "tab-detect").focus();
});
loadModelInfo().catch(error => message(error.message));
renderDistribution(null);
