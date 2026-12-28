"use strict";

const $ = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
const STAGES = {
  upload: "Dosya yükleniyor", read: "Kareler okunuyor", face: "Yüzler bulunuyor",
  model: "Model çalışıyor", write: "Sonuçlar hazırlanıyor", convert: "Video oynatma için dönüştürülüyor",
};

const COLORS = { fake: "#b3261e", real: "#17704a" };

let config = null;
let view = null; // {job, result, selected, playable}
let busy = false;

function number(value, digits = 2) {
  return value.toFixed(digits).replace(".", ",");
}

/* two decimals, or three when two would make score and threshold look equal */
function digitsFor(score, threshold) {
  return score.toFixed(2) === threshold.toFixed(2) ? 3 : 2;
}

function draw(parent, name, attributes, text) {
  const node = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  parent.appendChild(node);
  return node;
}

async function request(url, options) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || "İstek başarısız oldu.");
  return data;
}

function setBusy(value) {
  busy = value;
  document.body.classList.toggle("busy", value);
  $("file").disabled = value;
  for (const button of document.querySelectorAll(".thumbs button")) {
    button.disabled = value || button.dataset.available !== "1";
  }
}

function showError(message) {
  $("progress").hidden = true;
  $("intro").hidden = true;
  $("error").hidden = false;
  $("error").textContent = message;
}

function showProgress(stage, done, total) {
  $("progress").hidden = false;
  const counted = stage === "face" || stage === "model";
  $("progress-text").textContent = (STAGES[stage] || "Analiz sürüyor") + (counted && total > 1 ? ` (${done}/${total} kare)` : "");
  const order = { upload: [0, 5], read: [5, 10], face: [10, 75], model: [75, 90], write: [90, 97], convert: [97, 100] };
  const [from, to] = order[stage] || [0, 100];
  $("progress-bar").style.width = `${from + (to - from) * (total ? done / total : 0)}%`;
}

function reset(title, poster) {
  view = null;
  $("source-title").textContent = title;
  for (const id of ["video", "decision", "error", "layers", "mask-control", "transport", "timeline-panel", "intro", "source-empty"]) $(id).hidden = true;
  $("video").pause();
  $("video").removeAttribute("src");
  $("video").load();
  $("timeline").replaceChildren();
  // the video itself is only sent with the result; until then its first frame is shown
  $("frame-mask").hidden = true;
  if (poster) {
    $("frame-image").src = poster;
    $("layers").hidden = false;
  }
}

async function run(title, start, poster) {
  if (busy) return;
  setBusy(true);
  reset(title, poster);
  try {
    const { job } = await start();
    let state;
    do {
      await new Promise((resolve) => setTimeout(resolve, 300));
      state = await request(`/api/jobs/${job}`);
      if (state.status === "running") showProgress(state.stage, state.done, state.total);
    } while (state.status === "running");
    if (state.status === "error") showError(state.error);
    else show(job, state);
  } catch (error) {
    showError(error instanceof TypeError ? "Sunucuya ulaşılamadı." : error.message);
  } finally {
    setBusy(false);
  }
}

function show(job, state) {
  const result = state.result;
  const video = result.kind === "video";
  view = { job, result, selected: 0, playable: Boolean(state.media) };
  $("progress").hidden = true;
  // never hidden while in use: browsers do not finish a seek of a video that is not laid out.
  // The still frame (opaque) covers it unless the video is playing.
  $("video").hidden = !state.media;
  if (state.media) $("video").src = state.media;
  $("timeline-panel").hidden = !video;
  $("transport").hidden = !video;
  $("play").hidden = !state.media;
  $("mask-control").hidden = result.decision !== "fake";
  showDecision(result, state.truth);
  if (video) drawTimeline();
  // start on a typical frame: of the frames that agree with the decision, the one closest to the video score
  let best = 0;
  result.frames.forEach((frame, i) => {
    const distance = (f) => (f.score === null ? Infinity :
      Math.abs(f.score - result.score) + ((f.score >= result.threshold) === (result.decision === "fake") ? 0 : 1));
    if (distance(frame) < distance(result.frames[best])) best = i;
  });
  select(best);
}

function showDecision(result, truth) {
  const what = result.kind === "video" ? "videodaki" : "görüntüdeki";
  $("decision").hidden = false;
  $("verdict-box").className = `verdict ${result.decision || ""}`;
  $("verdict").textContent = result.decision === "fake" ? "Sahte" : result.decision === "real" ? "Gerçek" : "Karar verilemedi";
  $("explanation").textContent = result.decision === "fake" ? `Model, bu ${what} yüzün değiştirildiğine karar verdi.` :
    result.decision === "real" ? `Model, bu ${what} yüzde yeterli değişiklik izi bulmadı.` : result.message;
  const scored = result.score !== null;
  $("gauge").hidden = !scored;
  $("regions").hidden = !scored;
  $("meta").textContent = "";
  if (scored) {
    $("score").textContent = number(result.score, digitsFor(result.score, result.threshold));
    drawBar(result);
    const seconds = `${number(result.seconds, 1)} saniyede incelendi.`;
    $("meta").textContent = result.kind === "video" ?
      `${result.frames_sampled} karenin ${result.frames_with_face} tanesinde yüz bulundu. Karar, bu karelerin ortalama skoruna göre verildi. Video ${seconds}` : `Görüntü ${seconds}`;
  }
  $("truth").hidden = !truth;
  if (truth) {
    const label = truth.label === "fake" ? "Sahte" : "Gerçek";
    const wrong = Boolean(result.decision) && result.decision !== truth.label;
    $("truth").classList.toggle("wrong", wrong);
    $("truth-verdict").textContent = `Doğru cevap: ${label}. ` + (wrong ? "Model yanıldı." : result.decision ? "Model doğru bildi." : "");
    const source = truth.dataset === "celebdf" ? "Celeb-DF v2 (modelin eğitiminde hiç kullanılmadı)" : "FaceForensics++ test videosu";
    $("truth-source").textContent = [source, truth.compression === "c40" && truth.dataset === "ffpp" ? "güçlü sıkıştırılmış" : "",
      truth.manipulation && truth.dataset === "ffpp" ? `${truth.manipulation} yöntemiyle değiştirilmiş` : ""].filter(Boolean).join(", ");
  }
}

function drawBar(result) {
  const bar = $("bar");
  bar.replaceChildren();
  const width = bar.clientWidth || 700;
  const digits = digitsFor(result.score, result.threshold);
  const x = (value) => value * width;
  const t = x(result.threshold);
  draw(bar, "rect", { x: 0, y: 8, width: t - 2, height: 18, fill: "#cfe5da" });
  draw(bar, "rect", { x: t + 2, y: 8, width: width - t - 2, height: 18, fill: "#f0cfcc" });
  draw(bar, "circle", { cx: Math.min(width - 13, Math.max(13, x(result.score))), cy: 17, r: 11, fill: COLORS[result.decision], stroke: "#fff", "stroke-width": 3 });
  draw(bar, "text", { x: 0, y: 48 }, "Gerçek");
  draw(bar, "text", { x: t, y: 48, "text-anchor": "middle" }, `eşik ${number(result.threshold, digits)}`);
  draw(bar, "text", { x: width, y: 48, "text-anchor": "end" }, "Sahte");
}

function timelineScale() {
  const svg = $("timeline");
  const width = svg.clientWidth || 700;
  const height = svg.clientHeight || 190;
  const count = view.result.frames.length;
  return {
    width, height,
    x: (i) => 72 + (count > 1 ? i / (count - 1) : 0.5) * (width - 92),
    y: (score) => 14 + (1 - score) * (height - 48),
  };
}

function drawTimeline() {
  const svg = $("timeline");
  svg.replaceChildren();
  const { width, height, x, y } = timelineScale();
  const { frames, threshold } = view.result;
  draw(svg, "rect", { x: 64, y: y(1), width: width - 76, height: y(threshold) - y(1), fill: "#fbeceb" });
  draw(svg, "rect", { x: 64, y: y(threshold), width: width - 76, height: y(0) - y(threshold), fill: "#e8f4ee" });
  draw(svg, "line", { x1: 64, x2: width - 12, y1: y(threshold), y2: y(threshold), stroke: "#55636f", "stroke-width": 1.5, "stroke-dasharray": "6 5" });
  draw(svg, "text", { x: 56, y: y(1) + 12, "text-anchor": "end" }, "Sahte");
  draw(svg, "text", { x: 56, y: y(threshold) + 5, "text-anchor": "end" }, "eşik");
  draw(svg, "text", { x: 56, y: y(0), "text-anchor": "end" }, "Gerçek");
  draw(svg, "line", { id: "cursor", x1: 0, x2: 0, y1: y(1) - 4, y2: y(0) + 4, stroke: "#15202b", "stroke-width": 2 });
  let path = "";
  let pen = "M";
  frames.forEach((frame, i) => {
    if (frame.score === null) { pen = "M"; return; }
    path += `${pen}${x(i)},${y(frame.score)}`;
    pen = "L";
  });
  draw(svg, "path", { d: path, fill: "none", stroke: "#8d9aa6", "stroke-width": 1.5 });
  frames.forEach((frame, i) => {
    if (frame.score === null) draw(svg, "text", { x: x(i), y: y(0) - 4, "text-anchor": "middle" }, "×");
    else draw(svg, "circle", { cx: x(i), cy: y(frame.score), r: 5, "data-frame": i, fill: COLORS[frame.score >= threshold ? "fake" : "real"] });
  });
  const missing = frames.filter((frame) => frame.score === null).length;
  const timed = frames[0].time_s !== null;
  const edge = (i) => (timed ? `${number(frames[i].time_s, 1)} s` : `kare ${frames[i].index}`);
  draw(svg, "text", { x: 64, y: height - 6 }, edge(0));
  draw(svg, "text", { x: width - 12, y: height - 6, "text-anchor": "end" }, edge(frames.length - 1));
  draw(svg, "text", { x: width / 2 + 26, y: height - 6, "text-anchor": "middle" }, "Kare kare skor" + (missing ? ` (×: yüz bulunamadı)` : ""));
}

function setImage(id, name) {
  if (name) $(id).src = `/results/${view.job}/${name}`;
  else $(id).removeAttribute("src");
}

/* ``playing``: the video is running, so only the close-ups and the cursor follow it */
function select(i, playing = false) {
  const { result } = view;
  const frame = result.frames[i];
  view.selected = i;
  setImage("face", frame.face);
  setImage("face-under-mask", frame.face_mask && frame.face);
  setImage("face-mask", frame.face_mask);
  setImage("face-under-truth", frame.face_truth && frame.face);
  setImage("face-truth", frame.face_truth);
  $("truth-figure").hidden = !result.frames.some((other) => other.face_truth);
  $("face-mask-none").textContent = frame.score === null ? "Bu karede yüz bulunamadı." :
    result.decision === "real" ? "Karar gerçek olduğu için bölge gösterilmez." : "";
  $("frame-title").textContent = `Kare ${i + 1}/${result.frames.length}` +
    (frame.time_s !== null ? `, ${number(frame.time_s, 1)} s` : "") + (frame.score !== null ? `, skor ${number(frame.score)}` : "");

  const cursor = document.getElementById("cursor");
  if (cursor) {
    const x = timelineScale().x(i);
    cursor.setAttribute("x1", x);
    cursor.setAttribute("x2", x);
    for (const dot of $("timeline").querySelectorAll("circle")) dot.setAttribute("r", Number(dot.dataset.frame) === i ? 8 : 5);
  }
  if (playing) return;
  $("video").pause();
  $("layers").hidden = false;
  setImage("frame-image", frame.image);
  setImage("frame-mask", frame.mask);
  $("frame-mask").hidden = !frame.mask || !$("mask-on").checked;
  if (frame.time_s !== null && view.playable) $("video").currentTime = frame.time_s;
}

function follow() {
  if (!view || $("video").paused) return;
  const now = $("video").currentTime;
  let i = 0;
  view.result.frames.forEach((frame, k) => { if (frame.time_s !== null && frame.time_s <= now + 0.02) i = k; });
  if (i !== view.selected) select(i, true);
  requestAnimationFrame(follow);
}

function playLabel() {
  const playing = !$("video").paused;
  $("play").textContent = playing ? "Duraklat" : "Oynat";
  $("play").setAttribute("aria-label", $("play").textContent);
}

$("play").addEventListener("click", () => {
  const video = $("video");
  if (!video.paused) {
    select(view.selected);
    return;
  }
  if (view.selected === view.result.frames.length - 1) video.currentTime = 0;
  // the still frame stays on top until the video shows its first picture
  const uncover = () => { if (!video.paused) $("layers").hidden = true; };
  if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(uncover);
  else video.addEventListener("playing", uncover, { once: true });
  video.play().then(follow, () => { if (view) select(view.selected); });
});
$("video").addEventListener("play", playLabel);
$("video").addEventListener("pause", playLabel);
$("video").addEventListener("ended", () => { if (view) select(view.result.frames.length - 1); });
playLabel();

$("timeline").addEventListener("click", (event) => {
  if (!view) return;
  const { x } = timelineScale();
  const at = event.clientX - $("timeline").getBoundingClientRect().left;
  let best = 0;
  view.result.frames.forEach((_, i) => { if (Math.abs(x(i) - at) < Math.abs(x(best) - at)) best = i; });
  select(best);
});

$("timeline").addEventListener("keydown", (event) => {
  const step = event.key === "ArrowRight" ? 1 : event.key === "ArrowLeft" ? -1 : 0;
  if (!view || !step) return;
  event.preventDefault();
  select(Math.min(view.result.frames.length - 1, Math.max(0, view.selected + step)));
});

$("mask-on").addEventListener("change", () => { if (view) select(view.selected); });

window.addEventListener("resize", () => {
  if ($("about").open) drawResults();
  if (!view) return;
  if (view.result.score !== null) drawBar(view.result);
  if (view.result.kind === "video") {
    drawTimeline();
    select(view.selected, !$("video").paused);
  }
});

$("file").addEventListener("change", (event) => {
  const file = event.target.files[0];
  event.target.value = "";
  if (!file) return;
  for (const button of document.querySelectorAll(".thumbs button")) button.classList.remove("selected");
  run(file.name, async () => {
    const suffix = file.name.slice(file.name.lastIndexOf(".")).toLowerCase();
    if (!config.extensions.includes(suffix)) throw new Error("Desteklenmeyen dosya türü. Video ya da görüntü seçin.");
    if (file.size > config.max_upload_mb * 1024 * 1024) throw new Error(`Dosya çok büyük (sınır ${config.max_upload_mb} MB).`);
    showProgress("upload", 0, 1);
    return request(`/api/upload?name=${encodeURIComponent(file.name)}`, { method: "POST", body: file });
  });
});

/* name in expected.json, label, what makes it different from the training data */
const RESULTS = [
  ["ffpp_c23", "FaceForensics++", "eğitimle aynı kaynak"],
  ["ffpp_c40", "FaceForensics++", "güçlü sıkıştırma"],
  ["dfd_c23", "DeepFakeDetection", "başka veri seti"],
  ["celebdf_v2", "Celeb-DF v2", "başka veri seti"],
  ["df40", "DF40", "40 yöntemin ortalaması"],
  ["dfdc", "DFDC", "başka veri seti"],
  ["wilddeepfake", "WildDeepfake", "internetten toplanmış"],
  ["ffiw10k", "FFIW-10K", "başka veri seti"],
  ["dolos", "DOLOS", "yapay zekâyla üretilmiş yüz bölgeleri"],
];
let about = null;

function drawResults() {
  const svg = $("results");
  svg.replaceChildren();
  const rows = RESULTS.filter(([key]) => about.results[key] !== undefined).sort((a, b) => about.results[b[0]] - about.results[a[0]]);
  const width = svg.clientWidth || 750;
  const left = Math.min(420, width * 0.56);
  const x = (value) => left + Math.max(0, value - 0.5) * 2 * (width - left - 56);
  rows.forEach(([key, name, note], i) => {
    const y = i * 34 + 6;
    const value = about.results[key];
    const label = draw(svg, "text", { x: 0, y: y + 16 }, name);
    const small = document.createElementNS(SVG, "tspan");
    small.textContent = `  ${note}`;
    small.setAttribute("fill", "#55636f");
    small.setAttribute("dx", 8);
    label.appendChild(small);
    draw(svg, "rect", { x: left, y, width: x(1) - left, height: 22, fill: "#e9edf0" });
    draw(svg, "rect", { x: left, y, width: x(value) - left, height: 22, fill: i === 0 ? "#1f6fb5" : "#7fa9cc" });
    draw(svg, "text", { x: x(1) + 10, y: y + 17 }, number(value));
  });
  draw(svg, "text", { x: left, y: rows.length * 34 + 18, class: "dim" }, "0,5");
  draw(svg, "text", { x: x(1), y: rows.length * 34 + 18, class: "dim", "text-anchor": "end" }, "1");
}

$("about-open").addEventListener("click", async () => {
  about = about || await request("/api/about");
  $("about-size").hidden = !about.parameters;
  if (about.parameters) $("about-size").textContent = `Model küçüktür: ${number(about.parameters / 1e6, 1)} milyon parametre.`;
  $("about").showModal();
  drawResults();
});

async function load() {
  config = await request("/api/examples");
  $("limit").textContent = `Video ya da görüntü, en çok ${config.max_upload_mb} MB`;
  $("file").accept = config.extensions.join(",");
  for (const example of config.examples) {
    const button = document.createElement("button");
    const thumbnail = `/api/examples/${example.id}/thumbnail`;
    button.type = "button";
    if (example.available) {
      const image = document.createElement("img");
      image.src = thumbnail;
      image.alt = "";
      button.appendChild(image);
    }
    const name = document.createElement("span");
    name.textContent = [example.condition || example.name, example.available ? "" : "(dosya yok)"].filter(Boolean).join(" ");
    button.appendChild(name);
    button.dataset.available = example.available ? "1" : "0";
    button.disabled = !example.available;
    button.addEventListener("click", () => {
      for (const other of document.querySelectorAll(".thumbs button")) other.classList.toggle("selected", other === button);
      run([example.name, example.condition].filter(Boolean).join(", "),
        () => request(`/api/examples/${example.id}/analyze`, { method: "POST" }), thumbnail);
    });
    const item = document.createElement("li");
    item.appendChild(button);
    $(`examples-${example.group}`).appendChild(item);
  }
}

load().catch(() => showError("Sunucuya ulaşılamadı."));
