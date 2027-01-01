"use strict";

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => Array.from(document.querySelectorAll(selector));
const names = {
  source: "Input image",
  base: "Unaccelerated",
  taylor: "TaylorSeer",
  tea: "TeaCache",
  ras: "RAS",
  spot: "SpotEdit",
  region: "RegionE",
  reve: "REVE",
};
const models = { step: "Step1X-Edit", boogu: "Boogu-Image-0.1-Edit", longcat: "LongCat-Image-Edit" };
const devices = { step: "RTX 4090 (48 GB)", boogu: "A100 (40 GB)", longcat: "A100 (40 GB)" };
const datasets = { gedit: "GEdit-Bench", gie: "GIE-Bench" };
const scenes = {
  zebra: {
    bench: "gedit",
    prompt: "Switch to an American cartoon animation effect.",
    input: "A zebra grazing on grass",
    output: "a cartoon of a grazing zebra",
    focus: [0.65, 0.68, 2.4],
  },
  camel: {
    bench: "gie",
    prompt: "Add a camel walking in front of the palm trees in the desert landscape.",
    input: "Palm trees in the desert",
    output: "a camel added in front of the palm trees",
    focus: [0.62, 0.47, 1.55],
  },
  type: {
    bench: "gie",
    prompt: "Change the word ‘START’ to ‘DAY’ in the image.",
    input: "A journal page reading Fresh Start",
    output: "the word DAY in a journal",
    focus: [0.48, 0.75, 2.1],
  },
};

function selectButton(buttons, active) {
  for (const button of buttons) button.setAttribute("aria-pressed", button === active);
}

function options(select, keys, selected) {
  select.replaceChildren(...keys.map((k) => new Option(names[k], k)));
  select.value = keys.includes(selected) ? selected : keys[0];
}

function menu(open) {
  $(".menu").setAttribute("aria-expanded", open);
  $(".links").classList.toggle("active", open);
}
$(".menu").addEventListener("click", () => menu(!$(".links").classList.contains("active")));
document.addEventListener("click", (event) => {
  if (!event.target.closest(".menu")) menu(false);
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && $(".links").classList.contains("active")) {
    menu(false);
    $(".menu").focus();
  }
});
// Keep the framework visible when the browser restores a direct link on reload.
if (location.hash === "#framework") $(".framework").open = true;

const sections = $$(".links a, .cite-link").map((link) => [link, $(link.hash)]);
function markActiveSection() {
  const current = sections.filter(([, section]) => section.getBoundingClientRect().top <= 120).pop();
  for (const pair of sections) {
    if (pair === current) pair[0].setAttribute("aria-current", "location");
    else pair[0].removeAttribute("aria-current");
  }
}
window.addEventListener("scroll", markActiveSection, { passive: true });
markActiveSection();

// A comparison always uses times for the selected model and the example's benchmark.
const model = $("#model"),
  alternative = $("#alternative"),
  photos = $$(".photo");
const taskButtons = $$("[data-scene]");
const available = { step: ["taylor", "tea", "ras", "spot", "region"], boogu: ["region", "tea"] };
let scene = $('[data-scene][aria-pressed="true"]').dataset.scene,
  zoomed = false;

function pathFor(key, lossless = false) {
  const prefix = model.value === "boogu" && key !== "source" ? "boogu-" : "";
  return ["assets", lossless ? "full" : "examples", scene, prefix + key + ".webp"].join("/");
}
function describe(key) {
  const item = scenes[scene];
  if (key === "source") return item.input;
  if (model.value === "step" && scene === "camel" && ["taylor", "tea"].includes(key))
    return names[key] + " output showing a camel with an extra head";
  return models[model.value] + ", " + names[key] + " output showing " + item.output;
}
function crop([x, y, factor]) {
  // Clamp the focal point so the same crop fills every frame, even at the edges.
  const offset = (n) => Math.max(1 - factor, Math.min(0, 0.5 - n * factor)) * 100;
  return "translate(" + offset(x) + "%," + offset(y) + "%) scale(" + factor + ")";
}
function renderExample() {
  const item = scenes[scene],
    stats = benchmarks[item.bench][model.value];
  const keys = ["source", "base", alternative.value, "reve"];
  photos.forEach((button, i) => {
    const key = keys[i],
      image = button.querySelector("img");
    const src = pathFor(key, zoomed);
    button.dataset.method = key;
    button.setAttribute("aria-label", "Inspect " + names[key] + " at full resolution");
    if (image.getAttribute("src") !== src) image.src = src;
    image.alt = describe(key);
    if (!i) return;
    const line = button.parentElement.querySelector("small"),
      speed = document.createElement("span");
    speed.textContent = stats[key][7] + "×";
    if (key === "reve") speed.className = "green";
    line.replaceChildren(stats[key][6] + " s ", speed);
  });
  $("#images").style.setProperty("--crop", zoomed ? crop(item.focus) : "none");
  $("#zoom").setAttribute("aria-pressed", zoomed);
  $("#zoom span").textContent = zoomed ? "Zoom out" : "Zoom in";
  $("#prompt").textContent = "“" + item.prompt + "”";
  $("#timing").textContent =
    "Mean DiT time per image on " +
    datasets[item.bench] +
    " · " +
    models[model.value] +
    " · " +
    devices[model.value];
}
function changeModel() {
  options(alternative, available[model.value], available[model.value][0]);
  renderExample();
}
taskButtons.forEach((b) =>
  b.addEventListener("click", () => {
    selectButton(taskButtons, b);
    scene = b.dataset.scene;
    renderExample();
  }),
);
model.addEventListener("change", changeModel);
alternative.addEventListener("change", renderExample);
$("#zoom").addEventListener("click", () => {
  zoomed = !zoomed;
  renderExample();
});
for (const button of photos) {
  button.addEventListener("pointermove", (e) => {
    if (!zoomed || e.pointerType !== "mouse") return;
    const box = button.getBoundingClientRect();
    const factor = scenes[scene].focus[2];
    const x = (e.clientX - box.left) / box.width,
      y = (e.clientY - box.top) / box.height;
    $("#images").classList.add("panning");
    $("#images").style.setProperty("--crop", crop([x, y, factor]));
  });
  button.addEventListener("pointerleave", () => {
    $("#images").classList.remove("panning");
    if (zoomed) $("#images").style.setProperty("--crop", crop(scenes[scene].focus));
  });
  button.addEventListener("click", () => openInspector(button.dataset.method));
}
changeModel();

// Native range inputs support touch, mouse and keyboard adjustment.
function makeSplit(container, description) {
  const el = $("#split-template").content.firstElementChild.cloneNode(true);
  const range = el.querySelector("input");
  if (container.dataset.start) range.value = container.dataset.start;
  range.setAttribute("aria-label", description);
  function move() {
    el.style.setProperty("--split", range.value + "%");
    const [beforeLabel, afterLabel] = el.querySelectorAll(".badges span");
    beforeLabel.style.opacity = range.value < 18 ? 0 : 1;
    afterLabel.style.opacity = range.value > 82 ? 0 : 1;
    const left = beforeLabel.textContent;
    range.setAttribute("aria-valuetext", range.value + "% " + left + ", " + (100 - range.value) + "% REVE");
  }
  range.addEventListener("input", move);
  container.prepend(el);
  return function update(left, right, title, leftAlt, rightAlt, percent) {
    const [after, before] = el.querySelectorAll("img");
    before.alt = leftAlt;
    after.alt = rightAlt;
    if (before.getAttribute("src") !== left) before.src = left;
    if (after.getAttribute("src") !== right) after.src = right;
    el.querySelector(".badges span").textContent = title;
    if (percent !== undefined) range.value = percent;
    move();
  };
}
const inspector = $("#inspector"),
  reference = $("#reference"),
  detail = $("#detail");
const updateSplit = makeSplit($("#inspector-image"), "Compare the selected result with REVE");
function updateInspector(percent) {
  const key = reference.value;
  updateSplit(
    pathFor(key, true),
    pathFor("reve", true),
    names[key],
    describe(key),
    describe("reve"),
    percent,
  );
  $("#original").href = pathFor("reve", true);
}
function detailView(on) {
  detail.setAttribute("aria-pressed", on);
  detail.textContent = on ? "Zoom out" : "Zoom in";
  $("#inspector-image").style.setProperty("--crop", on ? crop(scenes[scene].focus) : "none");
}
function openInspector(key) {
  options(reference, ["base", "source", ...available[model.value]], key);
  detailView(zoomed);
  updateInspector(key === "reve" ? 0 : 50);
  inspector.showModal();
  $("#inspector-image input").focus({ preventScroll: true });
}
$("#compare").addEventListener("click", () => openInspector("base"));
$("#dismiss").addEventListener("click", () => inspector.close());
inspector.addEventListener("click", (e) => {
  if (e.target !== inspector) return;
  const rect = inspector.getBoundingClientRect();
  if (e.clientX < rect.left || e.clientX > rect.right || e.clientY < rect.top || e.clientY > rect.bottom)
    inspector.close();
});
reference.addEventListener("change", () => updateInspector(50));
detail.addEventListener("click", () => detailView(detail.getAttribute("aria-pressed") !== "true"));

const gallery = $$("[data-example]").map((figure) => {
  const label = figure.querySelector("figcaption").textContent;
  return { name: figure.dataset.example, label, update: makeSplit(figure, "Compare results for " + label) };
});
function showGallery() {
  const key = $("#gallery-model").value;
  for (const item of gallery) {
    const stem = "assets/gallery/" + item.name + "-" + key;
    item.update(
      stem + "-baseline.webp",
      stem + "-ours.webp",
      names.base,
      "Unaccelerated output for " + item.label,
      "REVE output for " + item.label,
    );
  }
}
const galleryToggle = $("#gallery-toggle");
const galleryCaption = $("#gallery-caption");
const comparisonHint = galleryCaption.textContent.trim();
function showInputs(show) {
  $("#gallery-grid").classList.toggle("show-inputs", show);
  galleryToggle.textContent = show ? "Show results" : "Show inputs";
  galleryCaption.textContent = show
    ? "These are the original images before editing."
    : comparisonHint;
}
galleryToggle.addEventListener("click", () => {
  showInputs(!$("#gallery-grid").classList.contains("show-inputs"));
});
$("#gallery-model").addEventListener("change", () => {
  showInputs(false);
  showGallery();
});
showGallery();

// The default fixed schedule in REVEConfig uses one-based step numbers.
const full = [1, 2, 3, 4, 5, 6, 16, 27, 28],
  edit = [9, 12, 20, 24];
const schedule = Array.from({ length: 28 }, (_, i) => {
  const n = i + 1;
  if (full.includes(n))
    return {
      type: "full",
      label: "Full-image evaluation",
      explanation: [6, 16].includes(n)
        ? "The DiT evaluates the entire image. REVE updates the edit mask from velocity agreement and saves attention keys and values for later edit-region evaluations."
        : n < 6
          ? "The DiT predicts velocities for every image token. The first six full-image steps establish the overall structure of the edit."
          : "The DiT evaluates the full image again. The last two steps refine the result across both edited and preserved regions.",
    };
  if (edit.includes(n))
    return {
      type: "edit",
      label: "Edit-region evaluation",
      explanation:
        "The DiT evaluates only the edit tokens. For the rest of the image, REVE uses cached attention keys and values and retains the velocities from the last full-image evaluation.",
    };
  const previous = [...full, ...edit]
    .filter((k) => k < n)
    .sort((a, b) => a - b)
    .slice(-2);
  return {
    type: "skip-step",
    label: "Skipped evaluation",
    explanation:
      "No DiT call is needed. REVE extrapolates velocities in the edit region using steps " +
      previous.join(" and ") +
      ". It reuses the latest velocities elsewhere and still updates the image.",
  };
});
const steps = schedule.map((entry, i) => {
  const button = document.createElement("button");
  button.textContent = i + 1;
  button.className = entry.type;
  button.setAttribute("aria-label", "Step " + (i + 1) + ", " + entry.label);
  button.addEventListener("click", () => {
    stopPlayback();
    showStep(i);
  });
  $("#steps").append(button);
  return button;
});
let index = 0,
  clock = null;
function showStep(i) {
  index = i;
  selectButton(steps, steps[i]);
  steps.forEach((step, j) => {
    step.tabIndex = i === j ? 0 : -1;
  });
  const entry = schedule[i];
  $("#step-id").textContent = "Step " + (i + 1) + " of 28";
  $("#step-name").textContent = entry.label;
  $("#step-detail").textContent = entry.explanation;
  $("#prev").disabled = i === 0;
  $("#next").disabled = i === 27;
}
function stopPlayback() {
  clearInterval(clock);
  clock = null;
  $("#play").textContent = "Play";
  $(".step-info").setAttribute("aria-live", "polite");
}
$("#prev").addEventListener("click", () => {
  stopPlayback();
  showStep(index - 1);
});
$("#next").addEventListener("click", () => {
  stopPlayback();
  showStep(index + 1);
});
$("#play").addEventListener("click", () => {
  if (clock !== null) {
    stopPlayback();
    return;
  }
  $(".step-info").setAttribute("aria-live", "off");
  if (index === 27) showStep(0);
  $("#play").textContent = "Pause";
  clock = setInterval(() => {
    showStep(index + 1);
    if (index === 27) stopPlayback();
  }, 1100);
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stopPlayback();
});
showStep(6);

// Numbers are strings to retain the precision of the tables in the paper.
let benchmark = "gedit";
function renderTable() {
  const key = $("#table-model").value,
    stats = benchmarks[benchmark][key];
  const rows = [];
  for (const [method, data] of Object.entries(stats)) {
    const row = document.createElement("tr");
    const title = document.createElement("th");
    title.scope = "row";
    title.textContent = names[method];
    row.append(title);
    const speed = document.createElement("div");
    speed.className = "speed";
    const bar = document.createElement("i"),
      number = document.createElement("span");
    bar.style.setProperty("--percent", (Number(data[7]) / 3) * 100 + "%");
    number.textContent = data[7] + "×";
    speed.append(bar, number);
    row.insertCell().append(speed);
    for (const i of [6, 0, 1, 2, 3, 4, 5]) row.insertCell().textContent = data[i] === "--" ? "—" : data[i];
    rows.push(row);
  }
  $("#rows").replaceChildren(...rows);
  $("#table-caption").textContent = models[key] + " on " + datasets[benchmark];
  $("#hardware").textContent =
    models[key] +
    " on " +
    datasets[benchmark] +
    " · " +
    devices[key] +
    " · Batch size 1. Times are means per image for DiT evaluations only.";
}
const benchButtons = $$("[data-bench]");
for (const b of benchButtons)
  b.addEventListener("click", () => {
    selectButton(benchButtons, b);
    benchmark = b.dataset.bench;
    renderTable();
  });
$("#table-model").addEventListener("change", renderTable);
renderTable();

const copyButton = $('[data-copy="bib"]');
let reset;
copyButton.addEventListener("click", async () => {
  const node = $("#bib");
  let success = true;
  try {
    await navigator.clipboard.writeText(node.textContent);
  } catch {
    const selection = window.getSelection(),
      range = document.createRange();
    range.selectNodeContents(node);
    selection.removeAllRanges();
    selection.addRange(range);
    try {
      success = document.execCommand("copy");
    } catch {
      success = false;
    }
    if (success) selection.removeAllRanges();
  }
  const label = success ? "Copied" : "Select & copy";
  $("#copy-status").textContent = label;
  copyButton.querySelector("span").textContent = label;
  clearTimeout(reset);
  reset = setTimeout(() => {
    copyButton.querySelector("span").textContent = "Copy";
    $("#copy-status").textContent = "";
  }, 2200);
});

// Keep the whole schedule one Tab stop and support direct keyboard navigation.
$("#steps").addEventListener("keydown", (event) => {
  const focused = steps.indexOf(event.target);
  if (focused < 0) return;
  const columns = getComputedStyle($("#steps")).gridTemplateColumns.split(" ").length;
  const targets = {
    ArrowLeft: focused - 1,
    ArrowRight: focused + 1,
    ArrowUp: focused - columns,
    ArrowDown: focused + columns,
    Home: 0,
    End: steps.length - 1,
  };
  if (!Object.hasOwn(targets, event.key)) return;
  event.preventDefault();
  stopPlayback();
  showStep(Math.max(0, Math.min(steps.length - 1, targets[event.key])));
  steps[index].focus();
});
