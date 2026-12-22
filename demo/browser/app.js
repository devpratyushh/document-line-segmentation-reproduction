const form = document.querySelector("form");
const error = document.querySelector("#error");
const status = document.querySelector("#status");
const output = document.querySelector("#output");
const grid = document.querySelector(".grid");
const buttons = form.querySelectorAll("button");

function ready() {
  status.textContent = "";
  for (const button of buttons) button.disabled = false;
}

function showError(message) {
  error.textContent = message;
  error.hidden = false;
  ready();
}

function render({ pictures, groups, ms, width, height }) {
  grid.replaceChildren(...pictures.map(([title, url]) => {
    const figure = document.createElement("figure");
    const caption = document.createElement("figcaption");
    const image = document.createElement("img");
    caption.textContent = title;
    image.alt = title;
    image.src = url;
    figure.append(caption, image);
    return figure;
  }));
  document.querySelector("#summary").textContent =
    `${groups} groups · ${ms.toFixed(1)} ms · ${width} × ${height} px`;
  output.hidden = false;
  ready();
}

let worker;
function startWorker() {
  const instance = new Worker("worker.js");
  instance.onmessage = ({ data }) => {
    if (data.status) status.textContent = data.status;
    if (data.result) render(data.result);
    if (data.error) showError(data.error);
  };
  instance.onerror = () => {
    instance.terminate();
    worker = null;
    showError("The browser worker stopped. Try running segmentation again.");
  };
  return instance;
}

form.elements.degradation.addEventListener("change", () => {
  form.elements.level.disabled = form.elements.degradation.value === "clean";
});

form.addEventListener("submit", async event => {
  event.preventDefault();
  if (buttons[0].disabled) return;
  error.hidden = true;
  output.hidden = true;
  for (const button of buttons) button.disabled = true;
  status.textContent = "Reading the image…";
  const { image, method, degradation, level } = form.elements;
  const options = { method: method.value, degradation: degradation.value, level: Number(level.value) };
  try {
    let bytes;
    if (event.submitter?.value === "example") {
      const response = await fetch("example.png");
      if (!response.ok) throw new Error("Could not load the Bengali example.");
      bytes = await response.arrayBuffer();
    } else {
      const file = image.files[0];
      if (!file) throw new Error("Choose an image or run the Bengali example.");
      if (file.size > 14 * 1024 * 1024) throw new Error("Choose an image under 14 MiB.");
      bytes = await file.arrayBuffer();
    }
    worker ??= startWorker();
    worker.postMessage({ bytes, ...options }, [bytes]);
  } catch (failure) {
    showError(failure.message);
  }
});

(async () => {
  try {
    const response = await fetch("benchmarks.json");
    if (!response.ok) throw new Error();
    const rows = await response.json();
    const tbody = document.querySelector("tbody");
    const datasets = { 2009: "ICDAR 2009", 2010: "ICFHR 2010", transkribus: "BL Transkribus" };
    for (const row of rows) {
      const tr = tbody.insertRow();
      for (const value of [datasets[row.dataset] ?? row.dataset, row.method, row.pages,
        (row.fm95 * 100).toFixed(2) + "%"]) {
        tr.insertCell().textContent = value;
      }
    }
  } catch {
    document.querySelector("#benchmark-error").hidden = false;
  }
})();
