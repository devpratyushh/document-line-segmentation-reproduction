const runtime = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
const modules = ["src/degrade.py", "src/preprocess.py", "src/segment.py", "src/strips.py",
  "demo/preview.py"];
let python;

async function initialize() {
  importScripts(runtime + "pyodide.js");
  const interpreter = await loadPyodide({ indexURL: runtime });
  await interpreter.loadPackage("opencv-python");
  interpreter.FS.mkdirTree("/src");
  interpreter.FS.mkdirTree("/demo");
  await Promise.all(modules.map(async path => {
    const response = await fetch(path);
    if (!response.ok) throw new Error("Could not load " + path);
    interpreter.FS.writeFile("/" + path, new Uint8Array(await response.arrayBuffer()));
  }));
  await interpreter.runPythonAsync(
    "import sys, json\nsys.path.insert(0, '/')\nfrom demo.preview import run_preview"
  );
  return interpreter;
}

onmessage = async ({ data }) => {
  try {
    if (!python) {
      postMessage({ status: "Loading Python and OpenCV for the first run…" });
      python = await initialize();
    }
    postMessage({ status: "Segmenting the page…" });
    python.FS.writeFile("/input-image", new Uint8Array(data.bytes));
    python.globals.set("method", data.method);
    python.globals.set("degradation", data.degradation);
    python.globals.set("level", data.level);
    try {
      const encoded = python.runPython(`
with open('/input-image', 'rb') as image:
    try:
        output = {'result': run_preview(image.read(), method, degradation, level)}
    except ValueError as error:
        output = {'error': str(error)}
json.dumps(output)
`);
      postMessage(JSON.parse(encoded));
    } finally {
      python.FS.unlink("/input-image");
    }
  } catch (error) {
    console.error(error);
    postMessage({ error: python ? "The image could not be processed." :
      "The browser runtime could not load. Check your connection and try again." });
  }
};
