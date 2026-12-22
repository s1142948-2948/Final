const BASE = "https://cdn.jsdelivr.net/pyodide/v0.27.7/full/";
importScripts(BASE + "pyodide.js");
let py, bridge;
const ready = (async () => {
  py = await loadPyodide({ indexURL: BASE });
  await py.loadPackage(["numpy", "opencv-python"]);
  for (const f of ["scanner.py", "web_bridge.py"]) {
    const r = await fetch(f);
    if (!r.ok) throw new Error("找不到 " + f);
    py.FS.writeFile(f, await r.text());
  }
  bridge = py.pyimport("web_bridge");
})();
const js = v => v && v.toJs ? v.toJs({ dict_converter: Object.fromEntries }) : v;

onmessage = async ({ data: m }) => {
  try {
    await ready;
    let out;
    if (m.cmd === "init") out = true;
    else if (m.cmd === "detect") out = js(bridge.detect(py.toPy(m.rgba), m.w, m.h));
    else if (m.cmd === "scan") out = js(bridge.scan.callKwargs(py.toPy(m.opts), { corners: m.corners ? py.toPy(m.corners) : undefined }));
    else if (m.cmd === "add") out = bridge.add_page();
    else if (m.cmd === "pdf") { await py.loadPackage("pillow"); out = js(bridge.pdf()); }
    postMessage({ id: m.id, out });
  } catch (e) { postMessage({ id: m.id, error: String(e.message || e) }); }
};
