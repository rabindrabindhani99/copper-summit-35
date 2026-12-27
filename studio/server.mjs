// Voice Studio: a local-only recording server for building a personal voice dataset.
// Serves the recording page on http://localhost:5178 and saves each take as a WAV file in voice/recordings/<set>/.
// Binds to 127.0.0.1 only; nothing is sent anywhere else.
import { createServer } from "node:http";
import { readFile, writeFile, mkdir, readdir, rename, stat } from "node:fs/promises";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = join(HERE, "..");
const DATA = join(ROOT, "data", "recordings");
const PORT = Number(process.env.VOICE_STUDIO_PORT ?? 5178);
const MAX_BYTES = 30 * 1024 * 1024; // one take: 30 MB is far more than any sentence needs
const SAFE_ID = /^[a-z0-9_-]{1,40}$/i;

const prompts = JSON.parse(await readFile(join(HERE, "prompts.json"), "utf8"));
const findPrompt = (set, id) => prompts.sets.find((s) => s.id === set)?.prompts.find((p) => p.id === id);

async function metadata(set) {
  // LJSpeech-style metadata.csv: <id>|<text>, rewritten from the files that exist on disk
  const dir = join(DATA, set);
  const files = new Set((await readdir(dir).catch(() => [])).filter((f) => f.endsWith(".wav") && !f.endsWith(".prev.wav")).map((f) => f.slice(0, -4))); // .prev.wav = kept backup of a re-recorded take
  const s = prompts.sets.find((x) => x.id === set);
  const rows = (s?.prompts ?? []).filter((p) => files.has(p.id)).map((p) => `${p.id}|${p.text}`);
  await writeFile(join(dir, "metadata.csv"), rows.join("\n") + (rows.length ? "\n" : ""));
  return [...files];
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let n = 0;
    req.on("data", (c) => {
      n += c.length;
      if (n > MAX_BYTES) { reject(new Error("too large")); req.destroy(); }
      else chunks.push(c);
    });
    req.on("end", () => resolve(Buffer.concat(chunks)));
    req.on("error", reject);
  });
}

const send = (res, code, body, type = "application/json") => {
  res.writeHead(code, { "content-type": type, "cache-control": "no-store" });
  res.end(typeof body === "string" || Buffer.isBuffer(body) ? body : JSON.stringify(body));
};

const server = createServer(async (req, res) => {
  try {
    const url = new URL(req.url, `http://localhost:${PORT}`);
    if (req.method === "GET" && (url.pathname === "/" || url.pathname === "/index.html"))
      return send(res, 200, await readFile(join(HERE, "index.html")), "text/html; charset=utf-8");
    if (req.method === "GET" && url.pathname === "/prompts.json") return send(res, 200, prompts);

    // ---- Voice Compare: listening page for cloned voices ----
    if (req.method === "GET" && url.pathname === "/compare")
      return send(res, 200, await readFile(join(HERE, "compare.html")), "text/html; charset=utf-8");
    // audio + manifest under data/compare, data/recordings, data/reference only (no path traversal); URL prefix stays /voice/
    if (req.method === "GET" && url.pathname.startsWith("/voice/")) {
      const rel = decodeURIComponent(url.pathname.slice("/voice/".length));
      if (!/^(compare|recordings|reference)\/[a-z0-9_.\/-]+$/i.test(rel) || rel.includes("..")) return send(res, 400, { error: "bad path" });
      const type = rel.endsWith(".json") ? "application/json" : rel.endsWith(".wav") ? "audio/wav" : "application/octet-stream";
      return send(res, 200, await readFile(join(ROOT, "data", rel)), type);
    }
    if (req.method === "GET" && url.pathname === "/api/compare-status") {
      // which generated samples exist, per voice folder
      const base = join(ROOT, "data", "compare"), out = {};
      for (const d of await readdir(base, { withFileTypes: true }).catch(() => []))
        if (d.isDirectory()) out[d.name] = (await readdir(join(base, d.name))).filter((f) => f.endsWith(".wav")).map((f) => f.slice(0, -4));
      return send(res, 200, out);
    }
    if (url.pathname === "/api/ratings") {
      const file = join(ROOT, "data", "compare", "ratings.json");
      if (req.method === "GET") return send(res, 200, await readFile(file, "utf8").catch(() => "{}"));
      if (req.method === "POST") {
        const body = JSON.parse((await readBody(req)).toString("utf8") || "{}");
        await writeFile(file, JSON.stringify(body, null, 2));
        return send(res, 200, { ok: true });
      }
    }

    // which prompts of a set are already recorded
    if (req.method === "GET" && url.pathname === "/api/status") {
      const set = url.searchParams.get("set") ?? "";
      if (!SAFE_ID.test(set)) return send(res, 400, { error: "bad set" });
      await mkdir(join(DATA, set), { recursive: true });
      return send(res, 200, { recorded: await metadata(set) });
    }

    // play back a saved take
    if (req.method === "GET" && url.pathname === "/api/take") {
      const set = url.searchParams.get("set") ?? "", id = url.searchParams.get("id") ?? "";
      if (!SAFE_ID.test(set) || !SAFE_ID.test(id)) return send(res, 400, { error: "bad id" });
      return send(res, 200, await readFile(join(DATA, set, `${id}.wav`)), "audio/wav");
    }

    // save a take (body = WAV bytes); an older take of the same prompt is kept as <id>.prev.wav
    if (req.method === "POST" && url.pathname === "/api/save") {
      const set = url.searchParams.get("set") ?? "", id = url.searchParams.get("id") ?? "";
      if (!SAFE_ID.test(set) || !SAFE_ID.test(id) || !findPrompt(set, id)) return send(res, 400, { error: "unknown prompt" });
      const body = await readBody(req);
      if (body.length < 44 || body.toString("ascii", 0, 4) !== "RIFF" || body.toString("ascii", 8, 12) !== "WAVE")
        return send(res, 400, { error: "not a WAV file" });
      const dir = join(DATA, set);
      await mkdir(dir, { recursive: true });
      const file = join(dir, `${id}.wav`);
      if (await stat(file).catch(() => null)) await rename(file, join(dir, `${id}.prev.wav`));
      await writeFile(file, body);
      return send(res, 200, { ok: true, recorded: await metadata(set) });
    }
    send(res, 404, { error: "not found" });
  } catch (e) {
    send(res, 500, { error: String(e?.message ?? e) });
  }
});

server.listen(PORT, "127.0.0.1", () => {
  console.log(`Voice Studio running: http://localhost:${PORT}`);
  console.log(`Recordings are saved to ${DATA}`);
});
