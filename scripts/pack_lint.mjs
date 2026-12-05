#!/usr/bin/env node
// Every numeric pack key must have a sources entry (leaf or ancestor). Empty/missing → fail.
// Also: the id is the file stem (sessions load "<id>.json"), and every pack has the same numeric key set
// (the loader falls back to a default for a missing key, so a typo would pass silently).
// Reports how many keys are cited (a tag names a standard), kernel tuning values, unconfirmed, or other
// (a tag without a clause, e.g. strict.v1's "not any standard"); that count never fails the lint.
import { readdirSync, readFileSync } from "fs";
import { join, dirname } from "path";
import { fileURLToPath } from "url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const packDir = join(root, "packs");
const skip = new Set(["id", "note", "sources", "queue_order"]);

function numericPaths(obj, prefix, out) {
  if (!obj || typeof obj !== "object" || Array.isArray(obj)) return;
  for (const [k, v] of Object.entries(obj)) {
    if (skip.has(k) && !prefix) continue;
    const path = prefix ? `${prefix}.${k}` : k;
    if (typeof v === "number") out.push(path);
    else if (v && typeof v === "object" && !Array.isArray(v)) numericPaths(v, path, out);
  }
}

function sourceOf(sources, path) {
  const parts = path.split(".");
  for (let i = parts.length; i >= 1; i--) {
    const key = parts.slice(0, i).join(".");
    const s = sources[key];
    if (typeof s === "string" && s.trim()) return s;
  }
  return "";
}

function grade(tag) {
  if (tag.startsWith("kernel tuning value")) return "tuning";
  if (tag.includes("unconfirmed")) return "unconfirmed";
  return /\b(DNV|IEC|IEEE|ISO|IACS)\b/.test(tag) ? "cited" : "other";
}

let nfail = 0;
let first = null;
for (const name of readdirSync(packDir).filter((f) => f.endsWith(".json")).sort()) {
  const j = JSON.parse(readFileSync(join(packDir, name), "utf8"));
  const sources = j.sources && typeof j.sources === "object" ? j.sources : {};
  const paths = [];
  numericPaths(j, "", paths);
  const missing = paths.filter((p) => !sourceOf(sources, p));
  const bad = [];
  if (j.id !== name.replace(/\.json$/, "")) bad.push(`id "${j.id}" is not the file stem`);
  if (first === null) first = { name, paths: new Set(paths) };
  else {
    const mine = new Set(paths);
    const lack = [...first.paths].filter((p) => !mine.has(p));
    const extra = paths.filter((p) => !first.paths.has(p));
    if (lack.length) bad.push(`lacks ${lack.join(", ")} (vs ${first.name})`);
    if (extra.length) bad.push(`extra ${extra.join(", ")} (vs ${first.name})`);
  }
  if (missing.length) bad.push(`missing sources for ${missing.join(", ")}`);
  if (bad.length) {
    console.error(`${name}: ${bad.join("; ")}`);
    nfail++;
  } else {
    const n = { cited: 0, tuning: 0, unconfirmed: 0, other: 0 };
    for (const p of paths) n[grade(sourceOf(sources, p))]++;
    console.log(
      `${name}: ok (${paths.length} numeric keys: cited ${n.cited}, tuning ${n.tuning}, unconfirmed ${n.unconfirmed}, other ${n.other})`
    );
  }
}
if (nfail) process.exit(1);
