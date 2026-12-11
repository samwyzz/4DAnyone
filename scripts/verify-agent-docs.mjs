#!/usr/bin/env node
// verify-agent-docs v7
// Keeps a project's LLM-facing docs complete and current. Project-agnostic; copied into each repo by
// `node scripts/agent-docs.mjs init|update <repo>` in claude-hub (do not edit the copy, edit the hub version).
//   node scripts/verify-agent-docs.mjs [<dir> | --root <dir>]   exit 1 with one ERROR line per problem; any other argument is an error
// Checks:
//   1. An entry file exists (AGENTS.md or CLAUDE.md); each existing one is under 200 lines.
//   2. The entry files, together with their @imports, link docs/STATUS.md and docs/ARCHITECTURE.md (and any
//      `requiredDocs` from the config), and those files exist.
//   3. docs/ARCHITECTURE.md names every top-level source directory (see config).
//   4. Every .claude/rules/*.md has frontmatter with a non-empty `paths:` list whose globs each match a file.
//   5. Rule ids (headings like `## TOOLS-01 ...`) are unique; every cited id with a defined prefix is defined.
//   6. Every .claude/skills/*/SKILL.md has `name` and `description` in its frontmatter.
//   9. docs/decisions/INDEX.md exists and has a row for every docs/decisions/NNNN-*.md record (0000 is the template).
// Placeholders: `TODO(agent-docs)` left in the entry files, STATUS, ARCHITECTURE or skills is a WARN (an ERROR when
// the config sets "strict": true). HTML comments are ignored by every check, as Claude Code strips them too.
// Optional config, `.agent-docs.json` at the repo root (all keys optional):
//   {
//     "srcRoots":  ["src"],            // dirs whose children must be named in ARCHITECTURE.md as `<root>/<child>`;
//                                      // "." means the top-level dirs of the repo, named as `<dir>/`.
//                                      // Default: ["src"] when src/ exists, else ["."].
//     "groupDirs": ["src/tools"],      // like srcRoots, but a child may be named `<root>/<child>` or `<last>/<child>`
//     "skipDirs":  ["generated"],      // extra directory names ignored everywhere (adds to the built-in list)
//     "requiredDocs": ["docs/HOW-TO-EXTEND.md"],   // more docs the entry must link (default: STATUS, ARCHITECTURE)
//     "citationSkip": ["docs/design/"],            // path prefixes not scanned for cited rule ids
//     "foundations": ["config/**/*.yml"],          // globs the hub's foundation-gate treats as foundation files
//     "maxEntryLines": 200,
//     "strict": false
//   }
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const VERSION = 7;
const BUILTIN_SKIP = ["node_modules", ".git", "dist", "build", "out", "coverage", "tmp", ".next", ".venv", "venv", "__pycache__", "target", ".cache"];

const argv = process.argv.slice(2);
// One repo path, positional or after --root; no path means the checker's own repo. Anything else is an error: a path
// that was silently ignored once made a worker check the wrong repo (lesson verify-agent-docs-ignores-path).
const USAGE = "usage: node scripts/verify-agent-docs.mjs [<dir> | --root <dir>]";
function parseArgs(args) {
  let dir = null;
  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    if (a === "--root") {
      if (i + 1 >= args.length || args[i + 1].startsWith("--") || dir !== null) return { error: "--root needs exactly one directory" };
      dir = args[++i];
    } else if (a.startsWith("--root=")) {
      if (dir !== null || a.length === 7) return { error: "--root needs exactly one directory" };
      dir = a.slice(7);
    } else if (a.startsWith("-")) return { error: `unknown option ${a}` };
    else if (dir !== null) return { error: `unexpected extra argument ${a}` };
    else dir = a;
  }
  return { dir };
}
const parsed = parseArgs(argv);
if (parsed.error) { console.error(`${parsed.error}\n${USAGE}`); process.exit(2); }
const root = parsed.dir !== null
  ? path.resolve(parsed.dir)
  : path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
if (!fs.existsSync(root) || !fs.statSync(root).isDirectory()) { console.error(`not a directory: ${root}\n${USAGE}`); process.exit(2); }
// A parent git hook exports GIT_DIR and friends, which would point every git call below at the wrong repo.
const gitEnv = Object.fromEntries(Object.entries(process.env).filter(([k]) => !/^GIT_(DIR|WORK_TREE|INDEX_FILE|COMMON_DIR|PREFIX|OBJECT_DIRECTORY|NAMESPACE)$/.test(k)));

const problems = [];
const warnings = [];
const fail = (message) => problems.push(message);
const rel = (file) => path.relative(root, file).split(path.sep).join("/");
const exists = (file) => fs.existsSync(file);
const stripComments = (text) => text.replace(/<!--[\s\S]*?-->/g, "");
const read = (file) => fs.readFileSync(file, "utf8");
const readClean = (file) => stripComments(read(file));

let config = {};
const configFile = path.join(root, ".agent-docs.json");
if (exists(configFile)) {
  try { config = JSON.parse(read(configFile)); } catch (error) { fail(`.agent-docs.json is not valid JSON (${error.message})`); }
}
const list = (v, d) => (Array.isArray(v) ? v.filter((x) => typeof x === "string") : d);
const skipDirs = new Set([...BUILTIN_SKIP, ...list(config.skipDirs, [])]);
const maxEntryLines = Number.isInteger(config.maxEntryLines) ? config.maxEntryLines : 200;
const requiredDocs = list(config.requiredDocs, ["docs/STATUS.md", "docs/ARCHITECTURE.md"]);
const citationSkip = list(config.citationSkip, []);
const srcRoots = list(config.srcRoots, exists(path.join(root, "src")) ? ["src"] : ["."]);
const groupDirs = list(config.groupDirs, []);

function listDirs(dir) {
  if (!exists(dir)) return [];
  return fs.readdirSync(dir, { withFileTypes: true }).filter((e) => e.isDirectory()).map((e) => e.name).sort();
}

/** Relative posix paths of every file under `root`, skipping dependency, build and scratch folders. */
function walk(dir = root, out = []) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (skipDirs.has(entry.name)) continue;
      walk(full, out);
    } else out.push(rel(full));
  }
  return out;
}

function globToRegExp(glob) {
  const brace = glob.match(/\{([^{}]+)\}/);
  if (brace) {
    const options = brace[1].split(",").map((o) => globToRegExp(glob.replace(brace[0], o)).source);
    return new RegExp(options.join("|"));
  }
  let re = "";
  for (let i = 0; i < glob.length; i++) {
    const c = glob[i];
    if (c === "*") {
      if (glob[i + 1] === "*") {
        i++;
        if (glob[i + 1] === "/") { i++; re += "(?:.*/)?"; } else re += ".*";
      } else re += "[^/]*";
    } else if (c === "?") re += "[^/]";
    else re += c.replace(/[.+^${}()|[\]\\]/g, "\\$&");
  }
  return new RegExp(`^${re}$`);
}

function frontmatter(text) {
  const m = text.match(/^---\r?\n([\s\S]*?)\r?\n---/);
  return m ? m[1] : null;
}

function frontmatterPaths(block) {
  const lines = block.split(/\r?\n/);
  const start = lines.findIndex((l) => /^paths\s*:/.test(l));
  if (start < 0) return null;
  const inline = lines[start].replace(/^paths\s*:/, "").trim();
  if (inline) return inline.replace(/^\[|\]$/g, "").split(/,(?![^{]*\})/).map((s) => s.trim().replace(/^["']|["']$/g, "")).filter(Boolean); // commas inside {a,b} stay
  const out = [];
  for (const line of lines.slice(start + 1)) {
    const m = line.match(/^\s*-\s*(.+?)\s*$/);
    if (!m) break;
    out.push(m[1].replace(/^["']|["']$/g, ""));
  }
  return out;
}

const files = walk();

// 1 and 2. entry files, links
const entryNames = ["AGENTS.md", "CLAUDE.md"].filter((n) => exists(path.join(root, n)));
if (entryNames.length === 0) fail("no entry file: add AGENTS.md (and a CLAUDE.md that starts with @AGENTS.md)");
let combined = "";
const seenImports = new Set();
function addWithImports(file, owner, depth = 0) {
  const text = readClean(file);
  combined += `\n${text}`;
  if (depth >= 4) return;
  for (const m of text.matchAll(/^@(\S+)\s*$/gm)) {
    const imported = path.resolve(path.dirname(file), m[1]);
    if (!exists(imported)) { fail(`${owner} imports @${m[1]}, which does not exist`); continue; }
    if (seenImports.has(imported)) continue;
    seenImports.add(imported);
    addWithImports(imported, owner, depth + 1);
  }
}
for (const name of entryNames) {
  const file = path.join(root, name);
  const lines = read(file).split(/\r?\n/).length;
  if (lines >= maxEntryLines) fail(`${name} has ${lines} lines; keep it under ${maxEntryLines} (move procedures to a skill, area rules to .claude/rules/)`);
  addWithImports(file, name);
}
if (entryNames.length) {
  for (const doc of requiredDocs) {
    if (!combined.includes(doc)) fail(`the entry file (with its @imports) does not link ${doc}`);
    else if (!exists(path.join(root, doc))) fail(`${doc} is linked from the entry file but does not exist`);
  }
} else {
  for (const doc of requiredDocs) if (!exists(path.join(root, doc))) fail(`${doc} is missing`);
}

// 3. ARCHITECTURE.md covers the source directories
const archFile = path.join(root, "docs", "ARCHITECTURE.md");
if (exists(archFile)) {
  const arch = readClean(archFile);
  const esc = (s) => s.replace(/[.+^${}()|[\]\\]/g, "\\$&");
  // `src/core` or `src/core/` for a child of src; a top-level dir must be written with its slash (`app/`), so a plain word does not count.
  const mentions = (prefix, dir) => new RegExp(`(?:^|[^\\w./-])${prefix ? `${esc(prefix)}/${esc(dir)}(?![\\w-])` : `${esc(dir)}/`}`).test(arch);
  for (const base of srcRoots) {
    const dir = base === "." ? root : path.join(root, base);
    for (const child of listDirs(dir)) {
      if (child.startsWith(".") || skipDirs.has(child)) continue;
      if (base === "." && ["docs", "scripts", "tests", "test", "templates", "examples", "public", "assets"].includes(child) && !config.srcRoots) continue;
      const prefix = base === "." ? "" : base;
      if (!mentions(prefix, child)) fail(`docs/ARCHITECTURE.md does not mention ${prefix ? `${prefix}/` : ""}${child}/ (add it, with what it does)`);
    }
  }
  for (const group of groupDirs) {
    const last = group.split("/").pop();
    for (const child of listDirs(path.join(root, group))) {
      if (!mentions(group, child) && !mentions(last, child)) fail(`docs/ARCHITECTURE.md does not mention the group ${group}/${child}/`);
    }
  }
}

// 4 and 5. rules
const defined = new Map();
const rulesDir = path.join(root, ".claude", "rules");
const ruleFiles = exists(rulesDir) ? fs.readdirSync(rulesDir).filter((f) => f.endsWith(".md")).sort() : [];
for (const name of ruleFiles) {
  const text = readClean(path.join(rulesDir, name));
  const block = frontmatter(read(path.join(rulesDir, name)));
  const globs = block === null ? null : frontmatterPaths(block);
  if (!globs || globs.length === 0) fail(`.claude/rules/${name} needs frontmatter with a non-empty \`paths:\` list`);
  else {
    for (const glob of globs) {
      const re = globToRegExp(glob);
      if (!files.some((f) => re.test(f))) fail(`.claude/rules/${name}: glob "${glob}" matches no file`);
    }
  }
  for (const m of text.matchAll(/^#{2,3}\s+([A-Z][A-Z0-9]+-\d{2,})\b/gm)) {
    if (defined.has(m[1])) fail(`rule id ${m[1]} is defined twice (${defined.get(m[1])} and .claude/rules/${name})`);
    else defined.set(m[1], `.claude/rules/${name}`);
  }
}
if (defined.size > 0) {
  const prefixes = [...new Set([...defined.keys()].map((id) => id.split("-")[0]))];
  const citation = new RegExp(`\\b(?:${prefixes.join("|")})-\\d{2,}\\b`, "g");
  const self = new Set(["scripts/verify-agent-docs.mjs", "scripts/test-verify-agent-docs.mjs", "tests/test-verify-agent-docs.mjs"]);
  for (const f of files) {
    if (self.has(f) || !/\.(md|ts|tsx|js|mjs|cjs|py|go|rs)$/.test(f)) continue;
    if (citationSkip.some((p) => f.startsWith(p))) continue;
    let text = read(path.join(root, f));
    if (f.endsWith(".md")) text = stripComments(text);
    for (const id of new Set(text.match(citation) ?? [])) {
      if (!defined.has(id)) fail(`${f} cites rule ${id}, which is not defined in .claude/rules/`);
    }
  }
}

// 6. skills
const skillsDir = path.join(root, ".claude", "skills");
for (const dir of listDirs(skillsDir)) {
  const file = path.join(skillsDir, dir, "SKILL.md");
  if (!exists(file)) { fail(`.claude/skills/${dir}/SKILL.md is missing`); continue; }
  const block = frontmatter(read(file)) ?? "";
  for (const key of ["name", "description"]) {
    if (!new RegExp(`^${key}\\s*:\\s*\\S`, "m").test(block)) fail(`.claude/skills/${dir}/SKILL.md needs a \`${key}:\` in its frontmatter`);
  }
}

// 7. Cross-platform basics (2026-11-22: the hub had no .editorconfig and the template neither file, so Windows tools
// wrote CRLF working copies; the projects must work the same on Windows, macOS and Linux).
const attrsFile = path.join(root, ".gitattributes");
if (!exists(attrsFile) || !/^\*\s+text=auto\b[^\n]*\beol=lf\b/m.test(read(attrsFile))) {
  fail(".gitattributes must contain `* text=auto eol=lf` (LF in git and in checkouts on every OS)");
}
const editorFile = path.join(root, ".editorconfig");
if (!exists(editorFile) || !/^\[\*\][^[]*^end_of_line\s*=\s*lf\b/m.test(read(editorFile))) {
  fail(".editorconfig must set `end_of_line = lf` under `[*]` (so editors write LF on every OS)");
}

// 8. Engineering baseline: checks that exist but never run are worse than none (2026-11-22: global rule 7 said
// verify-agent-docs runs in pre-commit, but no project hook called it and the hub itself failed it).
if (!exists(path.join(root, ".gitignore"))) fail(".gitignore is missing");
// No hosted CI (owner decision 2026-11-22): the local pre-commit is the gate, so it must exist, run the checks and be active.
const hookFile = path.join(root, ".githooks", "pre-commit");
if (!exists(hookFile)) {
  fail(".githooks/pre-commit is missing (the local gate that runs the checks before every commit)");
} else {
  if (!/verify-agent-docs|agent-docs\.mjs/.test(read(hookFile))) fail(".githooks/pre-commit does not run verify-agent-docs (via the hub or a vendored copy)");
  // The local gate must run the tests, in pre-commit or pre-push (2026-11-22: claude-affine's hook built and checked
  // docs but never ran the suite, so a change broke a test unnoticed).
  const prePush = path.join(root, ".githooks", "pre-push");
  const gates = read(hookFile) + (exists(prePush) ? read(prePush) : "");
  if (!config.noTests && !/\b(test|tests|ci\.mjs|--test)\b/.test(gates.replace(/^#.*$/gm, ""))) {
    fail(".githooks/pre-commit or pre-push does not run the tests (or set \"noTests\": true in .agent-docs.json with a reason in docs/STATUS.md)");
  }
  const hookText = read(hookFile) + (exists(prePush) ? read(prePush) : "");
  // git exports GIT_DIR/GIT_INDEX_FILE/GIT_WORK_TREE to hooks; from a linked worktree, tools that create scratch repos
  // then act on the real repo (2026-12-04: core.bare=true written into a main repo). Hooks must unset them first.
  if (!/\bunset\b[^\n]*\bGIT_DIR\b/.test(hookText.replace(/^#.*$/gm, ""))) {
    fail(".githooks/pre-commit does not unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE before running checks (git exports them to hooks; scratch repos created by tests would act on the real repo)");
  }
  let hooksPath = "";
  try { hooksPath = execFileSync("git", ["-C", root, "config", "--get", "core.hooksPath"], { windowsHide: true, encoding: "utf8", env: gitEnv }).trim(); } catch { /* unset */ }
  if (exists(path.join(root, ".git")) && hooksPath.replace(/\/$/, "") !== ".githooks") {
    fail("the pre-commit hook is not active: run `git config core.hooksPath .githooks` in the repo");
  }
}
// core.bare=true on a repo with a work tree breaks every git command there; a leaked hook environment caused it once.
if (exists(path.join(root, ".git"))) {
  let bare = "";
  try { bare = execFileSync("git", ["-C", root, "config", "--get", "core.bare"], { windowsHide: true, encoding: "utf8", env: gitEnv }).trim(); } catch { /* unset */ }
  if (bare === "true") fail("core.bare=true in a repo with a work tree: run `git config core.bare false` (a git hook's leaked GIT_DIR usually causes this)");
}

// 9. Decision records (2026-11-22, lesson code-monkey-no-intake): directional choices leave a findable record, and the
// index is what SessionStart injects, so a record missing from it would be invisible to later sessions.
const decisionsDir = path.join(root, "docs", "decisions");
const indexFile = path.join(decisionsDir, "INDEX.md");
if (!exists(indexFile)) {
  fail("docs/decisions/INDEX.md is missing (one row per decision record; copy it from the hub template templates/agent-docs/docs/decisions/)");
} else {
  const index = readClean(indexFile);
  for (const f of fs.readdirSync(decisionsDir).sort()) {
    const m = f.match(/^(\d{4})-.+\.md$/);
    if (m && m[1] !== "0000" && !new RegExp(`^\\|\\s*${m[1]}\\s*\\|`, "m").test(index)) fail(`docs/decisions/${f} has no row in docs/decisions/INDEX.md`);
  }
}

// Placeholders left from the template
const placeholderFiles = [...entryNames, "docs/STATUS.md", "docs/ARCHITECTURE.md", ...ruleFiles.map((n) => `.claude/rules/${n}`),
  ...listDirs(skillsDir).map((d) => `.claude/skills/${d}/SKILL.md`)];
const todo = placeholderFiles.filter((f) => exists(path.join(root, f)) && /TODO\(agent-docs\)/.test(readClean(path.join(root, f))));
if (todo.length) (config.strict ? fail : (m) => warnings.push(m))(`TODO(agent-docs) placeholders remain in ${todo.join(", ")}`);

for (const w of warnings) console.error(`WARN: ${w}`);
if (problems.length > 0) {
  for (const p of problems) console.error(`ERROR: ${p}`);
  console.error(`verify-agent-docs v${VERSION}: ${problems.length} problem(s)`);
  process.exit(1);
}
console.log(JSON.stringify({ ok: true, version: VERSION, rules: defined.size, ruleFiles: ruleFiles.length, warnings: warnings.length }));
