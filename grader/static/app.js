"use strict";

(() => {
  const $ = (id) => document.getElementById(id);
  const activeRequests = new Set();
  const state = { rubric: null, assignmentDetails: "", gradingGuidance: "", models: [], catalog: [], services: [], runtimeTimer: null, runtimeBudget: 0, runtimeRequest: false, runtimeActions: new Set(), workspaceBusy: false, explanationSettings: null, explanations: [], explanationContext: null, explanationElements: new Map(), defaults: null, result: null, comparison: null, overrides: {}, revision: 0, pageEpoch: 0, busy: false, grading: false, initialized: false, expandedCriteria: new Set() };
  const DEFAULT_VISION_MODEL = "openbmb/minicpm-v4.7:1b";
  const MAX_ASSIGNMENT_CHARS = 200000;
  const MAX_REFERENCE_CHARS = 4000;
  const MAX_CRITERIA = 32;
  state.assignmentReference = { draft: "", applied: null, busy: false, epoch: 0, controller: null };
  let assignmentCacheRequest = 0;
  state.visionSettings = { model: DEFAULT_VISION_MODEL, auto_detect: true, detailed_crops: true };
  state.vision = { file: null, prepared: null, analysis: null, detected: [], nativeImported: false, busy: false, epoch: 0, controller: null, added: false };
  state.autograde = { runtimes: [], available: false, loaded: false, loading: false, busy: false, epoch: 0, controller: null, result: null };
  state.lint = { busy: false, epoch: 0, controller: null, result: null };
  state.student = { busy: false, epoch: 0, controller: null, activeKind: null, selected: new Set(), result: null, coverageResult: null };
  state.submissionMode = "document";
  state.documentImport = null;
  state.project = { excludedJava: new Set(), files: [], filename: "", loading: false, epoch: 0, controller: null };
  const modelLetter = (index) => String.fromCharCode(65 + index);
  const selectedEntries = () => state.models.filter((entry) => entry.enabled);
  const currentModels = () => selectedEntries().map((entry) => modelSettings(entry.settings));
  const modelName = (entry) => entry.settings.display_name || entry.settings.model || "Custom local model";
  const SERVICE_IDS = new Set(["clef", "startlux", "d3", "ollama", "vega"]);
  const PRESET_IDS = new Set(["laya", "clef", "startlux", "d3", "vega"]);

  const uid = (prefix) => `${prefix}-${crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random().toString(36).slice(2)}`}`;
  const clone = (value) => JSON.parse(JSON.stringify(value));
  const number = (value) => Number.isFinite(Number(value)) ? Number(value) : 0;
  const fmt = (value) => value == null ? "—" : number(value).toLocaleString(undefined, { maximumFractionDigits: 2 });
  const percent = (value) => value == null ? "—" : `${fmt(number(value) * 100)}%`;
  const maxFor = (criterion) => Math.max(0, ...criterion.levels.map((level) => number(level.points)));
  const node = (tag, className = "", text = "") => { const element = document.createElement(tag); if (className) element.className = className; if (text !== "") element.textContent = text; return element; };
  const namedInput = (tag, className, value, label) => { const element = node(tag, className); element.value = value; element.setAttribute("aria-label", label); element.setAttribute("autocomplete", "off"); return element; };

  function announce(message, error = false) {
    const element = $("global-status");
    element.textContent = message;
    element.className = `global-status${error ? " error" : ""}`;
    element.hidden = !message;
  }

  function status(id, message, error = false) {
    $(id).textContent = message;
    $(id).classList.toggle("error", error);
  }

  function showSettings(active) {
    for (const panel of ["model-settings", "explanation-settings"]) {
      $(panel).hidden = panel !== active;
      $(panel + "-toggle").setAttribute("aria-expanded", String(panel === active));
    }
    if (active === "model-settings") startRuntimePolling();
    else stopRuntimePolling();
  }

  function updateGuidanceState() {
    $("guidance-state").textContent = state.gradingGuidance.trim() ? "Active" : "Optional";
    $("rubric-guidance-state").textContent = state.rubric?.instructions?.trim() ? "Active" : "Optional";
  }

  function updateReviewTiming() {
    const enabled = state.explanationSettings?.enabled;
    $("review-timing").textContent = !enabled ? "Off" : $("explanation-timing").value === "on-request" ? "On request" : "Auto";
  }

  function setReviewVisible(visible) {
    $("results-section").hidden = !visible;
    $("jump-review").hidden = !visible;
    $("results-content").hidden = !visible;
    $("result-actions").hidden = !visible || !state.result;
  }

  function invalidate() {
    if ($("global-status").className === "global-status error") announce("");
    clearAutograde();
    state.revision += 1;
    if (state.result || state.comparison) {
      state.result = null;
      state.comparison = null;
      state.overrides = {};
      state.explanations = []; state.explanationContext = null; state.explanationElements.clear();
      $("results-content").replaceChildren();
      setReviewVisible(false);
      status("grading-status", "Inputs changed. Grade again to get an up-to-date result.");
    }
    if (state.grading) status("grading-status", "Inputs changed. The pending result will be discarded; grade again when it finishes.");
  }

  function updateRubricMeta() {
    if (!state.rubric) return;
    $("rubric-total").textContent = `${fmt(state.rubric.criteria.reduce((sum, criterion) => sum + maxFor(criterion), 0))} points`;
    $("criteria-count").textContent = `${state.rubric.criteria.length} ${state.rubric.criteria.length === 1 ? "criterion" : "criteria"}`;
  }

  function setCodeMode(enabled) {
    enabled = state.submissionMode === "project" || enabled;
    clearAutograde();
    $("submission-code").checked = !!enabled;
    $("submission-text").classList.toggle("source-code", !!enabled);
    $("submission-text").setAttribute("wrap", enabled ? "off" : "soft");
    $("submission-code-help").hidden = !enabled || state.submissionMode === "project";
    $("autograde-panel").hidden = !enabled;
    if (!enabled) $("autograde-panel").open = false;
    renderAutogradeControls();
  }

  function renderSubmissionMode() {
    const project = state.submissionMode === "project";
    $("student-tests-panel").hidden = !project;
    $("submission-name").placeholder = project ? "e.g. Project 2 — final submission" : "e.g. Essay — draft 01";
    $("document-input").hidden = project; $("project-input").hidden = !project;
    $("document-code-mode").hidden = project; $("submission-text").hidden = project;
    $("submission-text").readOnly = project; $("submission-text-label").hidden = project;
    $("autograde-filename").hidden = project; $("autograde-entrypoint").hidden = !project;
    $("autograde-source-label").textContent = project ? "Project entrypoint" : "Source filename";
    $("autograde-source-label").setAttribute("for", project ? "autograde-entrypoint" : "autograde-filename");
    $("autograde-source-help").textContent = project ? "Select a source file for the chosen runtime. All included project files are available to your tests." : "One filename, without folders. Match the runtime and the class name for Java.";
    $("mode-document").setAttribute("aria-pressed", String(!project)); $("mode-project").setAttribute("aria-pressed", String(project));
    $("submission-mode-help").textContent = project ? "Import a code archive. Review its source with your rubric, run instructor tests locally, or use both independent checks." : "Paste text or upload a document. Review its text and detected visuals before grading.";
    updateModelSummary();
  }

  function clearProject() {
    state.project.epoch += 1; state.project.controller?.abort();
    state.project.controller = null; state.project.loading = false;
    state.project.files = []; state.project.filename = ""; state.project.excludedJava.clear();
    state.student.selected.clear(); state.student.selectionKey = ""; clearStudentTests(); renderStudentTests();
    $("java-compile-sources").hidden = true; $("java-compile-list").replaceChildren();
    $("project-file").value = ""; $("project-browser").hidden = true;
    for (const id of ["project-tree", "project-summary", "project-preview-name", "project-preview-text", "project-preview-language"]) $(id).textContent = "";
    $("autograde-entrypoint").replaceChildren();
    showWarnings("project-warnings", []); status("project-status", "");
  }

  function selectSubmissionMode(mode) {
    if (!["document", "project"].includes(mode) || mode === state.submissionMode) return;
    if (state.busy && !state.documentImport) return;
    const hasSubmission = $("submission-text").value || $("submission-name").value || state.comparison ||
      state.documentImport || state.project.loading || state.project.files.length ||
      state.vision.busy || state.vision.file || state.vision.prepared;
    if (hasSubmission && !window.confirm("Switch workflows and clear this submission and its results? Your assignment and rubric will stay.")) return;
    state.submissionMode = mode;
    renderSubmissionMode();
    clearSubmission();
    status("grading-status", hasSubmission ? "Submission cleared. Your assignment, rubric and instructor tests are ready to reuse." : "");
  }

  function renderProjectEntrypoints() {
    const selected = $("autograde-entrypoint").value, runtime = selectedAutogradeRuntime();
    const files = state.project.files.filter((file) => !runtime?.extensions || runtime.extensions.some((ext) => (runtime.id === "java" ? file.path : file.path.toLowerCase()).endsWith(ext)));
    $("autograde-entrypoint").replaceChildren(...files.map((file) => { const option = node("option", "", file.path); option.value = file.path; return option; }));
    $("autograde-entrypoint").value = files.some((file) => file.path === selected) ? selected : files[0]?.path || "";
    renderJavaCompileSources(); renderStudentTests(); renderAutogradeControls();
  }

  const renderProjectSource = (files) => JSON.stringify(files.map((file) => ({ path: file.path, text: file.text })));

  function renderJavaCompileSources() {
    const visible = state.submissionMode === "project" && selectedAutogradeRuntime()?.id === "java" && state.project.files.length > 0;
    $("java-compile-sources").hidden = !visible;
    $("java-compile-list").replaceChildren();
    if (!visible) return;
    const entrypoint = $("autograde-entrypoint").value;
    state.project.excludedJava.delete(entrypoint);
    for (const file of state.project.files.filter((item) => item.path.endsWith(".java"))) {
      const label = node("label", "vision-review-check"), input = node("input");
      input.type = "checkbox"; input.value = file.path;
      input.checked = !state.project.excludedJava.has(file.path); input.disabled = file.path === entrypoint;
      input.addEventListener("change", () => {
        if (file.path === $("autograde-entrypoint").value) { input.checked = true; return; }
        if (input.checked) state.project.excludedJava.delete(file.path); else state.project.excludedJava.add(file.path);
        clearAutograde(false);
      });
      label.append(input, node("span", "", file.path + (input.disabled ? " (entrypoint required)" : "")));
      $("java-compile-list").append(label);
    }
  }

  const codeLineBreaks = (path) => /\.(?:[cm]?js|jsx|tsx?)$/i.test(path) ? /\r\n|[\r\n\u2028\u2029]/g : /\r\n|[\r\n]/g;

  function paintCodePreview(path, text, prefix) {
    const extension = path.split(".").pop().toLowerCase();
    const language = { py: "Python", java: "Java", c: "C", h: "C/C++", cpp: "C++", cc: "C++", cxx: "C++", hpp: "C++", js: "JavaScript", cjs: "JavaScript", mjs: "JavaScript", jsx: "JavaScript", ts: "TypeScript", tsx: "TypeScript", sql: "SQL", json: "JSON" }[extension];
    const preview = $(`${prefix}-text`); preview.textContent = "";
    $(`${prefix}-language`).textContent = language ? `${language} · read-only` : "Plain text · read-only";
    if (!text) { preview.textContent = "(Empty file)"; return; }
    // Keep large files complete while bounding highlighting work and DOM nodes.
    if (text.length > 100000 || (text.match(codeLineBreaks(path)) || []).length > 3000) {
      preview.textContent = text; $(`${prefix}-language`).textContent = "Plain text · large file · read-only"; return;
    }
    let lineNumber = 1, line = node("span", "code-line"), tokens = 0;
    line.setAttribute("data-line", lineNumber); preview.append(line);
    const append = (value, className = "") => {
      for (const part of value.split(new RegExp(`(${codeLineBreaks(path).source})`))) {
        if (!part) continue;
        line.append(node("span", className, part));
        if (new RegExp(`^(?:${codeLineBreaks(path).source})$`).test(part)) { line = node("span", "code-line"); line.setAttribute("data-line", ++lineNumber); preview.append(line); }
      }
    };
    if (!language) { append(text); return; }
    const keywords = new Set("False None True and as assert async await break case catch class const continue def default del do else elif enum except export extends false finally for from function if implements import in instanceof interface is lambda let new not null of or pass private protected public raise return select from where join inner outer left right on group by order having limit insert into update delete create table primary key foreign references distinct as static struct super switch this throw throws true try typedef typeof union var void volatile while with yield int float double char boolean bool long short unsigned signed String final package print".split(" "));
    const pattern = /\/\*[\s\S]*?(?:\*\/|$)|\/\/[^\r\n]*|#[^\r\n]*|--[^\r\n]*|"(?:\\[\s\S]|[^"\\])*"|'(?:\\[\s\S]|[^'\\])*'|`(?:\\[\s\S]|[^`\\])*`|\b[A-Za-z_$][\w$]*\b|\b\d+(?:\.\d+)?\b/g;
    let cursor = 0;
    for (const match of text.matchAll(pattern)) {
      if (++tokens > 20000) { preview.textContent = text; $(`${prefix}-language`).textContent = "Plain text · large file · read-only"; return; }
      append(text.slice(cursor, match.index)); const value = match[0];
      const comment = value.startsWith("/*") || value.startsWith("//") || (extension === "py" && value.startsWith("#")) || (extension === "sql" && value.startsWith("--"));
      const kind = comment ? "code-comment" : /^["'`]/.test(value) ? "code-string" : /^\d/.test(value) ? "code-number" : keywords.has(extension === "sql" ? value.toLowerCase() : value) ? "code-keyword" : "";
      append(value, kind); cursor = match.index + value.length;
    }
    append(text.slice(cursor));
  }

  function renderCodePreview(path, text, options = {}) {
    const prefix = options.prefix || "project-preview";
    paintCodePreview(path, text, prefix);
    const issue = $(`${prefix}-issue`); issue.textContent = options.message || ""; issue.hidden = !options.message;
    if (!options.line) return;
    const preview = $(`${prefix}-text`);
    let target = [...preview.children].find((item) => item.getAttribute("data-line") === String(options.line));
    if (!target) {
      // Large-file fallback: keep all source, adding only three bounded spans.
      let line = 1, start = 0, end = text.length;
      for (const match of text.matchAll(codeLineBreaks(path))) {
        if (line === options.line) { end = match.index + match[0].length; break; }
        line += 1; start = match.index + match[0].length;
      }
      if (line !== options.line) return;
      target = node("span", "code-line", text.slice(start, end)); target.setAttribute("data-line", options.line);
      preview.textContent = ""; preview.append(node("span", "", text.slice(0, start)), target, node("span", "", text.slice(end)));
    }
    target.className += " code-target-line"; target.setAttribute("tabindex", "-1");
    target.setAttribute("aria-label", `Line ${options.line}: ${options.message || "Code issue"}`);
    target.focus({ preventScroll: true }); target.scrollIntoView({ block: "center", behavior: "auto" });
  }

  function renderLintFindings(result, payload, epoch) {
    const projectMode = Array.isArray(payload.project_files);
    const files = projectMode ? payload.project_files : [{ path: payload.source_filename, text: payload.source_code }];
    const byPath = new Map(files.map((file) => [file.path, file]));
    const lineCounts = new Map(files.map((file) => [file.path, (file.text.match(codeLineBreaks(file.path)) || []).length + 1]));
    const resolvePath = (raw) => {
      raw = raw.trim();
      if (/[:\\\u0000-\u001f]/.test(raw) || raw.split("/").some((part) => part === ".." || part === ".")) return null;
      const prefix = projectMode ? (raw.startsWith("/work/project/") ? "/work/project/" : "project/") : "/work/";
      // Runtime prefixes identify the submitted root, even if the project itself
      // contains another folder named project. Never resolve that prefix as a file.
      if (raw.startsWith(prefix)) {
        const path = raw.slice(prefix.length);
        return byPath.has(path) ? path : null;
      }
      return byPath.has(raw) ? raw : null;
    };
    const seen = new Set(), findings = [];
    const add = (path, line, column, message) => {
      const file = byPath.get(path); if (!file || findings.length >= 200) return;
      line = Number(line); column = column == null ? null : Number(column);
      if (!Number.isSafeInteger(line) || line < 1 || line > lineCounts.get(path) || (column !== null && (!Number.isSafeInteger(column) || column < 1 || column > 200001))) return;
      message = message.trim().slice(0, 1000);
      const key = JSON.stringify([path, line, column, message]); if (seen.has(key) || findings.length >= 200) return;
      seen.add(key); findings.push({ path, line, column, message });
    };
    for (const output of [result.stdout, result.stderr]) {
      let header = null, javaEchoLines = 0;
      for (const line of output.slice(0, 100000).split(/\r?\n/)) {
        if (javaEchoLines > 0) { javaEchoLines -= 1; continue; }
        // Submitted paths cannot contain colons. Split once instead of retrying
        // a path/number pattern at every colon in untrusted echoed source.
        const colon = line.indexOf(":");
        const located = colon < 0 ? null : line.slice(colon + 1).match(/^(\d+)(?::(\d+))?:[ \t]*(.*)/);
        if (located) {
          if (payload.runtime_id === "java" && !line.startsWith("/work/")) continue;
          add(resolvePath(line.slice(0, colon)), located[1], located[2], located[3]);
          if (payload.runtime_id === "java") javaEchoLines = 2; // javac source echo and caret
          continue;
        }
        const stylish = line.match(/^\s*(\d+):(\d+)\s+(error|warning)\s+(.+)$/);
        if (stylish && header) { add(header, stylish[1], stylish[2], `${stylish[3]}: ${stylish[4]}`); continue; }
        header = resolvePath(line);
      }
    }
    const list = $("lint-findings"); list.replaceChildren(); list.hidden = !findings.length;
    for (const finding of findings) {
      const button = node("button", "lint-finding", `${finding.path}:${finding.line}${finding.column ? `:${finding.column}` : ""} — ${finding.message}`); button.type = "button";
      button.addEventListener("click", () => {
        if (epoch !== state.lint.epoch || projectMode !== (state.submissionMode === "project")) return;
        const file = byPath.get(finding.path);
        if (projectMode) {
          if (!state.project.files.some((current) => current.path === file.path && current.text === file.text)) return;
          showProjectFile(finding.path, finding);
        } else {
          if ($("submission-text").value !== file.text || $("autograde-filename").value.trim() !== file.path) return;
          $("lint-source").hidden = false; $("lint-source-name").textContent = file.path;
          renderCodePreview(file.path, file.text, { ...finding, prefix: "lint-source" });
        }
      });
      list.append(button);
    }
  }

  function showProjectFile(path, options = {}) {
    const file = state.project.files.find((item) => item.path === path);
    if (!file) return;
    $("project-preview-name").textContent = file.path;
    renderCodePreview(file.path, file.text, options);
    for (const button of $("project-tree").querySelectorAll("button")) button.setAttribute("aria-pressed", String(button.value === path));
  }

  async function extractProject(file) {
    if (!file || state.busy || state.submissionMode !== "project") return;
    if (file.size > 15 * 1024 * 1024 || !/\.(zip|tar|tar\.gz|tgz)$/i.test(file.name)) { status("project-status", "Choose one ZIP, TAR, TAR.GZ, or TGZ archive up to 15 MB.", true); return; }
    clearSubmission();
    const project = state.project, epoch = project.epoch, pageEpoch = state.pageEpoch;
    project.loading = true; project.controller = new AbortController();
    $("grade-button").disabled = true; renderAutogradeControls();
    status("project-status", "Reading project files locally. No code is running…");
    const form = new FormData(); form.append("file", file);
    try {
      const data = await api("/api/code-project/extract", { method: "POST", body: form, signal: project.controller.signal }, 60000);
      if (epoch !== project.epoch || pageEpoch !== state.pageEpoch || state.submissionMode !== "project") return;
      if (!Array.isArray(data.files) || !data.files.length || data.files.some((item) => !item || typeof item.path !== "string" || !item.path || typeof item.text !== "string") || new Set(data.files.map((item) => item.path)).size !== data.files.length || typeof data.source_text !== "string" || !data.source_text.trim()) throw new Error("The local server returned an invalid code project.");
      if (data.source_text !== renderProjectSource(data.files)) throw new Error("The local server returned a mismatched project preview.");
      project.files = data.files.map((item) => ({ path: item.path, text: item.text })); project.filename = file.name;
      $("submission-name").value = file.name; $("submission-text").value = data.source_text;
      $("project-tree").replaceChildren(...project.files.map((item) => {
        const button = node("button", "project-file-button", item.path); button.type = "button"; button.value = item.path;
        button.addEventListener("click", () => showProjectFile(item.path)); return button;
      }));
      $("project-summary").textContent = `${file.name} · ${project.files.length} included files · previews are read-only`;
      $("project-browser").hidden = false; showProjectFile(project.files[0].path);
      showWarnings("project-warnings", Array.isArray(data.warnings) ? data.warnings : []);
      renderProjectEntrypoints(); invalidate(); updateTextMeta();
      status("project-status", "Project imported. Review included files, choose your runtime and tests, then run either check explicitly.");
    } catch (error) { if (epoch === project.epoch && pageEpoch === state.pageEpoch) status("project-status", error.message, true); }
    finally { if (epoch === project.epoch && pageEpoch === state.pageEpoch) { project.loading = false; project.controller = null; setBusy(state.busy); } }
  }

  function clearAutograde(clearDiagnostics = true) {
    if (clearDiagnostics) clearLint();
    const review = state.autograde;
    review.epoch += 1;
    review.controller?.abort();
    review.controller = null; review.busy = false; review.result = null;
    $("autograde-result").hidden = true;
    for (const id of ["autograde-result-title", "autograde-result-detail", "autograde-stdout", "autograde-stderr"]) $(id).textContent = "";
    status("autograde-status", "");
    renderAutogradeControls();
  }

  function clearLint() {
    const review = state.lint; review.epoch += 1; review.controller?.abort();
    review.controller = null; review.busy = false; review.result = null;
    $("lint-result").hidden = true;
    $("lint-findings").replaceChildren(); $("lint-findings").hidden = true; $("lint-source").hidden = true;
    for (const id of ["lint-source-name", "lint-source-language", "lint-source-text", "lint-source-issue", "project-preview-issue"]) $(id).textContent = "";
    $("project-preview-issue").hidden = true;
    for (const target of $("project-preview-text").querySelectorAll(".code-target-line")) { target.className = "code-line"; target.removeAttribute("tabindex"); target.removeAttribute("aria-label"); }
    for (const id of ["lint-result-title", "lint-result-detail", "lint-stdout", "lint-stderr"]) $(id).textContent = "";
    status("lint-status", ""); renderAutogradeControls();
  }

  function selectedAutogradeRuntime() {
    return state.autograde.runtimes.find((runtime) => runtime.id === $("autograde-runtime").value);
  }

  function studentJavaRunner() {
    return selectedAutogradeRuntime()?.id === "java" && ["maven", "gradle"].includes($("student-java-runner").value) ? $("student-java-runner").value : "junit";
  }

  function studentRunnerReady(runtime) {
    const runner = studentJavaRunner();
    const builds = Array.isArray(runtime?.build_runners) ? runtime.build_runners : [];
    return runner === "junit" ? runtime?.student_tests_installed === true : builds.find(item => item.id === runner)?.installed === true;
  }

  function renderAutogradeControls() {
    const review = state.autograde, runtime = selectedAutogradeRuntime();
    $("autograde-run").disabled = !state.initialized || state.busy || state.vision.busy || state.project.loading || review.busy || state.lint.busy || state.student.busy || !$("submission-code").checked || !review.available || !runtime?.installed || !$("submission-text").value.trim() || !$("autograde-tests").value.trim() || (state.submissionMode === "project" && !$("autograde-entrypoint").value);
    $("autograde-run").textContent = review.busy ? "Running local tests…" : "Run local tests";
    const lintReady = runtime?.lint_installed === true;
    $("lint-run").disabled = !state.initialized || state.busy || state.vision.busy || state.project.loading || review.busy || state.lint.busy || state.student.busy || !$("submission-code").checked || !review.available || !lintReady || !$("submission-text").value.trim() || (state.submissionMode === "project" && !$("autograde-entrypoint").value);
    $("lint-run").textContent = state.lint.busy ? "Running local code checks…" : "Run local code checks";
    $("lint-setup").textContent = runtime ? (lintReady ? `${runtime.lint_label || "Code checks"} is installed. Runs only when requested; no scores change.` : `${runtime.lint_label || "Code checks"} is not installed. Follow Set up runtimes, then refresh. Downloads require your permission.`) : "Choose a runtime to see available local code checks.";
    $("autograde-runtime").disabled = review.loading || review.busy || state.lint.busy || state.student.busy;
    $("autograde-refresh").disabled = review.loading || review.busy || state.lint.busy || state.student.busy;
    $("autograde-template").disabled = !runtime || review.busy || state.lint.busy || state.student.busy;
    const blocked = !state.initialized || state.busy || state.vision.busy || state.project.loading || review.busy || state.lint.busy || state.student.busy;
    const build = studentJavaRunner() !== "junit";
    $("student-tests-run").disabled = blocked || state.submissionMode !== "project" || !review.available || !studentRunnerReady(runtime) || (build ? !$("student-build-root").value : !state.student.selected.size);
    $("student-coverage-read").disabled = blocked || state.submissionMode !== "project" || !state.project.files.length;
    $("student-coverage-collect").disabled = blocked || (!build && runtime?.student_coverage_supported !== true);
    if (!build && runtime?.student_coverage_supported !== true) $("student-coverage-collect").checked = false;
    $("student-java-runner").disabled = blocked;
    $("student-build-root").disabled = blocked;
  }

  function clearStudentTests(kind = "all") {
    const review = state.student;
    // A runtime/test setting does not change an imported report. Keep the
    // unrelated result and its pending read intact when only tests change.
    if (!review.busy || kind === "all" || review.activeKind === kind) {
      review.epoch += 1; review.controller?.abort();
      review.controller = null; review.busy = false; review.activeKind = null;
      status("student-tests-status", "");
    }
    if (kind !== "coverage") { review.result = null; $("student-tests-output").textContent = ""; }
    if (kind !== "tests") { review.coverageResult = null; $("student-coverage-output").textContent = ""; }
  }

  function renderStudentTests() {
    const runtime = selectedAutogradeRuntime(), list = $("student-test-files"); list.replaceChildren();
    if (!$("student-java-runner").value) $("student-java-runner").value = "junit";
    const runner = studentJavaRunner(), build = runner !== "junit";
    $("student-java-options").hidden = runtime?.id !== "java";
    $("student-build-root-field").hidden = !build;
    $("student-test-selection").hidden = build;
    $("student-build-help").hidden = !build;
    const manifests = runner === "maven" ? ["pom.xml"] : ["build.gradle", "build.gradle.kts", "settings.gradle", "settings.gradle.kts"];
    const roots = [...new Set(state.project.files.filter(file => manifests.includes(file.path.split("/").pop())).map(file => file.path.includes("/") ? file.path.slice(0, file.path.lastIndexOf("/")) : "."))].sort();
    const selectedRoot = $("student-build-root").value;
    $("student-build-root").replaceChildren(...roots.map(root => { const option = node("option", "", root === "." ? "Project root" : root); option.value = root; return option; }));
    $("student-build-root").value = roots.includes(selectedRoot) ? selectedRoot : roots[0] || "";
    $("student-timeout").max = build ? "120" : "30";
    if (Number($("student-timeout").value) > (build ? 120 : 30)) $("student-timeout").value = "15";
    // Test loaders require canonical lowercase suffixes even though project
    // source files may use other casing (for example, Python imports and ESM).
    const files = state.project.files.filter(file => ["c","cpp"].includes(runtime?.id) ? file.path.endsWith(".sh") : runtime?.extensions?.some(ext => file.path.endsWith(ext)));
    const selectionKey = (runtime?.id || "") + ":" + JSON.stringify(files.map(file => file.path));
    if (state.student.selectionKey !== selectionKey) {
      state.student.selectionKey = selectionKey;
      state.student.selected = new Set(files.filter(file => /(?:^|\/)(?:test[^/]*|[^/]*[._]test[^/]*)$/i.test(file.path) || /Tests?\.java$/.test(file.path)).map(file => file.path));
    }
    const paths = new Set(files.map(file => file.path));
    for (const path of state.student.selected) if (!paths.has(path)) state.student.selected.delete(path);
    for (const file of files) {
      const label = node("label", "vision-review-check"), input = node("input"); input.type = "checkbox"; input.value = file.path;
      input.checked = state.student.selected.has(file.path);
      input.addEventListener("change", () => { if (input.checked) state.student.selected.add(file.path); else state.student.selected.delete(file.path); clearStudentTests("tests"); renderAutogradeControls(); });
      label.append(input, node("span", "", file.path)); list.append(label);
    }
    $("student-tests-help").textContent = !studentRunnerReady(runtime) ? "Student test runtime unavailable. Follow Set up runtimes, then refresh. No downloads start automatically." : build ? (roots.length ? "The selected build runs its standard test task, including its configured tests. All project files remain available to the offline build." : `No ${runner === "maven" ? "pom.xml" : "Gradle build or settings file"} was found in this archive.`) : "Select the student test files to run; test filenames must use lowercase extensions. C/C++ use shell test harnesses that compile and run the project. Tests run only when requested.";
  }

  async function runStudentEvidence(coverageOnly = false) {
    const review = state.student, runtime = selectedAutogradeRuntime();
    if (review.busy || state.autograde.busy || state.lint.busy || state.busy || state.vision.busy || state.project.loading) return;
    if (state.submissionMode !== "project" || !state.project.files.length) return;
    const runner = studentJavaRunner(), build = runner !== "junit";
    const timeout = Number($("student-timeout").value), maximum = build ? 120 : 30;
    if (!coverageOnly && (!state.autograde.available || !studentRunnerReady(runtime) || (build ? !$("student-build-root").value : !review.selected.size) || !Number.isInteger(timeout) || timeout < 1 || timeout > maximum)) {
      status("student-tests-status", `Choose an installed runtime, ${build ? "select a build root" : "select student tests"}, and set a 1–${maximum} second time limit.`, true); return;
    }
    const kind = coverageOnly ? "coverage" : "tests";
    clearStudentTests(kind); const epoch = review.epoch, pageEpoch = state.pageEpoch;
    review.busy = true; review.activeKind = kind; review.controller = new AbortController(); renderAutogradeControls();
    status("student-tests-status", coverageOnly ? "Reading submitted coverage reports locally…" : "Running selected student tests locally…");
    try {
      const payload = { project_files: state.project.files.map(file => ({path:file.path,text:file.text})) };
      if (!coverageOnly) {
        Object.assign(payload, {runtime_id:runtime.id,test_paths:build ? [] : [...review.selected],timeout_seconds:timeout,collect_coverage:!!$("student-coverage-collect").checked});
        if (build) Object.assign(payload, {java_runner:runner,build_root:$("student-build-root").value});
      }
      const requestTimeout = coverageOnly ? 30000 : (timeout + 90) * 1000;
      const result = await api(coverageOnly ? "/api/autograde/coverage" : "/api/autograde/student-tests", {...jsonRequest(payload),signal:review.controller.signal}, requestTimeout);
      if (epoch !== review.epoch || pageEpoch !== state.pageEpoch) return;
      if (coverageOnly) {
        if (!Array.isArray(result.reports) || !Array.isArray(result.warnings) || result.advisory_only !== true) throw new Error("Invalid local coverage response.");
        review.coverageResult = result;
        $("student-coverage-output").textContent = result.reports.map(report => `${report.path} · ${report.format} · student-supplied, unverified\nLines: ${report.line_total == null ? "unavailable" : `${report.line_covered}/${report.line_total} (${report.line_percent == null ? "n/a" : fmt(report.line_percent) + "%"})`}\nBranches: ${report.branch_total == null ? "unavailable" : `${report.branch_covered}/${report.branch_total} (${report.branch_percent == null ? "n/a" : fmt(report.branch_percent) + "%"})`}`).concat(result.warnings).join("\n\n") || "No supported coverage reports found in this archive.";
      } else {
        if (!["passed","failed","timeout","error"].includes(result.status) || result.advisory_only !== true || typeof result.stdout !== "string" || typeof result.stderr !== "string") throw new Error("Invalid local student-test response.");
        review.result = result;
        $("student-tests-output").textContent = [result.status, result.message, result.build_note, result.coverage_note, result.stdout, result.stderr].filter(Boolean).join("\n\n");
      }
      status("student-tests-status", "Evidence ready. Student tests and coverage do not prove correctness. Model and instructor scores are unchanged.");
    } catch (error) { if (epoch === review.epoch && pageEpoch === state.pageEpoch) status("student-tests-status",error.message,true); }
    finally { if (epoch === review.epoch && pageEpoch === state.pageEpoch) {review.busy=false;review.controller=null;review.activeKind=null;renderAutogradeControls();} }
  }

  async function refreshAutogradeRuntimes() {
    const review = state.autograde;
    if (review.loading || review.busy || state.lint.busy || state.student.busy) return;
    const pageEpoch = state.pageEpoch, selected = $("autograde-runtime").value;
    review.loading = true; renderAutogradeControls();
    status("autograde-runtime-status", "Checking the local Docker runtime and installed images…");
    try {
      const result = await api("/api/autograde/runtimes", {}, 30000);
      if (pageEpoch !== state.pageEpoch) return;
      if (typeof result.available !== "boolean" || !Array.isArray(result.runtimes) || result.runtimes.some((item) => !item || typeof item.id !== "string" || typeof item.label !== "string" || typeof item.image !== "string" || typeof item.source_filename !== "string" || typeof item.test_template !== "string" || (item.project_test_template !== undefined && typeof item.project_test_template !== "string") || (item.extensions !== undefined && (!Array.isArray(item.extensions) || item.extensions.some((ext) => typeof ext !== "string"))) || (item.lint_installed !== undefined && typeof item.lint_installed !== "boolean") || (item.lint_label !== undefined && typeof item.lint_label !== "string") || typeof item.installed !== "boolean")) throw new Error("The local server returned an invalid runtime list.");
      review.runtimes = result.runtimes; review.available = result.available; review.loaded = true;
      $("autograde-runtime").replaceChildren(...review.runtimes.map((runtime) => {
        const option = node("option", "", `${runtime.label}${runtime.installed ? "" : " · image not installed"}`); option.value = runtime.id; return option;
      }));
      $("autograde-runtime").value = review.runtimes.some((runtime) => runtime.id === selected) ? selected : (review.runtimes.find((runtime) => runtime.installed)?.id || review.runtimes[0]?.id || "");
      if (!$("autograde-filename").value) $("autograde-filename").value = selectedAutogradeRuntime()?.source_filename || "";
      renderProjectEntrypoints();
      status("autograde-runtime-status", typeof result.message === "string" ? result.message : (result.available ? "Local Docker is ready. Choose an installed runtime." : "Local Docker is unavailable."), !result.available);
    } catch (error) {
      if (pageEpoch === state.pageEpoch) { review.available = false; status("autograde-runtime-status", error.message, true); }
    } finally { review.loading = false; if (pageEpoch === state.pageEpoch) renderAutogradeControls(); }
  }

  async function runAutograde() {
    const review = state.autograde, runtime = selectedAutogradeRuntime();
    if (review.busy || state.lint.busy || state.student.busy || state.busy || state.vision.busy || state.project.loading) return;
    const projectMode = state.submissionMode === "project";
    const filename = projectMode ? $("autograde-entrypoint").value : $("autograde-filename").value.trim(), timeout = Number($("autograde-timeout").value);
    const source = projectMode ? state.project.files.find((file) => file.path === filename)?.text || "" : $("submission-text").value, tests = $("autograde-tests").value;
    if (!$("submission-code").checked || !source.trim()) { status("autograde-status", "Add source code and enable Review as source code before running tests.", true); return; }
    if (!review.available || !runtime?.installed) { status("autograde-status", "Choose an installed local runtime. Refresh runtimes after setup.", true); return; }
    if (runtime.id === "java" && (!filename.endsWith(".java") || (projectMode && state.project.files.some((file) => file.path.toLowerCase().endsWith(".java") && !file.path.endsWith(".java"))))) { status("autograde-status", "Java source filenames must use the lowercase .java extension. Rename them before running local tests.", true); return; }
    if (!projectMode && !/^[A-Za-z][A-Za-z0-9_-]{0,90}\.[A-Za-z0-9]{1,8}$/.test(filename)) { status("autograde-status", "Use a simple source filename starting with a letter, with one extension and no folders.", true); return; }
    if (!tests.trim()) { status("autograde-status", "Enter your instructor test script first.", true); return; }
    if (!Number.isInteger(timeout) || timeout < 1 || timeout > 30) { status("autograde-status", "Choose a whole-number time limit from 1 to 30 seconds.", true); return; }
    clearAutograde(false);
    const epoch = review.epoch, pageEpoch = state.pageEpoch;
    review.busy = true; review.controller = new AbortController(); renderAutogradeControls();
    status("autograde-status", `Running ${runtime.label} tests locally. Editing the source or tests discards the result; the container remains bounded by its time limit.`);
    try {
      const payload = { runtime_id: runtime.id, source_filename: filename, source_code: source, test_code: tests, timeout_seconds: timeout };
      if (projectMode) payload.project_files = clone(state.project.files.filter((file) => runtime.id !== "java" || !file.path.endsWith(".java") || file.path === filename || !state.project.excludedJava.has(file.path)));
      const result = await api("/api/autograde/run", { ...jsonRequest(payload), signal: review.controller.signal }, (timeout + 90) * 1000);
      if (epoch !== review.epoch || pageEpoch !== state.pageEpoch) return;
      if (!["passed", "failed", "timeout", "error"].includes(result.status) || typeof result.stdout !== "string" || typeof result.stderr !== "string" || typeof result.timed_out !== "boolean" || typeof result.truncated !== "boolean" || !(result.exit_code === null || Number.isInteger(result.exit_code)) || result.advisory_only !== true) throw new Error("The local server returned an invalid test result.");
      review.result = result;
      $("autograde-result-title").textContent = { passed: "Test script passed", failed: "Test script failed", timeout: "Test time limit reached", error: "Tests could not complete" }[result.status];
      $("autograde-result-detail").textContent = [result.exit_code === null ? "No exit code." : `Exit code: ${result.exit_code}.`, result.timed_out ? "Stopped at the time limit." : "", result.truncated ? "Output was truncated at the local output limit." : "", typeof result.message === "string" ? result.message : "", "Model and instructor scores are unchanged."].filter(Boolean).join(" ");
      $("autograde-stdout").textContent = result.stdout || "(No standard output)";
      $("autograde-stderr").textContent = result.stderr || "(No standard error)";
      $("autograde-result").hidden = false;
      status("autograde-status", "Local test request finished. Review the test coverage and output before deciding a score.", result.status !== "passed");
    } catch (error) { if (epoch === review.epoch && pageEpoch === state.pageEpoch) status("autograde-status", error.message, true); }
    finally { if (epoch === review.epoch && pageEpoch === state.pageEpoch) { review.busy = false; review.controller = null; renderAutogradeControls(); } }
  }

  async function runLint() {
    const review = state.lint, runtime = selectedAutogradeRuntime();
    if (review.busy || state.autograde.busy || state.student.busy || state.busy || state.vision.busy || state.project.loading) return;
    const projectMode = state.submissionMode === "project";
    const filename = projectMode ? $("autograde-entrypoint").value : $("autograde-filename").value.trim(), timeout = Number($("autograde-timeout").value);
    const source = projectMode ? state.project.files.find((file) => file.path === filename)?.text || "" : $("submission-text").value;
    if (!$("submission-code").checked || !source.trim()) { status("lint-status", "Add source code before running local code checks.", true); return; }
    if (!state.autograde.available || runtime?.lint_installed !== true) { status("lint-status", "The selected code checker is not installed. Follow Set up runtimes, then refresh. No download starts automatically.", true); return; }
    if (runtime.id === "java" && (!filename.endsWith(".java") || (projectMode && state.project.files.some((file) => file.path.toLowerCase().endsWith(".java") && !file.path.endsWith(".java"))))) { status("lint-status", "Java source filenames must use the lowercase .java extension. Rename them before running code checks.", true); return; }
    if (!projectMode && !/^[A-Za-z][A-Za-z0-9_-]{0,90}\.[A-Za-z0-9]{1,8}$/.test(filename)) { status("lint-status", "Use a simple source filename starting with a letter, with one extension and no folders.", true); return; }
    if (!Number.isInteger(timeout) || timeout < 1 || timeout > 30) { status("lint-status", "Choose a whole-number time limit from 1 to 30 seconds.", true); return; }
    clearLint(); const epoch = review.epoch, pageEpoch = state.pageEpoch;
    review.busy = true; review.controller = new AbortController(); renderAutogradeControls();
    status("lint-status", `Running ${runtime.lint_label || "code checks"} locally. Source is checked without running the submitted program.`);
    try {
      const payload = { runtime_id: runtime.id, source_filename: filename, source_code: source, timeout_seconds: timeout };
      if (projectMode) payload.project_files = clone(state.project.files);
      const result = await api("/api/autograde/lint", { ...jsonRequest(payload), signal: review.controller.signal }, (timeout + 90) * 1000);
      if (epoch !== review.epoch || pageEpoch !== state.pageEpoch) return;
      if (!["passed", "failed", "timeout", "error"].includes(result.status) || typeof result.stdout !== "string" || typeof result.stderr !== "string" || typeof result.timed_out !== "boolean" || typeof result.truncated !== "boolean" || !(result.exit_code === null || Number.isInteger(result.exit_code)) || result.advisory_only !== true) throw new Error("The local server returned invalid code-check results.");
      review.result = result;
      $("lint-result-title").textContent = { passed: "Code checks completed", failed: "Code issues reported", timeout: "Code-check time limit reached", error: "Code checks could not complete" }[result.status];
      $("lint-result-detail").textContent = [typeof result.diagnostic_label === "string" ? result.diagnostic_label : runtime.lint_label || "Local code checks", result.exit_code === null ? "No exit code." : `Exit code: ${result.exit_code}.`, result.truncated ? "Output was truncated at the local output limit." : "", typeof result.message === "string" ? result.message : "", "Review warnings below even when the checker exits successfully. Model and instructor scores are unchanged."].filter(Boolean).join(" ");
      $("lint-stdout").textContent = result.stdout || "(No standard output)";
      $("lint-stderr").textContent = result.stderr || "(No standard error)";
      renderLintFindings(result, payload, epoch);
      $("lint-result").hidden = false;
      status("lint-status", "Local code checks finished. Findings are advisory and do not assign or deduct points.", result.status !== "passed");
    } catch (error) { if (epoch === review.epoch && pageEpoch === state.pageEpoch) status("lint-status", error.message, true); }
    finally { if (epoch === review.epoch && pageEpoch === state.pageEpoch) { review.busy = false; review.controller = null; renderAutogradeControls(); } }
  }

  function updateAssignmentMeta() {
    const length = Array.from($("assignment-details").value).length;
    const overLimit = length > MAX_ASSIGNMENT_CHARS;
    $("assignment-char-count").textContent = `${length.toLocaleString()} / ${MAX_ASSIGNMENT_CHARS.toLocaleString()} characters${overLimit ? " · over the limit" : ""}`;
    $("assignment-char-count").classList.toggle("over-limit", overLimit);
    $("assignment-details").setAttribute("aria-invalid", String(overLimit));
    renderAssignmentReference();
  }

  const effectiveAssignmentDetails = () => state.assignmentReference.applied ?? state.assignmentDetails;

  function renderAssignmentReference() {
    const reference = state.assignmentReference;
    const length = Array.from(reference.draft).length;
    const unavailable = state.busy || state.vision.busy || !state.initialized;
    const explaining = !!state.explanationContext?.inFlight.size;
    $("prepare-assignment-reference").disabled = unavailable || explaining || reference.busy || reference.applied !== null || !state.assignmentDetails.trim();
    $("cancel-assignment-reference").hidden = !reference.busy;
    $("assignment-reference-draft").disabled = reference.busy;
    $("apply-assignment-reference").disabled = unavailable || reference.busy || !reference.draft.trim() || length > MAX_REFERENCE_CHARS || reference.applied === reference.draft;
    $("restore-assignment-source").disabled = unavailable || reference.busy || reference.applied === null;
    $("assignment-reference-count").textContent = `${length.toLocaleString()} / ${MAX_REFERENCE_CHARS.toLocaleString()} characters`;
    $("assignment-reference-count").classList.toggle("over-limit", length > MAX_REFERENCE_CHARS);
    $("assignment-reference-draft").setAttribute("aria-invalid", String(length > MAX_REFERENCE_CHARS));
    $("assignment-reference-model").textContent = `Uses local Ollama · ${state.explanationSettings?.model || "Select an installed explanation model in model settings"}. No downloads or cloud fallback.`;
    $("assignment-state").textContent = reference.applied !== null ? "Reviewed reference"
      : state.assignmentDetails.trim() ? "Full text" : state.gradingGuidance.trim() ? "Guidance active" : "Optional";
    $("assignment-reference-active").hidden = !reference.draft && reference.applied === null;
    $("assignment-reference-active").textContent = reference.applied === null
      ? "Grading uses the full assignment above. A draft is not used until you apply it."
      : `Grading uses your reviewed reference (${Array.from(reference.applied).length.toLocaleString()} characters). The full assignment is retained above.`;
    $("assignment-reference-panel").setAttribute("aria-busy", String(reference.busy));
  }

  function cancelAssignmentReference() {
    const reference = state.assignmentReference;
    if (reference.busy) status("assignment-reference-status", "Preparation canceled. Any existing draft remains available for review.");
    reference.epoch += 1;
    reference.controller?.abort(); reference.controller = null; reference.busy = false;
    renderAssignmentReference(); renderVisionControls();
  }

  function clearAssignmentReference() {
    cancelAssignmentReference();
    state.assignmentReference.draft = ""; state.assignmentReference.applied = null;
    $("assignment-reference-draft").value = "";
    status("assignment-reference-status", ""); renderAssignmentReference();
  }

  async function prepareAssignmentReference() {
    const reference = state.assignmentReference;
    if (state.busy || state.vision.busy || reference.busy || reference.applied !== null || state.explanationContext?.inFlight.size || !state.initialized) return;
    const source = state.assignmentDetails, model = state.explanationSettings?.model;
    if (!source.trim() || Array.from(source).length > MAX_ASSIGNMENT_CHARS) { status("assignment-reference-status", "Add assignment details within 200,000 characters first.", true); return; }
    if (typeof model !== "string" || !model.trim()) { status("assignment-reference-status", "Choose an installed local Ollama model in the model settings first.", true); return; }
    reference.epoch += 1; reference.busy = true; reference.controller = new AbortController();
    const epoch = reference.epoch, pageEpoch = state.pageEpoch;
    const current = () => epoch === reference.epoch && pageEpoch === state.pageEpoch && source === state.assignmentDetails && model === state.explanationSettings?.model;
    renderAssignmentReference(); renderVisionControls();
    const started = Date.now();
    const progress = () => { if (current()) status("assignment-reference-status", `Preparing a shorter reference locally… ${Math.floor((Date.now() - started) / 1000)}s. Long transcripts are processed in sections. Review the draft before using it.`); };
    progress(); const timer = setInterval(progress, 1000);
    try {
      const data = await api("/api/assignment/prepare", { ...jsonRequest({ assignment_details: source, model }), signal: reference.controller.signal });
      if (!current()) return;
      if (typeof data.reference !== "string" || !data.reference.trim() || Array.from(data.reference).length > MAX_REFERENCE_CHARS || typeof data.model !== "string" || !Number.isInteger(data.chunks) || data.chunks < 1 || !Number.isInteger(data.source_characters) || data.source_characters !== Array.from(source).length) throw new Error("The local server returned an invalid reference draft. Your assignment and scores are unchanged.");
      reference.draft = data.reference; $("assignment-reference-draft").value = data.reference;
      status("assignment-reference-status", `Draft ready from ${data.chunks} ${data.chunks === 1 ? "section" : "sections"}. Check requirements, facts, and qualifications against the original, then use the reviewed reference. Existing scores are unchanged.`);
    } catch (error) { if (current()) status("assignment-reference-status", error.message, true); }
    finally {
      clearInterval(timer);
      if (epoch === reference.epoch && pageEpoch === state.pageEpoch) { reference.busy = false; reference.controller = null; renderAssignmentReference(); renderVisionControls(); }
    }
  }

  function applyAssignmentReference() {
    const reference = state.assignmentReference;
    if (state.busy || reference.busy || !reference.draft.trim() || Array.from(reference.draft).length > MAX_REFERENCE_CHARS) return;
    cancelAssignmentReference(); reference.applied = reference.draft;
    invalidate(); renderAssignmentReference();
    status("assignment-reference-status", "Reviewed reference applied. Grade again to use it; the full assignment remains above.");
  }

  function restoreAssignmentSource() {
    if (state.busy || state.assignmentReference.busy || state.assignmentReference.applied === null) return;
    cancelAssignmentReference(); state.assignmentReference.applied = null;
    invalidate(); renderAssignmentReference();
    status("assignment-reference-status", "Full assignment restored for grading. Your reference draft is retained.");
  }

  function updateTextMeta() {
    const text = $("submission-text").value;
    const length = Array.from(text).length;
    const words = text.trim() ? text.trim().split(/\s+/u).length : 0;
    const limits = currentModels().map((settings) => settings.max_input_chars);
    const limit = limits.length ? Math.min(...limits) : 200000;
    $("submission-counts").hidden = state.submissionMode === "project" && !length;
    $("word-count").textContent = `${words.toLocaleString()} ${words === 1 ? "word" : "words"}`;
    $("char-count").textContent = `${length.toLocaleString()} / ${limit.toLocaleString()} characters${new Set(limits).size > 1 ? " · smallest model limit" : ""}`;
    $("char-count").parentElement.classList.toggle("over-limit", length > limit);
  }

  function setBusy(busy) {
    state.busy = busy;
    // A submission import can be cancelled explicitly. Shared work such as a
    // rubric import must finish before the workflow can invalidate its revision.
    $("mode-document").disabled = $("mode-project").disabled = busy && !state.documentImport;
    for (const id of ["grade-button", "probe-model", "import-rubric", "rubric-file", "submission-file", "project-file", "clear-submission", "forget-workspace"]) $(id).disabled = busy || !state.initialized;
    $("review-next").disabled = busy;
    $("workspace").setAttribute("aria-busy", String(busy));
    if (state.project.loading) $("grade-button").disabled = true;
    renderVisionControls();
    renderAssignmentReference();
    renderAutogradeControls();
    if (state.initialized) renderRuntimes();
  }

  async function api(path, options = {}, timeoutMs = 900000) {
    // All browser requests are same-origin. Model endpoints are only handled by the local backend.
    if (!path.startsWith("/api/")) throw new Error("Only local application requests are allowed.");
    const controller = new AbortController();
    const callerSignal = options.signal;
    const abortFromCaller = () => controller.abort();
    callerSignal?.addEventListener("abort", abortFromCaller, { once: true });
    if (callerSignal?.aborted) controller.abort();
    activeRequests.add(controller);
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const response = await fetch(path, { ...options, credentials: "same-origin", cache: "no-store", signal: controller.signal });
      let data;
      try { data = await response.json(); } catch { throw new Error("The local server returned an unreadable response. Check that the app is running."); }
      if (!response.ok) {
        const detail = data.error || data.detail || data.message || `Local request failed (${response.status}).`;
        throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
      }
      return data;
    } catch (error) {
      if (error.name === "AbortError") throw new Error("The local request took too long. Check your model server, then try again.");
      if (error instanceof TypeError) throw new Error("Cannot reach the local application. Make sure its server is still running.");
      throw error;
    } finally { clearTimeout(timer); activeRequests.delete(controller); callerSignal?.removeEventListener("abort", abortFromCaller); }
  }

  function jsonRequest(data) { return { method: "POST", headers: { "Content-Type": "application/json", "X-Margin-Scoring-Version": "4" }, body: JSON.stringify(data) }; }

  async function updateAssignmentCache(clear = false) {
    const button = $("clear-assignment-cache");
    if (button.disabled || !clear && !$("assignment-cache-panel").open) return;
    const request = ++assignmentCacheRequest;
    const pageEpoch = state.pageEpoch;
    if (clear) button.disabled = true;
    status("assignment-cache-status", clear ? "Clearing assignment cache…" : "Checking assignment cache…");
    try {
      const data = clear
        ? await api("/api/assignment-cache/clear", jsonRequest({}), 15000)
        : await api("/api/assignment-cache", {}, 15000);
      if (request !== assignmentCacheRequest || pageEpoch !== state.pageEpoch) return;
      if (typeof data?.populated !== "boolean") throw new Error("The local server returned an unreadable cache status.");
      if (clear && data.populated) throw new Error("The local server still reports a populated cache.");
      let message = data.populated ? "Assignment context is cached." : "The assignment cache is empty.";
      if (clear) message = "Assignment cache cleared.";
      if (Object.hasOwn(data, "startlux_populated")) {
        const prepared = data.prepared_populated ? "Prepared assignment context is cached." : "The prepared assignment cache is empty.";
        if (data.startlux_populated === null) {
          status("assignment-cache-status", prepared + " StartLux prefix status is unavailable.", true);
          return;
        }
        if (typeof data.startlux_populated !== "boolean") throw new Error("The local server returned an unreadable StartLux status.");
        message = clear ? "Prepared assignment context and the StartLux prefix were cleared." :
          prepared + (data.startlux_populated ? " StartLux has an instructor prefix in memory." : " The StartLux prefix cache is empty.");
      }
      status("assignment-cache-status", message);
    } catch (error) {
      if (request === assignmentCacheRequest && pageEpoch === state.pageEpoch) {
        const action = clear ? "Could not confirm the cache was cleared." : "Could not check the assignment cache.";
        status("assignment-cache-status", `${action} ${error.message}`, true);
      }
    } finally {
      if (clear) button.disabled = false;
    }
  }

  function normalizeRubric(value) {
    if (!value || typeof value !== "object" || !Array.isArray(value.criteria)) throw new Error("This JSON file is not a rubric. It must contain a title, instructions, and a criteria array.");
    return {
      title: typeof value.title === "string" ? value.title : "",
      instructions: typeof value.instructions === "string" ? value.instructions : "",
      criteria: value.criteria.map((criterion) => {
        if (!criterion || !Array.isArray(criterion.levels) || criterion.levels.length < 2 || criterion.levels.length > 12) throw new Error("Every criterion must include between 2 and 12 scoring levels.");
        return { id: typeof criterion.id === "string" && criterion.id ? criterion.id : uid("criterion"), name: String(criterion.name || ""), description: String(criterion.description || ""), levels: criterion.levels.map((level) => {
          if (!level || !Number.isFinite(Number(level.points)) || Number(level.points) < 0) throw new Error("All rubric levels need non-negative point values.");
          return { id: typeof level.id === "string" && level.id ? level.id : uid("level"), label: String(level.label || ""), description: String(level.description || ""), points: Number(level.points) };
        }) };
      })
    };
  }

  function validateModelSettings() {
    if (!selectedEntries().length) throw new Error("Enable at least one local model before grading or checking models.");
    if (state.models.length > 8) throw new Error("Configure at most eight local models.");
    const identities = new Set();
    for (const entry of selectedEntries()) {
      validateSettings(entry.settings);
      const identity = JSON.stringify([entry.settings.provider, entry.settings.model, entry.settings.provider === "systemone" ? entry.settings.endpoint : null]);
      if (identities.has(identity)) throw new Error("Enabled entries must use different local model configurations. Disable or remove the duplicate.");
      identities.add(identity);
    }
  }

  function focusRubricAction() {
    const cards = $("criteria-editor").children;
    const excess = cards[MAX_CRITERIA];
    if (excess) {
      excess.open = true;
      excess.querySelector(".remove-criterion").focus();
    } else if ($("add-criterion").disabled) {
      cards[cards.length - 1]?.querySelector(".criterion-summary").focus();
    } else {
      $("add-criterion").focus();
    }
  }

  function validate() {
    if (!state.rubric) throw new Error("The app is still loading. Please wait a moment.");
    if (state.submissionMode === "project" && !state.project.files.length) { $("project-file").focus(); throw new Error("Upload a code project before grading."); }
    try { validateModelSettings(); }
    catch (error) { $("model-settings-toggle").focus(); throw error; }
    if (!$("submission-text").value.trim()) { $("submission-text").focus(); throw new Error("Add a submission before grading."); }
    if (Array.from($("submission-text").value).length > 200000) { $("submission-text").focus(); throw new Error("Keep the submission within 200,000 characters. Text is never silently cut."); }
    if (Array.from(state.assignmentDetails).length > MAX_ASSIGNMENT_CHARS) { $("assignment-panel").open = true; $("assignment-details").focus(); throw new Error("Keep assignment details, including video transcripts or subtitles, within 200,000 characters. Your text has not been cut."); }
    if (state.assignmentReference.applied !== null && (!state.assignmentReference.applied.trim() || Array.from(state.assignmentReference.applied).length > MAX_REFERENCE_CHARS)) throw new Error("Review a shorter assignment reference before grading.");
    if (Array.from(state.gradingGuidance).length > 12000) { $("assignment-panel").open = $("guidance-panel").open = true; $("grading-guidance").focus(); throw new Error("Keep instructor grading guidance within 12,000 characters."); }
    if (!state.rubric.title.trim()) { $("rubric-title").focus(); throw new Error("Give your rubric a title before grading."); }
    if (!state.rubric.criteria.length || state.rubric.criteria.length > MAX_CRITERIA) {
      focusRubricAction();
      throw new Error(`Your rubric must contain between 1 and ${MAX_CRITERIA} criteria.`);
    }
    const ids = new Set();
    for (const [index, criterion] of state.rubric.criteria.entries()) {
      const invalid = (message, selector, row = 0) => {
        const card = $("criteria-editor").children[index];
        if (card) {
          card.open = true;
          card.querySelectorAll(selector)[row]?.focus();
        }
        throw new Error(message);
      };
      if (ids.has(criterion.id)) throw new Error("Criterion IDs must be unique. Check your imported rubric.");
      ids.add(criterion.id);
      if (!criterion.name.trim()) invalid("Give every criterion a name before grading.", ".criterion-name");
      if (!criterion.description.trim()) invalid(`Describe what “${criterion.name}” assesses before grading.`, ".criterion-description");
      if (criterion.levels.length < 2 || criterion.levels.length > 12) throw new Error(`Use between 2 and 12 scoring levels for “${criterion.name}”.`);
      if (!maxFor(criterion)) invalid(`Add a level worth more than zero points to “${criterion.name}”.`, ".level-points");
      const levelIds = new Set();
      for (const [row, level] of criterion.levels.entries()) {
        if (levelIds.has(level.id)) throw new Error(`Level IDs must be unique within “${criterion.name}”.`);
        levelIds.add(level.id);
        if (!level.label.trim()) invalid(`Give every level in “${criterion.name}” a label.`, ".level-label", row);
        if (!Number.isFinite(level.points) || level.points < 0) invalid("Point values must be valid non-negative numbers.", ".level-points", row);
      }
    }
  }

  function renderRubric() {
    $("rubric-title").value = state.rubric.title;
    $("rubric-instructions").value = state.rubric.instructions;
    const editor = $("criteria-editor");
    editor.replaceChildren();
    $("rubric-empty").hidden = state.rubric.criteria.length > 0;
    updateGuidanceState();
    state.rubric.criteria.forEach((criterion, criterionIndex) => {
      const card = node("details", "criterion-card");
      card.open = state.expandedCriteria.has(criterion.id);
      const collapseHeader = node("summary", "criterion-summary");
      const summaryName = node("span", "criterion-summary-name", criterion.name || "Untitled criterion");
      const summaryMax = node("span", "criterion-max", `${fmt(maxFor(criterion))} pts max`);
      const arrow = node("span", "criterion-chevron", "⌄"); arrow.setAttribute("aria-hidden", "true");
      collapseHeader.append(node("span", "criterion-number", String(criterionIndex + 1).padStart(2, "0")), summaryName, summaryMax, arrow);
      card.addEventListener("toggle", () => { if (card.open) state.expandedCriteria.add(criterion.id); else state.expandedCriteria.delete(criterion.id); });
      const cardBody = node("div", "criterion-body");
      const head = node("div", "criterion-head");
      const title = namedInput("input", "criterion-name", criterion.name, `Criterion ${criterionIndex + 1} name`);
      title.type = "text";
      title.placeholder = "Criterion name";
      const max = node("span", "criterion-max", `${fmt(maxFor(criterion))} pts max`);
      const remove = node("button", "icon-button remove-criterion", "×");
      remove.type = "button";
      remove.setAttribute("aria-label", `Remove criterion ${criterionIndex + 1}`);
      remove.addEventListener("click", () => {
        state.rubric.criteria.splice(criterionIndex, 1);
        invalidate(); renderRubric(); focusRubricAction();
      });
      title.addEventListener("input", () => { criterion.name = title.value; summaryName.textContent = criterion.name || "Untitled criterion"; invalidate(); });
      head.append(title, max, remove);
      const description = namedInput("textarea", "criterion-description", criterion.description, `Criterion ${criterionIndex + 1} description`);
      description.rows = 2;
      description.placeholder = "What does this criterion assess?";
      description.addEventListener("input", () => { criterion.description = description.value; invalidate(); });
      const levels = node("div", "levels-list");
      criterion.levels.forEach((level, levelIndex) => {
        const row = node("div", "level-row");
        const label = namedInput("input", "level-label", level.label, `Criterion ${criterionIndex + 1}, level ${levelIndex + 1} label`);
        label.type = "text";
        label.placeholder = "Level label";
        label.addEventListener("input", () => { level.label = label.value; invalidate(); });
        const pointsWrap = node("div", "points-wrap");
        const points = namedInput("input", "level-points", level.points, `Criterion ${criterionIndex + 1}, level ${levelIndex + 1} points`);
        points.type = "number"; points.min = "0"; points.step = "any";
        points.addEventListener("input", () => { level.points = points.value === "" ? 0 : Number(points.value); max.textContent = `${fmt(maxFor(criterion))} pts max`; summaryMax.textContent = max.textContent; updateRubricMeta(); invalidate(); });
        const unit = node("span", "", "pts"); unit.setAttribute("aria-hidden", "true");
        pointsWrap.append(points, unit);
        const removeLevel = node("button", "icon-button", "×");
        removeLevel.type = "button";
        removeLevel.disabled = criterion.levels.length <= 2;
        removeLevel.setAttribute("aria-label", `Remove level ${levelIndex + 1} from criterion ${criterionIndex + 1}`);
        removeLevel.addEventListener("click", () => { criterion.levels.splice(levelIndex, 1); invalidate(); renderRubric(); });
        const descriptor = namedInput("textarea", "level-description", level.description, `Criterion ${criterionIndex + 1}, level ${levelIndex + 1} descriptor`);
        descriptor.rows = 2;
        descriptor.placeholder = "Optional · criterion description supplies guidance";
        descriptor.addEventListener("input", () => { level.description = descriptor.value; invalidate(); });
        row.append(label, pointsWrap, removeLevel, descriptor);
        levels.append(row);
      });
      const addLevel = node("button", "add-level", "+ Add a level");
      addLevel.type = "button";
      addLevel.disabled = criterion.levels.length >= 12;
      addLevel.addEventListener("click", () => { criterion.levels.push({ id: uid("level"), label: "New level", points: 0, description: "" }); invalidate(); renderRubric(); const inputs = editor.children[criterionIndex].querySelectorAll(".level-label"); inputs[inputs.length - 1].focus(); inputs[inputs.length - 1].select(); });
      cardBody.append(head, description, levels, addLevel);
      card.append(collapseHeader, cardBody);
      editor.append(card);
    });
    updateRubricMeta();
    $("add-criterion").disabled = state.rubric.criteria.length >= MAX_CRITERIA;
  }

  function modelSettings(settings) {
    return { provider: settings.provider, display_name: settings.display_name || "", endpoint: settings.endpoint || "http://127.0.0.1:1234/v1/systemone", model: settings.model || "", confidence_threshold: settings.confidence_threshold ?? 0.65, scoring_mode: settings.scoring_mode || "suggest", max_input_chars: settings.max_input_chars ?? 24000 };
  }

  function validateSettings(settings) {
    if (!settings || !["laya", "systemone"].includes(settings.provider)) throw new Error("Choose Laya or a local System One provider.");
    if (typeof settings.model !== "string" || !settings.model.trim() || settings.model.length > 1000) throw new Error("Every model needs its local model identifier or file path.");
    if (typeof settings.display_name !== "string" || settings.display_name.length > 80) throw new Error("Keep model display names within 80 characters.");
    if (!Number.isFinite(settings.confidence_threshold) || settings.confidence_threshold < 0 || settings.confidence_threshold > 1) throw new Error("Set each review threshold between 0 and 100 percent.");
    if (!["suggest", "strict_review"].includes(settings.scoring_mode)) throw new Error("Choose a supported uncertainty rule for every model.");
    if (!Number.isInteger(settings.max_input_chars) || settings.max_input_chars < 100 || settings.max_input_chars > 200000) throw new Error("Set each character limit to a whole number from 100 to 200,000.");
    if (typeof settings.endpoint !== "string" || settings.endpoint.length > 500) throw new Error("Use a valid local model endpoint.");
    if (settings.provider === "systemone") {
      let url; try { url = new URL(settings.endpoint); } catch { throw new Error("Use a complete loopback URL for each local decision server."); }
      if (!["http:", "https:"].includes(url.protocol) || !["127.0.0.1", "localhost", "[::1]"].includes(url.hostname) || url.username || url.password || url.search || url.hash) throw new Error("Model endpoints must use loopback without credentials, query parameters, or fragments.");
    }
  }

  function normalizeWorkspace(value) {
    const exactKeys = (object, keys) => object && typeof object === "object" && !Array.isArray(object) && Object.keys(object).every((key) => keys.includes(key));
    if (!exactKeys(value, ["schema_version", "models", "explanation_settings", "vision_settings"]) || value.schema_version !== 1 || !Array.isArray(value.models) || value.models.length > 8) throw new Error("Choose a version 1 model configuration with up to eight entries. Rubrics, submissions, and scores do not belong in this file.");
    const ids = new Set();
    const models = value.models.map((entry) => {
      if (!exactKeys(entry, ["id", "enabled", "preset_id", "settings"]) || typeof entry.id !== "string" || !/^[A-Za-z0-9_-]{1,64}$/.test(entry.id) || ids.has(entry.id) || typeof entry.enabled !== "boolean" || !(entry.preset_id === null || PRESET_IDS.has(entry.preset_id))) throw new Error("Each configured model needs a unique ID, enabled state, and supported preset or custom connection.");
      ids.add(entry.id);
      if (!exactKeys(entry.settings, ["provider", "display_name", "endpoint", "model", "confidence_threshold", "scoring_mode", "max_input_chars"])) throw new Error("Model settings may contain only connection and scoring options.");
      const settings = modelSettings(entry.settings); validateSettings(settings);
      return { id: entry.id, enabled: entry.enabled, preset_id: entry.preset_id, settings };
    });
    const explanation = value.explanation_settings;
    if (!exactKeys(explanation, ["enabled", "model", "provider", "apple_fm_endpoint"]) || typeof explanation.enabled !== "boolean" || typeof explanation.model !== "string" || explanation.model.length > 200 || !/^[A-Za-z0-9][A-Za-z0-9._:/-]*$/.test(explanation.model) || explanation.model.includes("://")) throw new Error("Use the name of an installed local Ollama explanation model.");
    const explanationProvider = explanation.provider ?? "auto";
    if (!["auto", "ollama", "apple_fm"].includes(explanationProvider)) throw new Error("Choose Automatic, local Ollama, or Apple fm for explanations.");
    const appleEndpoint = new URL(explanation.apple_fm_endpoint ?? "http://127.0.0.1:1976");
    if (appleEndpoint.protocol !== "http:" || !["127.0.0.1", "localhost", "[::1]"].includes(appleEndpoint.hostname) || appleEndpoint.username || appleEndpoint.password || appleEndpoint.search || appleEndpoint.hash || appleEndpoint.pathname !== "/" || appleEndpoint.port === "0") throw new Error("Use an HTTP loopback address for the existing fm server, without a path or credentials.");
    const appleHost = appleEndpoint.hostname === "[::1]" ? "[::1]" : "127.0.0.1";
    const appleEndpointValue = `http://${appleHost}:${appleEndpoint.port || "80"}`;
    const vision = value.vision_settings === undefined ? { model: DEFAULT_VISION_MODEL } : value.vision_settings;
    if (!exactKeys(vision, ["model", "auto_detect", "detailed_crops"]) || typeof vision.model !== "string" || vision.model.length > 200 || !/^[A-Za-z0-9][A-Za-z0-9._:/-]*$/.test(vision.model) || vision.model.includes("://")) throw new Error("Use the name of an installed local Ollama vision model.");
    if (vision.auto_detect !== undefined && typeof vision.auto_detect !== "boolean") throw new Error("Automatic image detection must be enabled or disabled.");
    if (vision.detailed_crops !== undefined && typeof vision.detailed_crops !== "boolean") throw new Error("Detailed image reading must be enabled or disabled.");
    return { schema_version: 1, models, explanation_settings: { enabled: explanation.enabled, model: explanation.model, provider: explanationProvider, apple_fm_endpoint: appleEndpointValue }, vision_settings: { model: vision.model, auto_detect: vision.auto_detect ?? true, detailed_crops: vision.detailed_crops ?? true } };
  }

  function workspaceSnapshot() {
    // Explicit whitelist: never serialize rubric, assignment, submission, grades, or review notes.
    return normalizeWorkspace({ schema_version: 1, models: state.models.map((entry) => ({ id: entry.id, enabled: entry.enabled, preset_id: entry.preset_id, settings: modelSettings(entry.settings) })), explanation_settings: { enabled: !!state.explanationSettings.enabled, model: state.explanationSettings.model, provider: state.explanationSettings.provider ?? "auto", apple_fm_endpoint: state.explanationSettings.apple_fm_endpoint ?? "http://127.0.0.1:1976" }, vision_settings: { model: state.visionSettings.model, auto_detect: state.visionSettings.auto_detect ?? true, detailed_crops: state.visionSettings.detailed_crops ?? true } });
  }

  function applyWorkspace(value) {
    const workspace = normalizeWorkspace(value);
    state.models = workspace.models;
    state.explanationSettings = workspace.explanation_settings;
    cancelAssignmentReference();
    if (state.visionSettings.model !== workspace.vision_settings.model || state.visionSettings.detailed_crops !== workspace.vision_settings.detailed_crops) clearVisionAnalysis();
    state.visionSettings = workspace.vision_settings;
    invalidate(); renderSettings();
  }

  function modelChanged() { invalidate(); updateModelSummary(); status("model-status", ""); status("workspace-status", "Configuration changed in this page. Save explicitly to reuse it."); }

  function updateModelSummary() {
    const count = selectedEntries().length;
    $("enabled-count").textContent = String(count);
    $("provider-summary").textContent = `${count} enabled · ${state.models.length} configured`;
    $("model-count").textContent = `${state.models.length} / 8 configured`;
    if (!state.grading) $("grade-button-label").textContent = state.submissionMode === "project" ? `Grade project with ${count} ${count === 1 ? "model" : "models"}` : (count === 1 ? "Grade with selected model" : `Grade with ${count} models`);
    if (!count && !state.grading) $("grade-button-label").textContent = "Choose grading models";
    const names = selectedEntries().map(entry => {
      const preset = state.catalog.find(item => item.settings.model === entry.settings.model &&
        item.settings.provider === entry.settings.provider);
      return entry.settings.display_name || preset?.name || modelName(entry);
    });
    $("grading-model-count").textContent = count ? names.join("  ·  ") : "No grading models enabled";
    updateTextMeta();
  }

  function addModel(preset = null) {
    if (state.models.length >= 8) { status("workspace-status", "Eight models are already configured. Remove an entry before adding another.", true); return; }
    const settings = preset ? modelSettings(preset.settings) : modelSettings({ provider: "systemone", model: "", display_name: "Custom local model" });
    state.models.push({ id: uid("model"), enabled: true, preset_id: preset && PRESET_IDS.has(preset.id) ? preset.id : null, settings });
    modelChanged(); renderSettings();
    $("model-search").focus();
  }

  function moveModel(id, direction) {
    const index = state.models.findIndex((entry) => entry.id === id), target = index + direction;
    if (index < 0 || target < 0 || target >= state.models.length) return;
    [state.models[index], state.models[target]] = [state.models[target], state.models[index]];
    modelChanged(); renderSettings(); $("move-" + (direction < 0 ? "up-" : "down-") + id).focus();
  }

  function removeModel(id) {
    state.models = state.models.filter((entry) => entry.id !== id);
    modelChanged(); renderSettings(); $("model-search").focus();
  }

  function renderPicker() {
    const query = $("model-search").value.trim().toLocaleLowerCase();
    const results = $("model-search-results"); results.replaceChildren();
    const options = [...state.catalog, ...state.models.filter((entry) => !entry.preset_id).map((entry) => ({ id: entry.id, name: modelName(entry), description: "Copy a custom connection already in this page", settings: entry.settings, service_id: null }))];
    const matches = options.filter((item) => `${item.name} ${item.settings.model} ${item.description}`.toLocaleLowerCase().includes(query));
    for (const item of matches) {
      const row = node("div", "model-search-result"); const text = node("div");
      text.append(node("strong", "", item.name), node("p", "field-help", item.description || "Local decision model"));
      const service = state.services.find((candidate) => candidate.id === item.service_id);
      text.append(node("p", "catalog-state", item.service_id ? (service ? `${service.status}${service.ready ? " · ready" : ""}` : "Local server · check status below") : item.settings.provider === "laya" ? "Embedded · runs inside this app" : "Custom server · started manually"));
      const button = node("button", "small-button", "Add model"); button.type = "button"; button.disabled = state.models.length >= 8;
      button.setAttribute("aria-label", `Add ${item.name}`); button.addEventListener("click", () => addModel(item)); row.append(text, button); results.append(row);
    }
    if (!matches.length) results.append(node("p", "field-help", "No local presets or configured models match. Add a custom local server below."));
    $("add-custom-model").disabled = state.models.length >= 8;
  }

  function renderSettings() {
    const list = $("model-list"); list.replaceChildren();
    if (!state.models.length) list.append(node("p", "notice", "No models configured. Search the local catalog above to add a model before grading."));
    state.models.forEach((entry, index) => {
      const card = node("section", "model-config-card"); card.setAttribute("aria-label", `${modelName(entry)} configuration`);
      const header = node("div", "model-entry-header");
      const enabledLabel = node("label", "check-label"); const enabled = node("input"); enabled.type = "checkbox"; enabled.id = "enabled-" + entry.id; enabled.checked = entry.enabled;
      const name = node("span", "", modelName(entry)); enabledLabel.append(enabled, name);
      enabled.addEventListener("change", () => { entry.enabled = enabled.checked; modelChanged(); });
      const controls = node("div", "model-entry-actions");
      for (const [direction, symbol, label] of [[-1, "↑", "up"], [1, "↓", "down"]]) {
        const button = node("button", "icon-button", symbol); button.type = "button"; button.id = `move-${label}-${entry.id}`; button.setAttribute("aria-label", `Move ${modelName(entry)} ${label}`); button.disabled = direction < 0 ? index === 0 : index === state.models.length - 1; button.addEventListener("click", () => moveModel(entry.id, direction)); controls.append(button);
      }
      const remove = node("button", "icon-button", "×"); remove.type = "button"; remove.id = "remove-" + entry.id; remove.setAttribute("aria-label", `Remove ${modelName(entry)}`); remove.addEventListener("click", () => removeModel(entry.id)); controls.append(remove); header.append(enabledLabel, controls); card.append(header);
      const details = node("details", "model-advanced"); details.open = !entry.settings.model; details.append(node("summary", "", "Connection and scoring settings")); const fields = node("div", "model-fields");
      const field = (key, labelText, type = "text", options = null, help = "") => {
        const wrap = node("div", "field"), label = node("label", "", labelText); const id = `${key}-${entry.id}`; label.htmlFor = id;
        const input = node(options ? "select" : "input"); input.id = id; if (!options) input.type = type; input.setAttribute("autocomplete", "off"); input.spellcheck = false;
        if (options) for (const [value, text] of options) { const option = node("option", "", text); option.value = value; input.append(option); }
        input.value = key === "confidence_threshold" ? entry.settings[key] * 100 : entry.settings[key];
        if (key === "display_name") input.maxLength = 80;
        if (key === "confidence_threshold") { input.min = 0; input.max = 100; input.step = "any"; }
        if (key === "max_input_chars") { input.min = 100; input.max = 200000; input.step = 1; }
        input.addEventListener(options ? "change" : "input", () => {
          entry.settings[key] = key === "confidence_threshold" ? Number(input.value) / 100 : key === "max_input_chars" ? Number(input.value) : input.value;
          if (key === "provider" && input.value === "systemone" && entry.settings.model === "models/laya-multilingual") { entry.settings.model = ""; $("model-" + entry.id).value = ""; }
          endpointWrap.hidden = entry.settings.provider === "laya";
          name.textContent = modelName(entry); modelChanged();
        });
        wrap.append(label, input); if (help) wrap.append(node("p", "field-help", help)); fields.append(wrap); return wrap;
      };
      field("display_name", "Display name · optional");
      field("provider", "Inference provider", "text", [["laya", "Laya · embedded offline model"], ["systemone", "System One · local decision server"]]);
      const endpointWrap = field("endpoint", "Local endpoint", "url", null, "Loopback only. Custom servers must support System One decisions."); endpointWrap.hidden = entry.settings.provider === "laya";
      field("model", "Model identifier or local path", "text", null, "Required. Use cached Laya weights or the exact identifier served locally. No automatic downloads.");
      field("scoring_mode", "When this model is uncertain", "text", [["suggest", "Show provisional points (including abstentions)"], ["strict_review", "Withhold uncertain scores"]]);
      field("confidence_threshold", "Review threshold (%)", "number", null, "A review signal, not an accuracy guarantee.");
      field("max_input_chars", "Maximum input characters", "number", null, "This model rejects longer text; other selected models may still return results. Text is never cut.");
      details.append(fields); card.append(details);
      const preset = state.catalog.find((item) => item.id === entry.preset_id);
      const guide = node("details", "model-guide"); guide.append(node("summary", "", "Setup guide"));
      guide.append(node("p", "field-help", preset?.description || "Start a compatible decision server locally, then enter its loopback endpoint and exact model identifier. Custom connections are managed in their original terminal."));
      const link = node("a", "text-link", "Open local setup guide ↗"); link.href = `/setup#${entry.preset_id || "custom-models"}`; link.target = "_blank"; link.rel = "noopener"; guide.append(link); card.append(guide); list.append(card);
    });
    $("explanation-enabled").checked = !!state.explanationSettings?.enabled;
    $("explanation-model").value = state.explanationSettings?.model || "qwen38-27b:q4_k_m";
    $("explanation-provider").value = state.explanationSettings?.provider ?? "auto";
    $("apple-fm-endpoint").value = state.explanationSettings?.apple_fm_endpoint ?? "http://127.0.0.1:1976";
    renderExplanationSettings();
    $("vision-model").value = state.visionSettings.model;
    $("vision-auto-detect").checked = state.visionSettings.auto_detect ?? true;
    $("vision-detailed-crops").checked = state.visionSettings.detailed_crops ?? true;
    updateModelSummary(); renderPicker(); renderRuntimes();
  }

  function renderExplanationSettings() {
    const supported = state.appleFmSupported === true;
    $("explanation-timing").disabled = !state.explanationSettings?.enabled;
    updateReviewTiming();
    if (!supported && state.explanationSettings?.provider === "apple_fm") {
      state.explanationSettings.provider = "auto";
    }
    const provider = state.explanationSettings?.provider ?? "auto";
    const select = $("explanation-provider"); select.replaceChildren();
    const choices = [["auto", supported ? "Auto · Apple fm or Ollama" : "Automatic · local Ollama"]];
    if (supported) choices.push(["apple_fm", "Apple fm · on device"]);
    choices.push(["ollama", "Local Ollama"]);
    for (const [value, label] of choices) { const option = node("option", "", label); option.value = value; select.append(option); }
    select.value = provider;
    $("explanation-provider-help").textContent = supported
      ? "Auto uses Apple Foundation Models when you have accepted the license and the local fm server is ready. If either condition is unmet or the input exceeds the Apple budget, Auto uses local Ollama. A failed or declined explanation stays visible and leaves scores unchanged."
      : "Explanations use the installed local Ollama model on this platform. Apple fm settings imported from a Mac use local Ollama here. No downloads or cloud fallback.";
    $("ollama-explanation-field").hidden = provider === "apple_fm";
    $("apple-fm-fields").hidden = !supported || provider === "ollama";
    $("explanation-provider-summary").textContent = supported ? "Apple fm / Ollama · local only" : "Ollama · local only";
    renderAssignmentReference();
  }

  function explanationModelLabel() {
    const provider = state.explanationSettings?.provider ?? "auto";
    return provider === "apple_fm" ? "Apple Foundation Models · system (local)" : provider === "auto" ? "Automatic local explanation" : state.explanationSettings.model;
  }

  async function checkAppleFm() {
    const button = $("check-apple-fm"); button.disabled = true;
    status("apple-fm-status", "Checking the license and existing local server…");
    const pageEpoch = state.pageEpoch;
    const endpoint = $("apple-fm-endpoint").value;
    try {
      const settings = workspaceSnapshot().explanation_settings;
      const result = await api("/api/explanation/check", jsonRequest(settings));
      if (pageEpoch === state.pageEpoch && endpoint === $("apple-fm-endpoint").value) status("apple-fm-status", result.message, !result.ready);
    } catch (error) {
      if (pageEpoch === state.pageEpoch && endpoint === $("apple-fm-endpoint").value) status("apple-fm-status", error.message, true);
    } finally { button.disabled = false; }
  }

  function renderRuntimes() {
    const list = $("runtime-list"); list.replaceChildren();
    for (const service of state.services.filter((item) => SERVICE_IDS.has(item.id))) {
      const row = node("div", "runtime-row"); const text = node("div");
      text.append(node("strong", "", service.name), node("p", "field-help", `${service.status}${service.ready ? " · ready" : ""}. ${service.message || ""}`));
      if (service.status === "external") text.append(node("p", "field-help", "Started outside this app. Use its original terminal to stop it."));
      const actions = node("div", "runtime-actions");
      for (const action of ["start", "stop"]) {
        const button = node("button", "small-button", action === "start" ? "Start" : "Stop"); button.type = "button"; button.id = `${action}-runtime-${service.id}`;
        button.disabled = state.runtimeActions.has(service.id) || state.busy || !service[`can_${action}`] || (action === "stop" && !service.owned);
        button.setAttribute("aria-label", `${action === "start" ? "Start" : "Stop"} ${service.name}`); button.addEventListener("click", () => runtimeAction(service.id, action)); actions.append(button);
      }
      row.append(text, actions); list.append(row);
    }
    if (!state.services.length) list.append(node("p", "field-help", "Expand this workspace or refresh to check local server status. Laya runs inside this app."));
  }

  function stopRuntimePolling() { clearTimeout(state.runtimeTimer); state.runtimeTimer = null; state.runtimeBudget = 0; }
  async function refreshRuntimes() {
    if (state.runtimeRequest) return;
    const epoch = state.pageEpoch; state.runtimeRequest = true;
    try {
      const response = await api("/api/runtimes", {}, 15000);
      if (epoch !== state.pageEpoch) return;
      state.services = Array.isArray(response.services) ? response.services.filter((service) => SERVICE_IDS.has(service.id)) : [];
      renderRuntimes(); renderPicker(); status("runtime-status", "");
    } catch (error) { if (epoch === state.pageEpoch) status("runtime-status", error.message, true); }
    finally {
      state.runtimeRequest = false;
      if (epoch === state.pageEpoch && !$("model-settings").hidden && state.runtimeBudget > 0) { state.runtimeBudget -= 1; state.runtimeTimer = setTimeout(refreshRuntimes, 5000); }
    }
  }
  function startRuntimePolling() { stopRuntimePolling(); state.runtimeBudget = 60; void refreshRuntimes(); }
  async function runtimeAction(id, action) {
    const service = state.services.find((item) => item.id === id);
    if (!SERVICE_IDS.has(id) || !["start", "stop"].includes(action) || state.runtimeActions.has(id) || state.busy || !service?.[`can_${action}`] || (action === "stop" && !service.owned)) return;
    const epoch = state.pageEpoch; state.runtimeActions.add(id); renderRuntimes(); status("runtime-status", `${action === "start" ? "Starting" : "Stopping"} ${service.name}…`);
    try {
      const response = await api(`/api/runtimes/${id}/${action}`, { method: "POST" }, 180000);
      if (epoch !== state.pageEpoch) return;
      if (response.service?.id === id) state.services = state.services.map((item) => item.id === id ? response.service : item);
      status("runtime-status", response.service?.message || "Local server action completed.");
    } catch (error) { if (epoch === state.pageEpoch) status("runtime-status", error.message, true); }
    finally { state.runtimeActions.delete(id); if (epoch === state.pageEpoch) { renderRuntimes(); renderPicker(); startRuntimePolling(); } }
  }

  async function workspaceAction(action, file = null) {
    if (state.workspaceBusy) return;
    const revision = state.revision, epoch = state.pageEpoch;
    const visionSettings = JSON.stringify(state.visionSettings);
    state.workspaceBusy = true;
    for (const id of ["save-workspace", "load-workspace", "import-workspace"]) $(id).disabled = true;
    status("workspace-status", action === "save" ? "Saving model configuration only…" : "Loading model configuration…");
    try {
      let response;
      if (action === "save") response = await api("/api/workspace", { ...jsonRequest(workspaceSnapshot()), method: "PUT" }, 20000);
      else if (action === "load") response = await api("/api/workspace", {}, 20000);
      else {
        if (!file || file.size > 64 * 1024) throw new Error("Choose a model configuration JSON file no larger than 64 KB.");
        const raw = await file.text();
        normalizeWorkspace(JSON.parse(raw));
        if (revision !== state.revision || epoch !== state.pageEpoch || visionSettings !== JSON.stringify(state.visionSettings)) return;
        response = await api("/api/workspace/validate", { ...jsonRequest(null), body: raw }, 20000);
      }
      if (epoch !== state.pageEpoch) return;
      if (action === "save") status("workspace-status", revision === state.revision && visionSettings === JSON.stringify(state.visionSettings) ? "Model, explanation, and vision settings saved on this computer. No rubric, assignment, submission, images, or scores were saved." : "The earlier model configuration was saved. Your newer changes remain unsaved in this page.");
      else if (revision === state.revision && visionSettings === JSON.stringify(state.visionSettings)) { applyWorkspace(response.workspace); status("workspace-status", action === "load" ? (response.saved ? "Saved model configuration loaded." : "Default model configuration loaded; no saved configuration exists.") : "Configuration imported into this page. Save explicitly to reuse it. Student work and rubric were kept."); }
      else status("workspace-status", "Configuration changed while loading. The response was discarded; load again if needed.");
    } catch (error) { if (epoch === state.pageEpoch) status("workspace-status", error instanceof SyntaxError ? "This file is not valid model configuration JSON." : error.message, true); }
    finally { state.workspaceBusy = false; for (const id of ["save-workspace", "load-workspace", "import-workspace"]) $(id).disabled = false; }
  }

  function showWarnings(id, warnings) {
    const element = $(id);
    element.replaceChildren();
    for (const warning of warnings || []) element.append(node("p", "", String(warning)));
    element.hidden = !warnings?.length;
  }

  function renderVisionControls() {
    const vision = state.vision;
    const unavailable = state.busy || !state.initialized;
    $("vision-file").disabled = unavailable;
    $("vision-analyze").disabled = unavailable || vision.busy || state.assignmentReference.busy || !vision.prepared;
    $("vision-clear").disabled = !vision.file && !vision.prepared && !vision.busy;
    $("vision-show-page").disabled = unavailable || vision.busy || !vision.file;
    $("vision-detected-select").disabled = unavailable || vision.busy || !vision.file;
    $("vision-index").disabled = unavailable || vision.busy;
    $("vision-image-index").disabled = unavailable || vision.busy;
    $("vision-reviewed").disabled = vision.busy || !vision.analysis || vision.added;
    $("vision-append").disabled = unavailable || vision.busy || !vision.analysis || vision.added || !$("vision-reviewed").checked || ![visionNativeAppendText(), $("vision-transcription").value, $("vision-description").value].some((text) => text.trim());
    $("grade-button").disabled = unavailable || vision.busy || state.assignmentReference.busy;
    $("vision-panel").setAttribute("aria-busy", String(vision.busy));
    renderAssignmentReference();
  }

  function clearVisionAnalysis() {
    const vision = state.vision;
    vision.epoch += 1;
    vision.controller?.abort();
    vision.controller = null;
    vision.busy = false;
    vision.analysis = null;
    vision.added = false;
    $("vision-transcription").value = "";
    $("vision-description").value = "";
    $("vision-reviewed").checked = false;
    $("vision-analysis-model").textContent = "";
    $("vision-analysis").hidden = true;
    $("vision-views").hidden = true;
    $("vision-view-results").replaceChildren();
    $("vision-transcription-field").hidden = false;
    showWarnings("vision-uncertainties", []);
    status("vision-status", "");
    renderVisionControls();
  }

  function clearVision() {
    clearVisionAnalysis();
    state.vision.file = null;
    state.vision.prepared = null;
    state.vision.detected = [];
    state.vision.nativeImported = false;
    $("vision-file").value = "";
    $("vision-preview").hidden = true;
    $("vision-image").removeAttribute("src");
    $("vision-image").alt = "";
    $("vision-source").textContent = "";
    $("vision-index").value = "1";
    $("vision-index").max = "1";
    $("vision-count").textContent = "";
    $("vision-image-controls").hidden = true;
    $("vision-image-index").replaceChildren();
    $("vision-native").hidden = true;
    $("vision-native-text").value = "";
    $("vision-native-note").textContent = "";
    $("vision-detected").hidden = true;
    $("vision-detected-select").replaceChildren();
    $("vision-detected-summary").textContent = "";
    showWarnings("vision-warnings", []);
    renderVisionControls();
  }

  function visionItemKey(item) {
    return item.image_index === undefined ? String(item.index) : `${item.index}:${item.image_index}`;
  }

  function visionUsesNativeText() {
    return state.vision.prepared?.kind === "pdf_vectors" && !!state.vision.prepared.native_text?.trim();
  }

  function visionNativeAppendText() {
    return visionUsesNativeText() && !state.vision.nativeImported ? state.vision.prepared.native_text : "";
  }

  async function prepareVision(file, index = 1, detected = [], imageIndex = undefined, nativeImported = false) {
    if (!file || state.busy || !state.initialized) return;
    clearVision();
    if (file.size > 15 * 1024 * 1024) { status("vision-status", "Choose one image or document no larger than 15 MB.", true); return; }
    if (!/\.(png|jpe?g|webp|pdf|docx)$/i.test(file.name)) { status("vision-status", "Choose a PNG, JPEG, WebP, PDF, or Word (.docx) file.", true); return; }
    if (!Number.isInteger(index) || index < 1) { status("vision-status", "Choose a whole page or image number starting at 1.", true); return; }
    if (imageIndex !== undefined && (!Number.isInteger(imageIndex) || imageIndex < 0 || imageIndex > 300)) { status("vision-status", "Choose an embedded image or the page layout.", true); return; }
    const vision = state.vision;
    vision.file = file;
    vision.nativeImported = nativeImported;
    vision.detected = detected.filter((item) => item && Number.isInteger(item.index) && item.index >= 1 && item.index <= 300 && typeof item.label === "string" && (item.image_index === undefined || (Number.isInteger(item.image_index) && item.image_index >= 0 && item.image_index <= 300))).slice(0, 300).map((item) => ({ index: item.index, label: item.label, ...(item.image_index === undefined ? {} : { image_index: item.image_index }) }));
    if (vision.detected.length) {
      for (const item of vision.detected) { const option = node("option", "", item.label); option.value = visionItemKey(item); $("vision-detected-select").append(option); }
      $("vision-detected-select").value = visionItemKey({ index, image_index: imageIndex });
      $("vision-detected-summary").textContent = `${vision.detected.length} visual ${vision.detected.length === 1 ? "item" : "items"} detected in this submission. Check each relevant item; detection can miss some content.`;
      $("vision-detected").hidden = false;
    }
    vision.busy = true;
    vision.controller = new AbortController();
    const epoch = vision.epoch;
    const pageEpoch = state.pageEpoch;
    renderVisionControls();
    status("vision-status", "Preparing a local image preview…");
    try {
      const form = new FormData();
      form.append("file", file);
      form.append("index", String(index));
      if (imageIndex !== undefined) form.append("image_index", String(imageIndex));
      const data = await api("/api/vision/prepare", { method: "POST", body: form, signal: vision.controller.signal }, 120000);
      if (epoch !== vision.epoch || pageEpoch !== state.pageEpoch) return;
      if (typeof data.image_data_url !== "string" || data.image_data_url.length > 24 * 1024 * 1024 || !/^data:image\/(?:png|jpeg|webp);base64,[A-Za-z0-9+/]+={0,2}$/.test(data.image_data_url) || !Number.isInteger(data.index) || !Number.isInteger(data.count) || data.index !== index || data.count < index || !Number.isInteger(data.width) || !Number.isInteger(data.height) || data.width < 1 || data.height < 1) throw new Error("The local server returned an invalid image preview.");
      if (data.native_text !== undefined && (typeof data.native_text !== "string" || data.native_text.length > 200000)) throw new Error("The local server returned invalid native PDF text.");
      if (data.image_count !== undefined && (!Number.isInteger(data.image_count) || data.image_count < 0 || data.image_count > 300 || !Number.isInteger(data.image_index) || data.image_index < 0 || data.image_index > data.image_count || (imageIndex !== undefined && data.image_index !== imageIndex))) throw new Error("The local server returned an invalid embedded image selection.");
      vision.prepared = data;
      $("vision-image").src = data.image_data_url;
      $("vision-image").alt = "Local image preview. Review the original visual content against the extracted text.";
      $("vision-source").textContent = String(data.source_label || "Image") + ` · ${data.width} × ${data.height} pixels`;
      $("vision-index").value = String(data.index);
      $("vision-index").max = String(data.count);
      $("vision-count").textContent = `of ${data.count}`;
      $("vision-preview").hidden = false;
      if (Number.isInteger(data.image_count) && data.image_count > 0) {
        const pageOption = node("option", "", "Page layout"); pageOption.value = "0"; $("vision-image-index").append(pageOption);
        for (let image = 1; image <= data.image_count; image += 1) { const option = node("option", "", `Embedded image ${image} of ${data.image_count}`); option.value = String(image); $("vision-image-index").append(option); }
        $("vision-image-index").value = String(data.image_index);
        $("vision-image-controls").hidden = false;
      }
      const nativeText = data.native_text || "";
      $("vision-native").hidden = !nativeText;
      $("vision-native-text").value = nativeText;
      $("vision-native-note").textContent = nativeImported ? "Preserved in the submission text. Vision analysis does not rewrite or append this text." : "Extracted directly from this PDF page. When reading the page layout, adding reviewed content includes this text without rewriting it.";
      if (data.image_index !== undefined) $("vision-detected-select").value = visionItemKey({ index, image_index: data.image_index });
      showWarnings("vision-warnings", data.warnings);
      status("vision-status", "Preview ready. Analyze locally, then check the transcription and visual description.");
    } catch (error) { if (epoch === vision.epoch && pageEpoch === state.pageEpoch) status("vision-status", error.message, true); }
    finally { if (epoch === vision.epoch && pageEpoch === state.pageEpoch) { vision.busy = false; vision.controller = null; renderVisionControls(); } }
  }

  async function analyzeVision() {
    const vision = state.vision;
    if (state.busy || vision.busy || state.assignmentReference.busy || !vision.prepared || !state.initialized) return;
    const model = state.visionSettings.model;
    const detailedCrops = state.visionSettings.detailed_crops ?? true;
    const transcribe = !visionUsesNativeText();
    if (typeof model !== "string" || model.length > 200 || !/^[A-Za-z0-9][A-Za-z0-9._:/-]*$/.test(model) || model.includes("://")) { status("vision-status", "Enter an installed local vision model name.", true); return; }
    clearVisionAnalysis();
    vision.busy = true;
    vision.controller = new AbortController();
    const epoch = vision.epoch;
    const pageEpoch = state.pageEpoch;
    renderVisionControls();
    status("vision-status", detailedCrops ? "Reading the overview and detailed crops locally, one view at a time… This takes longer than a single image." : "Analyzing the image on this computer… The first model load can take longer.");
    try {
      const data = await api("/api/vision/analyze", { ...jsonRequest({ image_data_url: vision.prepared.image_data_url, model, detailed_crops: detailedCrops, transcribe }), signal: vision.controller.signal });
      if (epoch !== vision.epoch || pageEpoch !== state.pageEpoch || model !== state.visionSettings.model || detailedCrops !== (state.visionSettings.detailed_crops ?? true)) return;
      if (typeof data.transcription !== "string" || typeof data.description !== "string" || !Array.isArray(data.uncertainties) || data.uncertainties.some((item) => typeof item !== "string")) throw new Error("The local vision model returned an unreadable analysis. No submission text or grades were changed.");
      const views = data.views ?? [];
      if (!Array.isArray(views) || views.length > 10 || views.some((view) => !view || typeof view.label !== "string" || typeof view.transcription !== "string" || typeof view.description !== "string" || !Array.isArray(view.uncertainties) || view.uncertainties.some((item) => typeof item !== "string") || !Array.isArray(view.bounds) || view.bounds.length !== 4 || view.bounds.some((value) => !Number.isFinite(value) || value < 0) || view.bounds[0] >= view.bounds[2] || view.bounds[1] >= view.bounds[3] || view.bounds[2] > vision.prepared.width || view.bounds[3] > vision.prepared.height)) throw new Error("The local vision model returned unreadable crop details. No submission text or grades were changed.");
      const incompleteViews = data.incomplete_views ?? 0;
      if (!Number.isInteger(incompleteViews) || incompleteViews < 0 || incompleteViews > views.length || views.some((view) => view.status !== undefined && !["complete", "incomplete"].includes(view.status)) || views.filter((view) => view.status === "incomplete").length !== incompleteViews || views.some((view) => view.status === "incomplete" && (view.transcription || view.description))) throw new Error("The local vision model returned invalid partial results. No submission text or grades were changed.");
      vision.analysis = { model, uncertainties: data.uncertainties };
      $("vision-transcription").value = transcribe ? data.transcription : "";
      $("vision-transcription-field").hidden = !transcribe;
      for (const view of views) {
        const details = node("details", "vision-view");
        details.append(node("summary", "", `${view.label}${view.status === "incomplete" ? " · Could not read this view" : ""}`));
        details.append(node("p", "field-help", `Source region: ${view.bounds.join(", ")} (left, top, right, bottom).`));
        if (transcribe && view.transcription) { details.append(node("p", "vision-view-label", "Transcribed text")); details.append(node("pre", "vision-view-text", view.transcription)); }
        if (view.description) { details.append(node("p", "vision-view-label", "Visual description")); details.append(node("pre", "vision-view-text", view.description)); }
        for (const uncertainty of view.uncertainties) details.append(node("p", "field-help", uncertainty));
        $("vision-view-results").append(details);
      }
      $("vision-views").hidden = !views.length;
      $("vision-description").value = data.description;
      $("vision-analysis-model").textContent = `${model} · ${views.length || 1} local ${views.length === 1 || !views.length ? "view" : "views"} · Draft extraction, not a grade`;
      showWarnings("vision-uncertainties", data.uncertainties);
      $("vision-analysis").hidden = false;
      status("vision-status", incompleteViews ? `Partial reading: ${incompleteViews} of ${views.length} views could not be read. Completed views are available below. Unread regions are not missing student work; check the original before adding evidence.` : "Check labels, values, arrows, and relationships against the preview. Correct any mistakes before adding the text.", incompleteViews > 0);
    } catch (error) { if (epoch === vision.epoch && pageEpoch === state.pageEpoch) status("vision-status", error.message, true); }
    finally { if (epoch === vision.epoch && pageEpoch === state.pageEpoch) { vision.busy = false; vision.controller = null; renderVisionControls(); } }
  }

  function appendVision() {
    const vision = state.vision;
    if (state.busy || vision.busy || !vision.analysis || !vision.prepared || vision.added || !$("vision-reviewed").checked) return;
    const transcription = visionUsesNativeText() ? "" : $("vision-transcription").value.trim();
    const nativeText = visionNativeAppendText();
    const description = $("vision-description").value.trim();
    if (!transcription && !description && !nativeText.trim()) { status("vision-status", "There is no reviewed content to add. Recognition failure does not mean the student's answer is missing.", true); return; }
    const source = String(vision.prepared.source_label || "Image").replace(/[\r\n]/g, " ");
    const parts = [`[Reviewed image evidence: ${source}]`];
    if (nativeText) parts.push(`Native PDF text (verbatim):\n${nativeText}`);
    if (transcription) parts.push(`Transcribed text (reviewed):\n${transcription}`);
    if (description) parts.push(`AI-assisted visual description (reviewed):\n${description}`);
    if (vision.analysis.uncertainties.length) parts.push(`Recognition uncertainties to consider:\n${vision.analysis.uncertainties.join("\n")}`);
    parts.push("[End reviewed image evidence]");
    const text = [$("submission-text").value, parts.join("\n\n")].filter(Boolean).join("\n\n");
    if (Array.from(text).length > 200000) { status("vision-status", "Adding this content would exceed the 200,000-character submission limit. Shorten the reviewed text first.", true); return; }
    $("submission-text").value = text;
    vision.added = true;
    $("vision-reviewed").checked = false;
    invalidate(); updateTextMeta(); renderVisionControls();
    status("vision-status", "Reviewed image content added. Check the combined submission, then grade again when ready.");
  }

  async function extractFile(file, kind) {
    if (!file || state.busy || (kind === "submission" && state.submissionMode !== "document")) return;
    if (file.size > 15 * 1024 * 1024) { announce("This document exceeds the 15 MB upload limit.", true); return; }
    if (kind === "submission" && /\.(png|jpe?g|webp)$/i.test(file.name)) {
      $("vision-panel").open = true;
      return prepareVision(file);
    }
    if (kind === "submission") clearVision();
    const importing = kind === "submission" ? new AbortController() : null;
    state.documentImport = importing;
    announce("");
    setBusy(true);
    const originalRevision = state.revision;
    const pageEpoch = state.pageEpoch;
    const detectVisuals = kind === "submission" && (state.visionSettings.auto_detect ?? true) && /\.(pdf|docx)$/i.test(file.name);
    let detected = [], acceptedRevision = null;
    status(kind === "submission" ? "grading-status" : "rubric-import-status", `Reading ${file.name} locally…`);
    try {
      const form = new FormData();
      form.append("file", file);
      form.append("detect_visuals", String(detectVisuals));
      const data = await api("/api/extract", { method: "POST", body: form, signal: importing?.signal }, 120000);
      if (importing?.signal.aborted || state.pageEpoch !== pageEpoch) return;
      if (state.revision !== originalRevision) throw new Error("Your workspace changed while the document was being read. Import it again when you are ready to replace the text.");
      if (kind === "submission") {
        $("submission-text").value = data.text || "";
        setCodeMode(data.submission_type === "code");
        $("submission-name").value = data.filename || file.name;
        showWarnings("extraction-warnings", data.warnings);
        updateTextMeta();
        invalidate();
        acceptedRevision = state.revision;
        if (detectVisuals && Array.isArray(data.visuals)) detected = data.visuals.filter((item) => item && Number.isInteger(item.index) && item.index >= 1 && item.index <= 300 && typeof item.label === "string");
        status("grading-status", `${data.submission_type === "code" ? "Source code imported" : "Text extracted"} from ${file.name}${data.pages ? ` · ${data.pages} ${data.pages === 1 ? "page" : "pages"}` : ""}.${detected.length ? ` ${detected.length} visual ${detected.length === 1 ? "item" : "items"} detected for review below.` : ""} Check it before grading.`);
      } else {
        state.rubric.instructions = data.text || "";
        $("rubric-guidance").open = true;
        invalidate();
        renderRubric();
        announce(`Imported ${file.name} into grading instructions. Define or update the scored criteria below.${data.warnings?.length ? ` ${data.warnings.join(" ")}` : ""}`);
      }
    } catch (error) {
      if (state.pageEpoch === pageEpoch && !importing?.signal.aborted) {
        announce(error.message, true);
        if (kind === "submission") status("grading-status", "");
      }
    } finally {
      if (kind === "rubric") status("rubric-import-status", "");
      state.documentImport = null;
      setBusy(false);
    }
    // Reuse the same in-memory File, after text extraction has released its busy
    // state. A changed/cleared submission must never start a stale preview.
    if (detected.length && acceptedRevision === state.revision && pageEpoch === state.pageEpoch && (state.visionSettings.auto_detect ?? true)) {
      $("vision-panel").open = true;
      await prepareVision(file, detected[0].index, detected, detected[0].image_index, true);
    }
  }

  function download(filename, content, type) {
    const url = URL.createObjectURL(new Blob([content], { type }));
    const link = node("a");
    link.href = url; link.download = filename;
    document.body.append(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function safeFilename(value) { return String(value || "margin").replace(/[^a-zA-Z0-9_\-\u4e00-\u9fff]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 70) || "margin"; }

  function adjustedPoints(criterion) {
    const override = state.overrides[criterion.id];
    return override?.points ?? null;
  }

  function refreshTotal() {
    if (!state.result) return;
    const total = state.result.criteria.reduce((sum, criterion) => sum + (adjustedPoints(criterion) ?? 0), 0);
    const confirmed = state.result.criteria.filter((criterion) => state.overrides[criterion.id]?.points !== null && state.overrides[criterion.id]?.points !== undefined).length;
    const complete = confirmed === state.result.criteria.length;
    $("review-progress").max = state.result.criteria.length;
    $("review-progress").value = confirmed;
    $("next-unscored").hidden = complete;
    $("final-total").textContent = complete ? fmt(total) : "—";
    $("final-percent").textContent = complete ? "Instructor-confirmed score" : "Your independent review";
    $("original-total").textContent = complete ? `${fmt(total / state.result.max_points * 100)}% · All ${confirmed} criterion scores confirmed by you.` : `${confirmed} / ${state.result.criteria.length} scores confirmed. Enter your own score for every criterion to complete the grade.`;
  }

  const nativeModelAbstained = (criterion) => criterion?.model_abstained === true;
  const modelAbstained = (criterion) => criterion?.status === "abstained" && nativeModelAbstained(criterion);
  const appSuggestedAfterAbstention = (criterion) => nativeModelAbstained(criterion) && criterion?.status === "provisional" && criterion?.suggestion_source === "probability_preference" && criterion?.points != null;

  function modelDecision(entry, criterionId) {
    const block = node("div", "model-decision-block");
    block.append(node("p", "model-label", entry.label));
    const criterion = entry.ok ? entry.result.criteria.find((item) => item.id === criterionId) : null;
    if (!criterion) { block.append(node("p", "model-unavailable", entry.error || "No decision available.")); return block; }
    const abstained = modelAbstained(criterion);
    const appSuggestion = appSuggestedAfterAbstention(criterion);
    const withheld = abstained || criterion.points == null;
    const top = criterion.top_choice || { label: criterion.level_label, points: criterion.points, description: criterion.description, probability: criterion.confidence };
    if (withheld) {
      block.append(node("h4", "abstention-title", abstained ? "Abstained — no score" : "Review required"));
      if (abstained) block.append(node("p", "abstention-reason", "The local model responded but declined to choose a rubric level. No score was assigned."));
      block.append(node("p", "abstention-reason", criterion.review_reason || "The model is uncertain. Review the submission against the rubric."));
      if (!abstained && top.label) block.append(node("p", "top-preference", `Top preference: ${top.label} · ${percent(top.probability)}`));
      if (!abstained && top.points != null) block.append(node("p", "top-preference-note", `This rubric level is worth ${fmt(top.points)} points; this is not an assigned score.`));
    } else {
      const score = node("div", "criterion-score", fmt(criterion.points)); score.append(node("span", "", `/ ${fmt(criterion.max_points)}`)); block.append(score);
      if (appSuggestion) block.append(node("p", "provisional-label", "App suggestion · model abstained"));
      else if (criterion.needs_review) block.append(node("p", "provisional-label", "Provisional suggestion · review recommended"));
      block.append(node("p", "selected-level", criterion.needs_review ? `Top preference: ${criterion.level_label}` : criterion.level_label));
      block.append(node("p", "selected-description", criterion.description || "Uses the criterion guidance above."));
      const decision = node("div", "model-decision"); decision.append(node("span", "", "Level probability"), node("span", "", percent(criterion.confidence))); block.append(decision);
      if (!appSuggestion && criterion.needs_review && criterion.review_reason) block.append(node("p", "provisional-reason", criterion.review_reason));
    }
    const distribution = node("details", "probabilities"); distribution.append(node("summary", "", abstained ? "Diagnostic level probabilities" : appSuggestion ? "Probabilities and abstention details" : "All level probabilities"));
    if (appSuggestion) {
      distribution.append(node("p", "field-help", "The app suggests the highest-probability rubric level. The native model abstained; review this provisional suggestion before confirming a score."));
      if (criterion.review_reason) distribution.append(node("p", "provisional-reason", criterion.review_reason));
    }
    if (abstained) {
      distribution.append(node("p", "field-help", "These diagnostic preferences are not accepted ratings or a grade. The model abstained."));
      if (top.label) distribution.append(node("p", "top-preference", `Diagnostic top preference: ${top.label} · ${percent(top.probability)}`));
      if (top.points != null) distribution.append(node("p", "top-preference-note", `This rubric level is worth ${fmt(top.points)} points; no points were assigned.`));
    }
    const table = node("table", "probability-table");
    table.append(node("caption", "visually-hidden", `${entry.label}: model probabilities`));
    const tableHead = node("thead"); const headerRow = node("tr"); for (const label of ["Level", "Points", "Probability"]) { const th = node("th", "", label); th.scope = "col"; headerRow.append(th); } tableHead.append(headerRow); table.append(tableHead);
    const body = node("tbody");
    for (const probability of criterion.probabilities || []) { const row = node("tr"); row.append(node("td", "", probability.label), node("td", "", fmt(probability.points)), node("td", "", percent(probability.probability))); body.append(row); }
    table.append(body); distribution.append(table); block.append(distribution);
    return block;
  }

  function prepareExplanations(comparison, onRequest) {
    state.explanations = []; state.explanationContext = null; state.explanationElements.clear();
    if (!state.explanationSettings?.enabled || (comparison.results.length < 2 || comparison.results.length > 8) || !comparison.results.every((entry) => entry.ok)) return;
    for (const criterion of state.result.rubric.criteria) {
      const rows = comparison.results.map((entry) => entry.result.criteria.find((row) => row.id === criterion.id));
      if (!rows.every((row) => nativeModelAbstained(row) || (row?.level_id && row.points != null))) continue;
      if (rows.some(nativeModelAbstained)) {
        state.explanations.push({ criterion_id: criterion.id, mode: "abstention", status: "pending", model: explanationModelLabel(), message: "Waiting for an independent local explanation after a model abstention. Scores stay unchanged." });
        continue;
      }
      const unanimous = rows.every((row) => row.level_id === rows[0].level_id);
      if (unanimous && rows[0].points >= maxFor(criterion)) continue;
      state.explanations.push({ criterion_id: criterion.id, mode: unanimous ? "agreement" : "disagreement", status: "pending", model: explanationModelLabel(), message: "Waiting for the local explanation model. Scores stay unchanged." });
    }
    if (onRequest) {
      for (const record of state.explanations) {
        if (comparison.comparison?.some((row) => row.id === record.criterion_id && row.comparison_receipt)) {
          record.status = "ready";
          delete record.message;
        } else {
          record.status = "ineligible";
          record.message = "A current comparison is required to request an explanation.";
        }
      }
    }
  }

  function renderExplanation(record, container) {
    container.replaceChildren();
    container.append(node("h4", "", "Local explanation review"));
    if (record.status === "ok") {
      if (record.mode === "disagreement" || record.mode === "abstention") {
        const bestFit = record.verdict === "best_fit" ? record.best_fit_level : null;
        container.append(node("p", "explanation-verdict", bestFit ? `Advisory best fit: ${bestFit.label} · ${fmt(bestFit.points)} rubric points` : "Uncertain · no best-fit rubric level selected"));
        container.append(node("p", "field-help", record.mode === "abstention" ? "Independent advisory review after an abstention. Original model decisions and app suggestions remain unchanged; your instructor score stays independent." : "This is an explanation of the disagreement, not a replacement grade. Your instructor score stays independent."));
      } else {
        const verdict = { agree: "Agrees with the shared rating", disagree: "Disagrees with the shared rating", uncertain: "Uncertain about the shared rating" }[record.verdict] || "Review returned";
        container.append(node("p", "explanation-verdict", verdict));
      }
      container.append(node("p", "explanation-text", record.explanation || ""));
      if (record.evidence?.length) {
        const evidence = node("details", "explanation-evidence"); evidence.append(node("summary", "", "Quoted submission evidence"));
        for (const quote of record.evidence) evidence.append(node("blockquote", "", quote));
        container.append(evidence);
      }
    } else {
      if (record.status !== "ready") container.append(node("p", "explanation-text", record.message || "The local explanation is unavailable."));
      if (record.status === "ineligible") container.append(node("p", "field-help", "Grade again to create a current comparison before requesting an explanation."));
      const context = state.explanationContext;
      if ((record.status === "ready" || record.status === "unavailable") && currentExplanation(context)) {
        const ready = record.status === "ready";
        const action = node("button", ready ? "small-button request-explanation" : "small-button retry-explanation",
          ready ? "Request local explanation" : "Retry explanation");
        action.type = "button";
        action.addEventListener("click", () => {
          if (!currentExplanation(context) || (record.status !== "ready" && record.status !== "unavailable")) return;
          if (!context.onRequest) { void requestExplanation(record, context); return; }
          if (state.assignmentReference.busy) {
            status("assignment-reference-status", "Finish or cancel reference preparation before requesting an explanation.", true);
            return;
          }
          record.status = "queued"; record.message = "Queued for local explanation.";
          renderExplanation(record, container);
          context.queue = context.queue.then(() => requestExplanation(record, context));
        });
        container.append(action);
      }
    }
    container.append(node("p", "field-help", `${record.model || "Local explanation model"} · Explanation only. Model and instructor scores are unchanged.`));
  }

  function currentExplanation(context) {
    return !!context && state.explanationContext === context && state.revision === context.revision && state.pageEpoch === context.pageEpoch && state.comparison === context.comparison;
  }

  async function requestExplanation(record, context) {
    if (!currentExplanation(context) || context.inFlight.has(record.criterion_id) || state.assignmentReference.busy) return;
    const { payload, comparison, settings } = context;
    const container = state.explanationElements.get(record.criterion_id);
    const receipt = comparison.comparison?.find((row) => row.id === record.criterion_id)?.comparison_receipt;
    if (!receipt) {
      Object.assign(record, { status: "ineligible", message: "This comparison cannot be used for an explanation. It may come from an older app version or no longer match the current configuration." });
      if (container) renderExplanation(record, container);
      return;
    }
    context.inFlight.add(record.criterion_id);
    renderAssignmentReference();
    record.status = "pending";
    record.message = `${record.mode === "abstention" ? "The local explanation model is independently reviewing which rubric level fits after a model abstained." : record.mode === "disagreement" ? "The local explanation model is reviewing the disagreement and considering the existing rubric levels." : "The local explanation model is reviewing the shared below-full-credit rating."} This may take a while; you can continue your own review.`;
    if (container) renderExplanation(record, container);
    const decisions = comparison.results.map((entry, index) => { const row = entry.result.criteria.find((item) => item.id === record.criterion_id); const model = payload.models[index]; const abstained = nativeModelAbstained(row); return { model: entry.result.model, provider: entry.result.provider, endpoint: model.provider === "systemone" ? model.endpoint : null, level_id: abstained ? null : row.level_id, points: abstained ? null : row.points, ok: true, abstained }; });
    try {
      const response = await api("/api/explain", jsonRequest({ rubric: payload.rubric, text: payload.text, submission_type: payload.submission_type, assignment_details: payload.assignment_details, grading_guidance: payload.grading_guidance, criterion_id: record.criterion_id, decisions, comparison_receipt: receipt, settings }));
      if (!currentExplanation(context)) return;
      Object.assign(record, response, { criterion_id: record.criterion_id });
      if (record.status === "ok") delete record.message;
    } catch (error) {
      if (!currentExplanation(context)) return;
      Object.assign(record, { status: "unavailable", message: error.message });
    } finally { context.inFlight.delete(record.criterion_id); renderAssignmentReference(); }
    if (container) renderExplanation(record, container);
  }

  async function explainComparison(context) {
    for (const record of [...state.explanations]) {
      if (!currentExplanation(context)) return;
      await requestExplanation(record, context);
    }
  }

  function renderResults() {
    const content = $("results-content");
    content.replaceChildren();
    const entries = state.comparison.results;
    const successful = entries.filter(entry => entry.ok);
    const warningSources = new Map();
    for (const entry of successful) {
      for (const warning of new Set(entry.result.warnings || [])) {
        if (!warningSources.has(warning)) warningSources.set(warning, []);
        warningSources.get(warning).push(entry.label);
      }
    }
    const totals = node("div", "comparison-totals");
    for (const entry of entries) {
      const card = node("article", `comparison-total${entry.ok ? "" : " model-failed"}`);
      card.append(node("p", "model-label", entry.label));
      if (entry.ok) {
        const abstained = entry.result.criteria.filter(nativeModelAbstained).length;
        const incomplete = entry.result.criteria.some(modelAbstained) || entry.result.total == null;
        const score = node("div", "comparison-score", incomplete ? "—" : fmt(entry.result.total)); score.append(node("span", "", ` / ${fmt(entry.result.max_points)}`)); card.append(score);
        if (incomplete) {
          const count = entry.result.review_required_criteria ?? entry.result.criteria.filter((criterion) => criterion.points == null).length;
          card.append(node("p", "model-abstention-summary", abstained ? `Abstained on ${abstained} of ${entry.result.criteria.length} criteria. The model responded; no total was assigned.` : `Review required · ${count} of ${entry.result.criteria.length} criteria have no suggested score. No total assigned.`));
        } else {
          const reviewCount = entry.result.criteria.filter((criterion) => criterion.needs_review).length;
          const appSuggestions = entry.result.criteria.filter(appSuggestedAfterAbstention).length;
          card.append(node("p", "", `${entry.result.max_points ? fmt(entry.result.total / entry.result.max_points * 100) : "0"}% · ${appSuggestions ? "Provisional app suggestion" : reviewCount ? "Provisional model suggestion" : "Model suggestion"}`));
          if (abstained) card.append(node("p", "model-abstention-summary", `The native model abstained on ${abstained} of ${entry.result.criteria.length} criteria. The total includes provisional app suggestions for those criteria.`));
          if (reviewCount) card.append(node("p", "model-review-summary", `${reviewCount} of ${entry.result.criteria.length} criteria are uncertain and recommended for review.`));
        }
        const identifier = entry.result.model || entry.result.provider || "Local model";
        if (!entry.label.endsWith(" · " + identifier)) card.append(node("p", "model-identifier", identifier));
        for (const warning of new Set(entry.result.warnings || [])) {
          if (warningSources.get(warning).length === 1) card.append(node("p", "model-warning", warning));
        }
      } else {
        card.append(node("h3", "", "Model unavailable"));
        card.append(node("p", "", entry.error || "No result returned. Check local model settings."));
      }
      totals.append(card);
    }
    const appendModelTotals = () => {
      content.append(totals);
      for (const [warning, sources] of warningSources) {
        if (sources.length < 2) continue;
        const note = node("p", "comparison-note shared-model-warning", warning);
        note.append(node("span", "warning-sources", "Reported by " + sources.join(", ")));
        content.append(note);
      }
      for (const warning of state.comparison.warnings || []) content.append(node("p", "notice", warning));
    };
    setReviewVisible(true);
    if (!state.result) {
      appendModelTotals();
      content.append(node("p", "notice", "No local model returned a grade. Check the model configurations and try again. No score has been assigned."));
      return;
    }
    const result = state.result;
    const overview = node("div", "result-overview");
    const score = node("div", "result-score");
    const total = node("strong", "", "—"); total.id = "final-total"; score.append(total, node("span", "", `/ ${fmt(result.max_points)}`));
    const summary = node("div", "result-summary");
    const heading = node("h3", "", ""); heading.id = "final-percent";
    const explanation = node("p", "", ""); explanation.id = "original-total"; summary.append(heading, explanation);
    overview.append(score, summary); content.append(overview);
    const progress = node("progress", "review-progress");
    progress.id = "review-progress";
    progress.setAttribute("aria-label", "Confirmed criteria");
    summary.append(progress);
    const next = node("button", "small-button", "Next unscored");
    next.id = "next-unscored"; next.type = "button";
    const pendingScores = [];
    next.addEventListener("click", () => {
      const pending = pendingScores.find(({ id }) => state.overrides[id]?.points == null);
      if (pending) {
        pending.heading.focus({ preventScroll: true });
        pending.heading.scrollIntoView({ block: "start" });
      }
    });
    overview.append(next);
    appendModelTotals();
    const context = node("details", "grading-guidance-context");
    context.append(node("summary", "", "Instructor grading guidance used"), node("p", "criterion-guidance", (result.grading_guidance ?? state.gradingGuidance) || "No additional instructor grading guidance was provided."));
    content.append(context);
    if (state.explanationSettings?.enabled) content.append(node("p", "comparison-note", "Local explanations can suggest a rubric level. They leave model and instructor scores unchanged."));
    const comparable = (state.comparison.comparison || []).filter((item) => typeof item.disagrees === "boolean");
    const differences = comparable.filter((item) => item.disagrees).length;
    const comparesAppSuggestions = comparable.some((item) => entries.some((entry) => entry.ok && entry.result.criteria.some((row) => row.id === item.id && appSuggestedAfterAbstention(row))));
    const comparisonText = comparable.length ? `${comparesAppSuggestions ? "Suggested rubric levels" : "Rubric levels"} differ on ${differences} of ${comparable.length} comparable ${comparable.length === 1 ? "criterion" : "criteria"}. ${comparesAppSuggestions ? "Provisional app suggestions after abstention are included. " : ""}Withheld scores and failed models are excluded; agreement does not establish fairness or accuracy.` : "No criterion has a suggested score from at least two models. Review the top preferences and probabilities below; uncertainty is not a zero grade.";
    const availableModels = successful.length;
    content.append(node("p", "comparison-note", `${availableModels < entries.length ? `${availableModels} of ${entries.length} models returned predictions. This comparison is incomplete. ` : ""}${comparisonText}`));
    const list = node("div", "result-list comparison-list");
    for (const criterion of result.criteria) {
      const card = node("article", "result-card");
      const head = node("div", "result-card-head");
      const criterionTitle = node("h3", "", criterion.name);
      criterionTitle.tabIndex = -1;
      pendingScores.push({ id: criterion.id, heading: criterionTitle });
      head.append(criterionTitle);
      const comparison = (state.comparison.comparison || []).find((item) => item.id === criterion.id);
      const assignedCount = entries.filter((entry) => entry.ok && entry.result.criteria.some((row) => row.id === criterion.id && row.points != null)).length;
      const modelScope = assignedCount === entries.length ? `All ${assignedCount} models` : `${assignedCount} available models`;
      const comparesAppSuggestion = entries.some((entry) => entry.ok && entry.result.criteria.some((row) => row.id === criterion.id && appSuggestedAfterAbstention(row)));
      if (assignedCount >= 2 && comparison?.disagrees) head.append(node("span", "review-badge", comparesAppSuggestion ? `Suggested rubric levels differ among ${assignedCount} available models` : `Disagreement among ${assignedCount} available models`));
      else if (assignedCount >= 2 && comparison?.disagrees === false) head.append(node("span", "agreement-badge", comparesAppSuggestion ? "Suggested rubric levels agree" : `${modelScope} agree`));
      else if (entries.some((entry) => entry.ok && entry.result.criteria.some((row) => row.id === criterion.id && row.points == null && !modelAbstained(row)))) head.append(node("span", "review-badge", "Score withheld"));
      const abstainedCount = entries.filter((entry) => entry.ok && entry.result.criteria.some((row) => row.id === criterion.id && nativeModelAbstained(row))).length;
      if (abstainedCount) head.append(node("span", "review-badge", `${abstainedCount} ${abstainedCount === 1 ? "model abstained" : "models abstained"}`));
      card.append(head);
      const guidance = (result.rubric || state.rubric).criteria.find((item) => item.id === criterion.id)?.description;
      if (guidance) card.append(node("p", "criterion-guidance", guidance));
      const pair = node("div", "decision-pair"); for (const entry of entries) pair.append(modelDecision(entry, criterion.id)); card.append(pair);
      const controls = node("div", "review-controls");
      const overrideField = node("div"); const overrideId = uid("override"); const overrideLabel = node("label", "", "Instructor score"); overrideLabel.htmlFor = overrideId;
      const override = node("input"); override.type = "number"; override.id = overrideId; override.min = "0"; override.max = String(criterion.max_points); override.step = "any"; override.placeholder = "Enter score"; override.setAttribute("aria-label", `Instructor score for ${criterion.name}, 0 to ${fmt(criterion.max_points)} points`); override.setAttribute("autocomplete", "off");
      const noteField = node("div"); const noteId = uid("note"); const noteLabel = node("label", "", "Your review note"); noteLabel.htmlFor = noteId;
      const note = node("textarea"); note.id = noteId; note.rows = 1; note.placeholder = "Explain your decision or note a concern…"; note.setAttribute("autocomplete", "off");
      const overrideMessage = node("p", "override-label", "Enter your own score after reviewing the model suggestions.");
      state.overrides[criterion.id] = { points: null, note: "" };
      override.addEventListener("input", () => {
        const value = override.value === "" ? null : Number(override.value);
        if (value !== null && (!Number.isFinite(value) || value < 0 || value > criterion.max_points)) { override.setCustomValidity(`Enter a score between 0 and ${criterion.max_points}.`); overrideMessage.textContent = `Use a score from 0 to ${fmt(criterion.max_points)}.`; state.overrides[criterion.id].points = null; }
        else { override.setCustomValidity(""); state.overrides[criterion.id].points = value; overrideMessage.textContent = value === null ? "Enter your own score after reviewing the model suggestions." : `Confirmed by you: ${fmt(value)} / ${fmt(criterion.max_points)}. All model suggestions remain unchanged.`; }
        card.classList.toggle("confirmed", state.overrides[criterion.id].points !== null);
        refreshTotal();
      });
      note.addEventListener("input", () => { state.overrides[criterion.id].note = note.value; });
      overrideField.append(overrideLabel, override); noteField.append(noteLabel, note); controls.append(overrideField, noteField);
      card.append(controls, overrideMessage);
      const explanation = state.explanations.find((record) => record.criterion_id === criterion.id);
      if (explanation) {
        const explanationBlock = node("section", "explanation-block"); explanationBlock.setAttribute("aria-label", `Local explanation for ${criterion.name}`); explanationBlock.setAttribute("aria-live", "polite");
        state.explanationElements.set(criterion.id, explanationBlock); renderExplanation(explanation, explanationBlock); card.append(explanationBlock);
      }
      list.append(card);
    }
    content.append(list, node("p", "model-footnote", "All models evaluate the same rubric and submission independently. Provisional points use the most likely rubric level, including when uncertain; optional strict review withholds uncertain scores. Top preferences and full probabilities remain visible. Scores are never averaged. Probabilities are not verified accuracy, and comparing models does not eliminate bias."));
    refreshTotal();
  }

  function exportResult() {
    if (!state.result) throw new Error("Compare a submission before exporting a result.");
    for (const input of $("results-content").querySelectorAll("input")) { if (!input.checkValidity()) { input.reportValidity(); throw new Error("Correct the review score before exporting."); } }
    const total = state.result.criteria.reduce((sum, criterion) => sum + (adjustedPoints(criterion) ?? 0), 0);
    const confirmed = state.result.criteria.every((criterion) => state.overrides[criterion.id]?.points !== null && state.overrides[criterion.id]?.points !== undefined);
    return { ...clone(state.comparison), explanations: clone(state.explanations), submission_name: state.result.submission_name, assignment_details: state.result.assignment_details ?? state.assignmentDetails, grading_guidance: state.result.grading_guidance ?? state.gradingGuidance, rubric: clone(state.result.rubric || state.rubric), review: { status: confirmed ? "instructor_confirmed" : "incomplete", total: confirmed ? total : null, partial_points: total, max_points: state.result.max_points, percentage: confirmed && state.result.max_points ? total / state.result.max_points * 100 : null, criteria: state.result.criteria.map((criterion) => ({ id: criterion.id, name: criterion.name, instructor_points: state.overrides[criterion.id]?.points ?? null, final_points: adjustedPoints(criterion), confirmed: state.overrides[criterion.id]?.points !== null && state.overrides[criterion.id]?.points !== undefined, note: state.overrides[criterion.id]?.note || "" })) } };
  }

  function csvCell(value) {
    let text = String(value ?? "");
    // Prevent spreadsheet formula execution in user-controlled titles and notes.
    if (/^[\s]*[=+\-@\t\r]/.test(text)) text = `'${text}`;
    return `"${text.replace(/"/g, '""')}"`;
  }

  function resultCsvRows(result) {
    const modelHeaders = (label) => [label, `${label} status`, `${label} score`, `${label} suggested level`, `${label} top preference`, `${label} top preference rubric points`, `${label} top preference probability`, `${label} review reason`, `${label} probabilities JSON`];
    const modelCells = (entry, criterionId) => {
      if (!entry.ok) return [entry.label, "unavailable", "", "", "", "", "", entry.error || "", ""];
      const criterion = entry.result.criteria.find((row) => row.id === criterionId);
      if (!criterion) return [entry.label, "unavailable", "", "", "", "", "", "No criterion result returned.", ""];
      const top = criterion.top_choice || { label: criterion.level_label, points: criterion.points, probability: criterion.confidence };
      return [entry.label, modelAbstained(criterion) ? "abstained" : appSuggestedAfterAbstention(criterion) ? "provisional_after_abstention" : criterion.status || (criterion.points == null ? "review_required" : "suggested"), criterion.points ?? "", criterion.level_label || "", top.label || "", top.points ?? "", top.probability ?? "", criterion.review_reason || "", JSON.stringify(criterion.probabilities || [])];
    };
    const totalCells = (entry) => [entry.label, entry.ok ? entry.result.criteria.some(modelAbstained) ? "abstained" : entry.result.criteria.some(appSuggestedAfterAbstention) ? "provisional_after_abstention" : entry.result.status || (entry.result.total == null ? "review_required" : "suggested") : "unavailable", entry.ok ? entry.result.total ?? "" : "", "", "", "", "", entry.ok ? "" : entry.error || "", ""];
    const explanationHeaders = ["Explanation status", "Explanation mode", "Explanation verdict", "Explanation", "Explanation evidence JSON", "Explanation model", "Advisory best-fit level ID", "Advisory best-fit label", "Advisory best-fit rubric points"];
    const explanationCells = (id) => { const record = result.explanations?.find((item) => item.criterion_id === id); return record ? [record.status, record.mode || "agreement", record.verdict || "", record.explanation || record.message || "", JSON.stringify(record.evidence || []), record.model || "", record.best_fit_level?.level_id || "", record.best_fit_level?.label || "", record.best_fit_level?.points ?? ""] : explanationHeaders.map(() => ""); };
    const rows = [["Submission", "Rubric", "Assignment details", "Instructor grading guidance", "Criterion", ...result.results.flatMap((entry, index) => modelHeaders(`Model ${modelLetter(index)}`)), "Maximum points", "Instructor score", "Review score", "Review status", "Review note", ...explanationHeaders]];
    for (const review of result.review.criteria) {
      const criterion = result.rubric.criteria.find((row) => row.id === review.id);
      rows.push([result.submission_name, result.rubric.title, result.assignment_details, result.grading_guidance ?? "", review.name, ...result.results.flatMap((entry) => modelCells(entry, review.id)), criterion ? maxFor(criterion) : "", review.instructor_points ?? "", review.final_points ?? "", review.confirmed ? "instructor_confirmed" : "incomplete", review.note, ...explanationCells(review.id)]);
    }
    rows.push([result.submission_name, result.rubric.title, result.assignment_details, result.grading_guidance ?? "", "TOTAL", ...result.results.flatMap(totalCells), result.review.max_points, result.review.status === "instructor_confirmed" ? result.review.total : "", result.review.total ?? "", result.review.status, "", ...explanationCells(null)]);
    return rows;
  }

  async function grade() {
    if (state.busy || state.vision.busy || state.assignmentReference.busy || state.project.loading) return;
    announce("");
    try { validate(); } catch (error) { announce(error.message, true); return; }
    const revision = state.revision;
    const pageEpoch = state.pageEpoch;
    const onRequest = $("explanation-timing").value === "on-request";
    const models = currentModels();
    const payload = { rubric: clone(state.rubric), assignment_details: effectiveAssignmentDetails(), grading_guidance: state.gradingGuidance, models: clone(models), text: $("submission-text").value, submission_type: $("submission-code").checked ? "code" : "text", submission_name: $("submission-name").value.trim() || "Untitled submission" };
    if (state.submissionMode === "project") { payload.project_files = clone(state.project.files); payload.text = renderProjectSource(state.project.files); }
    state.grading = true; setBusy(true);
    $("grade-button-label").textContent = "Comparing locally…";
    $("grade-button-icon").textContent = "";
    $("grade-button-icon").classList.add("spinner");
    $("grading-status").classList.add("busy-text");
    const start = Date.now();
    const progress = () => { if (revision === state.revision) status("grading-status", `Running ${models.length} local models against ${payload.rubric.criteria.length} ${payload.rubric.criteria.length === 1 ? "criterion" : "criteria"}… ${Math.floor((Date.now() - start) / 1000)}s${Date.now() - start > 15000 ? " · First model load can take longer." : ""}`); };
    progress(); const timer = setInterval(progress, 1000);
    try {
      const result = await api("/api/compare", jsonRequest(payload));
      if (revision !== state.revision) { if (pageEpoch === state.pageEpoch) status("grading-status", "Inputs changed during grading. Grade again to evaluate the current version."); return; }
      if (!Array.isArray(result.results) || result.results.length !== models.length) throw new Error("The server returned an incomplete model list. Open the updated application and grade again.");
      state.comparison = result;
      const firstSuccessful = result.results.find((entry) => entry.ok);
      state.result = firstSuccessful?.result || null;
      state.overrides = {};
      prepareExplanations(result, onRequest);
      if (state.explanations.length) {
        state.explanationContext = { payload, comparison: result, revision, pageEpoch, onRequest,
          settings: clone(state.explanationSettings), inFlight: new Set(), queue: Promise.resolve() };
      }
      renderResults();
      if (state.explanationContext && !onRequest) void explainComparison(state.explanationContext);
      const completed = result.results.filter((entry) => entry.ok).length;
      status("grading-status", `${completed} / ${models.length} models returned predictions in ${Math.max(1, Math.round((Date.now() - start) / 1000))}s. ${completed === models.length ? "Compare the results below; uncertain scores require review." : "Review the predictions and local model errors below."}`, completed === 0);
      $("results-heading").focus({ preventScroll: true });
      $("results-section").scrollIntoView({ behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "start" });
    } catch (error) { if (revision === state.revision) status("grading-status", error.message, true); }
    finally {
      clearInterval(timer); state.grading = false; $("grading-status").classList.remove("busy-text"); updateModelSummary(); $("grade-button-icon").classList.remove("spinner"); $("grade-button-icon").textContent = "→"; setBusy(false);
      if (pageEpoch === state.pageEpoch) void updateAssignmentCache();
    }
  }

  function clearSubmission() {
    state.documentImport?.abort();
    clearProject();
    clearVision();
    setCodeMode(false);
    $("autograde-filename").value = selectedAutogradeRuntime()?.source_filename || "";
    $("submission-text").value = "";
    $("submission-name").value = "";
    $("submission-file").value = "";
    showWarnings("extraction-warnings", []);
    invalidate(); updateTextMeta(); status("grading-status", "Ready for the next student. Your rubric, assignment and guidance are unchanged.");
    announce("");
    (state.submissionMode === "project" ? $("project-file") : $("submission-text")).focus();
  }

  function bindEvents() {
    $("mode-document").addEventListener("click", () => selectSubmissionMode("document"));
    $("mode-project").addEventListener("click", () => selectSubmissionMode("project"));
    $("project-file").addEventListener("change", () => {
      const files = $("project-file").files, file = files[0], count = files.length; $("project-file").value = "";
      if (count > 1) { status("project-status", "Choose one project archive at a time.", true); return; }
      return extractProject(file);
    });
    const projectDrop = $("project-drop");
    for (const type of ["dragenter", "dragover"]) projectDrop.addEventListener(type, (event) => { event.preventDefault(); if (!state.busy) projectDrop.classList.add("dragover"); });
    for (const type of ["dragleave", "drop"]) projectDrop.addEventListener(type, (event) => { event.preventDefault(); projectDrop.classList.remove("dragover"); });
    projectDrop.addEventListener("drop", (event) => { event.preventDefault(); projectDrop.classList.remove("dragover"); if (event.dataTransfer.files.length > 1) { status("project-status", "Choose one project archive at a time.", true); return; } return extractProject(event.dataTransfer.files[0]); });
    $("autograde-entrypoint").addEventListener("change", () => { clearAutograde(); renderJavaCompileSources(); });
    $("autograde-panel").addEventListener("toggle", () => {
      if ($("autograde-panel").open && $("submission-code").checked && !state.autograde.loaded) return refreshAutogradeRuntimes();
    });
    $("autograde-refresh").addEventListener("click", refreshAutogradeRuntimes);
    $("autograde-runtime").addEventListener("change", () => {
      clearStudentTests("tests");
      clearAutograde();
      $("autograde-filename").value = selectedAutogradeRuntime()?.source_filename || "";
      renderProjectEntrypoints();
      status("autograde-status", "Review your test script for the selected runtime, or use its template.");
    });
    $("autograde-template").addEventListener("click", () => {
      const runtime = selectedAutogradeRuntime();
      if (!runtime) return;
      clearAutograde();
      $("autograde-tests").value = state.submissionMode === "project" ? (runtime.project_test_template || runtime.test_template) : runtime.test_template;
      renderAutogradeControls();
      status("autograde-status", "Example tests inserted. Adapt them to your assignment before running.");
    });
    for (const id of ["autograde-filename", "autograde-tests"]) $(id).addEventListener("input", clearAutograde);
    $("autograde-timeout").addEventListener("input", clearAutograde);
    $("autograde-run").addEventListener("click", runAutograde);
    $("lint-run").addEventListener("click", runLint);
    $("student-tests-run").addEventListener("click", () => runStudentEvidence());
    $("student-coverage-read").addEventListener("click", () => runStudentEvidence(true));
    $("student-coverage-collect").addEventListener("change", () => { clearStudentTests("tests"); renderAutogradeControls(); });
    $("student-timeout").addEventListener("input", () => { clearStudentTests("tests"); renderAutogradeControls(); });
    $("student-build-root").addEventListener("change", () => { clearStudentTests("tests"); renderAutogradeControls(); });
    $("student-java-runner").addEventListener("change", () => {
      clearStudentTests("tests");
      $("student-timeout").value = studentJavaRunner() === "junit" ? "15" : "60";
      renderStudentTests(); renderAutogradeControls();
    });
    $("vision-file").addEventListener("change", () => {
      const files = $("vision-file").files;
      const file = files[0];
      const count = files.length;
      $("vision-file").value = "";
      if (count > 1) { clearVision(); status("vision-status", "Choose one image or document at a time.", true); return; }
      if (file) return prepareVision(file);
    });
    $("vision-show-page").addEventListener("click", () => {
      if (state.vision.busy || !state.vision.file) return;
      const index = Number($("vision-index").value);
      if (!Number.isInteger(index) || index < 1 || index > state.vision.prepared?.count) { status("vision-status", "Choose a page or image number within this document.", true); return; }
      return prepareVision(state.vision.file, index, state.vision.detected, undefined, state.vision.nativeImported);
    });
    $("vision-detected-select").addEventListener("change", () => {
      if (state.vision.busy || !state.vision.file) return;
      const item = state.vision.detected.find((entry) => visionItemKey(entry) === $("vision-detected-select").value);
      if (item) return prepareVision(state.vision.file, item.index, state.vision.detected, item.image_index, state.vision.nativeImported);
    });
    $("vision-image-index").addEventListener("change", () => {
      if (state.vision.busy || !state.vision.file || !state.vision.prepared) return;
      const imageIndex = Number($("vision-image-index").value);
      if (Number.isInteger(imageIndex) && imageIndex >= 0 && imageIndex <= state.vision.prepared.image_count) return prepareVision(state.vision.file, state.vision.prepared.index, state.vision.detected, imageIndex, state.vision.nativeImported);
    });
    $("vision-analyze").addEventListener("click", analyzeVision);
    $("vision-append").addEventListener("click", appendVision);
    $("vision-clear").addEventListener("click", clearVision);
    $("vision-reviewed").addEventListener("change", renderVisionControls);
    for (const id of ["vision-transcription", "vision-description"]) $(id).addEventListener("input", () => { $("vision-reviewed").checked = false; state.vision.added = false; renderVisionControls(); });
    $("vision-model").addEventListener("input", () => {
      state.visionSettings.model = $("vision-model").value;
      clearVisionAnalysis();
      status("workspace-status", "Vision model changed in this page. Save the workspace explicitly to reuse it.");
    });
    $("vision-detailed-crops").addEventListener("change", () => {
      state.visionSettings.detailed_crops = $("vision-detailed-crops").checked;
      clearVisionAnalysis();
      status("workspace-status", "Detailed image reading changed. Save the workspace explicitly to reuse this setting.");
    });
    $("vision-auto-detect").addEventListener("change", () => {
      state.visionSettings.auto_detect = $("vision-auto-detect").checked;
      status("workspace-status", "Automatic image detection updated for document imports. Save the workspace explicitly to reuse this setting.");
    });
    $("explanation-enabled").addEventListener("change", () => { state.explanationSettings.enabled = $("explanation-enabled").checked; renderExplanationSettings(); invalidate(); });
    $("explanation-model").addEventListener("input", () => { state.explanationSettings.model = $("explanation-model").value; cancelAssignmentReference(); invalidate(); });
    $("explanation-provider").addEventListener("change", () => { state.explanationSettings.provider = $("explanation-provider").value; status("apple-fm-status", ""); renderExplanationSettings(); invalidate(); });
    $("apple-fm-endpoint").addEventListener("input", () => { state.explanationSettings.apple_fm_endpoint = $("apple-fm-endpoint").value; status("apple-fm-status", ""); invalidate(); });
    $("check-apple-fm").addEventListener("click", checkAppleFm);
    $("assignment-details").addEventListener("input", (event) => { state.assignmentDetails = event.target.value; clearAssignmentReference(); updateAssignmentMeta(); invalidate(); });
    $("prepare-assignment-reference").addEventListener("click", prepareAssignmentReference);
    $("assignment-cache-panel").addEventListener("toggle", () => updateAssignmentCache());
    $("clear-assignment-cache").addEventListener("click", () => updateAssignmentCache(true));
    $("cancel-assignment-reference").addEventListener("click", () => { cancelAssignmentReference(); status("assignment-reference-status", "Stopped waiting for preparation. A running local section may finish; the original assignment, draft, and scores are unchanged."); });
    $("apply-assignment-reference").addEventListener("click", applyAssignmentReference);
    $("restore-assignment-source").addEventListener("click", restoreAssignmentSource);
    $("assignment-reference-draft").addEventListener("input", (event) => {
      const reference = state.assignmentReference;
      cancelAssignmentReference(); reference.draft = event.target.value;
      if (reference.applied !== null) {
        reference.applied = null; invalidate();
        status("assignment-reference-status", "Reference edited. Review and apply it again before grading; the full assignment is currently active.");
      }
      renderAssignmentReference();
    });
    $("grading-guidance").addEventListener("input", (event) => { state.gradingGuidance = event.target.value; updateGuidanceState(); renderAssignmentReference(); invalidate(); });
    $("rubric-title").addEventListener("input", (event) => { state.rubric.title = event.target.value; invalidate(); });
    $("rubric-instructions").addEventListener("input", (event) => { state.rubric.instructions = event.target.value; updateGuidanceState(); invalidate(); });
    $("submission-code").addEventListener("change", () => { setCodeMode($("submission-code").checked); invalidate(); });
    $("submission-text").addEventListener("input", () => { clearStudentTests(); invalidate(); updateTextMeta(); });
    $("submission-name").addEventListener("input", invalidate);
    $("add-criterion").addEventListener("click", () => { const id = uid("criterion"); state.rubric.criteria.push({ id, name: "New criterion", description: "", levels: [{ id: uid("level"), label: "Meets expectations", points: 5, description: "" }, { id: uid("level"), label: "Needs improvement", points: 0, description: "" }] }); state.expandedCriteria.add(id); invalidate(); renderRubric(); const input = $("criteria-editor").lastElementChild.querySelector(".criterion-name"); input.focus(); input.select(); });
    $("model-search").addEventListener("input", renderPicker);
    $("add-custom-model").addEventListener("click", () => addModel());
    $("save-workspace").addEventListener("click", () => workspaceAction("save"));
    $("load-workspace").addEventListener("click", () => workspaceAction("load"));
    $("import-workspace").addEventListener("click", () => $("workspace-file").click());
    $("workspace-file").addEventListener("change", () => { const file = $("workspace-file").files[0]; $("workspace-file").value = ""; if (file) void workspaceAction("import", file); });
    $("export-workspace").addEventListener("click", () => { try { download("margin-model-workspace.json", JSON.stringify(workspaceSnapshot(), null, 2), "application/json"); status("workspace-status", "Exported model, explanation, and vision settings only."); } catch (error) { status("workspace-status", error.message, true); } });
    for (const panel of ["model-settings", "explanation-settings"]) {
      const toggle = $(panel + "-toggle");
      const close = () => { showSettings(null); toggle.focus(); };
      toggle.addEventListener("click", () => showSettings($(panel).hidden ? panel : null));
      $("close-" + panel).addEventListener("click", close);
      $("done-" + panel).addEventListener("click", close);
      const dismiss = (event) => {
        if (event.key === "Escape" && !event.defaultPrevented && !event.isComposing && !$(panel).hidden) close();
      };
      toggle.addEventListener("keydown", dismiss);
      $(panel).addEventListener("keydown", dismiss);
    }
    $("explanation-timing").addEventListener("change", updateReviewTiming);
    $("refresh-runtimes").addEventListener("click", startRuntimePolling);
    $("probe-model").addEventListener("click", async () => {
      if (state.busy) return;
      try { validateModelSettings(); } catch (error) { status("model-status", error.message, true); return; }
      const revision = state.revision;
      const models = currentModels();
      setBusy(true); status("model-status", "Checking each local model…");
      try {
        const results = [];
        for (const [index, settings] of models.entries()) {
          if (revision !== state.revision) return;
          status("model-status", `Checking ${settings.display_name || settings.model || `Model ${modelLetter(index)}`}…`);
          try { results.push({ status: "fulfilled", value: await api("/api/probe", jsonRequest({ settings: clone(settings) }), 180000) }); }
          catch (reason) { results.push({ status: "rejected", reason }); }
        }
        if (revision === state.revision) status("model-status", results.map((entry, index) => `${models[index].display_name || models[index].model || `Model ${modelLetter(index)}`}: ${entry.status === "fulfilled" ? entry.value.message || (entry.value.ok ? "Ready." : "Not ready.") : entry.reason.message}`).join(" · "), results.some((entry) => entry.status === "rejected" || !entry.value?.ok));
      }
      catch (error) { if (revision === state.revision) status("model-status", error.message, true); } finally { setBusy(false); }
    });
    $("import-rubric").addEventListener("click", () => $("rubric-file").click());
    $("rubric-file").addEventListener("change", async () => {
      const file = $("rubric-file").files[0];
      $("rubric-file").value = "";
      if (!file) return;
      if (file.size > 15 * 1024 * 1024) { announce("This rubric exceeds the 15 MB import limit.", true); return; }
      if (/\.json$/i.test(file.name)) {
        const revision = state.revision, pageEpoch = state.pageEpoch;
        setBusy(true);
        status("rubric-import-status", `Reading ${file.name} locally…`);
        try {
          const imported = JSON.parse(await file.text());
          if (pageEpoch !== state.pageEpoch) return;
          if (revision !== state.revision) throw new Error("The workspace changed during import. Your edits were kept. Import the rubric again when ready.");
          state.rubric = normalizeRubric(imported.rubric || imported); state.expandedCriteria.clear(); invalidate(); renderRubric(); announce(`Imported rubric from ${file.name}.`);
          status("grading-status", "");
        }
        catch (error) { if (pageEpoch === state.pageEpoch) announce(error instanceof SyntaxError ? "This file is not valid JSON. Choose a rubric JSON file or import a text document." : error.message, true); }
        finally { status("rubric-import-status", ""); setBusy(false); }
      } else await extractFile(file, "rubric");
    });
    $("export-rubric").addEventListener("click", () => { if (state.rubric) download(`${safeFilename(state.rubric.title)}-rubric.json`, JSON.stringify(state.rubric, null, 2), "application/json"); });
    $("submission-file").addEventListener("change", async () => { const files = $("submission-file").files; const file = files[0], count = files.length; $("submission-file").value = ""; if (count > 1) { announce("Choose one submission file at a time.", true); return; } await extractFile(file, "submission"); });
    const drop = $("submission-drop");
    for (const type of ["dragenter", "dragover"]) drop.addEventListener(type, (event) => { event.preventDefault(); if (!state.busy) drop.classList.add("dragover"); });
    for (const type of ["dragleave", "drop"]) drop.addEventListener(type, (event) => { event.preventDefault(); drop.classList.remove("dragover"); });
    drop.addEventListener("drop", (event) => { if (event.dataTransfer.files.length > 1) { announce("Choose one submission file at a time.", true); return; } extractFile(event.dataTransfer.files[0], "submission"); });
    $("clear-submission").addEventListener("click", clearSubmission);
    $("forget-workspace").addEventListener("click", () => {
      state.rubric = clone(state.defaults.rubric); state.expandedCriteria.clear(); state.models = clone(state.defaults.models);
      state.explanationSettings = clone(state.defaults.explanationSettings);
      $("explanation-timing").value = "automatic";
      state.visionSettings = clone(state.defaults.visionSettings);
      state.assignmentDetails = ""; $("assignment-details").value = "";
      clearAssignmentReference();
      updateAssignmentMeta();
      state.gradingGuidance = ""; $("grading-guidance").value = "";
      clearSubmission(); renderRubric(); renderSettings();
      $("autograde-tests").value = ""; $("autograde-filename").value = selectedAutogradeRuntime()?.source_filename || ""; $("autograde-timeout").value = "15"; renderAutogradeControls();
      $("rubric-file").value = ""; status("model-status", ""); announce("Workspace cleared. Your rubric, assignment details, and instructor guidance are blank, and default model settings are restored in this page. Any explicitly saved configuration is unchanged.");
    });
    $("grade-button").addEventListener("click", () => {
      if (state.initialized && !selectedEntries().length) {
        showSettings("model-settings");
        $("model-search").focus();
        return;
      }
      return grade();
    });
    $("export-result-json").addEventListener("click", () => { try { const result = exportResult(); download(`${safeFilename(result.submission_name)}-grade.json`, JSON.stringify(result, null, 2), "application/json"); } catch (error) { announce(error.message, true); } });
    $("export-result-csv").addEventListener("click", () => {
      try {
        const result = exportResult();
        const rows = resultCsvRows(result);
        download(`${safeFilename(result.submission_name)}-grade.csv`, "\uFEFF" + rows.map((row) => row.map(csvCell).join(",")).join("\r\n"), "text/csv;charset=utf-8");
      } catch (error) { announce(error.message, true); }
    });
    $("review-next").addEventListener("click", clearSubmission);
    // Do not let the browser restore potentially sensitive submission text from a prior history entry.
    window.addEventListener("pagehide", () => {
      state.revision += 1;
      state.pageEpoch += 1;
      status("rubric-import-status", "");
      state.assignmentDetails = ""; $("assignment-details").value = ""; clearAssignmentReference();
      clearProject();
      clearVision();
      showSettings(null);
      for (const controller of activeRequests) controller.abort();
      $("submission-text").value = ""; $("submission-name").value = ""; $("submission-file").value = "";
      setCodeMode(false);
      $("autograde-tests").value = ""; $("autograde-filename").value = "";
      state.result = null; state.comparison = null; state.overrides = {}; state.explanations = []; state.explanationContext = null; state.explanationElements.clear();
      $("results-content").replaceChildren(); setReviewVisible(false);
      showWarnings("extraction-warnings", []); announce(""); status("grading-status", ""); status("model-status", ""); status("workspace-status", ""); status("runtime-status", "");
    });
    window.addEventListener("pageshow", (event) => { if (event.persisted) { setReviewVisible(false); updateTextMeta(); updateAssignmentMeta(); status("grading-status", ""); } });
  }

  async function init() {
    setBusy(true);
    $("explanation-timing").value = "automatic";
    // Disable browser autofill for text that can contain student data.
    for (const input of document.querySelectorAll("input,textarea")) input.setAttribute("autocomplete", "off");
    $("submission-text").value = ""; $("submission-name").value = ""; $("assignment-details").value = ""; $("grading-guidance").value = "";
    state.assignmentDetails = ""; clearAssignmentReference(); updateAssignmentMeta();
    $("autograde-tests").value = ""; $("autograde-filename").value = ""; $("autograde-timeout").value = "15";
    clearProject(); setCodeMode(false); renderSubmissionMode();
    clearVision();
    try {
      const [defaultsResponse, catalogResponse, workspaceResponse] = await Promise.allSettled([api("/api/defaults", {}, 20000), api("/api/model-catalog", {}, 20000), api("/api/workspace", {}, 20000)]);
      if (defaultsResponse.status !== "fulfilled") throw defaultsResponse.reason;
      if (catalogResponse.status !== "fulfilled") throw catalogResponse.reason;
      const defaults = defaultsResponse.value, catalog = catalogResponse.value;
      state.appleFmSupported = defaults.apple_fm_supported === true;
      if (!Array.isArray(defaults.comparison_models) || !defaults.comparison_models.length || defaults.comparison_models.length > 8) throw new Error("Local model defaults are unavailable. Restart the updated application, then open a fresh page.");
      if (!Array.isArray(catalog.models) || catalog.models.some((item) => !PRESET_IDS.has(item.id) || !item.settings)) throw new Error("The local model catalog is unavailable.");
      state.catalog = catalog.models.map((item) => ({ ...item, settings: modelSettings(item.settings) }));
      const presetIds = ["laya", "clef", "startlux", "d3"];
      const defaultWorkspace = normalizeWorkspace({ schema_version: 1, models: defaults.comparison_models.map((settings, index) => ({ id: `default-${index + 1}`, enabled: true, preset_id: presetIds[index] || null, settings: modelSettings(settings) })), explanation_settings: defaults.explanation_settings || { enabled: true, model: "qwen38-27b:q4_k_m" }, vision_settings: defaults.vision_settings || { model: DEFAULT_VISION_MODEL } });
      state.defaults = { rubric: normalizeRubric(defaults.rubric), models: clone(defaultWorkspace.models), explanationSettings: clone(defaultWorkspace.explanation_settings), visionSettings: clone(defaultWorkspace.vision_settings), gradingGuidance: typeof defaults.grading_guidance === "string" ? defaults.grading_guidance : "" };
      let workspace = defaultWorkspace;
      try {
        if (workspaceResponse.status !== "fulfilled") throw new Error("Unavailable");
        workspace = normalizeWorkspace(workspaceResponse.value.workspace);
        if (workspaceResponse.value.saved) status("workspace-status", "Your explicitly saved model configuration is loaded. Student work is never restored.");
      } catch { status("workspace-status", "Saved configuration could not be loaded. Default models are active in this page; the saved file has not been changed. Import a valid configuration or save explicitly to recover.", true); }
      state.models = workspace.models; state.explanationSettings = workspace.explanation_settings;
      state.visionSettings = workspace.vision_settings;
      state.rubric = clone(state.defaults.rubric);
      state.gradingGuidance = state.defaults.gradingGuidance; $("grading-guidance").value = state.gradingGuidance;
      renderRubric(); renderSettings(); bindEvents(); state.initialized = true; setBusy(false);
    } catch (error) { announce(`${error.message} Reload the page after starting the local application.`, true); $("provider-summary").textContent = "Server unavailable"; }
  }

  init();
})();
