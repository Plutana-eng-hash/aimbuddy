// AimBuddy site: live, read-only integration with the public GitHub repository API.
const OWNER = "Plutana-eng-hash";
const REPO = "aimbuddy";
const API = `https://api.github.com/repos/${OWNER}/${REPO}`;
const $ = (id) => document.getElementById(id);
const escapeHtml = (value) => String(value ?? "").replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const dateLabel = (value) => {
  if (!value) return "Date unavailable";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "Date unavailable" : date.toLocaleString([], {month:"short",day:"numeric",hour:"numeric",minute:"2-digit"});
};
async function github(path) {
  const response = await fetch(`${API}/${path}`, {headers:{"Accept":"application/vnd.github+json"},cache:"no-store"});
  if (!response.ok) throw new Error(`GitHub returned ${response.status}`);
  return response.json();
}
async function loadModels() {
  const host = $("store-models");
  try {
    const response = await fetch(`https://raw.githubusercontent.com/${OWNER}/${REPO}/master/model/index.json`, {cache:"no-store"});
    if (!response.ok) throw new Error("Model catalogue could not be loaded.");
    const catalogue = await response.json();
    const models = Array.isArray(catalogue.models) ? catalogue.models : [];
    if (!models.length) throw new Error("The model catalogue is currently empty.");
    host.innerHTML = models.map((model) => {
      const files = [model.param,model.bin,model.profile].filter(Boolean);
      const size = files.reduce((sum,file)=>sum+(Number(file.size)||0),0);
      const sizeText = size ? (size/1048576).toFixed(1)+" MB" : "Size not listed";
      return `<article class="store-model"><div class="model-symbol">AI</div><div class="store-model-copy"><strong>${escapeHtml(model.title || model.id)}</strong><small>${escapeHtml(model.description || "AimBuddy detection model")}</small><span class="model-meta">v${escapeHtml(model.version ?? "—")} · ${sizeText} · ${escapeHtml(model.author || "AimBuddy")}</span></div><a class="store-model-link" href="https://github.com/${OWNER}/${REPO}/tree/master/model/${encodeURIComponent(model.id || "")}" target="_blank" rel="noreferrer">FILES ↗</a></article>`;
    }).join("");
    $("model-load-state").textContent = `${models.length} MODELS`;
  } catch (error) {
    host.innerHTML = `<div class="empty-row">${escapeHtml(error.message)} <a href="https://github.com/${OWNER}/${REPO}/tree/master/model">Open model folder ↗</a></div>`;
    $("model-load-state").textContent = "UNAVAILABLE";
  }
}
async function loadRelease() {
  try {
    const release = await github("releases/latest");
    const assets = Array.isArray(release.assets) ? release.assets : [];
    const apk = assets.find((asset)=>/\.apk$/i.test(asset.name) && !/-debug\.apk$/i.test(asset.name));
    $("release-name").textContent = release.name || release.tag_name || "Latest release";
    $("release-notes").textContent = release.body ? release.body.replace(/[#>*`]/g," ").replace(/\s+/g," ").trim().slice(0,220) : `Published ${dateLabel(release.published_at)}.`;
    if (apk) {
      $("release-download").href = apk.browser_download_url;
      $("release-download").textContent = `Download ${apk.name} · ${(apk.size/1048576).toFixed(1)} MB ↗`;
      $("download-latest").href = apk.browser_download_url;
      $("download-latest").innerHTML = "Download latest APK <b>↗</b>";
    } else {
      $("release-download").href = release.html_url;
      $("release-download").textContent = "Open latest release ↗";
      $("download-latest").href = release.html_url;
    }
  } catch (error) {
    // This repository publishes APKs as Actions artifacts rather than GitHub Releases.
    const data = await github("actions/artifacts?per_page=30");
    const artifact = (data.artifacts || []).find((item)=>!item.expired && item.name.startsWith("AimBuddy-release"));
    if (!artifact) throw new Error("No published release or unexpired APK build artifact was found.");
    const runUrl = `https://github.com/${OWNER}/${REPO}/actions/runs/${artifact.workflow_run.id}`;
    const version = artifact.name.replace(/^AimBuddy-release-?/,"");
    $("release-name").textContent = `APK build available · ${version}`;
    $("release-notes").textContent = `There is no published GitHub Release yet. The latest signed APK is in the Actions artifact from ${dateLabel(artifact.created_at)}. Open the build page and download its artifact.`;
    $("release-download").href = runUrl;
    $("release-download").textContent = "Open latest APK build artifact ↗";
    $("download-latest").href = runUrl;
    $("download-latest").innerHTML = "Get latest APK build <b>↗</b>";
  }
}
async function loadWorkflows() {
  const data = await github("actions/runs?per_page=8");
  const runs = Array.isArray(data.workflow_runs) ? data.workflow_runs.slice(0,5) : [];
  if (!runs.length) throw new Error("No workflow runs returned.");
  $("workflow-list").innerHTML = runs.map((run)=>{
    const status = run.status === "completed" ? (run.conclusion || "completed") : run.status;
    const kind = status === "success" ? "success" : (status === "failure" || status === "cancelled" ? "failure" : "running");
    return `<a class="workflow-row" href="${escapeHtml(run.html_url)}" target="_blank" rel="noreferrer" style="text-decoration:none;color:inherit"><span class="workflow-dot ${kind}"></span><span class="workflow-info"><strong>${escapeHtml(run.name || run.display_title || "Workflow")}</strong><small>${escapeHtml(run.display_title || run.head_branch || "master")} · ${dateLabel(run.updated_at)}</small></span><span class="workflow-result">${escapeHtml(status.toUpperCase())}</span></a>`;
  }).join("");
  const latest = runs.find((run)=>String(run.name || \"\").toLowerCase().includes(\"build signed release apk\")) || runs[0];
  $("assist-status-text").textContent = `Latest APK build: ${latest.name || "GitHub Actions"} · ${dateLabel(latest.updated_at)}`;
  $("assist-status-value").textContent = latest.status === "completed" ? String(latest.conclusion || "DONE").toUpperCase() : "RUNNING";
  $("assist-status").classList.toggle("is-failed", latest.conclusion === "failure");
}
async function refreshData() {
  const button = $("refresh-data");
  if (button) { button.disabled = true; button.textContent = "Refreshing…"; }
  const results = await Promise.allSettled([loadModels(),loadRelease(),loadWorkflows()]);
  if (results[1].status === "rejected") {
    $("release-name").textContent = "Release data unavailable";
    $("release-notes").textContent = "GitHub's public API could not be reached. You can still open the releases page.";
  }
  if (results[2].status === "rejected") {
    $("workflow-list").innerHTML = '<div class="empty-row">Build status could not be loaded. Open GitHub Actions to check the runs.</div>';
    $("assist-status-text").textContent = "Live workflow status is unavailable right now.";
    $("assist-status-value").textContent = "OFFLINE";
  }
  $("last-updated").textContent = "Updated " + new Date().toLocaleTimeString([], {hour:"numeric",minute:"2-digit"});
  if (button) { button.disabled = false; button.textContent = "Refresh live data ↻"; }
}
const year = $("year");
if (year) year.textContent = String(new Date().getFullYear());
document.querySelectorAll('a[href^="#"]').forEach((link) => {
  link.addEventListener("click", (event) => {
    const target = document.querySelector(link.getAttribute("href"));
    if (!target) return;
    event.preventDefault();
    target.scrollIntoView({behavior:"smooth",block:"start"});
  });
});
$("refresh-data")?.addEventListener("click",refreshData);
refreshData();
