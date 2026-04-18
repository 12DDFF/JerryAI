const API = "http://localhost:8080";
var capturedUrl = null;
var capturedIsHD = false;

async function init() {
  try {
    chrome.runtime.sendMessage({ action: "getCaptured" }, (resp) => {
      renderCapture(resp?.data, resp?.tabId);
    });
  } catch (e) {
    document.getElementById("captureSection").innerHTML =
      '<div class="capture-status waiting">Could not connect to background script.</div>';
  }
  try {
    await loadProjects();
  } catch (e) {
    document.getElementById("projectSection").innerHTML =
      '<p class="info" style="color:#f85149;">Error: ' + e.message + '</p>';
  }
}

function renderCapture(data, tabId) {
  const el = document.getElementById("captureSection");
  if (!data || !data.bestUrl) {
    capturedUrl = null;
    el.innerHTML = '<div class="capture-status waiting">No video stream detected on this page.</div>' +
      '<p class="info">Play a movie on yfsp.tv — the stream will be captured automatically.</p>';
    return;
  }
  capturedUrl = data.bestUrl;
  capturedIsHD = data.isHD;
  const badge = data.isHD ? '<span class="badge badge-hd">HD</span>' : '<span class="badge badge-sd">SD</span>';
  el.innerHTML =
    '<div class="capture-status ' + (data.isHD ? 'found' : 'sd') + '">✓ Stream captured ' + badge + '</div>' +
    '<div class="url-box">' + data.bestUrl + '</div>' +
    '<div style="display:flex;gap:6px;">' +
      '<button class="btn-small btn-link" id="btnCopy">Copy URL</button>' +
      '<button class="btn-small btn-link" id="btnClear" data-tab="' + tabId + '">Clear</button>' +
    '</div>';
  document.getElementById("btnCopy").addEventListener("click", copyUrl);
  document.getElementById("btnClear").addEventListener("click", function() { clearCapture(tabId); });
}

async function loadProjects() {
  const el = document.getElementById("projectSection");
  const resp = await fetch(API + "/api/projects/status");
  const projects = await resp.json();
  renderProjects(projects);
}

function renderProjects(projects) {
  const el = document.getElementById("projectSection");
  const available = projects.filter(function(p) { return !p.has_video; });
  const done = projects.filter(function(p) { return p.has_video; });

  var html = '<h2>Send to project</h2><div class="project-list">';

  if (available.length === 0 && done.length === 0) {
    html += '<p class="info">No projects yet.</p>';
  }

  available.forEach(function(p) {
    html += '<div class="project-item available" data-path="' + p.path.replace(/\\/g, '\\\\') + '" data-name="' + p.name + '">' +
      '<span class="name">' + p.name + '</span>' +
      '<span class="tag tag-ready">ready</span>' +
    '</div>';
  });

  done.forEach(function(p) {
    html += '<div class="project-item has-video" title="Already has video">' +
      '<span class="name">' + p.name + '</span>' +
      '<span class="tag tag-done">has video</span>' +
    '</div>';
  });

  html += '</div>';
  html += '<div class="new-project">' +
    '<input id="newName" placeholder="New project name..." />' +
    '<button class="btn-primary" id="btnCreate">+ Create & Send</button>' +
  '</div>';

  el.innerHTML = html;

  // Attach click handlers
  el.querySelectorAll(".project-item.available").forEach(function(item) {
    item.addEventListener("click", function() {
      sendTo(item.dataset.path, item.dataset.name);
    });
  });
  document.getElementById("btnCreate").addEventListener("click", createAndSend);
}

async function sendTo(projectPath, projectName) {
  if (!capturedUrl) { showToast("No URL captured yet", true); return; }
  try {
    const resp = await fetch(API + "/api/capture", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url: capturedUrl, project_path: projectPath }),
    });
    const data = await resp.json();
    if (data.ok) {
      showToast('Sent to "' + projectName + '" ✓');
      await loadProjects();
    } else {
      showToast(data.error || "Failed", true);
    }
  } catch (e) {
    showToast("Connection error", true);
  }
}

async function createAndSend() {
  var nameEl = document.getElementById("newName");
  var name = nameEl ? nameEl.value.trim() : "";
  if (!name) { showToast("Enter a project name", true); return; }
  if (!capturedUrl) { showToast("No URL captured yet", true); return; }
  try {
    var resp = await fetch(API + "/api/projects/create", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: name, url: capturedUrl, target_minutes: 30 }),
    });
    var data = await resp.json();
    if (data.path) {
      showToast('Created "' + name + '" & sent URL ✓');
      await loadProjects();
    }
  } catch (e) {
    showToast("Connection error", true);
  }
}

function copyUrl() {
  if (capturedUrl) {
    navigator.clipboard.writeText(capturedUrl);
    showToast("Copied ✓");
  }
}

function clearCapture(tabId) {
  chrome.runtime.sendMessage({ action: "clearTab", tabId: tabId }, function() {
    capturedUrl = null;
    renderCapture(null);
  });
}

function showToast(msg, isError) {
  var el = document.getElementById("toast");
  el.textContent = msg;
  el.className = "toast show" + (isError ? " error" : "");
  setTimeout(function() { el.classList.remove("show"); }, 2000);
}

init();
