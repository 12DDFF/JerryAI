// Background service worker — intercepts m3u8 requests from streaming sites

const CAPTURE_PATTERNS = [
  "*://*.pipecdn.vip/*chunklist.m3u8*",
  "*://*.pipecdn.vip/*playlist.m3u8*",
  "*://*.bilivideo.com/*.m3u8*",
  "*://*.yfsp.tv/*.m3u8*",
];

// Store captured URLs per tab
const captured = {};

chrome.webRequest.onBeforeRequest.addListener(
  (details) => {
    const url = details.url;
    const tabId = details.tabId;
    if (tabId < 0) return;

    // Only capture m3u8 URLs (not .ts segments)
    if (!url.includes(".m3u8")) return;

    // Prefer HD: check for "hd" or "s2" in URL (VIP quality markers)
    const isHD = url.includes("-hd-") || url.includes("/s2/");

    if (!captured[tabId]) {
      captured[tabId] = { urls: [], bestUrl: null, isHD: false, title: "", timestamp: Date.now() };
    }

    const entry = captured[tabId];
    entry.urls.push(url);
    entry.timestamp = Date.now();

    // Keep the best URL (prefer HD over SD)
    if (!entry.bestUrl || (isHD && !entry.isHD)) {
      entry.bestUrl = url;
      entry.isHD = isHD;
    }

    // Update badge
    chrome.action.setBadgeText({ text: "✓", tabId });
    chrome.action.setBadgeBackgroundColor({ color: isHD ? "#238636" : "#d29922", tabId });

    // Save to storage for popup
    chrome.storage.local.set({ captured });
  },
  { urls: CAPTURE_PATTERNS },
  []
);

// Get page title when tab updates
chrome.tabs.onUpdated.addListener((tabId, changeInfo, tab) => {
  if (changeInfo.title && captured[tabId]) {
    captured[tabId].title = changeInfo.title;
    chrome.storage.local.set({ captured });
  }
});

// Clean up when tab closes
chrome.tabs.onRemoved.addListener((tabId) => {
  delete captured[tabId];
  chrome.storage.local.set({ captured });
});

// Listen for messages from popup
chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (msg.action === "getCaptured") {
    // Return captured data for the active tab
    chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
      const tabId = tabs[0]?.id;
      const data = tabId && captured[tabId] ? captured[tabId] : null;
      sendResponse({ data, tabId });
    });
    return true; // async response
  }

  if (msg.action === "clearTab") {
    delete captured[msg.tabId];
    chrome.action.setBadgeText({ text: "", tabId: msg.tabId });
    chrome.storage.local.set({ captured });
    sendResponse({ ok: true });
  }
});
