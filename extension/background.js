// Opens the side panel from the toolbar button and forwards the global kill shortcut.
chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true }).catch(() => {});
chrome.commands.onCommand.addListener((cmd) => {
  if (cmd === 'kill-agent') chrome.runtime.sendMessage({ type: 'tn-kill' }).catch(() => {});
});
