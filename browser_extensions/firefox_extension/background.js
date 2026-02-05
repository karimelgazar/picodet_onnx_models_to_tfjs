const api = typeof browser !== 'undefined' ? browser : chrome;

api.browserAction.onClicked.addListener(() => {
  api.tabs.create({ url: api.runtime.getURL('page.html') });
});
