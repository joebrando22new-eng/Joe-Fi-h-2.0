const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('pickerApi', {
  getSources: () => ipcRenderer.invoke('picker:get-sources'),
  selectSource: (sourceId) => ipcRenderer.send('picker:select', sourceId),
  cancel: () => ipcRenderer.send('picker:cancel'),
});
