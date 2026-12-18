const {app,BrowserWindow}=require('electron');
const path=require('path');
function createWindow(){const win=new BrowserWindow({width:1500,height:950,minWidth:900,minHeight:650,backgroundColor:'#090c12',webPreferences:{contextIsolation:true,nodeIntegration:false}});const url=process.env.FRAMEFORGE_URL||'http://127.0.0.1:5173';win.loadURL(url);}
app.whenReady().then(()=>{createWindow();app.on('activate',()=>{if(BrowserWindow.getAllWindows().length===0)createWindow();});});
app.on('window-all-closed',()=>{if(process.platform!=='darwin')app.quit();});
