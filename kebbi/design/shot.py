import asyncio, base64, json, subprocess, sys, time, urllib.request, shutil
from pathlib import Path
import websockets
prof=Path("../tmp/prof-d").resolve(); shutil.rmtree(prof,ignore_errors=True)
p=subprocess.Popen([r"C:\Program Files\Google\Chrome\Application\chrome.exe","--headless","--disable-gpu","--hide-scrollbars",f"--user-data-dir={prof}","--remote-debugging-port=9460","--remote-allow-origins=*","about:blank"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
async def main():
    for _ in range(60):
        try: tabs=json.load(urllib.request.urlopen("http://127.0.0.1:9460/json")); break
        except Exception: time.sleep(.3)
    ws=await websockets.connect([t for t in tabs if t["type"]=="page"][0]["webSocketDebuggerUrl"],max_size=None); n=0; errors=[]
    async def call(method,**params):
        nonlocal n; n+=1; me=n; await ws.send(json.dumps({"id":me,"method":method,"params":params}))
        while True:
            m=json.loads(await ws.recv())
            if m.get("method")=="Runtime.exceptionThrown": errors.append(str(m["params"]["exceptionDetails"].get("exception",{}).get("description"))[:300])
            if m.get("id")==me: return m.get("result",{})
    await call("Runtime.enable"); await call("Page.enable")
    async def shot(name,w,h,full=False):
        s=await call("Page.captureScreenshot",format="png",captureBeyondViewport=full); Path(f"../tmp/{name}.png").write_bytes(base64.b64decode(s["data"]))
    await call("Emulation.setDeviceMetricsOverride",width=1100,height=2300,deviceScaleFactor=1,mobile=False)
    await call("Page.navigate",url=Path("index.html").resolve().as_uri()); await asyncio.sleep(3.2); await shot("d-top",1100,1500)
    for i,(m,t) in enumerate((("call",1.1),("invite",1.2),("watch",1.2),("hold",1.0),("yay",1.2),("hug",1.0),("worry",1.6),("bye",1.5),("talk",3.0),("listen",1.5),("laugh",1.1),("wow",1.0),("sad",2.2),("pat",.9),("cheek",1.2),("tummy",.9),("hand",1.2),("melt",.9),("bitter",1.4),("pout",2.3),("stop",1.1))):
        await call("Runtime.evaluate",expression=f"document.querySelector('[data-id={m}]').click()"); await asyncio.sleep(t)
        s=await call("Page.captureScreenshot",format="jpeg",quality=80,clip=dict(x=30,y=110,width=1050,height=500,scale=.5)); Path(f"../tmp/e{i:02}.jpg").write_bytes(base64.b64decode(s["data"]))
    await call("Emulation.setDeviceMetricsOverride",width=390,height=1500,deviceScaleFactor=1,mobile=True); await asyncio.sleep(.6); await shot("d-phone",390,1500)
    w=(await call("Runtime.evaluate",expression="document.documentElement.scrollWidth+' of '+innerWidth"))["result"]["value"]; print("phone width",w,"errors",errors)
try: asyncio.run(main())
finally: p.kill()
