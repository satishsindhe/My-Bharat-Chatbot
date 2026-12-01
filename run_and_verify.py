"""Start the real local server, verify HTTP + WebSocket, leave it serving."""
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import httpx
import websockets

root=Path(__file__).resolve().parent
digilocker_enabled = os.getenv("ENABLE_DIGILOCKER", "").strip() == "1"
server=subprocess.Popen([sys.executable,'src_code/main.py'],cwd=root)
try:
    with httpx.Client(trust_env=False,timeout=30) as c:
        for _ in range(120):
            if server.poll() is not None:
                raise RuntimeError('Server exited before readiness')
            try:
                health=c.get('http://127.0.0.1:8010/health')
                if health.status_code==200: break
            except httpx.HTTPError: pass
            time.sleep(.5)
        else: raise RuntimeError('Server did not start')
        results={'health':health.json(),'checks':[]}
        assert results['health']['embedding_backend']=='semantic'
        assert ('digilocker' in results['health']['sources']) == digilocker_enabled
        assert results['health']['sources']['mybharat']>250
        assert all(file['status'] == 'loaded' for file in results['health']['mybharat_files'].values())
        questions = [
            ('How can I register on MY Bharat Platform?','mybharat'),
            ('What can I do after registration?','mybharat'),
            ('What is volunteering on MY Bharat?','mybharat'),
            ('How do I create an account on MY Bharat?','mybharat'),
            ('What is my application status on MY Bharat?','mybharat'),
            ('What is the capital of France?','mybharat'),
        ]
        if digilocker_enabled:
            questions.insert(0, ('What is DigiLocker and what are its main features?', 'digilocker'))
        for q,source in questions:
            r=c.post('http://127.0.0.1:8010/chat',json={'text':q,'source':source});r.raise_for_status()
            b=r.json(); results['checks'].append({'question':q,'source':b.get('source'),'mode':b['mode'],'response':b['response'],'score':b['context'][0]['score'] if b['context'] else None})
        page = c.get('http://127.0.0.1:8010/').raise_for_status().text
        assert ('<option value="digilocker">' in page) == digilocker_enabled
        assert c.get('http://127.0.0.1:8010/static/chatbot_style.css').status_code==200
    async def ws_check():
        async with websockets.connect('ws://127.0.0.1:8010/ws?source=mybharat') as ws:
            await ws.send('How can I register on MY Bharat Platform?')
            answer=await ws.recv(); done=await ws.recv()
            assert 'Register' in answer and 'https://mybharat.gov.in/' in answer
            assert done=='[DONE]'
            return 'passed'
    results['websocket']=asyncio.run(ws_check())
    (root/'data'/'live-smoke-results.json').write_text(json.dumps(results,indent=2))
    print('LIVE_SMOKE_RESULTS',json.dumps(results,indent=2),flush=True)
    print('Localhost server running on http://127.0.0.1:8010',flush=True)
    server.wait()
finally:
    server.terminate()
