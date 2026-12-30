"""Optional browser history replay. Exercises a fresh temporary profile on loopback.
Tests the review clock and two export/import cycles. Leaves learner records untouched.
"""
import tempfile
from pathlib import Path
from playwright.sync_api import sync_playwright
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import shutil,json,threading,contextlib
class Desk(BaseHTTPRequestHandler):
    def log_message(self,*a):pass
    def do_GET(self):
        if self.path!='/':
            self.send_response(204)
            self.end_headers();return
        data=(Path(__file__).resolve().parents[2]/'STUDY.html').read_bytes()
        self.send_response(200)
        self.send_header('Content-type','text/html')
        self.send_header('Content-length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)
if __name__!="__main__":raise RuntimeError("Run as a script")
if not __debug__:raise SystemExit("Run with assertions enabled")
srv=ThreadingHTTPServer(('127.0.0.1',0),Desk)
threading.Thread(target=srv.serve_forever,daemon=True).start()
url=f'http://127.0.0.1:{srv.server_port}/'
errs=[]
@contextlib.contextmanager
def start():
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=shutil.which("chromium"))
        try:yield browser
        finally:browser.close()
def new(ctx,clock):
    p=ctx.new_page()
    p.set_default_timeout(12000)
    p.on('request',lambda r:errs.append('external request: '+r.url) if not r.url.startswith((url,'blob:','data:')) else None)
    p.on('pageerror',lambda e:errs.append(str(e)))
    p.on('crash',lambda e:errs.append('crash'))
    p.add_init_script('window.courseClock='+str(clock)+';Date.now=()=>courseClock')
    p.goto(url)
    return p
def backup(p,name):
    f=Path(name)
    with p.expect_download() as dl:p.get_by_role('button',name='Export progress').click()
    dl.value.save_as(f)
    d=json.loads(f.read_text(encoding='utf-8'))
    assert d==p.evaluate('state')==p.evaluate('JSON.parse(localStorage.getItem(key))')
    print(name,f.stat().st_size)
    return d
def restore(p,fn,d):
    msgs=[]
    def on_alert(dialog):
        msgs.append(dialog.message)
        dialog.accept()
    p.on('dialog',on_alert)
    p.locator('#load').set_input_files(fn)
    p.wait_for_function("document.getElementById('load').value===''")
    p.remove_listener('dialog',on_alert)
    assert len(msgs)==1 and msgs[0].startswith('Replace'),msgs
    assert d==p.evaluate('state')==p.evaluate('JSON.parse(localStorage.getItem(key))')
    p.reload()
    assert d==p.evaluate('state')

clock=1840000000000
day=86400000
def setup(p):p.evaluate(Path(__file__).with_name('history.js').read_text(encoding='utf-8'))
with start() as b,tempfile.TemporaryDirectory() as temp:
    ctx=b.new_context(viewport=dict(width=390,height=844),accept_downloads=True)
    p=new(ctx,clock)
    setup(p)
    assert p.evaluate('D.cards.length===954 && Object.keys(D.guides).length===213 && Object.keys(D.topics).length===40')
    print('batch first pass')
    totals=[0]*3
    for i in range(1,61):
        res=p.evaluate('(i)=>tryWeek(i,false)',i)
        totals=[x+y for x,y in zip(totals,res)]
        if i%10==0:print('study week',i,*totals)
    assert totals[0]==954
    p.evaluate("sel('Queue','due')")
    assert p.evaluate("queue(60).length")==0
    p.evaluate('courseClock+=memoryDay-1')
    assert p.evaluate("queue(60).length")==0
    p.evaluate('courseClock+=1')
    assert p.evaluate("queue(60).length")==totals[1]
    d=backup(p,Path(temp)/'middle.json')
    ctx.close()
    clock+=day
    ctx=b.new_context(accept_downloads=True)
    p=new(ctx,clock)
    restore(p,Path(temp)/'middle.json',d)
    setup(p)
    print('retry all by week')
    for i in range(1,61):
        res=p.evaluate('i=>tryWeek(i,true)',i)
        if i%10==0:print('retry week',i)
    print('reopen per week')
    for i in range(1,61):
        p.evaluate('i=>redo(i)',i)
    assert p.evaluate('D.cards.every(passed)')
    p.evaluate("button('Library')")
    guides=p.evaluate("Object.keys(D.guides)")
    for i,k in enumerate(guides,1):
        p.evaluate('k=>tryReading(k,true)',k)
        if i%40==0:print('guided reading',i)
    p.evaluate("button('Week')")
    for n in range(1,61):
        p.evaluate("""n=>{sel('Week',n);input('#n'+n,noteText('W'+n))}""",n)
    print('weekly and article notes saved')
    p.evaluate("""()=>{button('Review');button('Landmark papers · 0 due');
       for(let [k,d] of Object.entries(D.topics)){sel('Landmark field',d.family);sel('Landmark reading',k);button('Add to queue')}
       checkEq(duePapers().length,40,'all enrolled')}""")
    print('enrolled')
    pulls=[]
    for turn,days in enumerate([0,1,6,23,60,90]):
        if days:
            clock+=days*day
            p.evaluate('d=>{courseClock+=d*memoryDay-1;checkEq(duePapers().length,0,"premature");courseClock+=1;button("Review")}',days)
        assert p.evaluate('duePapers().length')==40
        sub=p.evaluate('ok=>Array.from({length:40},()=>recallPaper(ok))',turn>0)
        if turn>0:pulls.extend(sub)
        print('paper round',turn,len(set(map(tuple,pulls))))
        assert p.evaluate('duePapers().length')==0
    assert len(set(map(tuple,pulls)))==160
    assert p.evaluate('Object.values(state.memory).every(e=>e.misses===1&&e.passes===5&&!e.paused)')
    p.evaluate("""()=>{button('Experiment');button('Predict the results');
      D.trials.forEach((s,i)=>{
        if(i)button('Next study →');
        for(let j=0;j<3;j++)input('#bet'+j,(i+j)%3*50);
        input('#rival',answer(s.id));button('Commit and reveal');
        input('#learned',noteText(s.id));
        assert(s.questions.every(q=>document.querySelector('main').textContent.includes(q[2])),s.id+' feedback');
      });
      button('Labs');let n=D.labs.length;
      for(let j=0;j<n;j++)document.querySelectorAll('.lab input')[j].click();
      checkEq(Object.keys(state.labs).length,n,'lab count');
      button('Syllabus');sel('Research route','complete');
      for(let j=0;j<A.route.length;j++)document.querySelectorAll('.stop input')[j].click();
      checkEq(Object.keys(state.route).length,A.route.length,'route count')
    }""")
    d=backup(p,Path(temp)/'full.json')
    print('saved history', {k:len(v) if isinstance(v,(dict,list)) else v for k,v in d.items()})
    ctx.close()
    ctx=b.new_context(accept_downloads=True)
    p=new(ctx,clock)
    restore(p,Path(temp)/'full.json',d)
    setup(p)
    p.evaluate("button('Library')")
    for i,k in enumerate(guides,1):p.evaluate('k=>tryReading(k,false)',k)
    print('all notes rechecked')
    p.evaluate("""()=>{button('Notebook');
      for(let n=1;n<=60;n++)checkEq(document.getElementById('n'+n).value,noteText('W'+n),'note '+n)
      button('Review');sel('Queue','due');checkEq(queue(60).length,0,'all passed');
      button('Experiment');button('Predict the results');
      D.trials.forEach((s,i)=>{
        sel('Study',i);checkEq(document.querySelector('#learned').value,noteText(s.id),'learned '+s.id);
      });
      button('Labs');checkEq(document.querySelectorAll('.lab input:checked').length,D.labs.length,'labs all');
      button('Syllabus');sel('Research route','complete');checkEq(document.querySelectorAll('.stop input:checked').length,A.route.length,'stops all');
      button('Review');button('Landmark papers · 0 due');
      checkEq(duePapers(Date.now()+90*memoryDay).length,40,'cycle');
    }""")
    assert not errs,errs
    print('all recovered, no page errors, no external requests')

srv.shutdown()
srv.server_close()
