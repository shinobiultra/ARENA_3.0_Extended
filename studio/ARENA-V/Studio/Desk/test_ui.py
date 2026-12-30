"""Optional regression tests for the standalone study desk."""
from pathlib import Path
import shutil
from playwright.sync_api import sync_playwright
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import threading, tempfile, json
class Desk(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path!='/':
            self.send_response(204)
            self.end_headers()
            return
        data=(Path(__file__).resolve().parents[2]/'STUDY.html').read_bytes()
        self.send_response(200)
        self.send_header('Content-type','text/html')
        self.send_header('Content-length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)
srv=ThreadingHTTPServer(('127.0.0.1',0),Desk)
threading.Thread(target=srv.serve_forever,daemon=True).start()
with tempfile.TemporaryDirectory() as captures, sync_playwright() as pw:
    with pw.chromium.launch(executable_path=shutil.which("chromium")) as browser:
        p=browser.new_page(viewport=dict(width=1210,height=820))
        p.set_default_timeout(8000)
        p.set_default_navigation_timeout(30000)
        errors=[]
        p.on("pageerror",lambda e: errors.append(str(e)))
        p.goto(f'http://127.0.0.1:{srv.server_port}/')
        assert p.evaluate("""() => Object.keys(D.readings).length===213 && Object.keys(D.readings).every(k=>{
            const text=scheduledReturns(k);
            return (text.match(/W\\d\\d/g)||[]).length===3 && !text.includes('undefined')
        })""")
        def click(text):p.get_by_role('button',name=text,exact=True).click()
        def verify_notebook(link):
            href = link.get_attribute('href')
            source = Path(__file__).resolve().parents[2] / href
            with p.expect_download() as downloaded:
                link.click()
            name = p.evaluate('path => D.notebooks[path].filename', href)
            assert downloaded.value.suggested_filename == name
            assert downloaded.value.path().read_bytes() == source.read_bytes()

        assert p.evaluate("""() => {
            const names = Object.values(D.notebooks).map(file => file.filename.toLowerCase());
            return names.length===232 && new Set(names).size===names.length
        }""")
        # Two tabs share this origin. A stale tab can export its private edits,
        # but even a navigation in it must leave the newer stored record intact.
        pair=browser.new_context(viewport=dict(width=390,height=840))
        first,other=pair.new_page(),pair.new_page()
        for view in (first,other):
            view.on('pageerror',lambda e: errors.append(str(e)))
            view.goto(p.url)
        first.locator('#n1').fill('keep the first tab')
        current=first.evaluate('state')
        other.locator('#saveNotice').wait_for(state='visible')
        assert other.locator('#importRecord').is_disabled()
        other.locator('#n1').fill('my separate copy')
        other.get_by_role('button',name='Review',exact=True).click()
        assert other.evaluate('document.documentElement.scrollWidth<=390')
        assert other.evaluate('JSON.parse(localStorage.getItem(key))')==current
        with other.expect_download() as downloaded:
            other.locator('#saveNotice button').click()
        separate=Path(captures)/'other.json'
        downloaded.value.save_as(separate)
        private=json.loads(separate.read_text(encoding='utf-8'))
        assert private==other.evaluate('state') and private['notes']['1']=='my separate copy'
        other.locator('#load').set_input_files(separate)
        other.wait_for_function("document.getElementById('load').value===''")
        assert other.evaluate('JSON.parse(localStorage.getItem(key))')==current
        other.reload()
        assert other.locator('#n1').input_value()=='keep the first tab'
        assert other.locator('#saveNotice').is_hidden() and other.locator('#importRecord').is_enabled()
        # A local update with no storage event exercises the guard before each save.
        other.evaluate("localStorage.setItem(key,JSON.stringify(fresh()))")
        other.locator('#n1').fill('do not overwrite the latest revision')
        assert other.locator('#saveNotice').is_visible()
        assert other.evaluate('localStorage.getItem(key)===JSON.stringify(fresh())')
        pair.close()
        # Storage can be blocked for a local file. Import and export still work.
        offline=browser.new_page()
        offline.on('pageerror',lambda e: errors.append(str(e)))
        offline.add_init_script("Object.defineProperty(window,'localStorage',{get:()=>{throw new Error('disabled')}})")
        offline.goto(p.url)
        assert offline.locator('#saveNotice').is_visible()
        offline.on('dialog',lambda msg:msg.accept())
        offline.locator('#load').set_input_files(separate)
        offline.wait_for_function("document.getElementById('load').value===''")
        assert offline.evaluate('state')==private
        offline.locator('#n1').fill('edited while offline')
        with offline.expect_download() as downloaded:
            offline.locator('#saveNotice button').click()
        offline_file=Path(captures)/'offline.json'
        downloaded.value.save_as(offline_file)
        assert json.loads(offline_file.read_text(encoding='utf-8'))['notes']['1']=='edited while offline'
        offline.close()
        assert 'clock' in p.locator('h1').inner_text()
        p.screenshot(path=Path(captures)/'study-test.png')
        # Links naming desk tabs must work even when opened over another dialog.
        p.get_by_role('link',name='My deadline is this week',exact=False).click()
        p.locator('#articleView').get_by_role('link',name='Notebook',exact=True).click()
        assert p.evaluate("!book.open && !guideDialog.open && tabs[tab]==='Notebook' && state.week===1")
        for doc,label,dest in [
                ('Policy/README','Syllabus','Syllabus'),
                ('Research/Lineage','research notebook','Notebook'),
                ('Atlas/README','Open Syllabus in the study desk','Syllabus'),
                ('Research/Deadline','Week','Week')]:
            p.evaluate("doc=>{showGuide('L1');readEssay('Studio/'+doc+'.md')}",doc)
            p.locator('#articleView').get_by_role('link',name=label,exact=True).click()
            assert p.evaluate("!book.open && !guideDialog.open && state.week===1")
            assert p.locator('#nav .on').inner_text()==dest
        p.evaluate("readEssay('Studio/README.md')")
        p.locator('#articleView').get_by_role('link',name='Open STUDY.html',exact=True).click()
        assert p.evaluate("!book.open && tabs[tab]==='Week'")
        p.locator('main textarea').fill('forecast <3')
        click('Review')
        click('Reveal reasoning')
        click('Again tomorrow')
        p.get_by_label('Queue',exact=True).select_option('again')
        click('Reveal reasoning')
        click('Pass')
        p.reload()
        assert p.locator('textarea').input_value()=='forecast <3'
        click('Review')
        click('Landmark papers · 0 due')
        click('Add to queue')
        assert p.evaluate("duePapers()[0].code")=='S06'
        p.locator('#recall').fill('answer < 3')
        click('Reveal answer')
        assert p.locator('#recall').input_value()=='answer < 3'
        click('Retry in 24 hours')
        assert p.evaluate("state.memory.S06.misses===1&&duePapers().length===0")
        assert p.evaluate("duePapers(Date.now()+86400001).length===1")
        p.reload()
        click('Review')
        click('Landmark papers · 0 due')
        for d in [6,23,60,90,90]:
            p.evaluate('state.memory.S06.due=0;render()')
            click('Reveal answer')
            click(f'Pass · next in {d} days')
            assert p.evaluate('d=>Math.abs(state.memory.S06.due-Date.now()-d*86400000)<30000',d)
        click('Pause this paper')
        assert p.evaluate("state.memory.S06.paused&&duePapers(Date.now()+100*86400000).length===0")
        click('Resume paper')
        assert p.evaluate('valid(state)')
        for k in ['Perception','Shift','Service']:
            p.get_by_label('Landmark field').select_option(k)
            assert p.get_by_label('Landmark reading').locator('option').count()==10
        click('Week')
        p.locator('button[onclick^="weeklyGo"]').click()
        assert p.evaluate("!memoryMode && mode==='week'")
        p.evaluate("""()=>{
          const cache=state.grades;
          state.grades=Object.fromEntries(D.cards.filter(c=>c.week===1).map(c=>[c.id,{score:'again',time:Date.now(),attempts:1}]));
          let s=weekStatus(1), n=queue(1).length;
          for(let row of Object.values(state.grades))row.time-=86401000;
          let later=weekStatus(1),m=queue(1).length;
          state.grades=cache;
          if(s.fresh||n||s.wait!==6||later.due!==6||m!==6)throw Error('weekly return mismatch')
        }""")
        click('Study weeks')
        click('Labs')
        assert p.locator('.lab').count()==len(Path(__file__).with_name("labs.txt").read_text(encoding='utf-8').splitlines())
        assert p.locator('.lab a[download]').count() == 196
        assert p.evaluate("""() => Array.from(document.querySelectorAll('.lab a[download]'))
            .every(link => D.notebooks[link.getAttribute('href')].filename === link.download)""")
        for folder in ('Matched', 'Robustness'):
            verify_notebook(p.locator(f'.lab a[href="Studio/{folder}/01-Geometry.ipynb"]'))
        methods = p.locator('#methodExercises')
        before = p.evaluate('state')
        methods.locator(':scope > summary').click()
        exercises = methods.locator('a[href^="Studio/Methods/exercises/"]')
        solutions = methods.locator('a[href^="Studio/Methods/solutions/"]')
        assert exercises.count() == solutions.count() == 16
        assert methods.locator('a[download]:visible').count() == 16
        for i in range(16):
            exercise, solution = exercises.nth(i), solutions.nth(i)
            assert exercise.is_visible() and solution.is_hidden()
            assert solution.get_attribute('href') == exercise.get_attribute('href').replace('/exercises/', '/solutions/')
            assert exercise.get_attribute('download') != solution.get_attribute('download')
        methods.locator('details summary').first.click()
        assert solutions.first.is_visible() and methods.locator('a[download]:visible').count() == 17
        for link in (exercises.first, solutions.first):
            verify_notebook(link)
        methods.get_by_role('link', name='Methods guide').click()
        verify_notebook(p.locator('#articleView a[href^="Studio/Methods/exercises/"]').first)
        p.keyboard.press('Escape')
        methods.locator(':scope > summary').click()
        assert p.evaluate('state') == before
        p.get_by_label('Lab collection',exact=True).select_option('Features')
        assert p.locator('.lab').count()==3
        click('Reset filters')
        for q in p.evaluate("Object.keys(D.practicals)"):
            p.get_by_label('Research question',exact=True).select_option(q)
            assert p.locator('#labCollection .grid').first.locator('.lab').count()==3
        p.get_by_label('Research question',exact=True).select_option('refusal')
        click('Full syllabus route')
        assert p.evaluate("pathFilter==='refusal'")
        click('Three practicals and a defense')
        assert p.get_by_label('Research question',exact=True).input_value()=='refusal'
        p.get_by_label('Find a lab').fill('heretic')
        assert p.locator('.lab').count()==6
        p.locator('.lab input').first.check()
        p.get_by_label('Lab progress',exact=True).select_option('done')
        assert p.locator('.lab').count()==1
        p.locator('.lab input').first.click()
        assert p.locator('.lab').count()==0
        click('Reset filters')
        p.get_by_label('Find a lab').fill('unwanted nudity')
        assert p.locator('.lab').count()>=3
        for prefix,unit,n in [('R','Refusal',6),('V','Vision',4)]:
            for i in range(1,n+1):
                p.get_by_label('Find a lab').fill(prefix+str(i))
                assert p.locator('.lab').count()==1
                assert p.locator('.lab a.paper').get_attribute('href').startswith(f'Studio/{unit}/{i:02}-')
        for query in ('jailbreaks','single direction'):
            p.get_by_label('Find a lab').fill(query)
            assert p.locator('.lab a.paper[href^="Studio/Refusal/"]').count()==6
        for query,i in [('R1 Judgment',1),('How Spellbreaker Works',2),('R5 controls',5)]:
            p.get_by_label('Find a lab').fill(query)
            assert p.locator('.lab a.paper').get_attribute('href').startswith(f'Studio/Refusal/{i:02}-')
        click('Reset filters')
        p.evaluate("pathFilter='vision'")
        click('Library')
        for term in ('fairness','unwanted nudity','racism','age bias','jailbreak','gender bias'):
            p.get_by_label('Search library').fill(term)
            assert p.locator('#results .item').count() and p.locator('#related a').count(),term
        assert p.evaluate("!hasTerm('image or language','age')")
        assert p.evaluate("D.seminar.filter(s=>!s.code.startsWith('MM')).every(s=>D.essays['Studio/'+companion(s.code)+'.md'])")
        assert p.evaluate("D.cards.find(c=>c.id==='R11-change').url.endsWith('Descendants.md#selection') && D.topics.R11.url.includes('heretic')")
        assert p.evaluate("practice('X27')===practice('S21') && practice('A3')===practice('S06')")
        for term in ('R1','S2','MM3','L1'):
            p.get_by_label('Search library').fill(term)
            assert p.locator('#results .item').count()==1,term
        for term,first in [
                ('How Spellbreaker Works','R12'),
                ('https://spellbreak.ai/blog/how-spellbreaker-works/','R12'),
                ('Refusal in LLMs Is Mediated by a Single Direction','R01'),
                ('Heretic','R11'),('abliteration','R10'),('Spellbreaker','R12')]:
            p.get_by_label('Search library').fill(term)
            assert p.locator('#results .item .tag').first.inner_text().startswith(first),term
        for term,prefix in [('R1 Judgment','Refusal/01'),('R5 controls','Refusal/05'),('V4','Vision/04')]:
            p.get_by_label('Search library').fill(term)
            assert p.locator('#related a[download]').get_attribute('href').startswith('Studio/'+prefix+'-')
        for i in range(1,7):
            p.get_by_label('Search library').fill('R'+str(i))
            assert p.locator('#results .item').count()==1
            assert 'R0'+str(i) in p.inner_text('#results')
            assert p.locator('#related a[download]').get_attribute('href').startswith('Studio/Refusal/0'+str(i)+'-')
        p.get_by_label('Search library').fill('R1')
        assert p.locator('#related a').count()==1
        click('Practice this paper')
        assert p.evaluate("memoryMode && chosenPaper==='R01' && !state.memory.R01")
        click('Library')
        p.locator('input[type=search]').fill('Gender Shades')
        assert p.locator('#results .item').count()>=1
        p.locator('input[type=search]').fill('LatentLens interactive viewer')
        click('Guided reading')
        p.get_by_label('Private note',exact=False).fill('a saved prediction < & >')
        p.get_by_text('02 · Reconstruct the argument').click()
        assert 'persistence' in p.locator('#guide').inner_text()
        click('Close ✕')
        p.reload()
        p.evaluate("showGuide('L1')")
        assert p.locator('#thought').input_value()=='a saved prediction < & >'
        p.get_by_text('03 · Challenge it and connect it').click()
        click('Compare with L2 →')
        assert 'LatentLens' in p.locator('#guide h2').inner_text()
        p.keyboard.press('Escape')
        p.evaluate("go(2,30)")
        assert p.get_by_label('Deck',exact=True).locator('option').all_text_contents() == [
            'All decks', 'Original · 732', 'Seminar · 108', 'Refusal · 69', 'Multimodal · 45'
        ]
        p.get_by_label('Deck',exact=True).select_option('refusal')
        assert p.evaluate("queue(30).some(c=>c.title.includes('Spellbreaker')) ") and 'REFUSAL' in p.locator('article').inner_text().upper()
        p.get_by_label('Deck',exact=True).select_option('all')
        p.evaluate("go(2,1)")
        p.get_by_label('Deck',exact=True).select_option('multimodal')
        assert 'MM03' in p.inner_text('article')
        click('Reveal reasoning')
        p.get_by_text('Source →',exact=True).click()
        assert 'Sticker' in p.evaluate("essayPath")
        p.keyboard.press('Escape')
        p.get_by_label('Deck',exact=True).select_option('all')
        click('Library')
        p.get_by_text('Multimodal pairs',exact=True).click()
        assert 'fifteen' in p.inner_text('#articleView h1')
        p.locator('#articleView a').first.click()
        assert '01-Foils' in p.evaluate('essayPath')
        p.get_by_label('Previous page').click()
        assert 'fifteen' in p.inner_text('#articleView h1')
        p.keyboard.press('Escape')
        p.get_by_label('Search library').fill('L1')
        assert p.locator('#results .item').count()==1
        p.get_by_label('Search collection').select_option('chapters')
        p.get_by_label('Search library').fill('Heretic Spellbreaker')
        assert p.locator('.chapter').count()>=2
        p.locator('.chapter a[href*="Scorecard.md"]').click()
        assert 'Scorecard' in p.evaluate("essayPath")
        p.keyboard.press('Escape')
        p.get_by_label('Search library').fill('12')
        p.get_by_label('Search collection').select_option('plans')
        assert p.locator('.chapter').count()==7
        p.locator('.chapter button').first.click()
        assert p.locator('.stop pre').count()==1 and '12.' in p.locator('.stop:has(pre)').inner_text()
        click('Library')
        p.get_by_label('Search collection').select_option('papers')
        p.get_by_label('Search library').fill('')
        click('Notebook')
        assert '1 card passed' in p.locator('main').inner_text().lower()
        p.locator('#claim').fill('gain > 0')
        p.locator('#rule').fill('Frozen panel, unrounded.')
        p.locator('#prob').fill('80')
        click('Save forecast')
        p.locator('#evidence0').fill('score 0.01')
        click('Occurred')
        assert 'Brier score · 0.040' in p.inner_text('main')
        p.reload()
        click('Notebook')
        click('Correct outcome')
        click('Did not occur')
        assert 'Brier score · 0.640' in p.inner_text('main')
        assert p.evaluate("valid({week:1,grades:{},notes:{},labs:{},version:1})")
        p.evaluate("go(3,3)")
        p.evaluate('visitWeek(5)')
        assert p.evaluate("state.week===3 && previewWeek===5")
        assert "Five Experiments · section 04" in p.inner_text("main")
        assert p.locator('a[href*="Five-Experiments_exercises"]').count()==1
        verify_notebook(p.locator('main a[href*="Five-Experiments_exercises"]'))
        assert p.locator('a[href*="experiments/ideas.md"]').count()==1
        click('Set study week to W05')
        assert p.evaluate("state.week===5 && !previewWeek")
        assert p.evaluate("""Object.entries(D.paired).every(([k,ids])=>ids.every(id=>afterCard({code:k}).includes('Guide to '+id)))""")
        p.evaluate("visitWeek(39)")
        assert "$" not in p.evaluate("statText(D.weeks[38].statistics.case)+statText(D.weeks[38].statistics.check)")
        click("Return to W05")
        assert p.evaluate("state.week===5 && !previewWeek")
        p.evaluate("go(0,60);showGuide('G50')")
        assert 'Preview assignment · W60' in p.inner_text('#guide')
        click('First visit · W01')
        assert p.evaluate('previewWeek===1 && state.week===60')
        p.get_by_text('First-week workbook',exact=False).click()
        verify_notebook(p.locator('main a[href="First-Week/Labels.ipynb"]'))
        assert p.locator('main a[href="First-Week/Labels-solutions.ipynb"]').is_hidden()
        p.evaluate("go(2,1);readEssay('Studio/Math/Returns.md#m01')")
        assert p.locator('#articleView h2[id^=m]').count()==26
        assert p.locator('#articleView details').count()==78
        p.keyboard.press('Escape')
        assert p.evaluate("D.cards.filter(c=>c.kind==='math').every(c=>afterCard(c).includes('#'+c.code.toLowerCase()))")
        p.evaluate("""()=>{
          state.grades={};
          let ids=queue(1).slice(0,2).map(c=>c.id);
          ids.forEach((id,i)=>state.grades[id]={score:'pass',attempts:1,time:i});
          mode='passed';render()
        }""")
        a,b=p.evaluate("queue(1).map(c=>c.id)")
        p.get_by_label('Passed question',exact=True).select_option(b)
        assert p.evaluate("selectQuestion(queue(1)).id")==b
        assert p.evaluate("queue(1).length===2")
        click("Reveal reasoning")
        click("Again tomorrow")
        assert p.evaluate("queue(1).map(c=>c.id)")==[a]
        assert p.evaluate("id=>state.grades[id].score==='again'",b)
        for w in range(1,61):
            p.evaluate('n=>go(0,n)',w)
            assert p.locator('main h1').inner_text()
            p.evaluate('n=>go(2,n)',w)
            assert p.locator('article').count()
        p.evaluate('go(2,12)')
        p.evaluate("c=>{for(let x of queue(12)){if(x.code===c)break;state.grades[x.id]={score:'pass',time:0}};render()}",'X23')
        p.get_by_text('Try alternate case',exact=False).click()
        click('Reveal reasoning')
        assert 'dot product' in p.locator('main .check').inner_text()
        click('Syllabus')
        assert p.locator('.stop').count()>4
        p.get_by_role('link',name='How to start the local reader').click()
        assert p.locator('#articleView #current-course').count()==1
        assert p.locator('#articleView').get_by_role('heading',name='Open a current lesson').is_visible()
        p.keyboard.press('Escape')
        p.get_by_label('Research route').select_option('refusal')
        p.get_by_label('Search syllabus').fill('9.1')
        click('Explore plan →')
        assert p.locator('.stop pre').count()==1
        p.get_by_text('Forecast and intuition').click()
        p.get_by_label('Defend 9.1').check()
        assert p.locator('.stop').count()==1
        p.locator('.stop .item button.read').first.click()
        assert p.locator('.stop pre').count()==1
        p.get_by_label('Research route').select_option('complete')
        assert p.locator('.stop').count()==139
        # Inspect bookmarks without contacting a reader or opening external sites.
        reader='http://127.0.0.1:18505/?'
        for section,pages in [('6.4',[1]),('10.1',[1,6]),('11.2',[1,4]),('12.1',[1])]:
            p.get_by_label('Search syllabus').fill(section)
            for index,page in enumerate(pages):
                stop=p.locator('.stop').nth(index)
                stop.locator('.stopname').click()
                current=stop.get_by_role('link',name='Current lesson')
                assert current.get_attribute('href')==f'{reader}section={section}&part={page}'
                assert current.get_attribute('target')=='_blank'
                assert {'noopener','noreferrer'}<=set(current.get_attribute('rel').split())
                assert '/blob/40484af' in stop.get_by_role('link',name='Pinned lesson').get_attribute('href')
        assert p.get_by_role('link',name='New option · 12.8').get_attribute('href')==reader+'section=12.8&part=1'
        p.get_by_label('Search syllabus').fill('u01')
        p.locator('.stopname').first.click()
        assert p.get_by_role('link',name='Current companion').get_attribute('href')==reader+'alchemy=u01'
        p.get_by_label('Search syllabus').fill('0.0')
        p.locator('.stopname').first.click()
        assert p.get_by_role('link',name='Open lesson').get_attribute('href').startswith('https://learn.arena.education/')
        assert p.locator('.stop a[href^="http://127.0.0.1"]').count()==0
        for prefix,total in [('12',7),('1.3',4),('10.1',2),('11.2',2),('',139)]:
            p.get_by_label('Search syllabus').fill(prefix)
            assert p.locator('.stop').count()==total,prefix
        for key in p.evaluate("Object.keys(A.paths)"):
            p.get_by_label('Research route').select_option(key)
            assert p.evaluate("""() => {
                let path=A.paths[pathFilter], stops=selectedStops();
                return path.all.every(id=>stops.filter(s=>s.id===id).length===
                       (path.direct.includes(id)&&['10.1','11.2'].includes(id)?2:1))
                       &&stops.every(s=>prerequisites(s).every(d=>stops.includes(d)));
                }"""),key
        p.get_by_label('Research route').select_option('complete')
        p.get_by_label('Status',exact=True).select_option('done')
        assert p.locator('.stop').count()==1
        p.get_by_label('Status',exact=True).select_option('all')
        click('Experiment')
        p.get_by_label('Keys',exact=True).check()
        click('Reveal measured change')
        assert '+8.663' in p.locator('#readout').inner_text()
        p.get_by_label('Values',exact=True).check()
        click('Reveal measured change')
        assert '+9.122' in p.locator('#readout').inner_text()
        click('Compare heads')
        click('Reveal contribution')
        assert abs(p.evaluate('statisticsGame(D.games[0].v[0][0],32,0).phi')-4.13553645)<1e-6
        assert p.locator('.prow').count()==13
        p.locator('#pg8').click()
        p.get_by_label('Photographs',exact=True).select_option('2')
        p.get_by_label('Printed label',exact=True).select_option('1')
        click('Reveal contribution')
        assert '52.70%' in p.locator('#playerResult').inner_text()
        p.locator('#playerResult button').first.click()
        assert p.evaluate('backgroundHeads')==1756
        assert p.locator('.prow').count()==12
        p.screenshot(path=Path(captures)/'study-heads.png',full_page=True)
        p.set_viewport_size(dict(width=390,height=840))
        assert p.evaluate("document.documentElement.scrollWidth <= 390")
        p.get_by_label('Observer',exact=True).select_option('1')
        click('Group goes last')
        click('Reveal contribution')
        assert p.evaluate("backgroundHeads=== (8191^288)")
        assert 'undefined' not in p.locator('#playerResult').inner_text()
        p.set_viewport_size(dict(width=1210,height=820))
        click('Read the circles')
        click('Use left-color rule')
        click('Reveal four choices')
        assert '31 positive averages' in p.inner_text('main')
        assert p.locator('.tileGrid button').count()==64
        p.locator('summary').first.click()
        assert 'Two literal rows' in p.inner_text('main')
        assert p.evaluate('D.scenes.every(({scores,u})=>Math.abs(positionSummary(scores[0]).b-u[3]+u[0])<1e-7)')
        p.screenshot(path=Path(captures)/'study-circle.png',full_page=True)
        p.set_viewport_size(dict(width=390,height=840))
        assert p.evaluate("document.documentElement.scrollWidth <= 390")
        p.locator('.tileGrid button').nth(34).click()
        assert p.get_by_role('button',name='Reveal four choices').is_disabled()
        p.get_by_label('Noise step',exact=True).select_option('1')
        for q in range(4):p.locator(f'#claim{q}_{q%2}').click()
        click('Reveal four choices')
        assert '39 positive averages' in p.inner_text('main')
        assert p.evaluate("document.documentElement.scrollWidth <= 390")
        p.screenshot(path=Path(captures)/'circle-small.png',full_page=True)
        click('Try the other noise level')
        assert p.get_by_label('Circle layout',exact=True).input_value()=='34'
        assert p.get_by_label('Noise step',exact=True).input_value()=='0'
        click('Build a counterexample')
        assert p.evaluate("""() => {
            const bits=(m,n)=>Array.from({length:n},(_,i)=>(m>>i)&1);
            const first=Array.from({length:256},(_,i)=>witnessOrder(bits(i,8)).solved).filter(Boolean);
            const pairs=[];
            for(let i=1;i<=6;i++)for(let j=i+1;j<=6;j++)
                if(new Set(witnessModels([i,j])).size===3)pairs.push([i,j]);
            const signs=Array.from({length:16},(_,i)=>witnessSigns(bits(i,4).map(x=>2*x-1)).kind);
            if(first.length!==6||JSON.stringify(pairs)!=='[[3,6]]')return false;
            if(['Parallel','Orthogonal','Undefined'].some(k=>signs.filter(x=>x===k).length!==2))return false;
            const group=(m,n)=>Array.from({length:6},(_,j)=>j<m?2:j<n?1:0);
            let accepted=0;
            for(let a=0;a<=6;a++)for(let m=0;m<=a;m++)
                for(let b=0;b<=6;b++)for(let n=0;n<=b;n++)
                    if(witnessExposure([...group(m,a),...group(n,b)]).solved)accepted++;
            return accepted===1;
        }""")
        for i,changes in enumerate([[1,3,5,7],[3,6],[2,2,3,3,4,4,5,5,7,8],[0,1,1,2,2,3]]):
            p.locator('#witcase'+str(i)).click()
            assert 'Counterexample found' not in p.text_content('#proofLab')
            for j in changes:p.locator('#wit'+str(j)).click()
            assert 'Counterexample found' in p.text_content('#proofLab')
            assert p.evaluate("document.documentElement.scrollWidth <= 390")
            p.screenshot(path=Path(captures)/f'build-{i}.png',full_page=True)
            click('Reset this case')
            assert 'Counterexample found' not in p.text_content('#proofLab')
        click('Mix populations')
        assert '−0.725' in p.inner_text('#mixResult')
        assert '+0.084' in p.inner_text('#mixResult')
        assert p.evaluate("document.documentElement.scrollWidth <= 390")
        p.screenshot(path=Path(captures)/'mix-small.png',full_page=True)
        click('Dogs only')
        assert '+0.073' in p.locator('#mixResult h2').inner_text()
        click('1% cats')
        assert '−0.037' in p.locator('#mixResult h2').inner_text()
        click('Cats only')
        assert '+0.087' in p.locator('#mixResult h2').inner_text()
        click('Equal species')
        p.locator('#mxTime').select_option('3')
        assert '+0.344' in p.locator('#mixResult h2').inner_text()
        p.locator('#mxTower').select_option('1')
        assert '+0.254' in p.locator('#mixResult h2').inner_text()
        p.locator('#mxTime').select_option('2')
        p.locator('#mxTower').select_option('0')
        p.locator('#mxPanel').select_option('0')
        assert '−0.750' in p.locator('#mixResult h2').inner_text()
        p.locator('#mxWeight').focus()
        p.keyboard.press('ArrowRight')
        assert '50.1%' in p.locator('#mxShare').inner_text()
        assert p.evaluate("""() => {
            for(let d of D.mix) for(let x of [0,1]) for(let y of [2,3]) for(let i=0;i<=100;i++){
               let r=mixEstimate(d,x,y,i/100);
               if(!isFinite(r.residual+r.pooled)||Math.abs(r.pooled-r.within-r.between)>1e-10)return false;
            }
            return true
        }""")
        p.set_viewport_size(dict(width=1210,height=820))
        p.screenshot(path=Path(captures)/'mix-large.png',full_page=True)
        p.set_viewport_size(dict(width=1210,height=820))
        click('Find the cover')
        assert p.locator('#panelResult svg').count()==4
        assert p.inner_text('#panelResult').count('96/96')==1
        assert p.inner_text('#panelResult').count('0/96')==2
        p.screenshot(path=Path(captures)/'cover-large.png',full_page=True)
        p.set_viewport_size(dict(width=390,height=840))
        assert p.evaluate("document.documentElement.scrollWidth <= 390")
        p.locator('#vpQuestion').check()
        assert p.inner_text('#panelResult').count('96/96')>=2
        p.locator('#vpDisplay').check()
        assert p.inner_text('#panelResult').count('96/96')==3
        assert 'Extra information used' in p.inner_text('#panelResult')
        p.locator('#vpQuestion').uncheck()
        p.locator('#vpDisplay').uncheck()
        p.locator('#vpReader').select_option('3')
        assert '71/96' in p.inner_text('#panelResult')
        p.locator('#vpReader').select_option('1')
        assert '75/96' in p.inner_text('#panelResult') and '23/96' in p.inner_text('#panelResult')
        p.locator('#vpIndex').select_option('95')
        assert '127' in p.inner_text('#panelResult')
        p.screenshot(path=Path(captures)/'cover-small.png',full_page=True)
        p.locator('#vpModel').select_option('1')
        p.locator('#vpReader').select_option('2')
        assert 'logits' in p.inner_text('#panelResult').lower()
        assert p.evaluate("""()=>{
          for(const data of D.visibility.scores)for(const kind of data)for(const s of kind){
            const r=panelFit(s,0,0), q=panelFit(s,1,1);
            if(!isFinite(r.m+r.x+r.y+r.c)||q.x!==0||q.y!==0||r.c!==q.c)return false;
            if(q.passes.some(v=>v!==r.passes[0]))return false;
            if(r.passes[2]&&!r.passes[1]||r.passes[1]&&!r.passes[0])return false
          }
          return true
        }""")
        p.set_viewport_size(dict(width=1210,height=820))
        click('Predict the results')
        assert not p.locator('#verdict').count()
        for i in range(3):p.locator(f'#bet{i}').fill('50')
        p.locator('#rival').fill('A < B & C')
        click('Commit and reveal')
        assert 'mean brier loss 0.250' in p.inner_text('main').lower(),p.inner_text('main')
        p.locator('#learned').fill('check independence')
        click('Next study →')
        assert not p.locator('#verdict').count()
        p.reload()
        click('Experiment')
        click('Predict the results')
        assert p.locator('#learned').input_value()=='check independence'
        assert 'A < B & C' in p.inner_text('main')
        p.set_viewport_size(dict(width=390,height=840))
        for t in range(7):
            p.evaluate('t=>go(t,1)',t)
            assert p.evaluate('document.documentElement.scrollWidth')<=390,t
        p.evaluate("showGuide('A42')")
        assert p.evaluate("document.querySelector('#guide').scrollWidth<=document.querySelector('#guide').clientWidth")
        p.keyboard.press('Escape')
        for path in p.evaluate("Object.keys(D.essays)"):
            p.evaluate('path=>readEssay(path)',path)
            assert p.evaluate("book.scrollWidth<=book.clientWidth+1"),path
            assert p.locator('#articleView .prose').count()==1
            assert not p.locator('#articleView merror').count()
        p.evaluate("readEssay('Studio/Reading/Multimodal/05-Spokes.md')")
        assert p.locator('#articleView math').count()>0
        p.keyboard.press('Escape')
        saved=p.evaluate('state')
        with p.expect_download() as download:
            click('Export progress')
        file=Path(captures)/'session.json'
        download.value.save_as(file)
        assert json.loads(file.read_text(encoding='utf-8'))==saved
        # A bad import must leave the entire loaded record alone.
        messages=[]
        def accept(dialog):
            messages.append(dialog.message)
            dialog.accept()
        p.on('dialog',accept)
        bad=Path(captures)/'broken.json'
        bad.write_text(json.dumps({**saved,'labs':['unfinished']}),encoding='utf-8')
        p.locator('#load').set_input_files(bad)
        p.wait_for_function("document.getElementById('load').value===''")
        assert messages==['Invalid progress file'] and p.evaluate('state')==saved
        p.evaluate('()=>{state=fresh();go(0)}')
        assert p.evaluate('state')!=saved
        with p.expect_file_chooser() as picker:
            click('Import progress')
        picker.value.set_files(file)
        p.wait_for_function("document.getElementById('load').value===''")
        assert p.evaluate('state')==saved and len(messages)==2
        p.reload()
        assert p.evaluate('state')==saved
        assert not errors,errors
        print('Reader tests passed')
