window.assert=(v,hint)=>{if(!v)throw Error('assert '+hint)};
window.button=(t,s=document)=>{const a=Array.from(s.querySelectorAll('button')).filter(x=>x.textContent.trim()===t);assert(a.length===1,t+' '+a.length);a[0].click()};
window.sel=(t,v)=>{const a=document.querySelector('[aria-label="'+t+'"]');assert(a,t);a.value=String(v);assert(a.value===String(v),t+' '+v);a.dispatchEvent(new Event('change',{bubbles:true}))};
window.input=(s,v)=>{const a=document.querySelector(s);assert(a,s);a.value=String(v);a.dispatchEvent(new Event('input',{bubbles:true}))};
window.answer=(k)=>'My answer '+k+' < 3, > 2 ✨ / π 🐱, & </textarea>';
window.noteText=(k)=>answer(k)+'\n'+'One bounded comparison at a time. Raise the bar with a contrasting forecast. 预 测 制 定 🧠\n'.repeat(7);
window.checkEq=(v,e,t)=>{if(JSON.stringify(v)!==JSON.stringify(e))throw Error(t+' expected '+JSON.stringify(e)+' got '+JSON.stringify(v))};
window.tryWeek=(n,passRound)=>{
  if(tab!==2)button('Review');
  if(memoryMode)button('Study weeks');
  if(state.week!==n)sel('Week',n);
  let rows=D.cards.filter(c=>c.week===n);
  let fail=rows.filter((c,i)=>i%4===0);
  let q=passRound?fail:rows;
  checkEq(queue(n).map(c=>c.id),q.map(c=>c.id),'week '+n+' queue before');
  let alts=0;
  for(let i=0;i<q.length;i++){
    const c=q[i],miss=!passRound&&i%4===0;
    const prompt=()=>document.querySelector('.center article .lead').textContent;
    checkEq(prompt(),c.question,'prompt '+c.id);
    input('.center article textarea',answer(c.id));
    button('Reveal reasoning');
    checkEq(document.querySelector('.center article textarea').value,answer(c.id),c.id+' scratch');
    let answerShown=()=>document.querySelector('.center article .check').textContent;
    assert(answerShown().endsWith(c.principle),c.id+' principle');
    if(D.examples[c.code]?.stage===c.stage){
      button('Try alternate case · same credit');
      checkEq(prompt(),D.examples[c.code].prompt,'alternate '+c.id);
      button('Reveal reasoning');
      assert(answerShown().endsWith(D.examples[c.code].check),c.id+' alt answer');
      button('Use original · same credit');
      button('Reveal reasoning');
      alts++;
    }
    button(miss?'Again tomorrow':'Pass');
    checkEq(state.grades[c.id],{score:miss?'again':'pass',time:courseClock,attempts:passRound?2:1},c.id+' grade');
  }
  checkEq(queue(n).length,0,n+' clear after');
  checkEq(weekStatus(n),{fresh:0,due:0,wait:passRound?0:fail.length},n+' wait after');
  return [q.length,fail.length,alts]
};
window.redo=(n)=>{
  if(state.week!==n)sel('Week',n);
  sel('Queue','passed');
  let q=queue(n),last=q[q.length-1];
  if(q.length>1)sel('Passed question',last.id);
  checkEq(document.querySelector('.center article .lead').textContent,last.question,n+' reopen');
  button('Reveal reasoning');button('Again tomorrow');
  checkEq(state.grades[last.id].score,'again',last.id+' retry');
  sel('Queue','again');checkEq(queue(n).length,1,n+' misses');button('Reveal reasoning');button('Pass');
  checkEq(state.grades[last.id].score,'pass',last.id+' completed');
  sel('Queue','week')
};
window.tryReading=(code,first)=>{
  document.querySelector('#results button[onclick="showGuide(\''+code+'\')"]').click();
  const g=D.guides[code],r=D.readings[code];
  assert(guideDialog.open,'reading '+code);
  const title=()=>guideDialog.querySelector('h2').textContent;
  checkEq(title(),r.title,'reading title');
  checkEq(guideDialog.querySelector('.lead').textContent,g.forecast,'forecast');
  if(first)input('#thought',noteText(code));
  checkEq(guideDialog.querySelector('#thought').value,noteText(code),'saved '+code);
  let d=guideDialog.querySelectorAll('details summary');checkEq(d.length,2,'sections '+code);
  d.forEach(el=>el.click());
  const txt=guideDialog.textContent;
  for(let k of ['challenge','connection','reasoning','example'])assert(txt.includes(g[k]),code+' '+k);
  checkEq((guideDialog.querySelector('[data-schedule]').textContent.match(/✓/g)||[]).length,3,'scheduled '+code);
  button('Compare with '+g.link_id+' →',guideDialog);
  checkEq(title(),D.readings[g.link_id].title,'comparison');
  button('Close ✕',guideDialog)
};
window.recallPaper=(expectedPass)=>{
  let card=duePapers()[0],code=card.code,row=state.memory[code];
  let slot=row.passes%4,ok=expectedPass;
  checkEq(document.querySelector('.center article .lead').textContent,card.qa[slot][0],code+' question');
  input('#recall',answer(code));button('Reveal answer');
  checkEq(document.querySelector('#recall').value,answer(code),'paper scratch '+code);
  assert(document.querySelector('article .check').textContent.endsWith(card.qa[slot][1]),code+' key');
  let gap=ok?([6,23,60][row.passes]||90):1;
  button(ok?'Pass · next in '+gap+' days':'Retry in 24 hours');
  checkEq(row.due,courseClock+gap*memoryDay,code+' due');return [code,slot]
}
;void 0;
