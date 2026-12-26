const get=id=>document.getElementById(id);
const ref=get('batch-reference'), candidates=get('batch-candidates'), start=get('batch-start'), stop=get('batch-stop'), csv=get('batch-csv');
let running=false,cancel=false,rows=[],refURL,reviewURL;
let referenceFile=null,selectedFiles=[],analyzedFiles=[];
let startedAt=0,comparisonAt=0,candidateMs=0,candidateStart=0,progressTimer=null,totalCandidates=0;
const maxFiles=50;
const setText=(id,v)=>get(id).textContent=v;
const err=e=>e?.message||String(e);
const sortedRows=()=>rows.slice().sort((a,b)=>(b.score??-Infinity)-(a.score??-Infinity)||a.index-b.index);
function refresh(){
 const n=selectedFiles.length;
 setText('batch-count',n? n+' / '+maxFiles+' recordings selected.':'No candidates selected.');
 start.disabled=running||!referenceFile||!n;
 ref.disabled=running;candidates.disabled=running;
 const clear=get('batch-clear');clear.hidden=!n;clear.disabled=running;
 get('batch-file-details').hidden=!n;
 let list=get('batch-file-list');list.replaceChildren();
 selectedFiles.forEach((file,index)=>{
  const li=document.createElement('li');const name=document.createElement('span');name.textContent=file.name;
  const remove=document.createElement('button');remove.type='button';remove.className='batch-remove';remove.textContent='Remove';remove.disabled=running;remove.setAttribute('aria-label','Remove '+file.name);
  remove.onclick=()=>{if(running)return;selectedFiles.splice(index,1);reset();refresh()};
  li.append(name,remove);list.append(li);
 });
}
function addFiles(files){
 if(running||!files.length)return;
 if(selectedFiles.length+files.length>maxFiles){setText('batch-error','A maximum of 50 questioned recordings is allowed. Remove files or select a smaller group.');return}
 selectedFiles.push(...files);reset();refresh();setText('batch-error','');
}
function chooseReference(files){
 if(running||!files.length)return;
 if(files.length!==1){setText('batch-error','Choose exactly one trusted reference.');return}
 referenceFile=files[0];if(refURL)URL.revokeObjectURL(refURL);
 refURL=URL.createObjectURL(referenceFile);const player=get('batch-player');player.src=refURL;player.hidden=false;
 setText('batch-reference-name',referenceFile.name);
 reset();refresh();setText('batch-error','');
}
function bindDrop(id,handler){
 const zone=get(id);
 zone.ondragover=e=>{e.preventDefault();if(!running)zone.classList.add('drag')};
 zone.ondragleave=()=>zone.classList.remove('drag');
 zone.ondrop=e=>{e.preventDefault();zone.classList.remove('drag');if(!running)handler(Array.from(e.dataTransfer.files))};
}
function durationText(ms){
 const seconds=Math.max(0,Math.ceil(ms/1000)),minutes=Math.floor(seconds/60);
 return minutes?minutes+'m '+seconds%60+'s':seconds+'s';
}
function renderProgress(state){
 const done=rows.length,percent=totalCandidates?Math.floor(100*done/totalCandidates):0;
 const visual=get('batch-liquid-circle'),bar=get('batch-progress-bar');
 bar.max=Math.max(1,totalCandidates);bar.value=done;
 visual.style.setProperty('--fill',percent+'%');visual.dataset.state=state;
 setText('batch-percent',percent+'%');
 setText('batch-processed',done+' / '+totalCandidates);
 setText('batch-elapsed',durationText(performance.now()-startedAt));
 const titles={preparing:'Preparing comparison',comparing:'Comparing recordings',stopping:'Stopping comparison',complete:'Comparison complete',stopped:'Comparison stopped',error:'Comparison interrupted'};
 setText('batch-progress-heading',titles[state]);
 if(state==='complete')setText('batch-eta','Done');
 else if(state==='stopped'||state==='error')setText('batch-eta','—');
 else if(state==='stopping')setText('batch-eta','Stopping…');
 else if(state==='preparing'||!done)setText('batch-eta','Calculating…');
 else{
   const average=candidateMs/done;
   // Estimates are based on actual completed candidates; model initialization is excluded.
   const spent=candidateStart?performance.now()-candidateStart:0;
   const remaining=average*(totalCandidates-done)-spent;
   setText('batch-eta',remaining<=0?'Finishing current file…':'About '+durationText(remaining));
 }
}
function reset(){
 rows=[];analyzedFiles=[];csv.hidden=true;get('batch-table').hidden=true;get('batch-rows').replaceChildren();
 get('batch-progress').hidden=true;setText('batch-summary','Select recordings to begin.');
 if(reviewURL){URL.revokeObjectURL(reviewURL);reviewURL=null}
 const player=get('batch-review-player');player.pause();player.removeAttribute('src');player.load();get('batch-review').hidden=true;
 setText('batch-error','');
}
ref.onchange=()=>{chooseReference(Array.from(ref.files));ref.value=''};
candidates.onchange=()=>{addFiles(Array.from(candidates.files));candidates.value=''};
get('batch-clear').onclick=()=>{if(running)return;selectedFiles=[];reset();refresh()};
bindDrop('batch-reference-drop',chooseReference);bindDrop('batch-candidates-drop',addFiles);
function listenTo(r){
 const file=analyzedFiles[r.index];if(!file)return;
 if(reviewURL)URL.revokeObjectURL(reviewURL);
 reviewURL=URL.createObjectURL(file);const player=get('batch-review-player');player.src=reviewURL;
 setText('batch-review-name',r.name);get('batch-review').hidden=false;
 player.play().catch(()=>{});
 get('batch-review').scrollIntoView({block:'nearest'});
}
function cell(tr,text,cls){const td=document.createElement('td');td.textContent=text;if(cls)td.className=cls;tr.append(td);return td}
function resultRows(total,done=false){
 let ranked=sortedRows(),body=get('batch-rows');body.replaceChildren();
 let valid=ranked.filter(r=>r.score!==null),hits=valid.filter(r=>r.assessment==='Likely match');
 ranked.forEach((r,i)=>{
   const tr=document.createElement('tr');cell(tr,r.score===null?'—':String(i+1));cell(tr,r.name,'batch-filename');cell(tr,r.score===null?'—':r.score.toFixed(3),'batch-score');cell(tr,r.assessment,r.score===null?'batch-invalid':r.assessment==='Likely match'?'batch-likely':'');if(r.detail)tr.lastChild.title=r.detail;const playback=cell(tr,'');if(r.score!==null){const listen=document.createElement('button');listen.type='button';listen.className='batch-listen';listen.textContent='Listen';listen.setAttribute('aria-label','Listen to '+r.name);listen.onclick=()=>listenTo(r);playback.append(listen)}body.append(tr)
 });
 let best=valid[0],summary=get('batch-summary');summary.replaceChildren();
 let h=document.createElement('h4');h.textContent=best?(hits.length?'Highest-scoring candidate: '+best.name:'No likely match above the pairwise cutoff'):'No valid candidate results yet';summary.append(h);
 let p=document.createElement('p');p.textContent=(done?'Processed ':'Processing ')+rows.length+' of '+total+' · '+hits.length+' likely match'+(hits.length===1?'':'es')+' · '+(rows.length-valid.length)+' skipped.'+(best?' Highest cosine similarity: '+best.score.toFixed(3)+'.':'');summary.append(p);
 get('batch-table').hidden=!rows.length;csv.hidden=!done||!rows.length;
}
const qualityMessage=q=>q?.warnings?.join('; ')||'Speaker model could not evaluate the audio';
start.onclick=async()=>{
 if(running)return;
 const refFile=referenceFile,list=selectedFiles.slice();
 if(!refFile||!list.length||list.length>maxFiles){refresh();return}
 reset();running=true;cancel=false;analyzedFiles=list;refresh();stop.hidden=false;stop.disabled=false;csv.hidden=true;
 setText('batch-error','');get('batch-table').hidden=true;get('batch-progress').hidden=false;
 totalCandidates=list.length;startedAt=performance.now();comparisonAt=0;candidateMs=0;candidateStart=0;renderProgress('preparing');setText('batch-summary','Preparing reference recording…');
 progressTimer=setInterval(()=>renderProgress(cancel?'stopping':comparisonAt?'comparing':'preparing'),1000);
 try{
 const core=window.voiceguardCore;
 setText('batch-progress-text','Loading speaker model and embedding the reference…');
 const metrics=await core.speakerMetrics();
 if(!Number.isFinite(metrics.match_threshold))throw Error('Speaker cutoff unavailable.');
 const reference=await core.embedFile(refFile);
 if(!reference.embedding)throw Error('Reference quality check failed: '+qualityMessage(reference.quality));
 comparisonAt=performance.now()||1;renderProgress(cancel?'stopping':'comparing');
 for(let i=0;i<list.length&&!cancel;i++){
  const file=list[i];candidateStart=performance.now();setText('batch-progress-text','Comparing '+(i+1)+' of '+list.length+': '+file.name);
  let result={index:i,name:file.name,score:null,assessment:'Skipped',detail:''};
  try{
    const probe=await core.embedFile(file);
    if(!probe.embedding)throw Error(qualityMessage(probe.quality));
    if(probe.embedding.length!==reference.embedding.length)throw Error('Incompatible speaker embedding');
    let score=reference.embedding.reduce((sum,v,j)=>sum+v*probe.embedding[j],0);
    if(!Number.isFinite(score))throw Error('Invalid similarity score');
    score=Math.max(-1,Math.min(1,score));
    result.score=score;result.assessment=score>=metrics.match_threshold?'Likely match':'Below match cutoff';
  }catch(e){result.detail=err(e);result.assessment='Skipped: '+result.detail}
  candidateMs+=Math.max(0,performance.now()-candidateStart);candidateStart=0;rows.push(result);renderProgress(cancel?'stopping':'comparing');resultRows(list.length);
 }
 const completed=rows.length===list.length;renderProgress(completed?'complete':'stopped');
 setText('batch-progress-text',(completed?'Completed. ':'Stopped. ')+rows.length+' of '+list.length+' candidates processed. Pairwise cutoff: '+metrics.match_threshold.toFixed(3)+'.');
 resultRows(list.length,true);
 }catch(e){setText('batch-error',err(e));setText('batch-progress-text','Could not complete the search.');renderProgress('error');resultRows(list.length,true)}
 finally{clearInterval(progressTimer);progressTimer=null;running=false;stop.hidden=true;refresh();}
};
stop.onclick=()=>{cancel=true;stop.disabled=true;renderProgress('stopping');setText('batch-progress-text','Stopping after the current recording…')};
function csvCell(value){let s=String(value??'');if(/^[=+@\t\r]/.test(s)||(/^-/).test(s)&&!/^-[0-9]+(?:\.[0-9]+)?$/.test(s))s="'"+s;return '"'+s.replaceAll('"','""')+'"'}
csv.onclick=()=>{
 let table=[['Rank','Filename','Cosine similarity','Assessment','Detail']];
 sortedRows().forEach((r,i)=>table.push([r.score===null?'':i+1,r.name,r.score===null?'':r.score.toFixed(6),r.assessment,r.detail]));
 let url=URL.createObjectURL(new Blob([table.map(r=>r.map(csvCell).join(',')).join('\r\n')],{type:'text/csv;charset=utf-8'}));
 const a=document.createElement('a');a.href=url;a.download='voiceguard-speaker-matches.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),2000)
};
refresh();
