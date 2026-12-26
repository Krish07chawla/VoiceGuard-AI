const fs=require('fs'),vm=require('vm'),assert=require('assert');
class El{get lastChild(){return this.children.at(-1)} constructor(){this.children=[];this.files=[];this.dataset={};this.style={setProperty:(n,v)=>this[n]=v};this.classList={add(){},remove(){}};this.hidden=false;this.disabled=false;this.textContent='';this.attrs={}}append(...els){this.children.push(...els)}replaceChildren(...els){this.children=els}click(){this.onclick?.()}removeAttribute(k){delete this.attrs[k]}setAttribute(k,v){this.attrs[k]=v}pause(){}load(){}play(){return Promise.resolve()}scrollIntoView(){}}
const elements={};const get=id=>elements[id]??=new El();
const context={document:{getElementById:get,createElement:()=>new El()},window:{voiceguardCore:{speakerMetrics:async()=>({match_threshold:.334}),embedFile:async f=>{if(f.invalid)throw Error('bad file');return {quality:{usable:true},embedding:f.vec}}}},URL:{createObjectURL:(file)=>file.name,revokeObjectURL:()=>{}},Blob,console,setTimeout,setInterval,clearInterval,performance};
vm.createContext(context);vm.runInContext(fs.readFileSync('browser/dist/batch.js','utf8'),context);
function add(files){get('batch-candidates').files=files;get('batch-candidates').onchange()}
(async()=>{
assert(get('batch-start').disabled);get('batch-reference').files=[{name:'reference',vec:[1,0]}];get('batch-reference').onchange();
add(Array.from({length:30},(_,i)=>({name:'file-'+i,vec:i===17?[1,0]:[0,1]})));add(Array.from({length:20},(_,i)=>({name:'file-'+(i+30),vec:[0,1],invalid:i===19})));
assert.equal(get('batch-file-list').children.length,50);assert(!get('batch-start').disabled);
add([{name:'too many',vec:[1,0]}]);assert.equal(get('batch-file-list').children.length,50);assert.match(get('batch-error').textContent,/maximum/);
await get('batch-start').onclick();assert.equal(get('batch-rows').children.length,50);assert.equal(get('batch-rows').children[0].children[1].textContent,'file-17');assert.equal(get('batch-rows').children[49].children[3].textContent,'Skipped: bad file');assert(!get('batch-csv').hidden);assert.equal(get('batch-percent').textContent,'100%');assert.equal(get('batch-eta').textContent,'Done');
get('batch-rows').children[0].children[4].children[0].onclick();assert(!get('batch-review').hidden);assert.equal(get('batch-review-name').textContent,'file-17');assert.equal(get('batch-review-player').src,'file-17');
get('batch-clear').onclick();assert(get('batch-start').disabled);assert(get('batch-review').hidden);assert.equal(get('batch-file-list').children.length,0);assert(get('batch-table').hidden);
add([{name:'first',vec:[1,0]},{name:'second',vec:[0,1]},{name:'third',vec:[0,1]}]);get('batch-file-list').children[2].children[1].onclick();assert.equal(get('batch-file-list').children.length,2);
context.window.voiceguardCore.embedFile=async f=>{if(f.name==='reference')return {quality:{usable:true},embedding:[1,0]};get('batch-stop').onclick();return {quality:{usable:true},embedding:f.vec}};await get('batch-start').onclick();assert.equal(get('batch-percent').textContent,'50%');assert.equal(get('batch-liquid-circle').dataset.state,'stopped');
console.log('PASS: additive selection, 50-file cap, ranking, skipped audio, playback, clear/remove, cancellation and real progress.');
})().catch(e=>{console.error(e);process.exit(1)});
