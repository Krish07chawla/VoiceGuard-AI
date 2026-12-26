/* Browser-only inference: same frozen model weights, no audio upload. */
(function(g){
const base='./models/', json=async n=>{let r=await fetch(base+n+'.json');if(!r.ok)throw Error('Model asset unavailable: '+n);return r.json()},bytes=async n=>{let r=await fetch(base+n);if(!r.ok)throw Error('Model asset unavailable: '+n);return r.arrayBuffer()};
const sr=16000,N=512,H=320,B=64,T=199,L=64000, sigmoid=x=>1/(1+Math.exp(-x));
let models,spk;
const progress=(message)=>{if(typeof document!=="undefined")g.dispatchEvent(new CustomEvent("voiceguardprogress",{detail:message}));else if(typeof g.postMessage==="function")g.postMessage({progress:message})};
const rev=new Uint16Array(N);for(let i=0;i<N;i++){let k=i,r=0;for(let j=0;j<9;j++){r=r*2+(k&1);k>>=1}rev[i]=r}
const cs=Array.from({length:N},(_,i)=>Math.cos(2*Math.PI*i/N)),sn=Array.from({length:N},(_,i)=>-Math.sin(2*Math.PI*i/N));
const dct=Array.from({length:32},(_,k)=>Array.from({length:64},(_,j)=>Math.cos(Math.PI*(j+.5)*k/64)*Math.sqrt((k?2:1)/64)));
function feature(x,flt,start){
let at=start??Math.max(0,Math.floor((x.length-L)/2)), power=new Float64Array(257),re=new Float64Array(N),im=new Float64Array(N),active=new Uint8Array(T),bands=[new Float64Array(B*T),new Float64Array(B*T)],max=[-Infinity,-Infinity];
for(let t=0;t<T;t++){
 for(let j=0;j<N;j++){re[rev[j]]=(x[at+t*H+j]||0)*flt[j];im[j]=0}
 for(let len=2;len<=N;len*=2){let h=len/2,step=N/len;for(let p=0;p<N;p+=len)for(let j=0;j<h;j++){let u=p+j,v=u+h,c=cs[j*step],s=sn[j*step],a=re[v]*c-im[v]*s,b=re[v]*s+im[v]*c;re[v]=re[u]-a;im[v]=im[u]-b;re[u]+=a;im[u]+=b}}
 let sum=0;for(let j=0;j<257;j++){power[j]=re[j]*re[j]+im[j]*im[j];sum+=power[j]}active[t]=sum>1e-8?1:0;
 for(let ch=0;ch<2;ch++)for(let b=0;b<B;b++){let v=0,o=N+(ch*B+b)*257;for(let j=0;j<257;j++)v+=power[j]*flt[o+j];v=10*Math.log10(Math.max(v,1e-10));bands[ch][b*T+t]=v;if(v>max[ch])max[ch]=v}
}
if(!active.some(Boolean))active.fill(1);
let image=new Float32Array(2*B*T),vector=new Float32Array(192);
for(let ch=0;ch<2;ch++){let a=bands[ch];for(let i=0;i<a.length;i++){a[i]=Math.max(-80,a[i]-max[ch]);image[ch*B*T+i]=a[i]/40+1}
 for(let k=0;k<32;k++){let values=new Float64Array(T),s=0,sq=0,n=0,delta=0,nd=0;for(let t=0;t<T;t++){let v=0;for(let j=0;j<B;j++)v+=a[j*T+t]*dct[k][j];values[t]=v;if(active[t]){s+=v;sq+=v*v;n++}if(t&&active[t]&&active[t-1]){delta+=Math.abs(v-values[t-1]);nd++}}let o=ch*96+k;vector[o]=s/n;vector[o+32]=Math.sqrt(Math.max(0,sq/n-(s/n)**2));vector[o+64]=nd?delta/nd:0}
}
return {image,vector}
}
async function ortReady(){if(!g.ort)throw Error('Inference runtime unavailable');g.ort.env.wasm.numThreads=1;g.ort.env.wasm.wasmPaths=new URL('./vendor/',location.href).href;return g.ort}
async function pieces(prefix,n){let arr=await Promise.all(Array.from({length:n},(_,i)=>bytes(prefix+'-'+i+'.bin'))),out=new Uint8Array(arr.reduce((a,b)=>a+b.byteLength,0)),at=0;for(let a of arr){out.set(new Uint8Array(a),at);at+=a.byteLength}return out}
// Fail closed: exact, SHA-256-pinned model, never silently use the retired model.
async function load(){if(!models)models=(async()=>{
 const [cfg,ff]=await Promise.all([json('decision'),bytes('filters.bin')]);
 if(cfg.version!==3||!cfg.asset||!cfg.calibration)throw Error('Detector manifest missing or incompatible');
 let out=new Uint8Array(cfg.asset.bytes),at=0;
 for(let i=0;i<cfg.asset.parts;i++){progress('Downloading detection model · '+i+'/'+cfg.asset.parts+' parts');let a=new Uint8Array(await bytes('ishiki-'+i+'.bin'));if(at+a.byteLength>out.length)throw Error('Detector asset length mismatch');out.set(a,at);at+=a.byteLength}
 if(at!==out.length)throw Error('Detector asset incomplete');
 if(g.crypto?.subtle){let digest=Array.from(new Uint8Array(await g.crypto.subtle.digest('SHA-256',out)),v=>v.toString(16).padStart(2,'0')).join('');if(digest!==cfg.asset.sha256)throw Error('Detector checksum mismatch')}
 progress('Initializing speech detector…');let ort=await ortReady();
 const session=await ort.InferenceSession.create(out,{executionProviders:['wasm']});
 progress('Detection model ready');return {cfg,flt:new Float32Array(ff),session}
})().catch(e=>{models=null;throw Error('Detection model could not load. '+e.message+' Try a desktop browser or the local API. No verdict generated.')});return models}
function windows(x,n=64600){if(x.length<=n){let a=new Float32Array(n);for(let i=0;i<n;i++)a[i]=x[i%x.length];return [a]}let end=x.length-n,count=Math.ceil(end/Math.floor(n/2))+1;return Array.from({length:count},(_,i)=>x.slice(Math.floor(i*end/(count-1)),Math.floor(i*end/(count-1))+n))}
function median(x){let z=x.slice().sort((a,b)=>a-b),i=Math.floor(z.length/2);return z.length%2?z[i]:(z[i-1]+z[i])/2}
async function score(m,window){let r=await m.session.run({wave:new g.ort.Tensor('float32',window,[1,64600])}),v=r.spoof_score.data[0];if(!Number.isFinite(v))throw Error('Invalid detector output');return v}
function quality(x){if(!x.length||!x.every(Number.isFinite))throw Error("Invalid audio samples");let e=0,cl=0,es=[],max=0;for(let v of x){e+=v*v;if(Math.abs(v)>=.995)cl++}let rms=Math.sqrt(e/x.length);for(let i=0;i+320<=x.length;i+=320){let a=0;for(let j=i;j<i+320;j++)a+=x[j]**2;let v=Math.sqrt(a/320);es.push(v);max=Math.max(max,v)}if(!es.length){es=[rms];max=rms}let active=es.filter(v=>v>Math.max(.002,max*.05)).length/es.length,clip=cl/x.length,w=[];if(x.length<32000)w.push('At least two seconds of audio required');if(rms<.002||active<.15)w.push('Too quiet or mostly silent');if(clip>.03)w.push('Severe clipping');return {duration_seconds:x.length/sr,rms,active_frame_fraction:active,clipping_fraction:clip,usable:!w.length,warnings:w}}
async function decode(file){if(!file||file.size>20*1024*1024)throw Error('Choose an audio recording under 20 MB');let ac=new AudioContext({sampleRate:sr});try{let a=await ac.decodeAudioData(await file.arrayBuffer());if(a.duration>60)throw Error('Recording exceeds 60 seconds');let x=new Float32Array(a.length);for(let c=0;c<a.numberOfChannels;c++){let b=a.getChannelData(c);for(let i=0;i<x.length;i++)x[i]+=b[i]/a.numberOfChannels}if(a.sampleRate!==sr){let o=new OfflineAudioContext(1,Math.round(a.duration*sr),sr),buf=o.createBuffer(1,x.length,a.sampleRate);buf.copyToChannel(x,0);let s=o.createBufferSource();s.buffer=buf;s.connect(o.destination);s.start();x=(await o.startRendering()).getChannelData(0)}return x}finally{ac.close()}}
async function detect(x){
 let q=quality(x),warning='Detection is a screening aid, not proof of human origin or identity.';
 let r={quality:q,label:'insufficient_quality',synthetic_score:null,genuine_score:null,model:'Ishiki 86.8M · INT8 / VoiceGuard v3',warning};
 if(!q.usable)return r;
 let t=performance.now(),m=await load(),cfg=m.cfg,lo=cfg.genuine_max_synthetic,hi=cfg.synthetic_min_synthetic;
 let w=windows(x),raw=[];for(let i=0;i<w.length;i++){progress('Analyzing speech window '+(i+1)+' of '+w.length);raw.push(await score(m,w[i]));}
 let cal=v=>sigmoid(cfg.calibration.slope*v+cfg.calibration.intercept),p=cal(median(raw)),scores=raw.map(cal);
 let label=p>=hi?'likely_synthetic':p<=lo?'likely_genuine':'inconclusive';if(label==='likely_genuine'&&scores.some(v=>v>=hi)){label='inconclusive';warning+=' Strong synthetic evidence in another window.'}
 if(label==='inconclusive')warning+=' Evidence is insufficient or inconsistent for a conclusive verdict.';
 let f=feature(x,m.flt);return {...r,label,warning,synthetic_score:p,genuine_score:1-p,segment_scores:scores,thresholds:{genuine_max_synthetic:lo,synthetic_min_synthetic:hi},spectrogram:Array.from({length:B},(_,b)=>Array.from({length:100},(_,t)=>f.image[b*T+t*2])),elapsed_ms:performance.now()-t}
}
async function speaker(x){if(!spk)spk=(async()=>{let [m,o]=await Promise.all([json('ecapa'),ortReady()]);return o.InferenceSession.create(await pieces('ecapa',m.parts),{executionProviders:['wasm']})})().catch(e=>{spk=null;throw e});let s=await spk;if(x.length>128000){let at=Math.floor((x.length-128000)/2);x=x.slice(at,at+128000)}let a=(await s.run({wave:new g.ort.Tensor('float32',x,[1,x.length])})).embedding.data;let norm=Math.hypot(...a);if(!Number.isFinite(norm)||norm<=0)throw Error('Invalid speaker embedding');return Array.from(a,v=>v/norm)}
async function embed(x){let q=quality(x);if(!q.usable)return {quality:q,embedding:null};return {quality:q,embedding:await speaker(x)}}
function scam(t){let x=t.toLowerCase(),indicators=[];for(const [l,words] of Object.entries({'Urgency or pressure':['urgent','immediately','right now','hurry','जल्दी','तुरंत'],'Money or transfer':['transfer','money','pay','bank','upi','पैसे','payment'],'Credential request':['otp','password','pin','verification code'],'Secrecy':["don't tell",'do not tell','keep secret','किसी को मत']}))if(words.some(w=>x.includes(w)))indicators.push(l);return {indicators,guidance:['Call the person using an independently known number.','Never share OTPs or passwords.','Do not send money until the request has been independently verified.'],warning:'Transcript indicators are not fraud probabilities. No data sent externally.'}}
function pdf(r){let lines=['VoiceGuard AI','Audio authenticity screening report','Assessment: '+r.label.replaceAll('_',' '),'Synthetic score: '+(r.synthetic_score?.toFixed(4)??'N/A'),'Genuine score: '+(r.genuine_score?.toFixed(4)??'N/A'),'Model: '+r.model,'Duration: '+r.quality.duration_seconds.toFixed(2)+'s','Quality: '+(r.quality.usable?'Basic checks passed':r.quality.warnings.join('; ')),'Not proof of authenticity or identity.','Independently verify urgent financial or identity claims.'];let esc=x=>x.replace(/[()\\]/g,'\\$&').replace(/[^\x20-\x7e]/g,'?'),stream='BT /F1 14 Tf 45 780 Td '+lines.map((l,i)=>(i?'0 -28 Td ':'')+'('+esc(l)+') Tj').join('\n')+' ET',objs=['<< /Type /Catalog /Pages 2 0 R >>','<< /Type /Pages /Kids [3 0 R] /Count 1 >>','<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>','<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>','<< /Length '+stream.length+' >>\nstream\n'+stream+'\nendstream'];let out='%PDF-1.4\n',idx=[0];objs.forEach((o,i)=>{idx.push(out.length);out+=(i+1)+' 0 obj\n'+o+'\nendobj\n'});let at=out.length;out+='xref\n0 6\n0000000000 65535 f \n'+idx.slice(1).map(v=>String(v).padStart(10,'0')+' 00000 n \n').join('')+'trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n'+at+'\n%%EOF\n';return new Response(out,{headers:{'Content-Type':'application/pdf'}})}
let worker,seq=0,pending=new Map();
function compute(action,...args){
 if(typeof document==='undefined'||typeof Worker==='undefined')return action==='detect'?detect(args[0]):action==='embed'?embed(args[0]):Promise.reject(Error('Unsupported operation'));
 if(!worker){worker=new Worker(new URL('./inference-worker.js',location.href));worker.onmessage=e=>{let d=e.data;if(d.progress){progress(d.progress);return}let request=pending.get(d.id);if(request){pending.delete(d.id);d.error?request.reject(Error(d.error)):request.resolve(d.result)}};worker.onerror=()=>{for(let request of pending.values())request.reject(Error('Model worker failed. Try reloading on a desktop browser. No verdict generated.'));pending.clear();worker.terminate();worker=null}}
 let id=++seq;return new Promise((resolve,reject)=>{pending.set(id,{resolve,reject});try{worker.postMessage({id,action,args},args.map(a=>a.buffer))}catch(e){pending.delete(id);reject(e)}})
}
const jr=x=>new Response(JSON.stringify(x),{headers:{'Content-Type':'application/json'}});
async function browserRequest(path,o={}){if(path==='/health'){let d=await json('decision');return jr({status:d.version===3?'ready':'model_not_ready'})}if(path.endsWith('/metrics')){let r=await json('metrics-v3');r.speaker_verification=await json('speaker_metrics');return jr(r)}if(path.endsWith('/detect'))return jr(await compute('detect',await decode(o.body.get('file'))));if(path.endsWith('/report'))return pdf(await compute('detect',await decode(o.body.get('file'))));if(path.endsWith('/scam'))return jr(scam(JSON.parse(o.body).transcript));throw Error('Endpoint unavailable in hosted browser edition')}
g.browserRequest=browserRequest;g.voiceguardCore={feature,score,quality,load,detect,speaker,embed,windows,median,pdf,embedFile:async file=>compute('embed',await decode(file)),speakerMetrics:()=>json('speaker_metrics')};
})(globalThis);
