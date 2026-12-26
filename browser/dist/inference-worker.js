importScripts('./vendor/ort.wasm.min.js','./browser-api.js');
let queue=Promise.resolve();
self.onmessage=e=>{const {id,action,args}=e.data;queue=queue.then(async()=>{try{if(!['detect','embed'].includes(action))throw Error('Invalid operation');let result=await voiceguardCore[action](...args);self.postMessage({id,result})}catch(err){self.postMessage({id,error:err.message||String(err)})}})};
