import urllib.request, os, time, sys
u,p=sys.argv[1:3]; lim=int(sys.argv[3]) if len(sys.argv)>3 else 0
r=urllib.request.Request(u,headers={'Range':f'bytes=0-{lim-1}'} if lim else {})
t=time.time(); count=0
try:
 with urllib.request.urlopen(r,timeout=60) as f, open(p+'.part','wb') as out:
  print(f.status, f.headers.get('content-length'),f.headers.get('content-range'),flush=True)
  if lim and (f.status != 206 or not (f.headers.get('content-range') or '').startswith(f'bytes 0-{lim-1}/')): raise RuntimeError('Server did not honor the exact requested range')
  while True:
   b=f.read(4*1024*1024)
   if not b:break
   out.write(b);count+=len(b)
   if count//(64*1024*1024)!=(count-len(b))//(64*1024*1024):print(f'{count/1e6:.0f} MB {count/1e6/(time.time()-t):.1f} MB/s',flush=True)
 if lim and count!=lim: raise RuntimeError('Incomplete range')
 os.rename(p+'.part',p);print('done',count,flush=True)
except Exception as e:print('FAILED',repr(e),flush=True);raise
