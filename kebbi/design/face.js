// Draws the face of faces.json on a canvas: the robot's FaceView does the same steps with the same numbers.
const F=JSON.parse(document.getElementById('faces').textContent),C=F.colors;
const lerp=(a,b,k)=>a.map((v,i)=>v+(b[i]-v)*k);
function trace(g,d){g.moveTo(d[0],d[1]);for(let i=2;i<d.length;i+=6)g.bezierCurveTo(d[i],d[i+1],d[i+2],d[i+3],d[i+4],d[i+5])}
function shape(g,d,fill){g.beginPath();trace(g,d);g.closePath();g.fillStyle=fill;g.fill()}
const back=d=>{const r=d.slice(-2);for(let i=d.length-2;i>0;i-=6)r.push(d[i-2],d[i-1],d[i-4],d[i-3],i-6>0?d[i-6]:d[0],i-6>0?d[i-5]:d[1]);return r};   // the same curves from their end
function fade(g,y0,y1,stops,x0=0,x1=0){const f=g.createLinearGradient(x0,y0,x1,y1);for(const[k,c]of stops)f.addColorStop(k,c);return f}
class Face{
 constructor(name='neutral'){this.gaze=[0,0];this.look(name,true)}
 look(name,now){const f=this.to=F.faces[name];this.name=name;
  if(now||!this.eyes){this.eyes=f.eyes.map(e=>this.part(e));this.laugh=f.eyes.map(e=>e==='laugh'?1:0);this.brows=f.brows.map(b=>F.brows[b].slice());this.mouth=F.mouths[f.mouth].d.slice();this.line=F.mouths[f.mouth].line;this.blush=f.blush;this.mark=f.mark?1:0;this.shown=f.mark}}
 part(e){const p=F.eyes[e==='laugh'?'shut':e];return{lid:p.lid.slice(),gap:p.gap.slice(),iris:p.iris}}
 /** dt seconds; talk 0..1 how far the mouth opens for a sound, or null */
 step(dt,T,talk){const f=this.to,k=1-Math.exp(-dt*17),blink=T%4.3<.15||(T%9.7>9.1&&T%9.7<9.24);
  for(const s of[0,1]){const want=f.eyes[s],laughing=want==='laugh',p=this.part(blink&&!laughing?'shut':want),e=this.eyes[s],kk=blink?1-Math.exp(-dt*45):k;
   e.lid=lerp(e.lid,p.lid,kk);e.gap=lerp(e.gap,p.gap,kk);e.iris+=(p.iris-e.iris)*k;this.laugh[s]+=((laughing?1:0)-this.laugh[s])*(1-Math.exp(-dt*22));this.brows[s]=lerp(this.brows[s],F.brows[f.brows[s]],k)}
  let m=F.mouths[f.mouth];const d=talk==null?m.d:lerp(F.mouths.smile.d,F.mouths.open.d,talk*.8),q=talk==null?k:1-Math.exp(-dt*40);
  this.mouth=lerp(this.mouth,d,q);this.line+=(m.line-this.line)*k;this.blush+=(f.blush-this.blush)*k;
  if(this.shown!==f.mark){this.mark-=dt*7;if(this.mark<=0){this.mark=0;this.shown=f.mark}}else if(f.mark)this.mark=Math.min(1,this.mark+dt*6)}
 draw(g,w,h,T){const s=Math.min(w/F.w,h/F.h);g.setTransform(1,0,0,1,0,0);g.fillStyle='#000';g.fillRect(0,0,w,h);g.setTransform(s,0,0,s,(w-F.w*s)/2,(h-F.h*s)/2);g.lineCap=g.lineJoin='round';
  for(const i of[0,1]){const m=i?-1:1,x=F.w/2-m*F.eyeX;this.cheek(g,F.w/2+(i?1:-1)*362);g.save();g.translate(x,F.eyeY+6*Math.sin(T*1.7)*.25);g.scale(m,1);this.eye(g,this.eyes[i],this.laugh[i],m);
   const b=this.brows[i];shape(g,b,fade(g,-300,-100,[[0,C.browLight],[.35,C.brow],[1,C.brow]]));g.strokeStyle=C.browLight;g.lineWidth=4;g.beginPath();trace(g,b.slice(0,14));g.stroke();g.restore()}
  this.lips(g);if(this.name==='disgusted'){g.strokeStyle=C.brow;g.lineWidth=9;g.beginPath();g.arc(700,380,38,-.75,.75);g.stroke();g.beginPath();g.arc(850,380,38,Math.PI-.75,Math.PI+.75);g.stroke()}
  if(this.shown&&this.mark>0)this.sign(g,this.shown,this.mark,T)}
 cheek(g,x){const y=640,r=125,c=g.createRadialGradient(x,y,0,x,y,r),a=Math.min(.7,.42*this.blush);c.addColorStop(0,`rgba(210,74,68,${a})`);c.addColorStop(.35,`rgba(210,74,68,${a*.62})`);c.addColorStop(.7,`rgba(210,74,68,${a*.14})`);c.addColorStop(1,'rgba(210,74,68,0)');g.fillStyle=c;g.fillRect(x-r,y-r,2*r,2*r);
  g.strokeStyle=C.blushLine;g.lineWidth=11;for(const d of[-42,12]){g.beginPath();g.moveTo(x+d,y+3);g.lineTo(x+d+31,y-31);g.stroke()}}
 eye(g,e,laugh,m){if(laugh<.98){g.globalAlpha=1-laugh;const open=e.gap;
   g.save();g.beginPath();trace(g,open);g.closePath();g.clip();g.fillStyle=fade(g,-95,40,[[0,'#9aa0ac'],[.45,'#eef0f4'],[1,C.white]]);g.fillRect(-260,-160,400,290);
   const r=e.iris,x=this.gaze[0]*38*m,y=this.gaze[1]*22;g.translate(x,y);g.beginPath();g.arc(0,0,r,0,7);g.fillStyle=fade(g,-r,r,[[0,'#02080d'],[.2,'#04202c'],[.4,'#0a5d76'],[.53,C.teal],[.62,'#4a80ad'],[.7,'#9b93d4'],[.85,C.lavender],[1,'#b5a9e4']]);g.fill();g.lineWidth=4;g.strokeStyle='rgba(6,50,66,.55)';g.stroke();
   g.beginPath();g.arc(2,-3,r*.45,0,7);g.fillStyle=fade(g,-r*.45,r*.45,[[0,'#00060a'],[.55,'#001019'],[1,'#0a6f86']]);g.fill();
   g.save();g.scale(m,1);g.beginPath();g.ellipse(0,Math.max(-r*.5,open[7]+30),r*.27,r*.23,-.2,0,7);g.fillStyle=C.white;g.fill();g.restore();g.restore();
   const top=back(open.slice(0,14)),lid=[...e.lid,...line(e.lid.slice(-2),top),...top.slice(2)];g.beginPath();trace(g,lid);g.closePath();const t=Math.min(e.lid[7],e.lid[1]);g.fillStyle=fade(g,t,t+78,[[0,'#3d7d94'],[.3,'#1b4252'],[.62,C.lash],[1,'#010508']]);g.fill();
   const T0=e.lid.slice(0,2),O=open.slice(0,2),n=open.length,B=[.3*open[n-8]+.7*open[n-4]-14,.3*open[n-7]+.7*open[n-3]+8];g.beginPath();g.moveTo(...T0);g.quadraticCurveTo(T0[0]+42,(T0[1]+B[1])/2+14,...B);g.quadraticCurveTo(O[0]+6,(O[1]+B[1])/2+6,...O);g.closePath();g.fillStyle=fade(g,0,0,[[0,'#7fb2da'],[.45,'#2a5d73'],[1,C.lash]],T0[0],O[0]+10);g.fill();
   g.strokeStyle=fade(g,0,0,[[0,'#6fa6d6'],[.5,'#ffffff'],[.8,'#8fbbe0'],[1,'#3f7f9a']],e.lid[0],e.lid[12]);g.lineWidth=7;g.beginPath();trace(g,e.lid);g.stroke();g.globalAlpha=1}
  if(laugh>.02){g.save();g.globalAlpha=laugh;g.translate(0,(1-laugh)*40);const L=F.laugh;shape(g,L.crease,fade(g,-50,40,[[0,'#5b9db5'],[1,'#1b4554']]));shape(g,L.lash,fade(g,-29,80,[[0,'#2f6b80'],[.4,'#2b6579'],[.62,'#0b212b'],[.8,'#123643'],[1,'#4b8ca6']]));shape(g,L.shine,fade(g,0,0,[[0,'#a9b9dd'],[.25,'#e2e3f5'],[.5,'#fff'],[.78,'#d9d7f0'],[1,'#6f9fb6']],-165,105));g.strokeStyle='#7fa9c9';g.lineWidth=4;g.beginPath();g.moveTo(-124,50);g.bezierCurveTo(-80,28,-50,22,-24,22);g.bezierCurveTo(10,22,40,30,60,38);g.stroke();g.restore()}}
 lips(g){const d=this.mouth;let top=1e9,low=-1e9;for(let i=1;i<d.length;i+=2){top=Math.min(top,d[i]);low=Math.max(low,d[i])}const big=low-top>52;g.save();g.translate(F.w/2+4,F.mouthY);g.beginPath();trace(g,d);g.closePath();g.fillStyle=big?C.mouth:C.line;g.strokeStyle=big?C.mouth:C.line;g.lineWidth=this.line;g.stroke();g.fill();
  if(big){g.clip();g.beginPath();g.ellipse(0,low+this.line*.3,78,(low-top)*.52,0,0,7);g.fillStyle=C.tongue;g.fill()}g.restore()}
 sign(g,name,k,T){g.save();g.fillStyle=g.strokeStyle=C[name];g.globalAlpha=Math.min(1,k);const pop=k+.12*Math.sin(Math.min(1,k)*Math.PI)+(k>=1?.05*Math.sin(T*6):0),at=(x,y)=>{g.translate(x,y);g.scale(pop,pop)};
  if(name==='rays'){at(1200,140);g.lineWidth=12;for(const p of[[-28,-65,10,-47,-45,26,-58,20],[65,-15,90,20,-3,65,-15,55],[102,76,103,121,18,111,16,102]]){g.beginPath();g.moveTo(p[0],p[1]);for(let i=2;i<8;i+=2)g.lineTo(p[i],p[i+1]);g.closePath();g.stroke();g.fill()}}
  else if(name==='sweat'){at(1180,180+(T*60%26)*.5);for(const[x,y,r,a]of[[-2,-36,29,2.22],[50,37,26,2.76]]){g.beginPath();g.arc(x,y,r,a+.95,a-.95+6.2832);g.lineTo(x+Math.cos(a)*r*2.7,y+Math.sin(a)*r*2.7);g.closePath();g.fill()}}
  else if(name==='anger'){at(1172,184);g.lineWidth=21;g.rotate(.12);for(let i=0;i<4;i++){g.rotate(Math.PI/2);g.beginPath();g.moveTo(16,-76);g.lineTo(19,-42);g.quadraticCurveTo(23,-23,42,-20);g.lineTo(76,-17);g.stroke()}}
  else if(name==='stink'){at(1245,128);g.lineWidth=21;for(const x of[-42,46]){const u=5*Math.sin(T*4+x);g.beginPath();g.moveTo(x+12,-60+x*.2);g.bezierCurveTo(x-34+u,-40+x*.2,x-28,-14+x*.2,x-2,-2+x*.2);g.bezierCurveTo(x+28,10+x*.2,x+30-u,40+x*.2,x-10,60+x*.2);g.stroke()}}
  else if(name==='heart'){at(1200,160);g.beginPath();g.moveTo(0,52);g.bezierCurveTo(-92,-8,-50,-72,0,-28);g.bezierCurveTo(50,-72,92,-8,0,52);g.fill()}
  g.restore()}
}
const line=(a,b)=>[a[0],a[1],b[0],b[1],b[0],b[1]];
