/* SmartCredit AI: 3D scene in plain WebGL2, no libraries.
   Every block is one real past loan. Red ones were not repaid.
   The chain is debt: a rope simulation that pulls, swings and snaps. */
(() => {
'use strict';
const VS=`#version 300 es
precision highp float;
layout(location=0) in vec3 aP; layout(location=1) in vec3 aN;
layout(location=2) in vec4 iP; layout(location=3) in vec4 iQ; layout(location=4) in vec4 iC;
uniform mat4 uVP; out vec3 vW,vN,vL; flat out vec4 vC;
vec3 rot(vec4 q,vec3 v){return v+2.*cross(q.xyz,cross(q.xyz,v)+q.w*v);}
void main(){vec3 w=rot(iQ,aP*iP.w)+iP.xyz;vW=w;vN=rot(iQ,aN);vL=aP;vC=iC;gl_Position=uVP*vec4(w,1.);}`;
const FS=`#version 300 es
precision highp float;
in vec3 vW,vN,vL; flat in vec4 vC; uniform vec3 uCam,uCore; uniform float uAO,uInv,uCoin,uFade; out vec4 o;
float box(vec2 p,vec2 c,vec2 s,float f){vec2 d=abs(p-c)-s;return smoothstep(f,-f,max(d.x,d.y));}
vec3 env(vec3 r){                       // a photo studio: soft boxes, a bright cyclorama and a dark floor edge
  float y=r.y; vec3 c=mix(vec3(.055,.06,.075),vec3(.60,.63,.68),smoothstep(-.55,.75,y));
  c*=mix(1.,.16,smoothstep(.17,.03,abs(y+.06)));
  vec2 a=vec2(atan(r.x,r.z),y);
  c+=vec3(1.9)*box(a,vec2(-.95,.52),vec2(.42,.26),.05);
  c+=vec3(1.5,1.55,1.65)*box(a,vec2(1.25,.35),vec2(.16,.50),.04);
  c+=vec3(.9)*box(a,vec2(2.7,.2),vec2(.35,.45),.08);
  c+=vec3(1.3)*smoothstep(.86,.97,y);
  c+=vec3(.22,.24,.30)*box(a,vec2(.2,-.62),vec2(.8,.14),.1);
  return c;}
void main(){
  vec3 n=normalize(vN),V=normalize(uCam-vW),r=reflect(-V,n),c; float nv=max(dot(n,V),0.),fr=pow(1.-nv,5.);
  vec3 L=normalize(vec3(-.45,.80,.55)); float d=max(dot(n,L),0.),amb=.5+.5*n.y;
  float ao=mix(1.,clamp(.30+.70*dot(n,normalize(vW-uCore))+.18,.10,1.),uAO);
  if(uCoin>.5){ float rr=length(vL.xy); float ang=atan(vL.y,vL.x);
    if(abs(vL.z)>.07&&rr<.80){ float tick=step(.72,rr)*step(.5,fract(ang/6.28318*60.)); n=normalize(n+vec3(0.,0.,0.)+tick*.25*vec3(cos(ang),sin(ang),0.)); r=reflect(-V,n);
      float g=fract(ang/6.28318+.75); }
    if(rr>.985){ n=normalize(n+.35*sin(ang*150.)*vec3(-sin(ang),cos(ang),0.)); r=reflect(-V,n); }
    c=env(r)*vec3(.94,.96,1.)*(.55+.45*fr)*1.05; }
  else if(vC.a>.5){ c=env(r)*vC.rgb*(.72+.5*fr); }
  else { c=vC.rgb*(.16+.38*amb+.95*d)+env(r)*(.026+.80*fr)+pow(max(dot(r,L),0.),60.)*.8; }
  c*=ao; c=c/(1.+max(c-.75,0.)*.55); c=pow(clamp(c,0.,1.),vec3(1./2.2));
  c=mix(c,1.-c,uInv); o=vec4(c,1.)*uFade; }`;

const M={ /* column-major */
  mul(a,b){const o=new Float32Array(16);for(let c=0;c<4;c++)for(let r=0;r<4;r++){let s=0;for(let k=0;k<4;k++)s+=a[k*4+r]*b[c*4+k];o[c*4+r]=s}return o}};
const V={sub:(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]],cross:(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],dot:(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2],norm(a){const l=Math.hypot(a[0],a[1],a[2])||1;return[a[0]/l,a[1]/l,a[2]/l]}};
const Q={axis(a,t){const s=Math.sin(t/2);return[a[0]*s,a[1]*s,a[2]*s,Math.cos(t/2)]},mul:(a,b)=>[a[3]*b[0]+a[0]*b[3]+a[1]*b[2]-a[2]*b[1],a[3]*b[1]-a[0]*b[2]+a[1]*b[3]+a[2]*b[0],a[3]*b[2]+a[0]*b[1]-a[1]*b[0]+a[2]*b[3],a[3]*b[3]-a[0]*b[0]-a[1]*b[1]-a[2]*b[2]],
  from(u,v){const d=V.dot(u,v);if(d<-.9999)return[1,0,0,0];const c=V.cross(u,v),q=[c[0],c[1],c[2],1+d],l=Math.hypot(...q);return q.map(x=>x/l)},rot(q,v){const t=V.cross(q,v).map(x=>x*2),c=V.cross(q,t);return[0,1,2].map(i=>v[i]+q[3]*t[i]+c[i])}};
const rng=s=>()=>{s|=0;s=s+0x6D2B79F5|0;let t=Math.imul(s^s>>>15,1|s);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296};
const clamp=(v,a=0,b=1)=>Math.min(b,Math.max(a,v)),ease=t=>{t=clamp(t);return t*t*t*(t*(6*t-15)+10)};

/* meshes */
function roundedBox(b){const g=[-.5,-.5+b*.35,-.5+b,.5-b,.5-b*.35,.5],o=[],k=.5-b;
  const pt=(ax,u,v,s)=>{const p=[0,0,0];p[ax]=.5*s;p[(ax+1)%3]=u;p[(ax+2)%3]=v;const i=p.map(x=>clamp(x,-k,k)),n=V.norm(V.sub(p,i));return[...i.map((x,j)=>x+n[j]*b),...n]};
  for(let ax=0;ax<3;ax++)for(const s of[-1,1])for(let i=0;i<5;i++)for(let j=0;j<5;j++){const q=[pt(ax,g[i],g[j],s),pt(ax,g[i+1],g[j],s),pt(ax,g[i+1],g[j+1],s),pt(ax,g[i],g[j+1],s)],f=s>0?[0,1,2,0,2,3]:[0,2,1,0,3,2];for(const t of f)o.push(...q[t])}return new Float32Array(o)}
function chainLink(){const o=[],N=26,K=7,R=.30,L=.34,r=.115;const P=u=>{const per=2*Math.PI*R+4*L,s=u*per;if(s<2*L)return[[R,-L+s],[1,0]];let q=s-2*L;if(q<Math.PI*R){const a=q/R;return[[R*Math.cos(a),L+R*Math.sin(a)],[Math.cos(a),Math.sin(a)]]}q-=Math.PI*R;if(q<2*L)return[[-R,L-q],[-1,0]];const a=Math.PI+(q-2*L)/R;return[[R*Math.cos(a),-L+R*Math.sin(a)],[Math.cos(a),Math.sin(a)]]};
  const at=(i,j)=>{const[p,n]=P((i%N)/N),a=j/K*Math.PI*2,c=Math.cos(a),s=Math.sin(a);return[p[0]+n[0]*c*r,p[1]+n[1]*c*r,s*r,n[0]*c,n[1]*c,s]};
  for(let i=0;i<N;i++)for(let j=0;j<K;j++)o.push(...at(i,j),...at(i+1,j),...at(i+1,j+1),...at(i,j),...at(i+1,j+1),...at(i,j+1));return new Float32Array(o)}
function coinMesh(){const o=[],N=96,pr=[[0,.075,0,1],[.30,.075,0,1],[.34,.105,-.6,.8],[.40,.105,0,1],[.44,.075,.6,.8],[.80,.075,0,1],[.84,.13,-.7,.7],[.955,.13,0,1],[.99,.10,.7,.7],[1,.06,1,0],[1,-.06,1,0],[.99,-.10,.7,-.7],[.955,-.13,0,-1],[.84,-.13,-.7,-.7],[.80,-.075,0,-1],[0,-.075,0,-1]];
  const at=(i,j)=>{const a=i/N*Math.PI*2,p=pr[j];return[p[0]*Math.cos(a),p[0]*Math.sin(a),p[1],p[2]*Math.cos(a),p[2]*Math.sin(a),p[3]]};for(let i=0;i<N;i++)for(let j=0;j<pr.length-1;j++)o.push(...at(i,j),...at(i,j+1),...at(i+1,j+1),...at(i,j),...at(i+1,j+1),...at(i+1,j));return new Float32Array(o)}

const COL={blue:[.030,.055,1,0],ink:[.012,.014,.020,0],steel:[.86,.89,.95,1],red:[1,.050,.012,0],dark:[.30,.31,.34,1]};

function create(canvas,loans){
  const gl=canvas.getContext('webgl2',{antialias:true,alpha:true,premultipliedAlpha:true,powerPreference:'high-performance'});if(!gl)return null;
  const p=gl.createProgram();for(const[t,s]of[[gl.VERTEX_SHADER,VS],[gl.FRAGMENT_SHADER,FS]]){const h=gl.createShader(t);gl.shaderSource(h,s);gl.compileShader(h);if(!gl.getShaderParameter(h,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(h));gl.attachShader(p,h)}gl.linkProgram(p);if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(p));
  const U=n=>gl.getUniformLocation(p,n),u={vp:U('uVP'),cam:U('uCam'),core:U('uCore'),ao:U('uAO'),inv:U('uInv'),coin:U('uCoin'),fade:U('uFade')};
  const batch=(mesh,max)=>{const vao=gl.createVertexArray();gl.bindVertexArray(vao);const m=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,m);gl.bufferData(gl.ARRAY_BUFFER,mesh,gl.STATIC_DRAW);for(let i=0;i<2;i++){gl.enableVertexAttribArray(i);gl.vertexAttribPointer(i,3,gl.FLOAT,false,24,i*12)}
    const b=gl.createBuffer(),d=new Float32Array(max*12);gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferData(gl.ARRAY_BUFFER,d.byteLength,gl.DYNAMIC_DRAW);for(let i=0;i<3;i++){gl.enableVertexAttribArray(2+i);gl.vertexAttribPointer(2+i,4,gl.FLOAT,false,48,i*16);gl.vertexAttribDivisor(2+i,1)}gl.bindVertexArray(null);
    return{d,n:0,put(x,y,z,s,q,c){const o=this.n++*12;d[o]=x;d[o+1]=y;d[o+2]=z;d[o+3]=s;d[o+4]=q[0];d[o+5]=q[1];d[o+6]=q[2];d[o+7]=q[3];d[o+8]=c[0];d[o+9]=c[1];d[o+10]=c[2];d[o+11]=c[3]},draw(){if(!this.n)return;gl.bindVertexArray(vao);gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferSubData(gl.ARRAY_BUFFER,0,d,0,this.n*12);gl.drawArraysInstanced(gl.TRIANGLES,0,mesh.length/6,this.n)}}};
  const N=loans.length,cubes=batch(roundedBox(.085),N),links=batch(chainLink(),120),coin=batch(coinMesh(),1);

  /* ---- where each block goes in every scene ---- */
  const R=rng(21),B=loans.map((bad,i)=>{const k=R();return{i,bad,col:bad?COL.red:k<.42?COL.ink:k<.84?COL.blue:COL.steel,r:R(),r2:R(),r3:R(),ax:V.norm([R()-.5,R()-.5,R()-.5]),sp:.4+R()*1.2}});
  const GA=Math.PI*(3-Math.sqrt(5)),RAD=2.05;
  B.forEach((b,i)=>{ // sphere: rows of blocks standing on the surface
    const y=1-2*(i+.5)/N,rr=Math.sqrt(1-y*y),a=i*GA;b.n=[Math.cos(a)*rr,y,Math.sin(a)*rr];b.sq=Q.mul(Q.from([0,0,1],b.n),Q.axis([0,0,1],(b.r-.5)*.5));b.sr=RAD+(b.r2<.16?.16:b.r2<.3?-.10:0);b.ss=.305+b.r3*.045;
    b.ex=V.norm([b.n[0]+(b.r-.5)*.9,b.n[1]+(b.r2-.5)*.9,b.n[2]+(b.r3-.5)*.9]).map(v=>v*(4.2+b.r*5.5))});
  let bands=null; // histogram slots, filled from the real default rates
  function setBands(list){bands=list;const ROWS=18,per=3;const free={0:B.filter(b=>!b.bad),1:B.filter(b=>b.bad)};B.forEach(b=>b.bar=null);
    list.forEach((q,c)=>{const reds=Math.round(q.rate*ROWS*per);for(let k=0;k<ROWS*per;k++){const bad=k<reds?1:0,b=free[bad].shift();if(!b)continue;b.bar=[(c-(list.length-1)/2)*1.12+((k%per)-1)*.205,(Math.floor(k/per))*.205-2.0,0]}})}
  let wall=null,wallT=0;const wallCols=[];
  function setRisk(risk,soft){ // 100 blocks: how many people like this applicant would not repay
    if(risk==null){wall=null;return}const bad=Math.round(risk*100);wall=B.slice(0,100).map((b,k)=>({red:k<bad}));if(!soft)wallT=performance.now()}

  /* ---- chains: verlet ropes ---- */
  function rope(n,len){const P=[];for(let i=0;i<n;i++)P.push({p:[0,0,0],o:[0,0,0]});return{P,len,cut:-1,on:true,reset(a,b,sag){P.forEach((q,i)=>{const t=i/(n-1);q.p=[a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t-Math.sin(t*Math.PI)*sag,a[2]+(b[2]-a[2])*t];q.o=[...q.p]});this.cut=-1},
    step(a,b,ball,push,g=-.0065){for(const q of P){for(let k=0;k<3;k++){const v=(q.p[k]-q.o[k])*.975;q.o[k]=q.p[k];q.p[k]+=v}q.p[1]+=g}
      if(push){for(const q of P){const dx=q.p[0]-push[0],dy=q.p[1]-push[1],d=Math.hypot(dx,dy);if(d<.9){const f=(.9-d)*.05;q.p[0]+=dx/(d||1)*f+push[2]*.10*(.9-d);q.p[1]+=dy/(d||1)*f+push[3]*.10*(.9-d)}}}
      for(let it=0;it<14;it++){if(a&&this.cut!==0)P[0].p=[...a];if(b)P[n-1].p=[...b];for(let i=0;i<n-1;i++){if(i===this.cut)continue;const A=P[i].p,C=P[i+1].p,dx=C[0]-A[0],dy=C[1]-A[1],dz=C[2]-A[2],d=Math.hypot(dx,dy,dz)||1e-6,f=(d-len)/d*.5;A[0]+=dx*f;A[1]+=dy*f;A[2]+=dz*f;C[0]-=dx*f;C[1]-=dy*f;C[2]-=dz*f}
        if(ball)for(const q of P){const dx=q.p[0]-ball[0],dy=q.p[1]-ball[1],dz=q.p[2]-ball[2],d=Math.hypot(dx,dy,dz);if(d<ball[3]){const f=ball[3]/(d||1);q.p[0]=ball[0]+dx*f;q.p[1]=ball[1]+dy*f;q.p[2]=ball[2]+dz*f}}}},
    draw(col,scale=1){for(let i=0;i<n-1;i++){if(i===this.cut)continue;const A=P[i].p,C=P[i+1].p,d=V.norm(V.sub(C,A));links.put((A[0]+C[0])/2,(A[1]+C[1])/2,(A[2]+C[2])/2,len/.88*scale,Q.mul(Q.from([0,1,0],d),Q.axis([0,1,0],i%2?Math.PI/2+.12:.12)),col)}}}}
  const ch1=rope(46,.235),ch2=rope(34,.20);let started=false;

  let W=0,H=0,quality=1,VP=null,view=[0,0,0];
  function size(){const d=Math.min(devicePixelRatio||1,1.75)*quality,w=Math.max(2,canvas.clientWidth*d|0),h=Math.max(2,canvas.clientHeight*d|0);if(w!==W||h!==H){W=canvas.width=w;H=canvas.height=h}}
  /* s: scene weights, all 0..1. shift moves the picture sideways without changing perspective */
  function draw(s){
    size();const t=s.time,asp=W/H,fov=.62,f=1/Math.tan(fov/2),z=(s.dist||9.4)*(asp<1?1.0+.55*(1/asp-1):1),cam=[s.cx||0,s.cy||0,z];view=[cam[0],cam[1],z,f,asp,s.shift||0,s.lift||0];
    const n=.1,r=90,PM=new Float32Array([f/asp,0,0,0,0,f,0,0,-(s.shift||0),-(s.lift||0),(r+n)/(n-r),-1,0,0,2*r*n/(n-r),0]),VM=new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,-cam[0],-cam[1],-cam[2],1]);VP=M.mul(PM,VM);
    const spin=Q.mul(Q.axis([1,0,0],.22+(s.tilt||0)),Q.axis([0,1,0],t*.16+(s.turn||0))),build=s.build??1,open=ease(s.open||0),bar=s.bar||0,rib=s.ribbon||0,fall=ease(s.fall||0),app=s.app||0;
    cubes.n=links.n=coin.n=0;const now=performance.now(),wk=wall?clamp((now-wallT)/1500):0;
    for(const b of B){
      const st=(b.i/N)*.35+b.r*.25,e=ease(clamp((build-st*.6)/(1-.36)));
      // sphere, bursting in from the outside and opening like a shell
      const sr=b.sr+open*(1.7+b.r*1.5),sp=Q.rot(spin,[b.n[0]*sr,b.n[1]*sr*(1-open*.55),b.n[2]*sr]);const tw=(1-e)*(5+b.r*6)+open*(b.r-.5)*2.4+t*open*.25*b.sp;
      let P=[0,1,2].map(k=>b.ex[k]+(sp[k]-b.ex[k])*e),q=Q.mul(Q.mul(spin,b.sq),Q.axis(b.ax,tw)),sc=b.ss*(.85+.15*e)*(1-open*.18),col=b.col;
      if(bar>0){const k=ease(clamp((bar-st*.5)/.68));if(b.bar){for(let j=0;j<3;j++)P[j]+=(b.bar[j]-P[j])*k;P[2]+=Math.sin(k*Math.PI)*1.6;const a=Q.axis([0,1,0],-.0);q=nl(q,a,k);sc+=(.198-sc)*k}else{P[2]-=k*16;P[1]+=k*(b.r-.5)*14;sc*=1-k}}
      if(rib>0){const k=ease(clamp((rib-b.r*.3)/.7)),x=((b.i/N*26+t*.42+(s.slide||0)*5)%26)-13,ph=x*.42+t*.35,rr=.55+b.r2*.55,a2=b.i*2.4+t*.3,to=[x,Math.sin(ph)*1.25+Math.cos(a2)*rr,-2.6+Math.sin(a2)*rr];for(let j=0;j<3;j++)P[j]+=(to[j]-P[j])*k;q=nl(q,Q.axis(b.ax,t*b.sp*.6+b.r*9),k);sc+=((.16+b.r3*.17)-sc)*k}
      if(fall>0){const k=clamp((fall-b.r*.35)/.65),to=[(b.r-.5)*17,-4.6-b.r2*1.2+(b.r3>.55?(s.high||9.6)+b.r2*1.4:0),-3.4-b.r3*4];for(let j=0;j<3;j++)P[j]+=(to[j]-P[j])*ease(k);q=nl(q,Q.axis(b.ax,t*.12*b.sp+b.r*7),k);sc+=(.42+b.r3*.3-sc)*k}
      if(app>0){ // working area: a calm globe, or a wall of 100 when there is a result
        const g=Q.rot(spin,b.n.map(v=>v*1.72)),k=ease(app);let A=g,qa=Q.mul(spin,b.sq),sa=.255;
        if(wall){const w=wall[b.i],h=ease(clamp((wk-(b.i%100)/100*.45)/.55));if(w){const cxx=(b.i%10-4.5)*.40,cyy=(4.5-Math.floor(b.i/10))*.40,T=[cxx,cyy,w.red?.16:0];A=A.map((v,j)=>v+(T[j]-v)*h);A[2]+=Math.sin(h*Math.PI)*1.3;qa=nl(qa,[0,0,0,1],h);sa+=(.345-sa)*h;col=h>.35?(w.red?COL.red:(b.i%7===3?COL.steel:b.i%3?COL.blue:COL.ink)):col}else{A=A.map(v=>v*(1+h*4));sa*=1-h}}
        for(let j=0;j<3;j++)P[j]+=(A[j]-P[j])*k;q=nl(q,qa,k);sc+=(sa-sc)*k}
      if(sc>.004)cubes.put(P[0],P[1],P[2],sc,q,col)}
    const cs=(s.coin??1)*(1-ease(bar))*(1-app*ease(wk))*(1-rib)*(1-fall);if(cs>.01)coin.put(0,0,0,(1.02+open*.35)*cs*(app?.92:1),Q.mul(Q.axis([1,0,0],.12),Q.axis([0,1,0],t*.55+(s.turn||0)*1.5)),COL.steel);
    /* chains */
    const half=z*Math.tan(fov/2)*asp,top=z*Math.tan(fov/2),sh=(s.shift||0)*half,k=s.hang||0;
    const a1=[-half-1.2,-1.0+rib*2.4-app*.2,.35+rib*.6+app*.75],b1=[half+1.2,.95+Math.sin(t*.4)*.12-rib*1.9+app*.1,.35+rib*.6+app*.75];
    if(!started){ch1.reset(a1,b1,.2);ch1.P.forEach((q,i)=>{const w=Math.sin(i/(ch1.P.length-1)*Math.PI);q.p[2]+=w*3.1;q.o[2]=q.p[2]});ch2.reset([0,top+.6,1],[0,0,1],0);started=true}
    if(s.chain!==0){const reach=Math.hypot(b1[0]-a1[0],b1[1]-a1[1]),nl2=ch1.P.length;ch1.L=reach;const stretch=Math.max(.6,reach/(ch1.len*(nl2-1))*(app>.5?(s.tight?1.004:1.03):1.10+rib*.05));
      if(!s.still){const ball=rib<.3&&bar<.3&&!fall&&app<.5?[0,0,0,(RAD+.28+open*1.3)*ease(build)]:null;ch1.stepL(stretch,a1,ch1.cut>=0?null:b1,ball,s.push)}ch1.drawL(stretch,COL.dark)}
    if(k>0){const x=s.hx||0;const A=[x,top+(s.lift||0)*top+.5+(1-k)*4,.6],bob=[x+Math.sin(t*1.1)*.10+(s.sway||0),(s.hy??1.2)+(1-k)*4,.6];ch2.P.forEach((q,i)=>{const u=i/(ch2.P.length-1);q.p=[A[0]+(bob[0]-A[0])*u*u,A[1]+(bob[1]-A[1])*u,.6]});const L=Math.abs(A[1]-bob[1])/(ch2.P.length-1);for(let i=0;i<ch2.P.length-1;i++){const a=ch2.P[i].p,c=ch2.P[i+1].p,d=V.norm(V.sub(c,a));links.put((a[0]+c[0])/2,(a[1]+c[1])/2,.6,L/.88,Q.mul(Q.from([0,1,0],d),Q.axis([0,1,0],i%2?Math.PI/2+.1:.1)),COL.steel)}}

    gl.viewport(0,0,W,H);gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.enable(gl.DEPTH_TEST);gl.useProgram(p);gl.uniformMatrix4fv(u.vp,false,VP);gl.uniform3fv(u.cam,cam);gl.uniform3f(u.core,0,0,0);gl.uniform1f(u.inv,s.inv||0);gl.uniform1f(u.fade,s.fade??1);
    gl.uniform1f(u.coin,0);gl.uniform1f(u.ao,0);links.draw();gl.uniform1f(u.ao,(1-open*.75)*ease(build)*(1-ease(clamp(bar*2)))*(1-clamp(rib*2))*(1-fall)*(1-(app?ease(wk):0)));cubes.draw();gl.uniform1f(u.ao,0);gl.uniform1f(u.coin,1);coin.draw();
  }
  const nl=(a,b,t)=>{const s=a[0]*b[0]+a[1]*b[1]+a[2]*b[2]+a[3]*b[3]<0?-1:1,o=[0,1,2,3].map(i=>a[i]*(1-t)+b[i]*s*t),l=Math.hypot(...o)||1;return o.map(v=>v/l)};
  const base=ch1.len;ch1.stepL=function(k,a,b,ball,push){const f=base*k;const P=this.P,n=P.length;for(const q of P){for(let j=0;j<3;j++){const v=(q.p[j]-q.o[j])*.975;q.o[j]=q.p[j];q.p[j]+=v}q.p[1]-=.006}
    if(push)for(const q of P){const dx=q.p[0]-push[0],dy=q.p[1]-push[1],d=Math.hypot(dx,dy);if(d<1.1){q.p[0]+=push[2]*.16*(1.1-d);q.p[1]+=push[3]*.16*(1.1-d)}}
    for(let it=0;it<16;it++){if(this.cut<0||a)P[0].p=[...a];if(b)P[n-1].p=[...b];for(let i=0;i<n-1;i++){if(i===this.cut)continue;const A=P[i].p,C=P[i+1].p,dx=C[0]-A[0],dy=C[1]-A[1],dz=C[2]-A[2],d=Math.hypot(dx,dy,dz)||1e-6,g=(d-f)/d*.5;A[0]+=dx*g;A[1]+=dy*g;A[2]+=dz*g;C[0]-=dx*g;C[1]-=dy*g;C[2]-=dz*g}
      if(ball)for(const q of P){const dx=q.p[0]-ball[0],dy=q.p[1]-ball[1],dz=q.p[2]-ball[2],d=Math.hypot(dx,dy,dz);if(d<ball[3]){const g=ball[3]/(d||1);q.p[0]=ball[0]+dx*g;q.p[1]=ball[1]+dy*g;q.p[2]=ball[2]+dz*g}}}};
  ch1.drawL=function(k,col){const P=this.P;for(let i=0;i<P.length-1;i++){if(i===this.cut)continue;const A=P[i].p,C=P[i+1].p,d=V.norm(V.sub(C,A));links.put((A[0]+C[0])/2,(A[1]+C[1])/2,(A[2]+C[2])/2,base*k/.88,Q.mul(Q.from([0,1,0],d),Q.axis([0,1,0],i%2?Math.PI/2+.12:.12)),col)}};
  function snap(){const n=ch1.P.length;ch1.cut=n>>1;for(let i=0;i<n;i++){const d=i-ch1.cut,s=Math.exp(-Math.abs(d)*.14);ch1.P[i].o[0]-=(d<=0?-1:1)*.30*s;ch1.P[i].o[1]-=.22*s}}
  const mend=()=>{ch1.cut=-1;started=false};
  const project=(x,y,zz=0)=>{if(!VP)return null;const w=VP[3]*x+VP[7]*y+VP[11]*zz+VP[15];return w<=0?null:{x:((VP[0]*x+VP[4]*y+VP[8]*zz+VP[12])/w*.5+.5)*canvas.clientWidth,y:(.5-(VP[1]*x+VP[5]*y+VP[9]*zz+VP[13])/w*.5)*canvas.clientHeight}};
  const unproject=(px,py)=>{const[cx,cy,z,f,a,sx,sy]=view;return[cx+((px/canvas.clientWidth*2-1)-sx)*z*a/f,cy+((1-py/canvas.clientHeight*2)-sy)*z/f]};
  return{draw,project,unproject,setBands,setRisk,snap,mend,get quality(){return quality},set quality(v){quality=v}};
}
window.CreditScene={create};
})();
