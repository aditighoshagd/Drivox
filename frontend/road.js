// Draw an original topographic highway illustration at the banner's actual size.
const canvas = document.querySelector("#road");
function draw() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const scale = Math.min(devicePixelRatio, 2);
  canvas.width = w * scale;
  canvas.height = h * scale;
  const ctx = canvas.getContext("2d");
  ctx.scale(scale, scale);
  const vanishing = w * .77, horizon = h * .52;
  const sky = ctx.createLinearGradient(0, 0, 0, horizon);
  sky.addColorStop(0, "#111c36"); sky.addColorStop(1, "#65566b");
  ctx.fillStyle = sky; ctx.fillRect(0, 0, w, h);
  // Repeatable pinpricks of starlight stay still during resize.
  let seed = 73;
  function random() {
    seed = (seed * 16807) % 2147483647;
    return seed / 2147483647;
  }
  for (let i = 0; i < w * horizon / 800; i++) {
    const x = random() * w, y = random() * horizon;
    ctx.fillStyle = 'rgba(255,238,209,' + (.35 + random() * .5) + ')';
    ctx.beginPath();
    ctx.arc(x, y, .35 + random() * .55, 0, 2 * Math.PI);
    ctx.fill();
  }
  const moonX = w * .82, moonY = h * .28, radius = h * .095;
  const halo = ctx.createRadialGradient(moonX, moonY, radius, moonX, moonY, radius * 3);
  halo.addColorStop(0, "#f8d49830"); halo.addColorStop(1, "#f8d49800");
  ctx.fillStyle = halo; ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = "#f1d6a6";
  ctx.beginPath(); ctx.arc(moonX, moonY, radius, 0, 2 * Math.PI); ctx.fill();
  for(let layer=0;layer<3;layer++) {
    ctx.beginPath(); ctx.moveTo(0,h);
    for(let x=0;x<=w+3;x+=3) {
      const t=x/w;
      const ridge=Math.abs(Math.sin(t*12+layer*2.3)+.36*Math.sin(t*32+layer)+.15*Math.sin(t*71));
      ctx.lineTo(x,horizon+h*(layer*.064-.13*ridge));
    }
    ctx.lineTo(w,h);ctx.closePath();ctx.fillStyle=["#47465f","#303950","#1c2b40"][layer];ctx.fill();
  }
  const center = t => vanishing + w*(.11*Math.sin(t*4.8)*t-.23*t*t);
  const width = t => 1+w*.27*t*t;
  const floor = horizon+h*.11;
  const y = t => floor+(h-floor)*t;
  function stroke(points,color,size) {
    ctx.beginPath();
    points.forEach(([px,py],i)=>i?ctx.lineTo(px,py):ctx.moveTo(px,py));
    ctx.strokeStyle=color;ctx.lineWidth=size;ctx.stroke();
  }
  const times=Array.from({length:101},(_,i)=>i/100);
  for(let k=1;k<20;k++) {
    for(const side of [-1,1]) stroke(times.map(t=>[center(t)+side*(width(t)*(1+k*.29)+k*2),y(t)]),"#354959",.65);
  }
  const left=times.map(t=>[center(t)-width(t),y(t)]);
  const right=times.map(t=>[center(t)+width(t),y(t)]);
  ctx.beginPath(); [...left,...right.slice().reverse()].forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));
  ctx.closePath();ctx.fillStyle="#182335";ctx.fill();
  stroke(left,"#b6a179",1.4);stroke(right,"#b6a179",1.4);
  for(let t=.06;t<1;t=t*1.27+.025) {
    const end=Math.min(1,t+.055*t+.016);
    stroke([[center(t),y(t)],[center(end),y(end)]],"#ecc579",.6+3*t*t);
  }
}
new ResizeObserver(draw).observe(canvas);
