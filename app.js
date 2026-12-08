/* ============================================================
   DATA: every number pulled from the paper's TikZ / data files
   ============================================================ */
const RES = [48, 64, 80, 96, 112];

// Total params incl. actor+critic heads (images/cover_network_params.tex)
const PARAMS = {
  impala: {
    2: [982928, 1441680, 2031504, 2752400, 3604368],
    3: [1762512, 2450640, 3335376, 4416720, 5694672],
    4: [2735632, 3653136, 4832784, 6274576, 7978512]
  },
  impoola: {
    2: [409488, 409488, 409488, 409488, 409488],
    3: [902352, 902352, 902352, 902352, 902352],
    4: [1588752, 1588752, 1588752, 1588752, 1588752]
  }
};
// Aggregate test IQM, 16 games (images/scaling_performance.tex + cover_combined.tex)
const SCORE = {
  impala: { 2:[.44,.49,.49,.49,.48], 3:[.47,.51,.52,.52,.50], 4:[.48,.52,.527,.52,.51] },
  impoola:{ 2:[.47,.57,.62,.65,.66], 3:[.49,.58,.65,.66,.66], 4:[.50,.60,.64,.67,.674] }
};
// Starpilot pushed to 256², hard generalization, Impoola tau=2
// (images/scores/hd_hard/tau2/higher_res/scaling_trend_higher_res.tex)
const STAR_RES = [64,96,128,160,192,224,256];
const STARPILOT = {
  test:  { v:[.25,.46,.56,.64,.71,.74,.73], e:[.03,.06,.07,.055,.035,.04,.065] },
  train: { v:[.28,.47,.58,.64,.71,.76,.73], e:[.02,.055,.08,.05,.025,.04,.06] }
};
// Per-game Impoola gain 64->112 (tau=2 test, scores/hd/tau2/testing.md), sorted desc
const GAME_GAIN = [
  ["starpilot",.23],["maze",.23],["leaper",.17],["heist",.11],
  ["bigfish",.10],["dodgeball",.07],["caveflyer",.07],["bossfight",.06],
  ["climber",.06],["ninja",.05],["miner",.04],["fruitbot",.03],
  ["jumper",.01],["coinrun",.00],["chaser",-.01],["plunder",-.05]
];

const GAMES = {
  starpilot:"the ego aircraft and its projectiles shrink to a few pixels",
  bigfish:"the tiny green ego fish is almost impossible to orient",
  dodgeball:"incoming balls blur into the noisy floor",
  maze:"distant corridors and the goal smear together",
  heist:"keys and locks lose their distinct colors"
};
const CAPTIONS = {
  48:  g => `48²: below the standard resolution — ${g}.`,
  64:  () => `64²: the standard Procgen resolution.`,
  80:  () => `80²: more spatial detail; small objects begin to resolve.`,
  96:  () => `96²: most fine detail is recovered.`,
  112: () => `112²: highest resolution in the main experiments.`
};
const fmtM = n => (n/1e6).toFixed(n<1e6?2:1).replace(/\.0$/,'') + "M";
const asset = p => (window.ASSETS && window.ASSETS[p]) || p;   // data-URI lookup in standalone build
const COL = { impala:"#ff9a1f", impoola:"#3d7bff", cyan:"#22e3ff", yellow:"#ffe14d", red:"#ff4d6d", dim:"#8a90c8" };

/* ============================================================
   SVG CHART TOOLKIT (arcade style)
   ============================================================ */
const NS = "http://www.w3.org/2000/svg";
function el(tag, attrs, kids){
  const e = document.createElementNS(NS, tag);
  for(const k in (attrs||{})) e.setAttribute(k, attrs[k]);
  (kids||[]).forEach(c => e.appendChild(c));
  return e;
}
function txt(tag, attrs, s){ const e = el(tag, attrs); e.textContent = s; return e; }

// marker shapes: 'o' circle, 'sq' square, 'di' diamond (shape encodes network width tau)
function marker(shape, cx, cy, color, r, cls){
  r = r||4;
  const a = {fill:"#0a0e28", stroke:color, "stroke-width":2}; if(cls) a.class=cls;
  if(shape==='sq') return el("rect", {...a, x:cx-r, y:cy-r, width:2*r, height:2*r, rx:1});
  if(shape==='di') return el("polygon", {...a, points:`${cx},${cy-r-0.5} ${cx+r+0.5},${cy} ${cx},${cy+r+0.5} ${cx-r-0.5},${cy}`});
  return el("circle", {...a, cx, cy, r});
}

function glowDefs(id){
  const f = el("filter",{id:id,x:"-30%",y:"-30%",width:"160%",height:"160%"});
  f.appendChild(el("feGaussianBlur",{stdDeviation:"2.4",result:"b"}));
  const m = el("feMerge"); m.appendChild(el("feMergeNode",{in:"b"})); m.appendChild(el("feMergeNode",{in:"SourceGraphic"}));
  f.appendChild(m); const d = el("defs"); d.appendChild(f); return d;
}

function lineChart(hostId, cfg){
  const host = document.getElementById(hostId); if(!host) return;
  const W=470,H=240,padL=46,padR=14,padT=14,padB=36;
  const {series, yMin, yMax, yTicks, xLabels, yLabel, fmtY, fmtVal} = cfg;
  const iw=W-padL-padR, ih=H-padB-padT;
  const X = i => padL + i*iw/(xLabels.length-1);
  const Y = v => (padT+ih) - (v-yMin)/(yMax-yMin)*ih;
  const svg = el("svg",{viewBox:`0 0 ${W} ${H}`,role:"img"});
  svg.appendChild(glowDefs(hostId+"_g"));
  // grid + y ticks
  yTicks.forEach(t=>{
    svg.appendChild(el("line",{class:"grid-ln",x1:padL,y1:Y(t),x2:W-padR,y2:Y(t)}));
    svg.appendChild(txt("text",{class:"ax-tick","text-anchor":"end",x:padL-7,y:Y(t)+4}, fmtY?fmtY(t):t));
  });
  // axes
  svg.appendChild(el("line",{class:"axis-ln",x1:padL,y1:padT,x2:padL,y2:padT+ih}));
  svg.appendChild(el("line",{class:"axis-ln",x1:padL,y1:padT+ih,x2:W-padR,y2:padT+ih}));
  // x labels
  xLabels.forEach((lb,i)=> svg.appendChild(txt("text",{class:"ax-tick","text-anchor":"middle",x:X(i),y:padT+ih+18}, lb)));
  svg.appendChild(txt("text",{class:"ax-label","text-anchor":"middle",x:(padL+W-padR)/2,y:H-4},"INPUT RESOLUTION"));
  if(yLabel) svg.appendChild(txt("text",{class:"ax-label","text-anchor":"middle",x:12,y:padT+ih/2,transform:`rotate(-90 12 ${padT+ih/2})`}, yLabel));
  // series
  series.forEach(s=>{
    if(s.band){
      const top=s.data.map((v,i)=>`${X(i)},${Y(v+s.band[i])}`);
      const bot=s.data.map((v,i)=>`${X(i)},${Y(v-s.band[i])}`).reverse();
      svg.appendChild(el("polygon",{points:top.concat(bot).join(" "),fill:s.color,"fill-opacity":".13",stroke:"none"}));
    }
    const pts=s.data.map((v,i)=>`${X(i)},${Y(v)}`).join(" ");
    svg.appendChild(el("polyline",{points:pts,fill:"none",stroke:s.color,"stroke-width":s.w||2.6,
      "stroke-dasharray":s.dash||"", "stroke-opacity":s.op||1, filter:`url(#${hostId}_g)`,
      "stroke-linejoin":"round","stroke-linecap":"round"}));
    s.data.forEach((v,i)=>{
      const g=el("g");
      g.appendChild(txt("title",{}, `${s.name} @ ${xLabels[i]}: ${fmtVal?fmtVal(v):v}`));
      g.appendChild(marker(s.mark, X(i), Y(v), s.color, 4, "dot"));
      svg.appendChild(g);
    });
  });
  // legend: centered BELOW the plot so it never overlaps the curves
  const legItems=series.filter(s=>s.legend!==false);
  const SW=20, GAP=8, PAD=28, CH=8.6;   // swatch, text-gap, inter-item pad, char width (Press Start 2P is wide)
  const itemW=s=>SW+GAP+s.name.length*CH+PAD;
  const rows=[[]]; let rw=0;
  legItems.forEach(s=>{const w=itemW(s); if(rw+w>W-8 && rows[rows.length-1].length){rows.push([]); rw=0;} rows[rows.length-1].push(s); rw+=w;});
  const legY0=H+14;
  rows.forEach((rowArr,ri)=>{
    const total=rowArr.reduce((a,s)=>a+itemW(s),0);
    let x=(W-total)/2; const y=legY0+ri*18;
    rowArr.forEach(s=>{
      svg.appendChild(el("line",{x1:x,y1:y,x2:x+SW,y2:y,stroke:s.color,"stroke-width":3,"stroke-dasharray":s.dash||"","stroke-opacity":s.op||1}));
      svg.appendChild(marker(s.mark, x+SW/2, y, s.color, 3.4));
      svg.appendChild(txt("text",{class:"clegend",x:x+SW+GAP,y:y+3.5,fill:s.color}, s.name));
      x+=itemW(s);
    });
  });
  svg.setAttribute("viewBox",`0 0 ${W} ${H+rows.length*18+16}`);
  host.innerHTML=""; host.appendChild(svg);
}

function barChart(hostId, cfg){
  const host=document.getElementById(hostId); if(!host) return;
  const {items, xMin, xMax, xTicks} = cfg;
  const rowH=12, padL=78, padR=16, padT=6, padB=24;
  const W=470, H=padT+padB+items.length*rowH;
  const iw=W-padL-padR;
  const X = v => padL + (v-xMin)/(xMax-xMin)*iw;
  const svg=el("svg",{viewBox:`0 0 ${W} ${H}`,role:"img"});
  svg.appendChild(glowDefs(hostId+"_g"));
  // zero + grid
  xTicks.forEach(t=>{
    svg.appendChild(el("line",{class:"grid-ln",x1:X(t),y1:padT,x2:X(t),y2:H-padB,
      "stroke":t===0?"#3a4488":"#1c2450","stroke-width":t===0?1.5:1}));
    svg.appendChild(txt("text",{class:"ax-tick","text-anchor":"middle",x:X(t),y:H-padB+16}, (t>0?"+":"")+t.toFixed(2)));
  });
  items.forEach((it,i)=>{
    const y=padT+i*rowH, cy=y+rowH/2;
    const pos=it.value>=0, col=pos?COL.impoola:COL.red;
    const x0=X(0), x1=X(it.value);
    const g=el("g");
    g.appendChild(txt("title",{},`${it.label}: ${it.value>=0?"+":""}${it.value.toFixed(2)}`));
    g.appendChild(el("rect",{class:"cbar",x:Math.min(x0,x1),y:y+2.5,width:Math.abs(x1-x0)||1,height:rowH-6,
      rx:2,fill:col,"fill-opacity":it.hi?.95:.7,filter:it.hi?`url(#${hostId}_g)`:""}));
    g.appendChild(txt("text",{class:"ax-tick","text-anchor":"end",x:padL-8,y:cy+4,fill:it.hi?COL.yellow:COL.dim}, it.label));
    svg.appendChild(g);
  });
  host.innerHTML=""; host.appendChild(svg);
}

/* ============================================================
   RENDER THE FOUR CHARTS
   ============================================================ */
function drawCharts(){
  const xl = RES.map(r=>String(r));
  // 1) Starpilot pushed to 256 (appendix)
  lineChart("chart_starpilot",{
    yMin:0.2,yMax:0.8,yTicks:[0.2,0.4,0.6,0.8],xLabels:STAR_RES.map(String),yLabel:"IQM",
    fmtY:t=>t.toFixed(1),fmtVal:v=>v.toFixed(2),
    series:[
      {name:"Impoola Test",color:COL.impoola,w:2.8,data:STARPILOT.test.v,band:STARPILOT.test.e},
      {name:"Impoola Train",color:COL.cyan,dash:"3 3",w:2,op:.85,data:STARPILOT.train.v}
    ]
  });
  // 2) Aggregate IQM (all 6): shape = width (o/sq/di), color = architecture
  lineChart("chart_agg",{
    yMin:0.42,yMax:0.70,yTicks:[0.45,0.50,0.55,0.60,0.65,0.70],xLabels:xl,yLabel:"IQM",
    fmtY:t=>t.toFixed(2),fmtVal:v=>v.toFixed(2),
    series:[
      {name:"Impala τ2",color:COL.impala,dash:"5 4",mark:"o", w:2.2,data:SCORE.impala[2]},
      {name:"Impala τ3",color:COL.impala,dash:"5 4",mark:"sq",w:2.2,data:SCORE.impala[3]},
      {name:"Impala τ4",color:COL.impala,dash:"5 4",mark:"di",w:2.2,data:SCORE.impala[4]},
      {name:"Impoola τ2",color:COL.impoola,mark:"o", w:2.4,data:SCORE.impoola[2]},
      {name:"Impoola τ3",color:COL.impoola,mark:"sq",w:2.4,data:SCORE.impoola[3]},
      {name:"Impoola τ4",color:COL.impoola,mark:"di",w:2.4,data:SCORE.impoola[4]}
    ]
  });
  // 3) Params (all 6): shape = width, color = architecture
  lineChart("chart_params",{
    yMin:0,yMax:8200000,yTicks:[0,2000000,4000000,6000000,8000000],xLabels:xl,yLabel:"PARAMS",
    fmtY:t=>t===0?"0":(t/1e6)+"M",fmtVal:fmtM,
    series:[
      {name:"Impala τ2",color:COL.impala,dash:"5 4",mark:"o", w:2.2,data:PARAMS.impala[2]},
      {name:"Impala τ3",color:COL.impala,dash:"5 4",mark:"sq",w:2.2,data:PARAMS.impala[3]},
      {name:"Impala τ4",color:COL.impala,dash:"5 4",mark:"di",w:2.2,data:PARAMS.impala[4]},
      {name:"Impoola τ2",color:COL.impoola,mark:"o", w:2.4,data:PARAMS.impoola[2]},
      {name:"Impoola τ3",color:COL.impoola,mark:"sq",w:2.4,data:PARAMS.impoola[3]},
      {name:"Impoola τ4",color:COL.impoola,mark:"di",w:2.4,data:PARAMS.impoola[4]}
    ]
  });
  // 4) Per-game gain bars
  const items = GAME_GAIN.map(([g,v])=>({label:g.toUpperCase(),value:v,hi:["starpilot","maze","heist"].includes(g)}));
  barChart("chart_games",{items, xMin:-0.08, xMax:0.25, xTicks:[0,0.1,0.2]});
}

/* ============================================================
   RESOLUTION DIAL
   ============================================================ */
let curResIdx=1, curGame="starpilot", curW=2;
const $=id=>document.getElementById(id);
const dialImg=$("dialImg"), resTag=$("resTag"), gameTag=$("gameTag"), dialCap=$("dialCap");
const impalaBar=$("impalaBar"), impoolaBar=$("impoolaBar"), impalaP=$("impalaP"),
      impoolaP=$("impoolaP"), impalaS=$("impalaS"), impoolaS=$("impoolaS"), impalaTag=$("impalaTag");
const PMAX=8000000;

function renderDial(){
  const r=RES[curResIdx];
  dialImg.style.opacity=0;
  const src=asset(`static/frames/${curGame}_${r}.png`);
  const pre=new Image(); pre.onload=()=>{dialImg.src=src; dialImg.style.opacity=1;}; pre.src=src;
  resTag.textContent=r+"²"; gameTag.textContent=curGame.toUpperCase();
  dialCap.textContent=CAPTIONS[r](GAMES[curGame]);
  const ip=PARAMS.impala[curW][curResIdx], op=PARAMS.impoola[curW][curResIdx];
  impalaBar.style.width=Math.max(6,ip/PMAX*100)+"%";
  impoolaBar.style.width=Math.max(6,op/PMAX*100)+"%";
  impalaP.textContent=fmtM(ip); impoolaP.textContent=fmtM(op);
  impalaS.textContent=SCORE.impala[curW][curResIdx].toFixed(2);
  impoolaS.textContent=SCORE.impoola[curW][curResIdx].toFixed(2);
  const growth=ip/PARAMS.impala[curW][0];
  impalaTag.textContent=growth>2.2?"BLOATED":growth>1.5?"GROWING":"FLATTEN";
  document.querySelectorAll('#ticks span').forEach(s=>s.classList.toggle('on',+s.dataset.i===curResIdx));
}
const slider=$("resSlider");
slider.addEventListener('input',e=>{curResIdx=+e.target.value; renderDial();});
document.querySelectorAll('#ticks span').forEach(s=>s.addEventListener('click',()=>{curResIdx=+s.dataset.i; slider.value=curResIdx; renderDial();}));
document.querySelectorAll('#gameSeg button').forEach(b=>b.addEventListener('click',()=>{
  document.querySelectorAll('#gameSeg button').forEach(x=>x.classList.remove('on')); b.classList.add('on'); curGame=b.dataset.g; renderDial();}));
document.querySelectorAll('#widthSeg button').forEach(b=>b.addEventListener('click',()=>{
  document.querySelectorAll('#widthSeg button').forEach(x=>x.classList.remove('on')); b.classList.add('on'); curW=+b.dataset.w; renderDial();}));
renderDial();
drawCharts();

/* ============================================================
   AGENT VISION TOGGLE
   ============================================================ */
document.querySelectorAll('.vtoggle').forEach(tg=>{
  const arch=tg.dataset.arch;
  tg.querySelectorAll('button').forEach(b=>b.addEventListener('click',()=>{
    tg.querySelectorAll('button').forEach(x=>x.classList.remove('on')); b.classList.add('on');
    const r=b.dataset.r;
    $(arch+'_orig').src=asset(`static/frames/sal_${arch}_${r}_orig.png`);
    $(arch+'_policy').src=asset(`static/frames/sal_${arch}_${r}_policy.png`);
  }));
});

/* ============================================================
   BIBTEX COPY
   ============================================================ */
function copyBib(btn, id="bib"){
  navigator.clipboard.writeText($(id).innerText)
    .then(()=>{const t=btn.textContent; btn.textContent="COPIED!"; setTimeout(()=>btn.textContent=t,1500);});
}
window.copyBib=copyBib;

/* ============================================================
   FIXED TOP BAR: reveal after hero + active-section highlight
   ============================================================ */
(function(){
  const bar=document.getElementById('topbar'); if(!bar) return;
  const links=[...bar.querySelectorAll('a.navlink')];
  const map={}; links.forEach(a=>map[a.getAttribute('href').slice(1)]=a);
  const onScroll=()=>document.body.classList.toggle('scrolled', scrollY > innerHeight*0.72);
  addEventListener('scroll', onScroll, {passive:true}); onScroll();
  // nav clicks: center the target section's content in the visible area (below the bar)
  const BAR=48;
  links.forEach(a=>a.addEventListener('click',e=>{
    const sec=document.getElementById(a.getAttribute('href').slice(1));
    if(!sec) return; e.preventDefault();
    const wrap=sec.querySelector('.wrap')||sec;
    const r=wrap.getBoundingClientRect();
    const absCenter=r.top+scrollY+r.height/2;
    const visibleCenter=BAR+(innerHeight-BAR)/2;
    window.scrollTo({top:Math.max(0,absCenter-visibleCenter), behavior:'smooth'});
    history.replaceState(null,'',a.getAttribute('href'));
  }));
  const obs=new IntersectionObserver(entries=>{
    entries.forEach(e=>{ if(e.isIntersecting){
      links.forEach(l=>l.classList.remove('active'));
      if(map[e.target.id]) map[e.target.id].classList.add('active');
    }});
  }, {rootMargin:'-45% 0px -50% 0px', threshold:0});
  Object.keys(map).forEach(id=>{const el=document.getElementById(id); if(el) obs.observe(el);});
})();

/* ============================================================
   STARFIELD
   ============================================================ */
(function(){
  const c=$("stars"), x=c.getContext('2d'); let W,H,stars;
  function init(){ W=c.width=innerWidth; H=c.height=innerHeight;
    stars=Array.from({length:Math.min(160,(W*H)/9000)},()=>({x:Math.random()*W,y:Math.random()*H,z:Math.random()*1.4+.2,s:Math.random()*1.6+.3}));}
  function loop(){ x.clearRect(0,0,W,H);
    for(const st of stars){ st.x-=st.z*0.35; if(st.x<0){st.x=W; st.y=Math.random()*H;}
      x.globalAlpha=.3+st.z*.5; x.fillStyle=st.z>1.1?'#7fe9ff':'#aab4ff'; x.fillRect(st.x,st.y,st.s,st.s);}
    requestAnimationFrame(loop);}
  addEventListener('resize',init); init(); loop();
})();
