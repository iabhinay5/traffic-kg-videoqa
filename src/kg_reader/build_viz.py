"""
build_viz -- offline viewer: one clip, all representations side by side (2026-11-16).

Left: the clip as frames (5 fps) with the detector boxes, object ids, image zone lines and the traffic-light state
drawn on (R0 = what perception sees). Right: one tab per representation R1-R9; lines that refer to the current
time light up while the clip plays (R8: the current second's column). Below: the clip's questions + answers.

  python build_viz.py --clip Set_28__clip_000
  -> $KG_DATA/outputs/viz/<clip>/index.html  (open in a browser; no internet needed)
"""

import argparse
import html
import json
from pathlib import Path

import cv2
import numpy as np

import replab as RL
from scene_state import shift_to_ref
import paths

FPS_OUT = 5
W_OUT = 960
REPS = [
    ("R1_current_graph", "R1 old graph", "Our original graph: every node attribute and edge as a triple."),
    ("R2_layered", "R2 layered", "Anwar idea 1: STATIC / SPATIAL snapshots / TEMPORAL per object / CONTEXT (light states)."),
    ("R3_frame_diff", "R3 frame changes", "Anwar idea 2: snapshots every second, only WHAT CHANGED between them is written."),
    ("R4_tables", "R4 tables", "Relational style: one row per object, one row per traffic light."),
    ("R5_narrative", "R5 narrative", "Plain-language story in time order."),
    ("R6_event_graph", "R6 event graph", "Events and states as time intervals + formal (Allen) time relations."),
    ("R7_snapshots", "R7 snapshots only", "Positions every second, nothing derived (spatial only, no change layer)."),
    ("R8_grid", "R8 grid", "Symbolic timeline: one zone code per object per second; one light row."),
    ("R9_json", "R9 JSON", "Structured machine-readable storage of the layered facts."),
    ("R10_neo4j", "R10 Neo4j graph", "Property graph (Neo4j model): nodes = clip, location, scene objects, vehicles, "
     "zones, lights, light states; relationships carry times. Lit up = true at the current moment. The Cypher script "
     "below loads the same graph into Neo4j."),
]
KG_DESC = ("The single stored KG of this clip (kg.json). Every text format R2-R10 is printed from this one file. "
           "Left: static facts of the place; middle: clip, traffic lights with their state timeline, image zones; "
           "right: objects. The slider moves time: orange lines are true now (where each object is, events, which "
           "light state is on); objects not in view are faded. Click a node for everything stored about it.")
VIS = Path(__file__).parent / "vendor" / "vis-network-9.1.9.min.js"     # inlined: the page works offline
COLS = {"red": (60, 60, 255), "amber": (0, 190, 255), "green": (80, 220, 80), "dark": (160, 160, 160)}


def render_frames(rec, geo, video, states, cam, out):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W, H = rec["width"], rec["height"]
    s = W_OUT / W
    T = RL.tracks_of(rec)
    sig_p = Path(__file__).parent / "signal_dets" / f"{cam}.json"
    heads, ref = [], None
    if sig_p.exists():
        d = json.load(open(sig_p))
        heads = [h for h in d["heads"] if h.get("use", True)]
        ref = cv2.imread(str(sig_p.with_name(d["ref"])), cv2.IMREAD_GRAYSCALE)
    # zoom window: the region where objects and lights are (union of all boxes, with a margin, 16:9)
    allb = [tr["box"] * [W, H, W, H] for tr in T.values()] + [np.array([h["box"]], float) for h in heads]
    allb = np.vstack(allb) if allb else np.array([[0, 0, W, H]], float)
    zx1, zy1 = np.percentile(allb[:, 0], 2), np.percentile(allb[:, 1], 2)
    zx2, zy2 = np.percentile(allb[:, 2], 98), np.percentile(allb[:, 3], 98)
    cx, cy = (zx1 + zx2) / 2, (zy1 + zy2) / 2
    zw = max(zx2 - zx1 + 160, (zy2 - zy1 + 120) * 16 / 9, 480)
    zw = min(zw, W)
    zh = zw * 9 / 16
    zx1 = int(np.clip(cx - zw / 2, 0, W - zw))
    zy1 = int(np.clip(cy - zh / 2, 0, H - zh))
    zone = (zx1, zy1, int(zx1 + zw), int(zy1 + zh))
    n = 0
    for k, t in enumerate(np.arange(0, float(rec.get("duration", 10)), 1 / FPS_OUT)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, f = cap.read()
        if not ok:
            break
        zx1, zy1, zx2, zy2 = zone
        dx, dy = shift_to_ref(f, ref) if (heads and ref is not None) else (0, 0)
        objs = []                                                    # (x1, y1, x2, y2, label, colour)
        for tid, tr in T.items():
            i = int(np.argmin(np.abs(tr["t"] - t)))
            if abs(tr["t"][i] - t) <= 0.15:
                objs.append((*(tr["box"][i] * [W, H, W, H]), f"#{tid} {tr['type']}", (0, 255, 255)))
        for h in heads:
            st = next((r["state"] for x in states if x["name"] == h["name"] for r in x["timeline"]
                       if r["from"] <= t < r["to"]), "dark")
            b = np.array(h["box"], float) + [dx - 4, dy - 4, dx + 4, dy + 4]
            objs.append((*b, f"{h['name']}: {st}", COLS.get(st, (200, 200, 200))))

        def draw(canvas, ox, oy, sc, font):
            """boxes and labels drawn at the output scale, so labels stay small and readable"""
            h_, w_ = canvas.shape[:2]
            for name, lo, hi in geo["depth"][1:]:
                y = int((lo * H - oy) * sc)
                if 0 <= y < h_:
                    cv2.line(canvas, (0, y), (w_, y), (255, 200, 0), 1)
                    cv2.putText(canvas, f"{name} below", (6, y - 4), cv2.FONT_HERSHEY_SIMPLEX, font, (255, 200, 0), 1)
            for name, lo, hi in geo["lateral"][1:]:
                x = int((lo * W - ox) * sc)
                if 0 <= x < w_:
                    cv2.line(canvas, (x, int(max(0, (0.55 * H - oy) * sc))), (x, h_), (255, 120, 255), 1)
            for x1, y1, x2, y2, lab, c in objs:
                p1 = (int((x1 - ox) * sc), int((y1 - oy) * sc))
                p2 = (int((x2 - ox) * sc), int((y2 - oy) * sc))
                cv2.rectangle(canvas, p1, p2, c, 2)
                cv2.putText(canvas, lab, (p1[0], max(10, p1[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, font, c, 1)
            return canvas

        zs = W_OUT / (zx2 - zx1)
        zoom = draw(cv2.resize(f[zy1:zy2, zx1:zx2], (W_OUT, int((zy2 - zy1) * zs))), zx1, zy1, zs, 0.42)
        cv2.imwrite(str(out / "frames" / f"z{k:03d}.jpg"), zoom, [cv2.IMWRITE_JPEG_QUALITY, 80])
        img = draw(cv2.resize(f, None, fx=s, fy=s), 0, 0, s, 0.35)
        cv2.rectangle(img, (int(zx1 * s), int(zy1 * s)), (int(zx2 * s), int(zy2 * s)), (255, 255, 255), 1)
        cv2.rectangle(img, (0, 0), (110, 30), (0, 0, 0), -1)
        cv2.putText(img, f"t={t:.1f}s", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imwrite(str(out / "frames" / f"{k:03d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        n += 1
    cap.release()
    return n


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>KG viewer</title>
<script>__VIS__</script>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1f2933;--muted:#616e7c;--line:#d9dee5;--hi:#fff1b8;--acc:#1d4e89}
@media (prefers-color-scheme:dark){:root{--bg:#14171c;--card:#1d2128;--ink:#e4e7eb;--muted:#9aa5b1;--line:#2f3540;--hi:#4a3f12;--acc:#7fb0f0}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,sans-serif}
header{padding:12px 16px;border-bottom:1px solid var(--line)}h1{font-size:18px;margin:0}header p{margin:4px 0 0;color:var(--muted)}
main{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:14px;padding:14px 16px}
@media (max-width:1000px){main{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px}
#frame{width:100%;border-radius:6px;display:block}.ctl{display:flex;gap:8px;align-items:center;margin-top:8px}
.ctl input{flex:1}button{background:var(--acc);color:#fff;border:0;border-radius:6px;padding:6px 12px;cursor:pointer}
.tabs{display:flex;flex-wrap:wrap;gap:4px;margin-bottom:8px}.tab{background:transparent;color:var(--ink);border:1px solid var(--line)}
.tab.on{background:var(--acc);color:#fff;border-color:var(--acc)}.desc{color:var(--muted);margin:0 0 6px}
pre{margin:0;max-height:62vh;overflow:auto;font:12px/1.5 ui-monospace,Consolas,monospace;white-space:pre-wrap}
pre span{display:block;border-radius:3px;padding:0 3px}pre span.now{background:var(--hi)}
table.grid{border-collapse:collapse;font:12px ui-monospace,Consolas,monospace}table.grid td{padding:1px 4px;text-align:center}
table.grid td.lab{text-align:left;white-space:nowrap}table.grid td.now{background:var(--hi)}
.qa{grid-column:1/-1}.qa li{margin:3px 0}.qa .a{color:var(--muted)}.meta{color:var(--muted);font-size:12px}
main.kg{grid-template-columns:minmax(0,0.7fr) minmax(0,1.5fr)}@media (max-width:1000px){main.kg{grid-template-columns:1fr}}
#kgnet{height:640px;border:1px solid var(--line);border-radius:6px}.kgbar{display:flex;gap:14px;align-items:center;margin:6px 0;flex-wrap:wrap;font-size:12px;color:var(--muted)}
.kgbar i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:4px;vertical-align:middle}
#kginfo{margin-top:8px;font-size:12px;max-height:30vh;overflow:auto}#kginfo table{border-collapse:collapse;width:100%}
#kginfo td{border-top:1px solid var(--line);padding:2px 6px;vertical-align:top}#kginfo td:first-child{color:var(--muted);white-space:nowrap;width:1%}
</style></head><body>
<header><h1>KG viewer: __CLIP__</h1>
<p>Left: what the detector sees (boxes, ids, zone lines, traffic-light state). Right: the stored KG of the clip, and the text formats printed from it; what is true at the current moment lights up.</p></header>
<main>
<section class="card"><img id="frame" alt="clip frame"><img id="zoom" alt="zoomed view" style="width:100%;border-radius:6px;margin-top:6px"><div class="ctl"><button id="play">Play</button>
<input id="slider" type="range" min="0" max="__N__" value="0"><span id="time">0.0 s</span></div>
<p class="meta">Lower picture: zoom of the white rectangle. R0 legend: yellow boxes = detected objects (#id type); blue lines = image zones (background / midground / foreground); coloured boxes = traffic lights with their state.</p></section>
<section class="card"><div class="tabs" id="tabs"></div><p class="desc" id="desc"></p><div id="view"></div><p class="meta" id="size"></p></section>
<section class="card qa"><b>Questions on this clip (dataset answers)</b><ul>__QA__</ul></section>
</main>
<script>
const REPS=__REPS__, N=__N__, FPS=__FPS__, GRAPH=__GRAPH__, KG=__KG__;
let net=null, nodesDS=null, edgesDS=null;
// ── KG tab: the single stored KG (kg.json), fixed layout by layer, driven by the time slider ──
const KCOL={Clip:'#1d4e89',Location:'#5b6b7c',SceneObject:'#8a9aa9',Weather:'#4dabf7',ClipFact:'#a5b4c4',Zone:'#c9a227',
  Vehicle:'#2b8a3e',Person:'#c2255c',Aircraft:'#0c8599',TrafficLight:'#7048e8',LightState:'#adb5bd'};
let kgN=null,kgE=null,kgNet=null,kgAll=false;
const KN={}; KG.nodes.forEach(n=>KN[n.id]=n);
const short=(s,k)=>s.length>k?s.slice(0,k-1)+'…':s;
function kgLabel(n){const p=n.props;
  if(['Vehicle','Person','Aircraft'].includes(n.label)) return '#'+p.id+' '+p.type+(p.colour?'\n('+p.colour+')':'');
  if(n.label==='LightState') return p.colour+'\n'+p.from_s+'–'+p.to_s+' s';
  if(n.label==='Clip') return 'CLIP\n'+Math.round(p.duration_s)+' s, '+p.lighting;
  if(n.label==='Location') return 'LOCATION';
  if(n.label==='Zone') return p.name.toUpperCase();
  if(n.label==='SceneObject') return short(p.kind,22);
  if(n.label==='Weather') return 'weather / sky';
  if(p.text) return short(p.text.split(':')[0],22);
  return p.name||n.label;}
function kgLayout(){ // x/y per node: static | clip+lights | zones | objects
  const pos={}, stat=KG.nodes.filter(n=>['SceneObject','Weather','ClipFact'].includes(n.label)).sort((a,b)=>a.props.order-b.props.order);
  const half=Math.ceil(stat.length/2); stat.forEach((n,i)=>pos[n.id]={x:i<half?-930:-770,y:-330+(i%half)*48});
  pos.clip={x:-540,y:-200}; pos.loc={x:-540,y:-330};
  const ZY={sky:-300,background:-150,midground:0,foreground:150};
  KG.nodes.filter(n=>n.label==='Zone').forEach(n=>pos[n.id]={x:-230,y:ZY[n.props.name]??250});
  KG.nodes.filter(n=>n.label==='TrafficLight').forEach((n,i)=>{const y=0+i*170; pos[n.id]={x:-540,y};
    KG.rels.filter(r=>r.from===n.id&&r.type==='HAS_STATE').forEach((r,j)=>pos[r.to]={x:-610+j*140,y:y+75});});
  const objs=KG.nodes.filter(n=>['Vehicle','Person','Aircraft'].includes(n.label)).sort((a,b)=>a.props.seen_from-b.props.seen_from);
  const per=Math.max(8,Math.ceil(objs.length/2)); objs.forEach((n,i)=>pos[n.id]={x:i<per?60:250,y:-330+(i%per)*(680/per)});
  return pos;}
function drawKG(div){
  if(typeof vis==='undefined'){div.textContent='(vis-network library missing)';return;}
  const pos=kgLayout();
  kgN=new vis.DataSet(KG.nodes.map(n=>{const p=pos[n.id]||{x:0,y:400}, pp=n.props; const box=['SceneObject','Weather','ClipFact','Zone','Clip','Location'].includes(n.label);
    return {id:n.id,label:kgLabel(n),x:p.x,y:p.y,shape:box?'box':'dot',size:n.label==='LightState'?9:12,
      color:{background:KCOL[n.label]||'#999',border:KCOL[n.label]||'#999'},
      title:pp.text||kgLabel(n).split(String.fromCharCode(10)).join(' '),font:{size:box?13:13,color:box?'#fff':getComputedStyle(document.body).color,face:'system-ui'},
      widthConstraint:n.label==='Zone'?{minimum:120}:undefined,margin:6};}));
  kgE=new vis.DataSet(KG.rels.map((r,i)=>({id:i,from:r.from,to:r.to,arrows:'to',smooth:{type:'curvedCW',roundness:0.08},
    color:{color:'#8a94a2'},width:1,font:{size:10,align:'middle',strokeWidth:3,strokeColor:getComputedStyle(document.body).backgroundColor,color:'#8a94a2'}})));
  kgNet=new vis.Network(div,{nodes:kgN,edges:kgE},{physics:false,interaction:{hover:true,dragNodes:true,zoomView:true},layout:{randomSeed:1}});
  kgNet.on('click',e=>{ if(e.nodes.length) kgInfo(e.nodes[0]); else if(e.edges.length) kgInfoEdge(e.edges[0]); });
  kgNet.once('afterDrawing',()=>kgNet.fit());
  kgTime(idx/FPS); kgInfo(null);
}
function relLabel(r){const p=r.props; if(r.type==='AT') return 'AT ('+p.lane+')';
  if(p.t!==undefined) return r.type+' '+p.t+' s'; if(p.from!==undefined) return r.type+' '+p.from+'–'+p.to+' s'; return r.type;}
function kgTime(t){
  if(!kgE) return; const snap=Math.min(Math.round(t),Math.max(...KG.rels.filter(r=>r.type==='AT').map(r=>r.props.t),0));
  const active=new Set();
  kgE.update(KG.rels.map((r,i)=>{const p=r.props; let show=true, on=false;
    if(r.type==='AT'){show=kgAll||p.t===snap; on=p.t===snap;}
    else if(r.type==='CONTAINS'){show=kgAll;}
    else if(['FIRST_SEEN_IN','ENTERS','LEAVES_VIEW_FROM'].includes(r.type)){on=Math.abs(t-p.t)<=0.6; show=kgAll||on;}
    else if(r.type==='IN_FRONT_OF'){on=t>=p.from&&t<p.to; show=kgAll||on;}
    else if(r.type==='HAS_STATE'){on=t>=p.from&&t<p.to; if(on) active.add(r.to);}
    const c=on?'#f59f00':'#8a94a2';
    return {id:i,hidden:!show,label:(on||kgAll)&&!['HAS','FILMED_AT','CONTAINS'].includes(r.type)?relLabel(r):(r.type==='HAS'||r.type==='CONTAINS'?undefined:r.type),
      color:{color:c},width:on?2.5:1,dashes:r.type==='IN_FRONT_OF',font:{color:c}};}));
  kgN.update(KG.nodes.map(n=>{const p=n.props;
    if(['Vehicle','Person','Aircraft'].includes(n.label)){const on=kgAll||(t>=p.seen_from-0.1&&t<=p.seen_to+0.1); return {id:n.id,opacity:on?1:0.18};}
    if(n.label==='LightState'){const on=kgAll||active.has(n.id); const c=SCOL[p.colour]||'#adb5bd'; return {id:n.id,opacity:on?1:0.25,color:{background:c,border:c},size:on?13:9};}
    if(n.label==='TrafficLight'){const st=KG.rels.find(r=>r.from===n.id&&r.type==='HAS_STATE'&&active.has(r.to)); const c=st?SCOL[KN[st.to].props.colour]:KCOL.TrafficLight;
      return {id:n.id,color:{background:c,border:KCOL.TrafficLight},borderWidth:3};}
    return {id:n.id};}));
}
function kgInfo(id){
  const box=document.getElementById('kginfo'); if(!box) return;
  if(!id){const cnt={}; KG.nodes.forEach(n=>cnt[n.label]=(cnt[n.label]||0)+1); const rc={}; KG.rels.forEach(r=>rc[r.type]=(rc[r.type]||0)+1);
    box.innerHTML='<b>kg.json ('+esc(KG.version)+')</b>: '+KG.nodes.length+' nodes, '+KG.rels.length+' relationships. Click a node or a line to see its stored facts.<table>'+
      '<tr><td>nodes</td><td>'+Object.entries(cnt).map(([k,v])=>k+' '+v).join(', ')+'</td></tr><tr><td>relationships</td><td>'+Object.entries(rc).map(([k,v])=>k+' '+v).join(', ')+'</td></tr></table>'; return;}
  const n=KN[id]; let h='<b>'+esc(n.label)+'</b> <span class="meta">('+esc(n.id)+')</span><table>';
  Object.entries(n.props).forEach(([k,v])=>{ if(k!=='order') h+='<tr><td>'+esc(k)+'</td><td>'+esc(typeof v==='object'?JSON.stringify(v):String(v))+'</td></tr>';});
  const rs=KG.rels.filter(r=>(r.from===id||r.to===id)&&r.type!=='AT');
  const at=KG.rels.filter(r=>r.from===id&&r.type==='AT');
  if(rs.length) h+='<tr><td>relationships</td><td>'+rs.map(r=>r.from===id?esc(relLabel(r))+' → '+esc(kgLabel(KN[r.to]).replace('\n',' ')):'← '+esc(relLabel(r))+' ← '+esc(kgLabel(KN[r.from]).replace('\n',' '))).join('<br>')+'</td></tr>';
  if(at.length) h+='<tr><td>positions (AT)</td><td>'+at.map(r=>r.props.t+' s: '+esc(KN[r.to].props.name)+', '+esc(r.props.lane)).join('; ')+'</td></tr>';
  box.innerHTML=h+'</table>';
}
function kgInfoEdge(i){const r=KG.rels[i], box=document.getElementById('kginfo');
  box.innerHTML='<b>'+esc(r.type)+'</b>: '+esc(kgLabel(KN[r.from]).replace('\n',' '))+' → '+esc(kgLabel(KN[r.to]).replace('\n',' '))+'<table>'+
    Object.entries(r.props).map(([k,v])=>'<tr><td>'+esc(k)+'</td><td>'+esc(String(v))+'</td></tr>').join('')+'</table>';}
function esc(s){return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}
const LCOL={Clip:'#1d4e89',Location:'#5b6b7c',SceneObject:'#8a9aa9',Weather:'#8a9aa9',Zone:'#c9a227',Vehicle:'#2b8a3e',Person:'#c2255c',TrafficLight:'#7048e8',LightState:'#adb5bd'};
const SCOL={red:'#e03131',green:'#2f9e44',amber:'#f08c00',dark:'#868e96'};
function nodeLabel(n){const p=n.props; if(n.label==='Vehicle'||n.label==='Person') return '#'+p.id+' '+p.type+(p.colour?' ('+p.colour+')':'');
  if(n.label==='LightState') return p.colour+' '+p.from_s+'-'+p.to_s+'s'; if(n.label==='SceneObject'||n.label==='Weather') return p.kind;
  return p.name||n.label;}
function drawGraph(div){
  if(typeof vis==='undefined'){div.textContent='(graph drawing needs internet for the vis-network library; the Cypher script below is the full graph)';return;}
  nodesDS=new vis.DataSet(GRAPH.nodes.map(n=>({id:n.id,label:nodeLabel(n),group:n.label,
    color:n.label==='LightState'?(SCOL[n.props.colour]||'#adb5bd'):LCOL[n.label]||'#999',font:{color:'#e4e7eb',size:12},
    title:n.label+' '+JSON.stringify(n.props),shape:n.label==='Zone'?'box':'dot',size:n.label==='Clip'?18:10})));
  edgesDS=new vis.DataSet(GRAPH.rels.map((r,i)=>({id:i,from:r.from,to:r.to,label:r.type,arrows:'to',
    font:{size:9,color:'#9aa5b1',strokeWidth:0},color:{color:'#5b6470'},width:1,props:r.props,
    title:r.type+' '+JSON.stringify(r.props)})));
  net=new vis.Network(div,{nodes:nodesDS,edges:edgesDS},{physics:{solver:'forceAtlas2Based',stabilization:{iterations:200}},
    interaction:{hover:true}});
}
function graphTime(t){
  if(!edgesDS) return;
  edgesDS.update(edgesDS.get().map(e=>{const p=e.props||{}; let on=false;
    if(p.from!==undefined) on=t>=p.from&&t<p.to; else if(p.t!==undefined) on=Math.abs(t-p.t)<=0.6;
    return {id:e.id,color:{color:on?'#f59f00':'#5b6470'},width:on?3:1,font:{size:on?11:9,color:on?'#f59f00':'#9aa5b1',strokeWidth:0}};}));
  nodesDS.update(GRAPH.nodes.filter(n=>n.label==='Vehicle'||n.label==='Person').map(n=>{
    const on=t>=n.props.seen_from&&t<=n.props.seen_to; return {id:n.id,opacity:on?1:0.25,size:on?13:8};}));
}
let cur=0, idx=0, timer=null;
const img=document.getElementById('frame'), sl=document.getElementById('slider'), tm=document.getElementById('time');
function times(line){ // [start,end] a line refers to, or null
  let m;
  if(m=line.match(/^(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)s:/)) return [+m[1],+m[2]];
  if(m=line.match(/^0s:/)) return [0,0.6];
  if(m=line.match(/^t=(\d+(?:\.\d+)?)s:/)) return [+m[1],+m[1]+1];
  if(m=line.match(/\[(\d+(?:\.\d+)?), (\d+(?:\.\d+)?)\]/)) return [+m[1],Math.max(+m[2],+m[1]+0.6)];
  if(m=line.match(/^At (\d+(?:\.\d+)?) s/)) return [+m[1],+m[1]+0.8];
  if(m=line.match(/\| (\d+(?:\.\d+)?)-(\d+(?:\.\d+)?) \|/)) return [+m[1],+m[2]];
  if(m=line.match(/t=(\d+(?:\.\d+)?)(?:-(\d+(?:\.\d+)?))?s?\)$/)) return [+m[1],m[2]?+m[2]:+m[1]+0.6];
  return null;
}
function render(){
  const r=REPS[cur]; document.getElementById('desc').textContent=r.desc;
  document.getElementById('size').textContent=r.text.length.toLocaleString()+' characters';
  const v=document.getElementById('view'); v.innerHTML='';
  document.querySelector('main').classList.toggle('kg',r.key==='KG');
  if(r.key==='KG'){
    document.getElementById('size').textContent='';
    const bar=document.createElement('div'); bar.className='kgbar';
    bar.innerHTML=Object.entries({Clip:'clip',Location:'location',SceneObject:'static place fact',Weather:'weather',ClipFact:'clip fact',Zone:'image zone',
      Vehicle:'vehicle',Person:'person',Aircraft:'airplane',TrafficLight:'traffic light'}).map(([k,v])=>'<span><i style="background:'+KCOL[k]+'"></i>'+v+'</span>').join('')+
      '<label><input type="checkbox" id="kgall"'+(kgAll?' checked':'')+'> show all relationships (whole clip)</label>';
    v.appendChild(bar); const d=document.createElement('div'); d.id='kgnet'; v.appendChild(d);
    const info=document.createElement('div'); info.id='kginfo'; v.appendChild(info);
    document.getElementById('kgall').onchange=e=>{kgAll=e.target.checked; kgTime(idx/FPS);};
    drawKG(d);
  } else if(r.key==='R8_grid'){
    const lines=r.text.split('\n'), pre=document.createElement('pre'), tb=document.createElement('table'); tb.className='grid';
    lines.forEach(l=>{const m=l.match(/^(.{22,}?)\s((?:[BMFRAG.] ){5,}[BMFRAG.])(.*)$/);
      if(m && !l.startsWith('second')){const tr=tb.insertRow(); const c=tr.insertCell(); c.className='lab'; c.textContent=m[1].trim()+m[3];
        m[2].split(' ').forEach((ch,i)=>{const td=tr.insertCell(); td.textContent=ch; td.dataset.s=i;});}
      else if(!l.startsWith('second')){const s=document.createElement('span'); s.textContent=l; pre.appendChild(s);} });
    v.appendChild(pre); v.appendChild(tb);
  } else if(r.key==='R10_neo4j'){
    const d=document.createElement('div'); d.style.height='430px'; d.style.border='1px solid var(--line)'; d.style.borderRadius='6px';
    v.appendChild(d); drawGraph(d);
    const pre=document.createElement('pre'); pre.style.maxHeight='22vh'; pre.style.marginTop='8px';
    r.text.split('\n').forEach(l=>{const e=document.createElement('span'); e.textContent=l; pre.appendChild(e);}); v.appendChild(pre);
  } else if(r.key==='R5_narrative'){
    const pre=document.createElement('pre'); r.text.split(/(?<=\.)\s+(?=At |Overall|The clip|At the start)/).forEach(s=>{const e=document.createElement('span'); e.textContent=s; pre.appendChild(e);}); v.appendChild(pre);
  } else if(r.key==='R9_json'){
    const pre=document.createElement('pre'); let t=r.text; try{t=JSON.stringify(JSON.parse(t),null,1)}catch(e){}
    t.split('\n').forEach(l=>{const e=document.createElement('span'); e.textContent=l; pre.appendChild(e);}); v.appendChild(pre);
  } else {
    const pre=document.createElement('pre'); r.text.split('\n').forEach(l=>{const e=document.createElement('span'); e.textContent=l; pre.appendChild(e);}); v.appendChild(pre);
  }
  [...document.querySelectorAll('.tab')].forEach((b,i)=>b.classList.toggle('on',i===cur));
  highlight();
}
function highlight(){
  const t=idx/FPS; let first=null;
  document.querySelectorAll('#view pre span').forEach(s=>{
    let iv=times(s.textContent.trim()); const j=s.textContent.match(/"t":(\d+(?:\.\d+)?)/); if(!iv&&j) iv=[+j[1],+j[1]+0.8];
    const on=!!iv && t>=iv[0]-0.1 && t<=iv[1]+0.1; s.classList.toggle('now',on); if(on&&!first) first=s;});
  document.querySelectorAll('table.grid td[data-s]').forEach(td=>td.classList.toggle('now',+td.dataset.s===Math.floor(t)));
  if(REPS[cur].key==='R10_neo4j') graphTime(t);
  if(REPS[cur].key==='KG') kgTime(t);
  if(first && timer) first.scrollIntoView({block:'nearest'});
}
function show(i){idx=Math.max(0,Math.min(N,i)); img.src='frames/'+String(idx).padStart(3,'0')+'.jpg'; document.getElementById('zoom').src='frames/z'+String(idx).padStart(3,'0')+'.jpg'; sl.value=idx; tm.textContent=(idx/FPS).toFixed(1)+' s'; highlight();}
REPS.forEach((r,i)=>{const b=document.createElement('button'); b.className='tab'; b.textContent=r.label; b.onclick=()=>{cur=i;render();}; document.getElementById('tabs').appendChild(b);});
sl.oninput=e=>show(+e.target.value);
document.getElementById('play').onclick=e=>{ if(timer){clearInterval(timer);timer=null;e.target.textContent='Play';}
  else{ if(idx>=N) show(0); timer=setInterval(()=>{ if(idx>=N){clearInterval(timer);timer=null;document.getElementById('play').textContent='Play';return;} show(idx+1);},1000/FPS); e.target.textContent='Pause';}};
const hs=decodeURIComponent(location.hash.slice(1)).split(':'); const hi=REPS.findIndex(r=>hs[0]&&r.key.startsWith(hs[0]));
if(hi>=0) cur=hi; render(); show(hs[1]?+hs[1]:0); setTimeout(()=>show(idx),1500);
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default=str(paths.PACK))
    ap.add_argument("--clip", default="Set_28__clip_000")
    ap.add_argument("--reps", default=str(paths.OUT / "rep_compare"))
    ap.add_argument("--out", default=str(paths.OUT / "viz"))
    args = ap.parse_args()
    rec, geo, qs, _, video = RL.load(args.pack, args.clip)
    rdir = Path(args.reps) / args.clip
    ss = json.load(open(rdir / "scene_state.json")) if (rdir / "scene_state.json").exists() else {}
    out = Path(args.out) / args.clip
    (out / "frames").mkdir(parents=True, exist_ok=True)
    n = render_frames(rec, geo, video, ss.get("states", []), args.clip.split("__")[0], out)
    reps = [{"key": k, "label": lab, "desc": d, "text": (rdir / f"{k}.txt").read_text(encoding="utf-8")}
            for k, lab, d in REPS if (rdir / f"{k}.txt").exists()]
    kg = (rdir / "kg.json").read_text(encoding="utf-8") if (rdir / "kg.json").exists() else None
    if kg:
        reps.insert(0, {"key": "KG", "label": "KG (stored graph)", "text": "", "desc": KG_DESC})
    qa = "".join(f"<li><b>[{html.escape(q['qtype'])}]</b> {html.escape(q['question'])} "
                 f"<span class='a'>&rarr; {html.escape(str(q['actual_answer']))}</span></li>" for q in qs)
    page = (PAGE.replace("__CLIP__", html.escape(args.clip)).replace("__N__", str(n - 1))
            .replace("__FPS__", str(FPS_OUT)).replace("__QA__", qa)
            .replace("__REPS__", json.dumps(reps).replace("</", "<\\/"))
            .replace("__GRAPH__", (rdir / "R10_graph.json").read_text(encoding="utf-8").replace("</", "<\\/")
                     if (rdir / "R10_graph.json").exists() else '{"nodes":[],"rels":[]}')
            .replace("__KG__", (kg or '{"nodes":[],"rels":[],"version":""}').replace("</", "<\\/"))
            .replace("__VIS__", VIS.read_text(encoding="utf-8")))          # last: the library text is not scanned
    (out / "index.html").write_text(page, encoding="utf-8")
    print(f"{n} frames, {len(reps)} representations -> {out / 'index.html'}")


if __name__ == "__main__":
    main()
