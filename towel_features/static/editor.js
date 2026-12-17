"use strict";
const $ = id => document.getElementById(id);
const canvas = $("canvas"), ctx = canvas.getContext("2d");
const tools = {
  edge:["边缘","pen-tool","A"], corner:["角点","circle-dot","C"], polygon:["多边形","pentagon"],
  brush:["画笔","brush"], eraser:["橡皮","eraser","E"], erase_polygon:["圈擦","lasso","R"],
  ignore:["忽略","eye-off"], move:["移动","mouse-pointer-2"], hand:["平移","hand"]
};
const layers = {outer:"外边缘",inner:"内边缘",corner:"角点",ignore:"忽略区"};
const colors = {outer:"#ffff00", inner:"#00ff00", corner:"#0080ff", ignore:"#7f7f7f"};
const statuses = {pending:"待审核",unlabeled:"未标注",reviewed:"已审核",rejected:"已剔除"};
const visible = new Set(Object.keys(layers));
const before = [], after = [];
let code = sessionStorage.getItem("pair") || "", items = [], index = 0;
let sample, photo, masks = {}, state, saved, mode = 1, tool, side = 1;
let scale = 1, dx = 0, dy = 0, points = [], drag, busy = false, sequence = 0;
function cursorSvg(content, hotspot="14 14") {
  const svg='<svg xmlns="http://www.w3.org/2000/svg" width="28" height="28" viewBox="0 0 28 28">'+
    '<g fill="none" stroke="white" stroke-width="4" stroke-linecap="round" stroke-linejoin="round">'+content+
    '</g><g fill="none" stroke="#173331" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'+content+'</g></svg>';
  return 'url("data:image/svg+xml,'+encodeURIComponent(svg)+'") '+hotspot+', crosshair';
}
const cursors = {
  edge: cursorSvg('<path d="M5 23 8 16 20 4l4 4L12 20z"/><path d="m8 16 4 4"/>', "5 23"),
  corner: cursorSvg('<circle cx="14" cy="14" r="7"/><path d="M14 3v5M14 20v5M3 14h5M20 14h5"/>'),
  polygon: cursorSvg('<path d="m5 5 15 2 4 10-12 7-8-9z"/><circle cx="5" cy="5" r="2"/>', "5 5"),
  brush: cursorSvg('<path d="m7 17 11-11a3 3 0 0 1 4 4L11 21H5z"/><path d="M5 21c-1-3 1-5 3-5"/>', "7 21"),
  eraser: cursorSvg('<path d="m4 18 10-10a3 3 0 0 1 4 0l5 5-8 8H7z"/><path d="m10 12 8 8M15 21h8"/>', "7 21"),
  erase_polygon: cursorSvg('<path d="M7 22c-2-2-2-5 1-6"/><path d="M8 16C2 14 2 7 8 4c7-4 16 0 16 6 0 5-6 8-11 6"/><circle cx="8" cy="18" r="2"/>', "8 18"),
  ignore: cursorSvg('<path d="M4 4l20 20M5 10l-2 4q5 9 15 6M10 8q10-2 15 6l-3 4"/><circle cx="14" cy="14" r="3"/>', "4 4"),
  move: "move", hand: "grab"
};
function focusWorkspace() { canvas.focus({preventScroll:true}); }
function icon(name) {
  return '<svg aria-hidden="true"><use href="/icons.svg#'+name+'"/></svg>';
}
document.querySelectorAll("[data-icon]").forEach(b => {
  b.insertAdjacentHTML("afterbegin",icon(b.dataset.icon));
  if (b.title) b.setAttribute("aria-label",b.title);
});
function message(msg, warn=false) {
  $("message").textContent = msg;
  $("message").classList.toggle("warn",warn);
}
function pair() {
  if (!$("pair").open) $("pair").showModal();
}
$("pair").oncancel = e => e.preventDefault();
async function request(path, body, binary=false) {
  const headers = {"X-Annotation-Code":code};
  const options = {headers};
  if (body) {
    headers["Content-Type"]="application/json";
    Object.assign(options,{method:"POST",body:JSON.stringify(body)});
  }
  const res = await fetch("/api/"+path,options);
  if (!res.ok) {
    if (res.status===401) { sessionStorage.removeItem("pair"); pair(); }
    if (res.status===409) $("backup").hidden=false;
    throw Error((await res.json()).error);
  }
  return binary ? res.blob() : res.json();
}
async function action(fn) {
  if (busy) return;
  busy = true;
  $("stage").setAttribute("aria-busy","true");
  try { await fn(); }
  catch(e) {
    message(e.message,true);
    if ($("pair").open) $("error").textContent=e.message;
  } finally {
    busy=false;
    $("stage").removeAttribute("aria-busy");
    update();
  }
}
function dirty() { return state !== saved || points.length>0; }
function update() {
  $("undo").disabled=busy || (!before.length && !points.length);
  $("redo").disabled=busy || !after.length;
  $("finish").disabled=!points.length || busy;
  $("cancel").disabled=!points.length || busy;
  $("save").disabled=busy || !sample || state===saved || !!points.length;
  for (const id of ["files","prev","next","reload","review","reject","predict"])
    $(id).disabled=busy || !sample;
  if (sample) $("status").textContent=dirty() ? "未保存" : statuses[sample.status];
}
function describe() {
  const item=items[index];
  item.status=sample.status;
  $("files").options[index].textContent=item.filename+" · "+statuses[item.status];
  $("files").value=index;
  $("count").textContent=(index+1)+" / "+items.length;
  $("meta").textContent=sample.size.join(" × ")+" · "+({none:"原图",manual:"人工",model_pseudo:"模型草稿"}[sample.label]||sample.label);
}
async function decode(src) {
  const img = new Image();
  img.src=src;
  await img.decode();
  return img;
}
async function decodeMasks(m) {
  const result={};
  await Promise.all(Object.entries(m).map(async ([key,b64])=>{
    const img=await decode("data:image/png;base64,"+b64);
    const layer=document.createElement("canvas");
    layer.width=img.width;
    layer.height=img.height;
    const c=layer.getContext("2d");
    c.drawImage(img,0,0);
    const pixels=c.getImageData(0,0,img.width,img.height);
    const a=pixels.data, color=parseInt(colors[key].slice(1),16);
    for (let i=0;i<a.length;i+=4) {
      a[i+3]=a[i]; a[i]=color>>16; a[i+1]=(color>>8)&255; a[i+2]=color&255;
    }
    c.putImageData(pixels,0,0);
    result[key]=layer;
  }));
  return result;
}
async function load(i) {
  i=(i+items.length)%items.length;
  $("files").value=index;
  if (dirty() && !confirm("放弃未保存的修改？")) return;
  const sid=items[i].id;
  message("载入中…");
  const d=await request("sample/"+sid);
  const url=URL.createObjectURL(await request("image/"+sid,null,true));
  let img,bitmap;
  try { [img,bitmap]=await Promise.all([decode(url),decodeMasks(d.masks)]); }
  finally { URL.revokeObjectURL(url); }
  ++sequence;
  index=i; sample=d; photo=img; masks=bitmap;
  state=saved={shapes:d.shapes,draft:null};
  before.length=after.length=0;
  points=[]; drag=null;
  $("backup").hidden=true;
  describe(); fit(); message(items[i].filename);
}
async function start() {
  const listing=await request("samples");
  sessionStorage.setItem("pair",code);
  $("code").value="";
  $("pair").close();
  $("predict").hidden=!listing.model;
  $("predict").title=listing.model||"";
  if (sample && dirty()) { message("已重新连接"); return; }
  items=listing.samples;
  $("files").replaceChildren(...items.map((x,i)=>new Option(x.filename+" · "+statuses[x.status],i)));
  if (items.length) await load(0);
  else message("没有图片");
}
$("login").onsubmit=e=>{ e.preventDefault();code=$("code").value.trim();action(start); };
function payload() { return {...state, revision:sample.revision}; }
function send(verb,extra={}) { return request("sample/"+sample.id+"/"+verb,{...payload(),...extra}); }
async function preview() {
  const serial=++sequence;
  try {
    const data=await send("preview");
    const bitmap=await decodeMasks(data.masks);
    if (sequence!==serial) return;
    masks=bitmap;
    message(state===saved ? "已恢复" : "未保存");
    draw();
  } catch(e) { if (sequence===serial) message(e.message,true); }
}
function change(next,bitmap=null) {
  before.push(state);
  if (before.length>60) before.shift();
  after.length=0;
  state=next; points=[]; drag=null;
  if (bitmap) { ++sequence; masks=bitmap;draw(); }
  else { message("更新预览…");preview(); }
  update();
}
function undo(from,to) {
  if (busy || drag) return;
  if (points.length) { points.pop();draw();update();return; }
  if (!from.length) return;
  to.push(state);state=from.pop();preview();update();
}
function commit(review=null) {
  if (!sample || busy || drag) return;
  if (points.length) return message("请先完成或取消绘制",true);
  const negative=review==="reviewed" && sample.label==="none" && !state.draft && !state.shapes.length;
  if (review && !confirm(negative?"确认此图没有可见特征，按负样本审核通过？":
      review==="reviewed"?"确认整张图已经检查，保存并通过审核？":"保存修改并剔除此图？")) return;
  action(async()=>{
    ++sequence;
    const d=await send("save",{review,negative});
    sample=d; state=saved={shapes:d.shapes,draft:null};
    before.length=after.length=0;
    masks=await decodeMasks(d.masks);
    describe();draw();message("已保存 · "+statuses[d.status]);
  });
}
$("predict").onclick=()=>action(async()=>{
  if (points.length || drag) return message("请先完成或取消绘制",true);
  if ((state.shapes.length || Object.keys(masks).length || sample.status!=="unlabeled") &&
      !confirm("用模型草稿替换当前标注和忽略区？保存前可撤销。")) return;
  message("模型预标中…");
  const result=await send("predict");
  change({shapes:[],draft:result.draft},await decodeMasks(result.masks));
  message("模型草稿 · 未保存");
});
$("save").onclick=()=>commit();
$("review").onclick=()=>commit("reviewed");
$("reject").onclick=()=>commit("rejected");
$("reload").onclick=()=>action(()=>load(index));
$("files").onchange=e=>action(()=>load(Number(e.target.value)));
$("prev").onclick=()=>action(()=>load(index-1));
$("next").onclick=()=>action(()=>load(index+1));
$("backup").onclick=()=>{
  const a=document.createElement("a");
  a.download=sample.id+"-draft.json";
  a.href=URL.createObjectURL(new Blob([JSON.stringify({id:sample.id,...payload(),preview:masksForBackup()})]));
  a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000);
};
function masksForBackup() {
  return Object.fromEntries(Object.entries(masks).map(([k,m])=>[k,m.toDataURL()]));
}
$("undo").onclick=()=>undo(before,after);
$("redo").onclick=()=>undo(after,before);
function fit() {
  if (!photo) return;
  scale=Math.min((canvas.clientWidth-16)/photo.width,(canvas.clientHeight-16)/photo.height);
  dx=(canvas.clientWidth-photo.width*scale)/2;dy=(canvas.clientHeight-photo.height*scale)/2;
  draw();
}
function zoom(f,x=canvas.clientWidth/2,y=canvas.clientHeight/2) {
  if (!photo) return;
  const next=Math.max(.02,Math.min(14,scale*f));
  dx=x-(x-dx)*next/scale;dy=y-(y-dy)*next/scale;scale=next;draw();
}
$("fit").onclick=fit;
$("in").onclick=()=>zoom(1.35);
$("out").onclick=()=>zoom(1/1.35);
canvas.onwheel=e=>{e.preventDefault();zoom(e.deltaY>0?.85:1/.85,e.offsetX,e.offsetY);};
function draw() {
  if (!photo) return;
  const ratio=devicePixelRatio||1;
  ctx.setTransform(ratio,0,0,ratio,0,0);
  ctx.clearRect(0,0,canvas.clientWidth,canvas.clientHeight);
  ctx.translate(dx,dy);ctx.scale(scale,scale);
  ctx.fillStyle="black";
  if (mode===2) ctx.fillRect(0,0,photo.width,photo.height);
  else ctx.drawImage(photo,0,0);
  ctx.imageSmoothingEnabled=false;
  ctx.globalAlpha=mode===2?1:Number($("alpha").value);
  if (mode!==0) for (const k of Object.keys(layers))
    if (visible.has(k) && masks[k]) ctx.drawImage(masks[k],0,0);
  ctx.imageSmoothingEnabled=true;
  ctx.globalAlpha=1;
  $("scale").textContent=Math.round(scale*100)+"%";
  if (tool==="move") {
    ctx.fillStyle="white";ctx.strokeStyle="#07574c";ctx.lineWidth=1/scale;
    for (const shape of state.shapes) for (const [x,y] of shape.points) {
      ctx.fillRect(x-3/scale,y-3/scale,6/scale,6/scale);
      ctx.strokeRect(x-3/scale,y-3/scale,6/scale,6/scale);
    }
  }
  if (!points.length) return;
  ctx.save();
  const stroke=tool==="brush"||tool==="eraser";
  ctx.strokeStyle=stroke&&tool==="brush"?colors[$("layer").value]:"#ff456b";
  ctx.lineWidth=stroke?2*number("radius"):2/scale;
  ctx.lineCap=ctx.lineJoin="round";
  ctx.globalAlpha=stroke?.6:1;
  ctx.beginPath();
  for (const p of points) ctx.lineTo(...p);
  if (points.length>=3 && ["polygon","ignore","erase_polygon"].includes(tool)) ctx.closePath();
  ctx.stroke();
  if (!stroke) for (const [x,y] of points) {
    ctx.fillStyle="#ff456b";ctx.beginPath();ctx.arc(x,y,4/scale,0,Math.PI*2);ctx.fill();
  }
  if (tool==="edge") for (let i=1;i<points.length;i++) {
    const [x,y]=points[i-1],[u,v]=points[i];
    ctx.save();ctx.translate((x+u)/2,(y+v)/2);
    ctx.rotate(Math.atan2(v-y,u-x)+side*Math.PI/2);ctx.scale(1/scale,1/scale);
    ctx.strokeStyle="#d01ada";ctx.lineWidth=3;
    ctx.beginPath();ctx.moveTo(0,0);ctx.lineTo(22,0);ctx.lineTo(15,-5);ctx.moveTo(22,0);ctx.lineTo(15,5);
    ctx.stroke();ctx.restore();
  }
  ctx.restore();
}
new ResizeObserver(()=>{
  canvas.width=Math.round(canvas.clientWidth*devicePixelRatio);
  canvas.height=Math.round(canvas.clientHeight*devicePixelRatio);fit();
}).observe($("viewport"));
function number(id) {return Math.max(1,Math.min(512,Math.round(Number($(id).value)||1)));}
function selectTool(t) {
  if (t===tool) return focusWorkspace();
  if (busy || drag || (points.length && !confirm("取消未完成的图形？"))) return;
  points=[];tool=t;
  for (const id in tools) $("tool-"+id).classList.toggle("active",id===t);
  $("current").textContent=tools[t][0];
  const erase=["eraser","erase_polygon"].includes(t);
  $("layerRow").hidden= !erase && !["brush","polygon"].includes(t);
  $("layer").options[4].disabled=!erase;
  if (erase) $("layer").value="all";
  else if ($("layer").value==="all") $("layer").value="outer";
  $("radiusRow").hidden=!["corner","brush","eraser"].includes(t);
  $("widths").hidden=t!=="edge";
  $("params").hidden=t==="hand"||t==="ignore"||t==="move";
  canvas.style.cursor=cursors[t];
  focusWorkspace();
  draw();update();
}
const toolKeys=new Map();
for (const [t,[name,symbol,shortcut]] of Object.entries(tools)) {
  const b=document.createElement("button");b.id="tool-"+t;
  b.innerHTML=icon(symbol)+name;
  b.title=({edge:"边缘折线",move:"移动顶点",erase_polygon:"圈选擦除",ignore:"忽略区"}[t]||name);
  if (shortcut) {
    toolKeys.set(shortcut.toLowerCase(),t);
    b.setAttribute("aria-keyshortcuts",shortcut);
    b.title+=" · "+shortcut;
    b.insertAdjacentHTML("beforeend",'<kbd aria-hidden="true">'+shortcut+'</kbd>');
  }
  b.onclick=()=>selectTool(t);$("tools").append(b);
}
for (const [k,name] of Object.entries(layers)) {
  const b=document.createElement("button");
  function render() {
    b.innerHTML='<i id="'+k+'Color"></i>'+name+icon(visible.has(k)?"eye":"eye-off");
    b.classList.toggle("visible",visible.has(k));b.title=visible.has(k)?"隐藏"+name:"显示"+name;
  }
  b.onclick=()=>{ if (visible.has(k)) visible.delete(k);else visible.add(k);render();draw(); };
  render();$("legend").append(b);$("layer").add(new Option(name,k));
}
$("layer").add(new Option("全部","all"));
$("alpha").oninput=draw;
function flipSide() {
  if (tool!=="edge" || busy || drag) return;
  side*=-1;$("flip").classList.toggle("active",side<0);draw();focusWorkspace();
}
$("flip").onclick=flipSide;
Array.from($("modes").children).forEach((b,i)=>b.onclick=()=>{
  mode=i;for (const a of $("modes").children) a.classList.toggle("active",a===b);draw();
});
function finish() {
  if (!points.length || busy || drag) return;
  const type=tool==="ignore"?"polygon":tool;
  if (points.length<(type==="edge"?2:type.includes("polygon")?3:1)) return message("点数不足",true);
  const shape={type,points};
  if (type==="edge") Object.assign(shape,{side,outer_width:number("outer"),inner_width:number("inner")});
  else {
    if (type!=="corner") shape.layer=tool==="ignore"?"ignore":$("layer").value;
    if (!type.includes("polygon")) shape.radius=number("radius");
  }
  change({...state,shapes:state.shapes.concat(shape)});
}
$("finish").onclick=finish;
$("cancel").onclick=()=>{points=[];drag=null;draw();update();};
function position(e) { return [Math.round((e.offsetX-dx)/scale),Math.round((e.offsetY-dy)/scale)]; }
canvas.oncontextmenu=e=>e.preventDefault();
canvas.onpointerdown=e=>{
  focusWorkspace();
  if (busy || !photo || drag) return;
  canvas.setPointerCapture(e.pointerId);
  if (e.button!==0 || tool==="hand") {
    drag={id:e.pointerId,pan:true,x:e.offsetX-dx,y:e.offsetY-dy};return;
  }
  const [x,y]=position(e);
  if (x<0||y<0||x>=photo.width||y>=photo.height) return;
  if (tool==="move") {
    let best=14/scale;
    state.shapes.forEach((s,i)=>s.points.forEach(([a,b],j)=>{
      const d=Math.hypot(x-a,y-b);
      if (d<=best) { best=d;drag={id:e.pointerId,i,j};points=s.points.slice(); }
    }));
    if (!drag) message("未选中顶点");
  } else {
    if (["eraser","brush"].includes(tool)) drag={id:e.pointerId,stroke:true};
    points.push([x,y]);
    if (tool==="corner") return finish();
  }
  draw();update();
};
canvas.onpointermove=e=>{
  if (drag?.id!==e.pointerId) return;
  if (drag.pan) { dx=e.offsetX-drag.x;dy=e.offsetY-drag.y; }
  else {
    let [x,y]=position(e);
    const p=[Math.min(photo.width-1,Math.max(x,0)),Math.min(photo.height-1,Math.max(y,0))];
    if (drag.stroke) {
      if (p[0]!==points.at(-1)[0] || p[1]!==points.at(-1)[1]) points.push(p);
    } else points[drag.j]=p;
  }
  draw();
};
canvas.onpointerup=e=>{
  if (drag?.id!==e.pointerId) return;
  canvas.onpointermove(e);
  const op=drag;drag=null;
  if (op.pan) return;
  if (op.stroke) return finish();
  const shapes=state.shapes.slice();
  shapes[op.i]={...shapes[op.i],points};
  change({...state,shapes});
};
canvas.onpointercancel=()=>{ if (drag && !drag.pan) points=[];drag=null;draw();update(); };
window.onbeforeunload=e=>{if (dirty()) {e.preventDefault();e.returnValue="";}};
function workspaceFocused(target) {
  return target===canvas || target===$("workspace") || target===document.body ||
    target===document.documentElement;
}
window.onkeydown=e=>{
  if ($("pair").open || !workspaceFocused(e.target) || e.isComposing || e.altKey || e.defaultPrevented) return;
  const key=e.key.toLowerCase();
  if (e.ctrlKey||e.metaKey) {
    const btn={z:e.shiftKey?"redo":"undo",y:"redo",s:"save"}[key];
    if (btn) {e.preventDefault();$(btn).click();}
    return;
  }
  const next=toolKeys.get(key);
  const btn={" ":"finish",enter:"finish",escape:"cancel",f:"flip",x:"flip"}[key];
  if (!next && !btn) return;
  e.preventDefault();
  if (e.repeat || busy || drag) return;
  if (next) selectTool(next);
  else $(btn).click();
};
selectTool("edge");
if (code) action(start); else pair();
