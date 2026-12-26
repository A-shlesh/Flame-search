"use strict";
const $ = selector => document.querySelector(selector);
const all = selector => [...document.querySelectorAll(selector)];
const make = (tag, text, cls) => {
  const el = document.createElement(tag);
  if (text != null) el.textContent = text;
  if (cls) el.className = cls;
  return el;
};
function action(text, fn, cls) {
  const btn = make("button", text, cls);
  btn.onclick = fn;
  return btn;
}

// Local line art. API text is always inserted through textContent.
const paths = {
  copy:"M8 8h13v13H8z M16 5V3H3v13h2",
  search:"M18 10a8 8 0 1 1-16 0 8 8 0 1 1 16 0 M16 16l6 6",
  clock:"M22 12a10 10 0 1 1-10-10 10 10 0 0 1 10 10 M12 6v6l4 2",
  scan:"M3 9V3h6 M15 3h6v6 M3 15v6h6 M21 15v6h-6 M7 9h10 M7 13h10 M7 17h5",
  shield:"M12 2L3 6v6q0 6 9 10 9-4 9-10V6z M8 12l3 3 5-6",
  pulse:"M2 12h5l3-9 4 18 3-9h5",terminal:"M4 5l7 7-7 7 M13 19h8",
  arrow:"M3 12h18 M14 5l7 7-7 7", right:"M9 5l7 7-7 7"
};
function icon(key) {
  return '<svg class="icon" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"><path d="'+paths[key]+'"/></svg>';
}
all("[data-icon]").forEach(el => el.insertAdjacentHTML(el.matches("button")?"beforeend":"afterbegin",icon(el.dataset.icon)));
const repeat = (n, draw) => Array.from({length:n},(_,i)=>draw(i)).join("");
const grid = (id,art,h) => `<svg viewBox="-180 ${-h/2} 360 ${h}" aria-hidden="true" fill="none" stroke="#111827" stroke-width=".5">
<defs><pattern id="g${id}" width="16" height="16" patternUnits="userSpaceOnUse"><path d="M0 16V0H16" opacity=".22"/></pattern></defs>
<rect x="-400" y="-250" width="800" height="500" stroke="none" fill="url(#g${id})"/>${art}</svg>`;
$("#blueprint").innerHTML = grid(0,`
<g stroke-dasharray="3 4" opacity=".45"><path d="M0 -155V155 M-195 0H195 M-145 -112L145 112 M-145 112L145 -112"/><circle r="128"/></g>
${repeat(4,i=>`<g transform="translate(0 ${54-i*36})">
<path d="M-115 0L0 -56 115 0 0 56Z" fill="white" fill-opacity=".85"/>
<path d="M-115 0v4L0 60l115-56V0M0 56v4"/>
<g transform="matrix(.94 .46 -.94 .46 0 -42)" opacity=".55">
${repeat(9,j=>`<path d="M4 ${j*10+5}h${j%3===2?47:79}"/>`)}</g></g>`)}
<g transform="translate(0 -54) scale(1 .5)"><circle r="46" fill="white"/>${repeat(8,i=>`<circle r="${10+i*5}" opacity=".65"/>`)}<circle r="6" fill="#111827"/></g>
<path d="M0 -54V-130h69 M70 -133v6m-3-3h6 M-115 0h-37v66 M-155 66h6m-3-3v6"/>
<g fill="#111827" stroke="none">${repeat(4,i=>`<circle cx="115" cy="${54-i*36}" r="2.5"/>`)}</g>`,310);

// --- tool dock ---
const dock=$(".dock");
const dockItems=all(".dock a");
const magnify=matchMedia("(hover:hover) and (min-width:641px) and (prefers-reduced-motion:no-preference)");
function resetDock() {
  for(const item of dockItems) item.style.removeProperty("--zoom");
}
dock.onpointermove=event=>{
  if(!magnify.matches || event.pointerType==="touch") return;
  for(const item of dockItems) {
    const box=item.getBoundingClientRect();
    const distance=Math.abs(event.clientX-box.left-box.width/2);
    item.style.setProperty("--zoom",Math.max(0,1-distance/130));
  }
};
dock.onpointerleave=resetDock;
dock.onpointercancel=resetDock;
magnify.onchange=resetDock;

// Navigation and requests
const output=$("#output"), statusLine=$("#status"), ask=$("#ask");
const historyItems=[], watches=new Map();
let controller, view;
function begin(message) {
  controller?.abort();
  controller=new AbortController();
  statusLine.textContent=message;
  return controller.signal;
}
function failure(error,signal) {
  if (!signal.aborted) statusLine.textContent=error.message;
}
async function post(path,body,signal) {
  const data=["/find","/inspect","/open"].includes(path)?{contract:"agent-search/1",...body}:body;
  const res=await fetch(path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data),signal});
  const result=await res.json();
  if (!res.ok) throw Error(result.error?.message || "Request failed ("+res.status+"). Check your input.");
  return result;
}
function navigate() {
  view=location.hash.slice(1);
  if (!["search","inspect","watch","verify","history","copycat","timeline"].includes(view)) view="search";
  comparison.hidden=true;
  begin("");
  output.replaceChildren();
  all(".view").forEach(el=>el.hidden=el.id!==view);
  all("nav a").forEach(a=>{
    a.classList.toggle("active",a.hash==="#"+view);
    if (a.classList.contains("active")) $("#section").textContent=(a.querySelector(".dock-label")||a).textContent.trim();
  });
  $("#search").classList.remove("compact");
  resetDock();
  if(view==="search" || $(".dock a.active")) $("nav details").open=true;
  recent();
  window.scrollTo(0,0);
}
function go(key) {
  if (location.hash!=="#"+key) history.pushState(null,"","#"+key);
  navigate();
}
window.onhashchange=navigate;
function recent() {
  const list=$("#recent"), filter=$("#filter").value.toLowerCase();
  list.replaceChildren();
  for (const item of historyItems.filter(item=>item.query.toLowerCase().includes(filter))) {
    list.append(action(item.query,()=>{
      go("search");
      $("#question").value=item.query;
      $("#role").value=item.role;
      $("#age").value=item.age;
      ask.requestSubmit();
    }));
  }
  if (!list.childElementCount) list.append(make("p",filter?"No matching questions.":"Your searches will appear here during this session."));
  $("#clear").hidden=!historyItems.length;
}
$("#filter").oninput=()=>{if(view!=="history") go("history"); recent()};
$("#clear").onclick=()=>{historyItems.length=0;recent()};
function warnings(parent,items) {
  for(const warning of items||[]) parent.append(make("div",warning.code+" · "+warning.detail,"notice"));
}
function link(url,label) {
  const a=make("a",label);
  if (/^https?:\/\//i.test(url)) {
    a.href=url;
    a.target="_blank";
    a.rel="noopener noreferrer";
  }
  return a;
}
const estimate=obj=>Math.ceil(new TextEncoder().encode(JSON.stringify(obj)).length/4);

// --- token comparison ---
const comparison=$("#comparison");
function showTokens(total,used,count) {
  const stats=make("div",null,"metrics");
  for(const [label,value] of [["Full page tokens",total],["Our tokens",used]]) {
    const cell=make("div",null,"metric");
    cell.append(make("small",label),make("strong",value?.toLocaleString()??"—"));
    stats.append(cell);
  }
  const pct=total?Math.round((1-used/total)*100):null;
  const summary=pct===null?"Full count unavailable":Math.abs(pct)+(pct<0?"% overhead":"% saved");
  const note=make("div",null,"row");
  note.append(make("b",summary),make("span","Estimate · outline + "+count+" distinct section"+(count===1?"":"s")));
  comparison.replaceChildren(stats,note);
  comparison.hidden=false;
}

// Ranked sources and evidence
ask.onsubmit=async event=>{
  event.preventDefault();
  const query=$("#question").value.trim(),role=$("#role").value,age=$("#age").value;
  if(!query) return;
  const signal=begin("Finding and ranking sources…"), start=performance.now();
  output.replaceChildren();
  $("#search").classList.add("compact");
  $("nav details").open=false;
  comparison.hidden=true;
  historyItems.unshift({query,role,age});
  historyItems.splice(20);
  try {
    const {results}=await post("/find",{query,role:role||null,freshness:age?{max_age_days:Number(age)}:null},signal);
    const elapsed=((performance.now()-start)/1000).toFixed(2);
    statusLine.textContent="";
    const heading=make("div",null,"row");
    heading.append(make("h2",results.length+(results.length===1?" source":" sources")+" · "+elapsed+" s"));
    output.append(heading);
    if(!results.length) return output.append(make("p","No results. Try a broader question or a longer time range."));
    if(results.length>1) heading.append(action("Copycat check",()=>{
      go("copycat");
      $("#copycat textarea").value=results.slice(0,12).map(hit=>hit.url).join("\n");
    }));
    const split=make("div",null,"split"), list=make("div"), detail=make("section",null,"panel detail");
    split.append(list,detail);
    output.append(split);
    results.forEach((hit,i)=>{
      const btn=action("",()=>{
        for(const other of list.children) other.classList.toggle("selected",other===btn);
        inspect(hit.url,query,detail);
      },"source");
      btn.append(make("small",String(i+1).padStart(2,"0")+" · Trust "+Math.round(hit.trust*100)+"% · "+(hit.date||"Undated")),
        make("strong",hit.title||hit.url),make("p",hit.why));
      list.append(btn);
    });
    list.firstChild.click();
  } catch(e){failure(e,signal)}
};
async function inspect(url,query,detail) {
  comparison.hidden=true;
  const signal=begin("");
  detail.replaceChildren(make("small","Source evidence"),make("p","Inspecting page…"));
  try {
    const info=await post("/inspect",{url,query},signal);
    detail.replaceChildren(link(url,url));
    warnings(detail,info.warnings);
    if(!info.outline.length) return detail.append(make("p","No readable sections found."));
    const select=make("select"), evidence=make("div");
    select.setAttribute("aria-label","Page section");
    for(const row of info.outline) select.add(new Option(row.title+" · "+row.tokens+" tokens",row.slice_id));
    detail.append(select,evidence);
    let total;
    const seen=new Map();
    async function openSlice() {
      comparison.hidden=true;
      const active=begin("");
      evidence.replaceChildren(make("p","Opening section…"));
      try {
        const row=await post("/open",{url,slice_id:select.value},active);
        seen.set(row.slice_id,estimate(row));
        evidence.replaceChildren(make("small",row.kind+" · "+(row.date||"Undated")));
        warnings(evidence,row.warnings.filter(w=>!info.warnings.some(x=>x.code===w.code&&x.detail===w.detail)));
        const actions=make("div",null,"actions");
        const used=estimate(info)+[...seen.values()].reduce((a,b)=>a+b,0);
        evidence.append(make("pre",row.content));
        actions.append(action("Watch page",()=>saveWatch(url)),action("Verify claim",()=>{
          go("verify");
          $("#verify input").value=url;
          $("#verify textarea").focus();
        }));
        evidence.append(actions);
        if(total===undefined) total=(await post("/dashboard/tokens",{url},active)).tokens;
        showTokens(total,used,seen.size);
      } catch(e){
        if(!active.aborted) {
          if(!evidence.querySelector("pre")) evidence.replaceChildren();
          evidence.append(make("p",e.message,"notice"));
        }
      }
    }
    select.onchange=openSlice;
    await openSlice();
  } catch(e){if(!signal.aborted) detail.replaceChildren(make("p",e.message,"notice"))}
}
$("#inspect form").onsubmit=e=>{
  e.preventDefault();
  const detail=make("div",null,"panel detail");
  output.replaceChildren(make("h2","Page outline"),detail);
  inspect(e.target.elements[0].value,e.target.elements[1].value,detail);
};

// --- shared wording ---
function showGroup(title,urls) {
  const card=make("div",null,"panel detail");
  for(const url of urls) card.append(make("p",url));
  output.append(make("h2",title),card);
}
$("#copycat form").onsubmit=async event=>{
  event.preventDefault();
  const lines=$("#copycat textarea").value.split("\n").map(line=>line.trim());
  const urls=[...new Set(lines.filter(Boolean))];
  const signal=begin("Comparing public pages…");
  output.replaceChildren();
  if(urls.length<2 || urls.length>12 || urls.some(url=>!/^https?:\/\//i.test(url) || !URL.canParse(url))) {
    statusLine.textContent="Enter 2 to 12 different HTTP or HTTPS URLs, one per line.";
    return;
  }
  try {
    const {source_count,groups,uncompared}=await post("/copycat",{urls},signal);
    const count=groups.flat().length;
    statusLine.textContent=count?count+" page"+(count===1?"":"s")+" compared · "+source_count+
      " distinct source"+(source_count===1?"":"s"):"No pages could be compared.";
    groups.forEach((group,i)=>showGroup("Source "+(i+1)+(group.length>1?" · Shared wording":""),group));
    if(uncompared.length) showGroup("Not compared",uncompared);
  } catch(e){failure(e,signal)}
};

// --- time machine ---
function timelineStep(step) {
  const item=make("li",null,"timeline-step");
  item.append(make("small",step.date+" · "+step.kind),make("pre",step.sentence));
  if(step.end_date) item.append(make("p","Until "+step.end_date));
  return item;
}
function showTimeline(result) {
  const card=make("div",null,"panel detail");
  card.append(make("small","On "+result.date),make("h2",result.status.replaceAll("_"," ")));
  if(result.applied) card.append(make("p","Applied rule"),make("pre",result.applied.sentence));
  else card.append(make("p","No single active rule was identified."));
  warnings(card,result.warnings);
  const list=make("ol",null,"timeline-list");
  for(const step of result.steps) list.append(timelineStep(step));
  output.append(make("h2","Rule on selected date"),card);
  if(result.steps.length) output.append(make("h2","Dated timeline"),list);
}
$("#timeline form").onsubmit=async event=>{
  event.preventDefault();
  const [url,date,question]=event.target.elements;
  const signal=begin("Checking dated rules.");
  output.replaceChildren();
  try {
    const result=await post("/timeline",{url:url.value,date:date.value,query:question.value.trim()||null},signal);
    statusLine.textContent="";
    showTimeline(result);
  } catch(e){failure(e,signal)}
};

// Proof checker and public snapshots
$("#verify form").onsubmit=async e=>{
  e.preventDefault();
  const signal=begin("Checking source…");
  output.replaceChildren();
  try {
    const result=await post("/verify",{url:$("#verify input").value,claim:$("#verify textarea").value},signal);
    statusLine.textContent="";
    const detail=make("div",null,"panel detail");
    detail.append(make("strong",result.verdict.replaceAll("_"," ")),make("p",result.reason));
    if(result.quote) detail.append(make("pre",result.quote));
    detail.append(link(result.link,"Open source ↗"));
    warnings(detail,result.warnings);
    output.append(make("h2","Verdict"),detail);
  } catch(e){failure(e,signal)}
};
function showWatches(){
  $("#saved").replaceChildren();
  $("#count").textContent=watches.size;
  for(const [id,item] of watches){
    const row=make("div",null,"row");
    row.append(make("span",item.url+" · "+item.slices+" sections"),action("Check now",()=>checkWatch(id)));
    $("#saved").append(row);
  }
}
async function saveWatch(url){
  go("watch");
  $("#watch input").value=url;
  const signal=begin("Saving snapshot…");
  try {
    const data=await post("/watch",{url},signal);
    watches.set(data.watch_id,{url,slices:data.slices});
    showWatches();
    statusLine.textContent="Snapshot saved. Check now to compare with the original.";
  } catch(e){failure(e,signal)}
}
$("#watch form").onsubmit=e=>{e.preventDefault();saveWatch($("#watch input").value)};
async function checkWatch(id){
  const signal=begin("Checking for changes…");
  output.replaceChildren();
  try {
    const {changes}=await post("/watch/"+encodeURIComponent(id)+"/check",{},signal);
    statusLine.textContent=changes.length?changes.length+" section(s) changed.":"No changes since the snapshot.";
    output.append(make("p",watches.get(id).url));
    for(const item of changes){
      const card=make("div",null,"panel detail");
      for(const key of ["before","after"]) if(item[key]!=null) card.append(make("small",key),make("pre",item[key]));
      output.append(make("h2",item.change+" · "+item.slice_id),card);
    }
  } catch(e){failure(e,signal)}
}
navigate();
