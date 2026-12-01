'use strict';
const $ = id => document.getElementById(id);
const esc = value => String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let DATA, BLOCKS, CANDIDATES, selected, blockId, photoIndex=0, view, allResults=false, currentResults=[];
let blockPaths={},candidatePaths={},origin,cosLat,drag;
const fieldNames={frontage:'街面类型',door_density:'店门密度',continuity:'街面连续',stroll:'探索类型'};
const num = n => new Intl.NumberFormat('en-US').format(n);
function project([lon,lat]) { return [(lon-origin[0])*111320*cosLat,-(lat-origin[1])*111320]; }
function rings(g) { return g.type==='Polygon' ? g.coordinates : g.coordinates.flat(); }
function points(g) { return rings(g).flat().map(project); }
function path(g) { return rings(g).map(r=>r.map((p,i)=>(i?'L':'M')+project(p).join(',')).join(' ')+'Z').join(' '); }
function bounds(pts) { const xs=pts.map(p=>p[0]),ys=pts.map(p=>p[1]);return [Math.min(...xs),Math.min(...ys),Math.max(...xs),Math.max(...ys)]; }
function fit(g) {
  const b=bounds(points(g)),rect=$('map').getBoundingClientRect(),aspect=rect.width/Math.max(1,rect.height);
  const w=Math.max(b[2]-b[0],(b[3]-b[1])*aspect,130)*1.38,h=w/aspect;
  view=[(b[0]+b[2]-w)/2,(b[1]+b[3]-h)/2,w,h];renderMap();
}
function interestShare(c) {
  const interest=$('interest').value;
  const n=interest==='arts' ? (c.categories.arts_and_entertainment||0)+(c.categories.cultural_and_historic||0) : (c.categories[interest]||0);
  return n/Math.max(1,c.poi_count);
}
function filterCandidates() {
  const budget=Number($('budget').value);
  $('budget-value').textContent=budget;
  currentResults=DATA.candidates.filter(c=>c.minutes<=budget).sort((a,b)=>
    ($('interest').value==='all'?0:interestShare(b)-interestShare(a)) || a.conductance-b.conductance || a.id.localeCompare(b.id));
  const gallery=[];
  if(allResults) gallery.push(...currentResults);
  else for(const c of currentResults){
    const own=new Set(c.blocks);
    // Existing preview's .75 near-duplicate suppression is presentation-only.
    if(gallery.some(r=>{const n=r.blocks.filter(b=>own.has(b)).length;return n/(own.size+r.blocks.length-n)>=.75;}))continue;
    gallery.push(c);if(gallery.length===6)break;
  }
  $('result-count').textContent=`· ${num(currentResults.length)}`;
  $('show-all').textContent=allResults?'精选展示':'全部候选';
  if(!gallery.length){
    selected=null;blockId=null;photoIndex=0;
    $('cards').innerHTML='<div class="empty">这个预算下没有可展示的候选，请增加时间。</div>';
    $('detail-title').textContent='试试更长的步行预算';$('detail-sub').textContent='当前筛选无结果';
    for(const id of ['metric-time','metric-poi','metric-blocks'])$(id).textContent='—';
    $('composition').replaceChildren();$('labels').replaceChildren();$('block-select').replaceChildren();
    $('map-title').textContent='SoHo · 全区概览';renderPhoto();renderMap();return;
  }
  if(!gallery.some(c=>c.id===selected))selected=gallery[0].id;
  $('cards').innerHTML=gallery.map((c,i)=>`<button class="candidate${c.id===selected?' active':''}" data-candidate="${c.id}" aria-pressed="${c.id===selected}"><div class="candidate-top"><span>${esc(c.id)} · SOHO</span>${i===0?'<span class="candidate-badge">当前排序首位</span>':''}</div><h3>${esc(c.location.replace(' / ',' · '))}</h3><div class="candidate-meta"><span>约 ${Math.ceil(c.minutes)} 分钟</span><span>${c.blocks.length} 街块</span><span>${num(c.poi_count)} POI</span></div></button>`).join('');
  renderDetail();fit(CANDIDATES[selected].geometry);
}
function selectCandidate(id){
  selected=id;blockId=null;photoIndex=0;
  document.querySelectorAll('[data-candidate]').forEach(el=>{const active=el.dataset.candidate===id;el.classList.toggle('active',active);el.setAttribute('aria-pressed',active);});
  renderDetail();fit(CANDIDATES[id].geometry);
}
function renderDetail(){
  const c=CANDIDATES[selected];
  $('detail-title').textContent=c.location.replace(' / ',' · ');
  $('detail-sub').textContent=`${c.id} · ${Math.round(c.area_m2/10000*10)/10} 公顷 · ${Math.round(c.walk_m).toLocaleString()} 米关联步行线段`;
  $('map-title').textContent=c.location.replace(' / ',' · ');
  $('metric-time').textContent=Math.ceil(c.minutes);$('metric-poi').textContent=num(c.poi_count);$('metric-blocks').textContent=c.blocks.length;
  const allCats=Object.entries(c.categories).sort((a,b)=>b[1]-a[1]);
  const rows=allCats.slice(0,4),other=allCats.slice(4).reduce((a,[,n])=>a+n,0);if(other)rows.push(['other',other]);
  $('composition').innerHTML=rows.map(([k,n])=>`<div class="composition-row"><span>${esc(DATA.category_names[k]||'其他类别')}</span><div class="bar-bg"><div class="bar-fill" style="width:${n/c.poi_count*100}%"></div></div><span>${Math.round(n/c.poi_count*100)}%</span></div>`).join('');
  if(!blockId||!c.blocks.includes(blockId))blockId=c.blocks.find(k=>BLOCKS[k].photos.length)||c.blocks[0];
  $('block-select').innerHTML=c.blocks.map(k=>`<option value="${k}">${k} · ${BLOCKS[k].photos.length} 张关联街景</option>`).join('');
  $('block-select').value=blockId;renderEvidence();
}
function renderEvidence(){
  const block=BLOCKS[blockId];
  $('labels').innerHTML=Object.entries(fieldNames).map(([field,name])=>{
    const label=block.labels[field],v=Object.values(label.votes);
    const title=v.length ? v.map((value,i)=>`标注者 ${i+1}：${value}`).join('\n') : '该字段暂无标注';
    return `<div class="label-row" title="${esc(title)}"><span>${name}</span><b class="${label.consensus?'':'no-consensus'}">${esc(label.text||(v.length?'暂无双人共识':'暂无标注'))}</b></div>`;
  }).join('');renderPhoto();
}
function renderPhoto(){
  const photos=BLOCKS?.[blockId]?.photos||[];
  photoIndex=photos.length?((photoIndex%photos.length)+photos.length)%photos.length:0;
  const p=photos[photoIndex];
  $('photo-open').disabled=!p;$('photo-prev').disabled=photos.length<2;$('photo-next').disabled=photos.length<2;
  $('photo-counter').textContent=p?`${photoIndex+1} / ${photos.length}`:'无关联照片';
  if(!p){$('photo').removeAttribute('src');$('photo').alt='此街块暂无可用街景';$('photo-meta').textContent='暂无可用街景';return;}
  $('photo').src=`/img/${blockId}/${encodeURIComponent(p.file)}`;
  $('photo').alt=`SoHo ${blockId} 关联街景，拍摄于 ${p.date||'日期未知'}，朝向 ${p.heading??'未知'} 度`;
  $('photo-meta').textContent=`${p.date||'日期未知'} · 朝向 ${p.heading??'—'}° · ${p.credit||'© Google'}`;
  $('photo-large-caption').textContent=`${blockId} · ${$('photo-meta').textContent} · 街块关联照片，具体街道可见性未经核验`;
}
function renderMap(){
  if(!view)return;
  const c=CANDIDATES[selected],members=new Set(c?.blocks||[]),s=view[2]/Math.max(1,$('map').clientWidth),parts=[];
  $('map').setAttribute('viewBox',view.join(' '));
  for(const b of DATA.blocks)parts.push(`<path class="${members.has(b.id)?'block':''}" data-block="${b.id}" d="${blockPaths[b.id]}" fill="${members.has(b.id)?'#dbe7c8':'#e3e8dc'}" stroke="#cbd4c2" stroke-width=".8" vector-effect="non-scaling-stroke" fill-rule="evenodd"><title>${b.id} · ${members.has(b.id)?'点击查看关联街景':'范围外街块'}</title></path>`);
  for(const st of DATA.streets){const p=st.geometry.coordinates.map(project);parts.push(`<path d="${p.map((v,i)=>(i?'L':'M')+v.join(',')).join(' ')}" fill="none" stroke="#fafbf6" stroke-width="3.5" vector-effect="non-scaling-stroke" pointer-events="none"/>`);}
  if(c)parts.push(`<path d="${candidatePaths[c.id]}" fill="#aac582" fill-opacity=".14" stroke="#527844" stroke-width="2.5" vector-effect="non-scaling-stroke" fill-rule="evenodd" pointer-events="none"/>`);
  if($('show-poi').checked)for(const p of DATA.pois){const [x,y]=project(p.coords);if(x<view[0]||x>view[0]+view[2]||y<view[1]||y>view[1]+view[3])continue;const inside=members.has(p.block);parts.push(`<circle cx="${x}" cy="${y}" r="${s*(inside?1.8:1.1)}" fill="${inside?'#ae8251':'#b6beab'}" opacity="${inside?.7:.45}" pointer-events="none"/>`);}
  const seen=new Set();
  for(const st of [...DATA.streets].sort((a,b)=>b.properties.length_m-a.properties.length_m)){
    const name=st.properties.name;if(!name||seen.has(name))continue;
    const ps=st.geometry.coordinates.map(project),p=ps[Math.floor(ps.length/2)];
    if(p[0]<view[0]+25*s||p[0]>view[0]+view[2]-65*s||p[1]<view[1]+40*s||p[1]>view[1]+view[3]-40*s)continue;
    seen.add(name);if(seen.size>16)break;
    const first=ps[0],last=ps[ps.length-1];let angle=Math.atan2(last[1]-first[1],last[0]-first[0])*180/Math.PI;if(angle>90)angle-=180;if(angle< -90)angle+=180;
    parts.push(`<text class="street-label" x="${p[0]}" y="${p[1]-3*s}" text-anchor="middle" transform="rotate(${angle},${p[0]},${p[1]})" style="font-size:${10*s}px;stroke-width:${3*s}px">${esc(name)}</text>`);
  }
  if(blockId&&c?.blocks.includes(blockId)){
    parts.push(`<path d="${blockPaths[blockId]}" fill="#d4a570" fill-opacity=".25" stroke="#bb8951" stroke-width="2" stroke-dasharray="4 3" vector-effect="non-scaling-stroke" pointer-events="none"/>`);
    const b=bounds(points(BLOCKS[blockId].geometry)),x=(b[0]+b[2])/2,y=(b[1]+b[3])/2;
    parts.push(`<circle cx="${x}" cy="${y}" r="${6*s}" fill="#285b48" stroke="white" stroke-width="2" vector-effect="non-scaling-stroke" pointer-events="none"/>`);
  }
  $('map').innerHTML=parts.join('');
  const scale=s>2?200:s>.8?100:50;$('scale-line').style.width=`${scale/s}px`;$('scale-label').textContent=`${scale} m`;
}
function zoom(factor,anchor){
  if(!view)return;const [x,y,w,h]=view,nw=w*factor;if(nw<60||nw>10000)return;
  const [ax,ay]=anchor||[x+w/2,y+h/2];view=[ax-(ax-x)*factor,ay-(ay-y)*factor,nw,h*factor];renderMap();
}
function mapPoint(e){const r=$('map').getBoundingClientRect();return [view[0]+(e.clientX-r.left)/r.width*view[2],view[1]+(e.clientY-r.top)/r.height*view[3]];}
function bind(){
  $('budget').oninput=()=>{allResults=false;filterCandidates();};$('interest').onchange=()=>{allResults=false;filterCandidates();};
  $('show-all').onclick=()=>{allResults=!allResults;filterCandidates();};
  $('cards').onclick=e=>{const card=e.target.closest('[data-candidate]');if(card)selectCandidate(card.dataset.candidate);};
  $('block-select').onchange=()=>{blockId=$('block-select').value;photoIndex=0;renderEvidence();renderMap();};
  $('photo-prev').onclick=()=>{photoIndex--;renderPhoto();};$('photo-next').onclick=()=>{photoIndex++;renderPhoto();};
  $('photo-open').onclick=()=>{if(!$('photo').getAttribute('src'))return;$('photo-large').src=$('photo').src;$('lightbox').showModal();};
  $('photo-close').onclick=()=>$('lightbox').close();$('about-close').onclick=()=>$('about').close();
  $('about-open').onclick=$('method-open').onclick=()=>$('about').showModal();
  document.querySelectorAll('dialog').forEach(d=>d.onclick=e=>{if(e.target===d){const r=d.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)d.close();}});
  $('zoom-in').onclick=()=>zoom(.75);$('zoom-out').onclick=()=>zoom(1.35);$('fit').onclick=()=>{if(selected)fit(CANDIDATES[selected].geometry);};$('show-poi').onchange=renderMap;
  $('map').onwheel=e=>{e.preventDefault();zoom(e.deltaY>0?1.12:.88,mapPoint(e));};
  $('map').onpointerdown=e=>{if(e.button!==0)return;drag={x:e.clientX,y:e.clientY,view:[...view],moved:false,block:e.target.closest('[data-block]')?.dataset.block};$('map').setPointerCapture(e.pointerId);};
  $('map').onpointermove=e=>{if(!drag)return;const r=$('map').getBoundingClientRect(),dx=e.clientX-drag.x,dy=e.clientY-drag.y;if(Math.hypot(dx,dy)>4)drag.moved=true;view=[drag.view[0]-dx/r.width*drag.view[2],drag.view[1]-dy/r.height*drag.view[3],drag.view[2],drag.view[3]];renderMap();};
  $('map').onpointerup=()=>{if(drag&&!drag.moved&&drag.block&&CANDIDATES[selected]?.blocks.includes(drag.block)){blockId=drag.block;photoIndex=0;$('block-select').value=blockId;renderEvidence();renderMap();}drag=null;};
  $('map').onpointercancel=()=>{drag=null;};
  $('map').onkeydown=e=>{if(e.key==='+'||e.key==='='){e.preventDefault();zoom(.8);}if(e.key==='-'){e.preventDefault();zoom(1.25);}};
  new ResizeObserver(()=>{if(selected)fit(CANDIDATES[selected].geometry);}).observe($('map'));
  $('download').onclick=()=>{
    if(!selected)return;const c=CANDIDATES[selected];
    const feature={type:'Feature',geometry:c.geometry,properties:{id:c.id,location:c.location,blocks:c.blocks,estimated_walk_minutes:c.minutes,walk_length_m:c.walk_m,time_rule:DATA.provenance.time_rule,source_run:DATA.run_id}};
    const url=URL.createObjectURL(new Blob([JSON.stringify(feature,null,2)],{type:'application/geo+json'}));
    const a=document.createElement('a');a.href=url;a.download=`pace-soho-${c.id}.geojson`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  };
}
async function start(){
  try{
    const r=await fetch('/api/demo');if(!r.ok)throw new Error(`数据读取失败 (${r.status})`);DATA=await r.json();
    BLOCKS=Object.fromEntries(DATA.blocks.map(b=>[b.id,b]));CANDIDATES=Object.fromEntries(DATA.candidates.map(c=>[c.id,c]));
    const coords=DATA.blocks.flatMap(b=>rings(b.geometry).flat());origin=[Math.min(...coords.map(p=>p[0])),Math.min(...coords.map(p=>p[1]))];cosLat=Math.cos(origin[1]*Math.PI/180);
    blockPaths=Object.fromEntries(DATA.blocks.map(b=>[b.id,path(b.geometry)]));candidatePaths=Object.fromEntries(DATA.candidates.map(c=>[c.id,path(c.geometry)]));
    $('about-stats').innerHTML=`<div><b>${DATA.stats.blocks}</b><span>SoHo 街块</span></div><div><b>${num(DATA.stats.candidates)}</b><span>冻结候选</span></div><div><b>${DATA.stats.photos}</b><span>本地关联街景</span></div>`;
    $('provenance').textContent=`候选版本 ${DATA.run_id}。数据快照与既有标注只读；所有图片从本地读取。`;
    bind();filterCandidates();
  }catch(e){$('error').hidden=false;$('error').textContent=`页面加载失败：${e.message}。请在项目目录运行 .venv/bin/python demo/serve.py。`;console.error(e);}
}
start();
