// NODE_PATH=/tmp/pace-w5-dom-check/node_modules node experiments/aoi_candidate_client_checks.mjs
// DOM checks only; no production annotations or browser interaction.
import fs from 'node:fs';
import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
const require=createRequire(import.meta.url),{JSDOM}=require('jsdom');
const html=fs.readFileSync(new URL('../outputs/soho_aoi_candidates_v1/index.html',import.meta.url),'utf8');
const source=html.match(/<script>\s*([\s\S]*?)<\/script>/)[1];
let snapshot=null,blob=null,failSave=false;
const tick=()=>new Promise(resolve=>setImmediate(resolve));
function open(saved={}){
 const dom=new JSDOM(html,{url:'http://127.0.0.1:8794/',runScripts:'outside-only'}),w=dom.window;
 w.setTimeout=()=>1;w.clearTimeout=()=>{};w.Blob=Blob;w.URL.createObjectURL=b=>{blob=b;return 'blob:test'};w.URL.revokeObjectURL=()=>{};w.HTMLAnchorElement.prototype.click=()=>{};
 for(const [k,v] of Object.entries(saved))w.localStorage.setItem(k,v);
 w.fetch=async(url,options)=>{if(options?.method==='POST'){if(failSave)return {ok:false,json:async()=>({error:'test disk error'})};snapshot=JSON.parse(options.body);return {ok:true,json:async()=>({saved:true})}}return {ok:true,json:async()=>({reviews:snapshot?.reviews||null})}};
 w.eval(source);return dom;
}
let dom=open(),w=dom.window;await tick();const $=id=>w.document.getElementById(id);
assert.match($('summary').textContent,/24 个代表范围/);assert.equal($('list').children.length,6);assert.equal($('size').value,'medium');
assert.ok($('map').querySelectorAll('path').length>67);assert.ok(!$('map').innerHTML.includes('NaN'));const first=$('title').textContent;
const view=$('map').getAttribute('viewBox');$('zoom-in').click();assert.notEqual($('map').getAttribute('viewBox'),view);$('fit').click();assert.equal($('map').getAttribute('viewBox'),view);
$('next').click();assert.notEqual($('title').textContent,first);$('previous').click();assert.equal($('title').textContent,first);
$('show-overlap').checked=true;$('show-overlap').dispatchEvent(new w.Event('change'));assert.ok($('map').querySelectorAll('path[stroke-dasharray]').length>0);assert.ok($('overlaps').children.length>0);
$('choices').querySelector('[data-value=fits]').click();$('comment').value='测试判断\n第二行';$('comment').dispatchEvent(new w.Event('input'));$('save').click();await tick();assert.equal(Object.keys(snapshot.reviews).length,1);assert.match($('status').textContent,/已保存到项目/);
$('download-reviews').click();const rows=(await blob.text()).trim().split('\n').map(JSON.parse);assert.equal(rows.length,1);assert.equal(rows[0].value,'fits');assert.equal(rows[0].comment,'测试判断\n第二行');
failSave=true;$('save').click();await tick();assert.match($('error').textContent,/保存未成功/);failSave=false;
$('scope').value='all';$('scope').dispatchEvent(new w.Event('change'));assert.ok($('list').children.length>6);$('size').value='small';$('size').dispatchEvent(new w.Event('change'));assert.ok($('info').textContent.match(/^[2-5] 个 block/));
$('download-areas').click();const exported=JSON.parse(await blob.text());assert.equal(exported.type,'FeatureCollection');assert.equal(exported.features.length,2061);
const stored=Object.fromEntries(Array.from({length:w.localStorage.length},(_,i)=>{const k=w.localStorage.key(i);return [k,w.localStorage.getItem(k)]}));
dom.window.close();dom=open(stored);w=dom.window;await tick();assert.ok($('list').textContent.includes('已判断'));dom.window.close();
console.log('PASS: 24 representative scopes, real polygon paths, filtering, navigation, zoom, crossing overlays, save/reload, save failure, JSONL and GeoJSON exports. No production answers written.');
