// Regression for real pointer down/up with a retargeted click, plus freehand.
// NODE_PATH=/tmp/pace-w5-dom-check/node_modules node experiments/place_reference_pointer_checks.mjs
import fs from 'node:fs';import assert from 'node:assert/strict';import {createRequire} from 'node:module';
const require=createRequire(import.meta.url),{JSDOM}=require('jsdom');
const html=fs.readFileSync(new URL('../outputs/hangzhou_zhongshan_reference_v2/index.html',import.meta.url),'utf8');
const client=fs.readFileSync(new URL('./place_reference_client.js',import.meta.url),'utf8');
const tick=()=>new Promise(resolve=>setImmediate(resolve));let saved=null,exportedBlob=null,failSave=false,captures=0;
function open(local={}){const dom=new JSDOM(html,{url:'http://127.0.0.1:8795/',runScripts:'outside-only'}),w=dom.window;w.setTimeout=()=>1;w.clearTimeout=()=>{};w.Blob=Blob;w.URL.createObjectURL=b=>{exportedBlob=b;return 'blob:check'};w.URL.revokeObjectURL=()=>{};w.HTMLAnchorElement.prototype.click=()=>{};for(const [k,v]of Object.entries(local))w.localStorage.setItem(k,v);const map=w.document.getElementById('map');map.getBoundingClientRect=()=>({left:0,top:0,width:1000,height:720});map.setPointerCapture=()=>captures++;map.hasPointerCapture=()=>false;w.fetch=async(url,opts)=>{if(opts?.method==='POST'){if(failSave)return {ok:false,json:async()=>({error:'test disk error'})};saved=JSON.parse(opts.body);return {ok:true,json:async()=>({saved:true})}}return {ok:true,json:async()=>({state:saved})}};w.eval(client);return dom}
let dom=open(),w=dom.window;await tick();const $=id=>w.document.getElementById(id);
function fire(target,type,x,y){const e=new w.Event(type,{bubbles:true});Object.assign(e,{clientX:x,clientY:y,pointerId:1,button:0});target.dispatchEvent(e)}
function pointerClick(target,x=200,y=200){fire(target,'pointerdown',x,y);fire($('map'),'pointerup',x,y);$('map').dispatchEvent(new w.MouseEvent('click',{bubbles:true,detail:1,clientX:x,clientY:y}))}
function useTool(value){const n=w.document.querySelector(`input[name=tool][value=${value}]`);n.checked=true;n.dispatchEvent(new w.Event('change'))}
assert.equal($('map').querySelectorAll('[data-unit]').length,1569);assert.ok(!$('map').innerHTML.includes('NaN'));
// Start on a unit, end on SVG: the original immediate-capture implementation
// lost this unit and never selected it. No capture is needed for a click.
useTool('units');let unit=$('map').querySelector('[data-unit]'),id=unit.dataset.unit;pointerClick(unit);assert.equal(captures,0);assert.match($('counts').textContent,/小面 1/);assert.equal($('map').querySelector(`[data-unit=${id}]`).getAttribute('fill'),'#84bc97');
pointerClick($('map').querySelector(`[data-unit=${id}]`));assert.match($('counts').textContent,/小面 0/);
// Dragging pans but does not create an annotation.
unit=$('map').querySelector('[data-unit]');const vb=$('map').getAttribute('viewBox');fire(unit,'pointerdown',200,200);fire($('map'),'pointermove',240,230);fire($('map'),'pointerup',240,230);assert.equal(captures,1);assert.notEqual($('map').getAttribute('viewBox'),vb);assert.match($('counts').textContent,/小面 0/);
useTool('draw');pointerClick($('map'),200,200);pointerClick($('map'),350,200);pointerClick($('map'),350,350);assert.match($('drawing-status').textContent,/3 个拐点/);$('finish-drawing').click();assert.equal($('map').querySelectorAll('[data-shape]').length,1);assert.match($('counts').textContent,/圈选 1/);
$('save').click();await tick();assert.equal(saved.shapes.length,1);assert.equal(saved.shapes[0].points.length,3);assert.equal(saved.shapes[0].value,'inside');assert.equal(Object.keys(saved.labels).length,0);
$('export').click();const out=JSON.parse(await exportedBlob.text());assert.equal(out.shapes.length,1);assert.equal(out.source_manifest.projection,'EPSG:32651');assert.ok(Array.isArray(out.source_manifest.display_origin_m));
// A bow-tie must not be accepted as a finished area.
pointerClick($('map'),200,200);pointerClick($('map'),350,350);pointerClick($('map'),200,350);pointerClick($('map'),350,200);$('finish-drawing').click();assert.match($('error').textContent,/相交/);assert.equal($('map').querySelectorAll('[data-shape]').length,1);$('cancel-drawing').click();
failSave=true;$('save').click();await tick();assert.match($('error').textContent,/保存未成功/);failSave=false;
const local=Object.fromEntries(Array.from({length:w.localStorage.length},(_,i)=>{const k=w.localStorage.key(i);return [k,w.localStorage.getItem(k)]}));dom.window.close();dom=open(local);w=dom.window;await tick();assert.equal($('map').querySelectorAll('[data-shape]').length,1);assert.match($('status').textContent,/恢复/);dom.window.close();
console.log('PASS: real pointer sequence with SVG-retargeted release selects once; drag does not select; 1,569 fine faces; freehand/validation/save/export/restore and disk-error retention. No production labels written.');
