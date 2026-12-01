// DOM-level checks, without browser automation or production answer writes.
// npm install --prefix /tmp/pace-w5-dom-check --no-audit --no-fund jsdom
// NODE_PATH=/tmp/pace-w5-dom-check/node_modules node experiments/w5_pilot_client_checks.mjs
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {createRequire} from 'node:module';
const require=createRequire(import.meta.url);
const {JSDOM}=require('jsdom');
const page=fs.readFileSync(new URL('../outputs/w5_pilot/soho_pilot20.html',import.meta.url),'utf8');
const script=page.match(/<script>\s*([\s\S]*?)<\/script>/)[1];
const state=new Map();let failSave=false,blob=null,downloadName='';
function open(saved={}){
  const dom=new JSDOM(page,{url:'http://127.0.0.1:8793/',runScripts:'outside-only'}),w=dom.window;
  w.setTimeout=()=>1;w.clearTimeout=()=>{};w.Blob=Blob;
  w.URL.createObjectURL=value=>{blob=value;return 'blob:test'};w.URL.revokeObjectURL=()=>{};
  w.HTMLAnchorElement.prototype.click=function(){downloadName=this.download};
  w.HTMLDialogElement.prototype.showModal=function(){this.open=true};w.HTMLDialogElement.prototype.close=function(){this.open=false};
  for(const [key,value] of Object.entries(saved))w.localStorage.setItem(key,value);
  w.fetch=async(url,options)=>{
    if(url==='/api/save'){
      if(failSave)return {ok:false,json:async()=>({error:'test disk failure'})};
      const body=JSON.parse(options.body);state.set(body.annotator,body);
      return {ok:true,json:async()=>({saved:true,count:body.records.length})};
    }
    const who=new URL(url,w.location.href).searchParams.get('annotator');
    const body=state.get(who);return {ok:true,json:async()=>({draft:body?.draft||null,records:body?.records||[]})};
  };
  w.eval(script);return dom;
}
const tick=()=>new Promise(resolve=>setImmediate(resolve));
let dom=open(),w=dom.window;await tick();
const $=id=>w.document.getElementById(id);
assert.match($('progress').textContent,/已答 0/);
assert.equal($('nav').children.length,20);
assert.ok($('map').querySelectorAll('path').length>200);
assert.equal($('map').querySelector('path').getAttribute('d').startsWith('M'),true);
const initialView=$('map').getAttribute('viewBox');$('zoom-in').click();assert.notEqual($('map').getAttribute('viewBox'),initialView);
$('local').click();assert.equal($('map').getAttribute('viewBox'),initialView);
$('show-poi').checked=false;$('show-poi').dispatchEvent(new w.Event('change'));assert.equal($('map').querySelectorAll('circle title').length,0);
const choose=value=>{const n=w.document.querySelector(`input[value=${value}]`);n.checked=true;n.dispatchEvent(new w.Event('change',{bubbles:true}))};
choose('merge');$('comment').value='我熟悉这里\n第二行';$('comment').dispatchEvent(new w.Event('input'));assert.match($('progress').textContent,/已答 1/);
$('next').click();choose('both_reasonable');$('next').click();choose('insufficient_evidence');
$('save').click();await tick();assert.equal(state.get('001').records.length,3);assert.match($('status').textContent,/已保存到项目/);
assert.equal(state.get('001').records[0].value,'merge');
assert.equal(state.get('001').records[1].value,'both_reasonable');
$('export').click();const exported=await blob.text();const rows=exported.trim().split('\n').map(JSON.parse);
assert.equal(rows.length,3);assert.equal(rows[0].comment,'我熟悉这里\n第二行');assert.ok(!rows[0].blocks);assert.match(downloadName,/street_aoi_pair_v1_001/);
const local=Object.fromEntries(Array.from({length:w.localStorage.length},(_,i)=>{const k=w.localStorage.key(i);return [k,w.localStorage.getItem(k)]}));
dom.window.close();dom=open(local);w=dom.window;await tick();assert.match($('progress').textContent,/已答 3/);
// Both browser drafts and project state resume without affecting another rater.
$('annotator').value='002';$('annotator').dispatchEvent(new w.Event('change'));await tick();assert.match($('progress').textContent,/已答 0/);choose('separate');
$('annotator').value='001';$('annotator').dispatchEvent(new w.Event('change'));await tick();assert.match($('progress').textContent,/已答 3/);assert.equal(state.get('002').records[0].value,'separate');
$('clear').click();assert.match($('progress').textContent,/已答 2/);
failSave=true;$('save').click();await tick();assert.match($('notice').textContent,/保存未成功/);assert.ok(Array.from({length:w.localStorage.length},(_,i)=>w.localStorage.key(i)).some(k=>k.endsWith(':001')));
failSave=false;$('save').click();await tick();assert.equal(state.get('001').records.length,2);
$('photos').querySelector('button').click();assert.equal($('photo-dialog').open,true);$('close-photo').click();assert.equal($('photo-dialog').open,false);
dom.window.close();dom=open();w=dom.window;await tick();assert.match($('progress').textContent,/已答 2/);assert.match($('status').textContent,/恢复项目/);dom.window.close();
console.log('PASS: map generation/zoom, answer, navigation, draft reload, rater isolation, project resume, retraction, save failure/retry, real JSONL newlines, photo dialog. No production answers written.');
