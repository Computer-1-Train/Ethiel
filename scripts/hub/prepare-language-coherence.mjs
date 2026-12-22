import {pathToFileURL} from 'node:url';
// Immutable multi-source preparation: publish selections and hashes, not corpus or model files.
import {listFiles} from '@huggingface/hub';
import {parquetMetadataAsync,parquetReadObjects} from 'hyparquet';
import {compressors} from 'hyparquet-compressors';
import {execFileSync} from 'node:child_process';
import {mkdir,mkdtemp,readFile,rm,writeFile} from 'node:fs/promises';
import {performance} from 'node:perf_hooks';
import {dirname,join} from 'node:path';
import {tmpdir} from 'node:os';
import {check,datasetInfo,datasetRevision,digest,fileFacts,verifyLocalFile} from './dataset-metadata.mjs';
import {sourceFile} from './source-ranges.mjs';
import {Hub} from './transport.mjs';

const anchor={repo:'Nexuss0781/ethiel',revision:'284e1a77adb63b736c96967647930e9e45ea9a12',folder:'Ethiel-7B-351'};
const sources={
  cosmo:{repo:'HuggingFaceTB/smollm-corpus',revision:'3ba9d605774198c5868892d7a8deda78031a781f',path:'cosmopedia-v2',license:'ODC-BY',cols:['text','format','audience']},
  stories:{repo:'roneneldan/TinyStories',revision:'f54c09fd23315a6f9c86f9dc80f725de7d8f9c64',path:'data',license:'CDLA-Sharing-1.0',cols:['text']},
  web:{repo:'HuggingFaceFW/fineweb-edu',revision:'87f09149ef4734204d70ed1d046ddc9ca3f2b8f9',path:'sample/10BT',license:'ODC-BY',cols:['text','int_score','language_score']},
  tulu:{repo:'allenai/tulu-3-sft-personas-instruction-following',revision:'fe0c7d350c9b4542b8d829a6f1daa1c259f0ba0e',path:'data',license:'ODC-BY',cols:['messages']},
  squad:{repo:'rajpurkar/squad',revision:'7b6d24c440a36b6815f21b70d25016731768db1f',path:'plain_text',license:'CC-BY-SA-4.0',cols:['title','context','question','answers']},
};
const budget={cosmo:1250000,stories:750000,web:500000}, workers=20, bin='./build/ethiel';
const namespace='inputs/language-coherence/v1', norm=s=>s.normalize('NFKC').toLowerCase().replace(/\s+/gu,' ').trim();
const enc=s=>s.replace(/[\\\r\n\t]/g,c=>({'\\':'\\\\','\r':'\\r','\n':'\\n','\t':'\\t'}[c]));
const native=(args,input)=>execFileSync(bin,args,{input,encoding:'utf8',maxBuffer:16*1024*1024});
const notice=(title,o)=>console.log(`::notice title=${title}::${JSON.stringify(o)}`);
const total=(entries,k)=>entries.reduce((acc,x)=>acc+x[k],0);
let work,phase='initialize';
const readerCache=new Map();
async function reader(key,spec) {
  const id=`${key}/${spec.path}`;
  if(!readerCache.has(id)) readerCache.set(id,(async()=>{
    const file=await sourceFile(sources[key],spec);
    const metadata=await parquetMetadataAsync(file,{initialFetchSize:8,geoparquet:false});
    const rows=Number(metadata.num_rows);
    check(Number.isSafeInteger(rows) && rows>0,'Invalid Parquet file size');
    return {file,metadata,rows};
  })());
  return readerCache.get(id);
}
async function range(key,spec,start,end) {
  const {file,metadata,rows}=await reader(key,spec);
  check(Number.isSafeInteger(start) && Number.isSafeInteger(end) && start>=0 && start<end && end<=rows,'Invalid half-open range');
  const data=await parquetReadObjects({file,metadata,rowStart:start,rowEnd:end,columns:sources[key].cols,compressors,geoparquet:false});
  check(data.length===end-start,'Incorrect decoded Parquet row count');
  return data;
}
function document(key,row) {
  if(typeof row.text!=='string') return '';
  if(key==='cosmo' && (!['middle_school_students','college_students','general','children','young_children'].includes(row.audience) ||
    typeof row.format!=='string' || !/^(textbook|story|dialogue|wikihow|e-learning_module)/.test(row.format))) return '';
  if(key==='web' && (Number(row.int_score)<3 || !Number.isFinite(Number(row.language_score)) || Number(row.language_score)<0.9)) return '';
  const s=row.text.normalize('NFC').replace(/[\r\n]+/g,' ').trim();
  return s.length>=80 && s.length<=24000 && !/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/u.test(s)?s:'';
}
function conversation(key,row) {
  let messages=row.messages;
  if(key==='squad') {
    const answer=row.answers?.text?.[0];
    if(![row.title,row.context,row.question,answer].every(x=>typeof x==='string' && x.trim()) || !row.context.includes(answer)) return null;
    messages=[{role:'user',content:`Read the passage and answer the question using only the passage.\n\nPassage: ${row.context}\n\nQuestion: ${row.question}`},
      {role:'assistant',content:answer}];
  }
  if(!Array.isArray(messages) || messages.length!==2 || messages[0]?.role!=='user' || messages[1]?.role!=='assistant') return null;
  const text=messages.map(m=>typeof m.content==='string'?m.content.normalize('NFC').trim():'');
  if(text.some(s=>!s || s.length>5000 || /[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/u.test(s))) return null;
  return {line:`user:${enc(text[0])}\tassistant:${enc(text[1])}`,
    fingerprint:digest(norm(key==='squad'?row.question:text[0])),group:key==='squad'?digest(norm(row.title)):null};
}
function encodeMask(idx,length) {
  const result=Buffer.alloc(Math.ceil(length/8));
  for(const i of idx) result[i>>3]|=1<<(i&7);
  return result.toString('base64');
}
const picked=(mask,i)=>(mask[i>>3]&(1<<(i&7)))!==0;
async function batchPre(key,spec,start,end,tok,seen,cap) {
  const candidates=(await range(key,spec,start,end)).map((row,i)=>({line:document(key,row),i})).filter(r=>r.line);
  if(!candidates.length) return {lines:[],span:null,targets:0};
  const counts=native(['pretrain-lengths','--tokenizer',tok],candidates.map(x=>x.line).join('\n')+'\n').trim().split('\n').map(Number);
  check(counts.length===candidates.length && counts.every(n=>Number.isSafeInteger(n)&&n>0),'Invalid token count');
  const lines=[],indices=[];
  let targets=0;
  for(const [j,{line,i}] of candidates.entries()) {
    const n=counts[j], key=digest(norm(line));
    if(n>4096 || n<32 || n+targets>cap || seen.has(key)) continue;
    seen.add(key); targets+=n; lines.push(line);indices.push(i);
  }
  return {lines,span:lines.length?{key,...spec,start,end,mask:encodeMask(indices,end-start),count:lines.length}:null,targets};
}
async function preSlice(key,spec,start,stop,tok,seen,cap) {
  const spans=[],lines=[];
  let targets=0;
  for(let at=start; at<stop && cap-targets>2048; at+=2048) {
    const r=await batchPre(key,spec,at,Math.min(at+2048,stop),tok,seen,cap-targets);
    lines.push(...r.lines); if(r.span) spans.push(r.span); targets+=r.targets;
  }
  check(targets>=cap-2048,`${key} ${spec.path}: filled only ${targets}/${cap} targets from lane ${start}:${stop}`);
  return {spans,lines,targets};
}
function auditSelections(units) {
  const seen=new Map();
  for(const unit of units) for(const span of unit.spans) {
    const id=`${span.key}:${span.path}`, rows=seen.get(id)??new Set();
    seen.set(id,rows);
    const mask=Buffer.from(span.mask,'base64'); let n=0;
    for(let i=span.start;i<span.end;++i) if(picked(mask,i-span.start)) {
      check(!rows.has(i),`Duplicate source row in ${id}`); rows.add(i); ++n;
    }
    check(n===span.count,'Selection bitmap count differs from manifest');
  }
}
async function getFiles(key) {
  const s=sources[key], fs=[];
  for await(const f of listFiles({repo:{type:'dataset',name:s.repo},revision:s.revision,path:s.path})) {
    if(f.type==='file' && f.path.endsWith('.parquet')) fs.push({path:f.path,bytes:f.size});
  }
  return fs.sort((a,b)=>a.path.localeCompare(b.path));
}
async function prepared(lines,tok,path,phase,context) {
  check(lines.length>0,'Cannot prepare an empty split');
  native(['prepare','--phase',phase,'--context',String(context),'--input','-','--out',path,'--tokenizer',tok],lines.join('\n')+'\n');
  return {...datasetInfo(bin,tok,path),...await fileFacts(path)};
}
async function tokenizer(tok) {
  const hub=new Hub('model',anchor.repo,anchor.revision), archive=await hub.json(`${anchor.folder}/archive.json`);
  const origin=`${anchor.folder}/tokenizer.ethtok`;
  await hub.download(origin,tok);
  await verifyLocalFile(tok,archive.files['tokenizer.ethtok']);
  return await fileFacts(tok);
}
async function sftSlice(key,spec,start,end,tok,seen,groups,split,want,max=2048) {
  const spans=[],lines=[];
  for(let at=start; at<end && lines.length<want; at+=max) {
    const stop=Math.min(at+max,end), data=await range(key,spec,at,stop);
    const candidates=data.map((row,i)=>({i,c:conversation(key,row)})).filter(r=>r.c);
    if(!candidates.length) continue;
    const allowed=new Set(native(['filter-sft','--tokenizer',tok,'--context','512'],candidates.map(r=>r.c.line).join('\n')+'\n').trimEnd().split('\n'));
    const ix=[];
    for(const {c,i} of candidates) {
      if(!allowed.has(c.line) || seen.has(c.fingerprint) || (c.group && groups.has(c.group) && groups.get(c.group)!==split)) continue;
      seen.add(c.fingerprint); if(c.group) groups.set(c.group,split);
      lines.push(c.line);ix.push(i);
      if(lines.length===want) break;
    }
    if(ix.length) spans.push({key,...spec,start:at,end:stop,mask:encodeMask(ix,stop-at),count:ix.length});
  }
  check(lines.length===want,`${split}: found only ${lines.length}/${want} ${key} examples`);
  return {lines,spans};
}
async function plan(out) {
  await mkdir(out,{recursive:true});
  const tok=join(work,'tokenizer.ethtok'), tokFacts=await tokenizer(tok);
  phase='list pinned datasets';
  const files=Object.fromEntries(await Promise.all(Object.keys(sources).map(async key=>[key,await getFiles(key)])));
  const st=files.stories.filter(f=>f.path.includes('/train-')), sv=files.stories.find(f=>f.path.includes('/validation-'));
  const sqt=files.squad.find(f=>f.path.includes('/train-')), sqv=files.squad.find(f=>f.path.includes('/validation-'));
  check(files.cosmo.length===104 && st.length===4 && sv && files.web.length>=6 && files.tulu.length===1 && sqt && sqv,'Unexpected source inventory');
  const seen=new Set(), mix=[], held={};
  for(const [j,split] of ['validation','test'].entries()) {
    const src={cosmo:files.cosmo[j?103:0],stories:sv,web:files.web[4+j]};
    const spans=[],lines=[],components={};
    for(const [key,spec] of Object.entries(src)) {
      phase=`pretraining ${split} ${key}`;
      const {rows}=await reader(key,spec), start=key==='stories'?j*Math.floor(rows/2):0;
      const result=await preSlice(key,spec,start,Math.min(start+2048,rows),tok,seen,80000);
      spans.push(...result.spans);lines.push(...result.lines);
      components[key]={documents:result.lines.length,targets:result.targets};
    }
    held[split]={spans,components,stats:await prepared(lines,tok,join(work,'pre.ethdata'),'pretrain',256)};
  }
  const started=performance.now();
  for(let i=0;i<workers;++i) {
    const src={cosmo:files.cosmo[Math.floor((i+.5)*files.cosmo.length/workers)],stories:st[i%4],web:files.web[i%4]};
    const spans=[],lines=[],components={};
    for(const [key,spec] of Object.entries(src)) {
      phase=`pretraining worker ${i} ${key}`;
      const {rows}=await reader(key,spec), lane=Math.floor(i/4), width=Math.floor(rows/5);
      const start=key==='cosmo'?Math.floor((rows-10000)*((i*53%101)+.5)/101):lane*width+128;
      const end=key==='cosmo'?Math.min(rows,start+10000):Math.min((lane+1)*width,start+16384);
      const r=await preSlice(key,spec,start,end,tok,seen,budget[key]);
      spans.push(...r.spans);lines.push(...r.lines);
      components[key]={documents:r.lines.length,targets:r.targets};
    }
    const stats=await prepared(lines,tok,join(work,'pre.ethdata'),'pretrain',256);
    check(stats.targets===total(Object.values(components),'targets'),'C++ preparation and budget counters disagree');
    mix.push({worker:i,spans,components,stats});
    console.log(`Worker ${i}: ${stats.records} native records, ${stats.targets} targets`);
  }
  const pt={schema:'ethiel.language-mixture.v1',phase:'pretrain',context:256,tokenizer:{...anchor,...tokFacts},sources,
    training:mix,...held,budgetPerWorker:budget,policy:'Cross-source exact normalized document dedup; heldouts selected first; full accepted documents, native windows; no near-duplicate claim.'};
  const data={};
  const pSeen=new Set(), groups=new Map();
  const tulu=files.tulu[0], tuluRows=(await reader('tulu',tulu)).rows, squadTestRows=(await reader('squad',sqv)).rows;
  for(const [split,tWant,sWant] of [['test',120,80],['validation',300,200],['train',3000,2000]]) {
    phase=`final SFT ${split}`;
    const i=split==='test'?0:split==='validation'?1:2, squad=i===2?sqt:sqv;
    const a=await sftSlice('tulu',tulu,i*4096,i===2?tuluRows:(i+1)*4096,tok,pSeen,groups,split,tWant);
    const b=await sftSlice('squad',squad,i===2?0:i*Math.floor(squadTestRows/2),
      i===2?(await reader('squad',sqt)).rows:i===0?Math.floor(squadTestRows/2):squadTestRows,tok,pSeen,groups,split,sWant);
    const stats=await prepared([...a.lines,...b.lines],tok,join(work,'sft.ethdata'),'sft',512);
    check(stats.records===tWant+sWant,'Prepared SFT size mismatch');
    data[split]={spans:[...a.spans,...b.spans],components:{tulu:tWant,squad:sWant},stats};
  }
  const sft={schema:'ethiel.language-mixture.v1',phase:'sft',context:512,tokenizer:pt.tokenizer,sources,
    policy:'Assistant-only targets; no truncation; unique normalized user questions; SQuAD heldout article titles never assigned to another split; book-keeping does not prove cross-campaign independence.',...data};
  auditSelections([...mix,...Object.values(held)]);
  auditSelections(Object.values(data));
  const documents=key=>total(mix.map(x=>x.components[key]),'documents');
  const targets=key=>total(mix.map(x=>x.components[key]),'targets');
  const report={trainingStarted:false,firstBlock:{workers,targets:total(mix.map(x=>x.stats),'targets'),records:total(mix.map(x=>x.stats),'records'),
    sources:Object.fromEntries(Object.keys(budget).map(k=>[k,{documents:documents(k),targets:targets(k)}])),
    workerTargetRange:[Math.min(...mix.map(x=>x.stats.targets)),Math.max(...mix.map(x=>x.stats.targets))],
    validation:pt.validation.stats,test:pt.test.stats},finalSft:Object.fromEntries(Object.entries(data).map(([k,v])=>[k,v.stats])),
    dataPreparationSeconds:(performance.now()-started)/1000};
  const names=[['pretrain.json',pt],['sft.json',sft],['report.json',report]];
  const contents=names.map(([name,x])=>[name,JSON.stringify(x)+'\n']);
  for(const [name,text] of contents) await writeFile(join(out,name),text);
  phase='re-materialize one mixed assignment and the final SFT test';
  await materializeCoherence(pt,'worker-0',join(work,'proof-pre.ethdata'),tok);
  await materializeCoherence(sft,'test',join(work,'proof-sft.ethdata'),tok);
  phase='publish and read back metadata only';
  const hub=new Hub('model',anchor.repo), head=await hub.snapshotModel();
  const current=await head.blob(`${namespace}/pretrain.json`);
  const rev=current?head.revision:(await hub.publish('Prepare coherence pretraining and separate final SFT manifests',
    contents.map(([name,text])=>[`${namespace}/${name}`,new Blob([text])]),undefined,head.revision))?.commit?.oid;
  check(datasetRevision(rev),'No immutable metadata commit');
  const snap=new Hub('model',anchor.repo,rev);
  for(const [name,text] of contents) check(digest(await (await snap.blob(`${namespace}/${name}`))?.text()??'')===digest(text),`Manifest mismatch: ${name}`);
  notice('Prepared Ethiel coherence corpora',{revision:rev,path:namespace,...report});
}
export function validateCoherence(m,expected) {
  check(m.schema==='ethiel.language-mixture.v1' && ['pretrain','sft'].includes(m.phase) && m.context===(m.phase==='pretrain'?256:512),
    'Invalid language mixture manifest');
  check(JSON.stringify(m.sources)===JSON.stringify(sources),'Unexpected pinned source catalog');
  check(m.phase===expected && m.tokenizer?.repo===anchor.repo && m.tokenizer?.revision===anchor.revision &&
    m.tokenizer?.folder===anchor.folder && /^[a-f0-9]{64}$/.test(m.tokenizer.sha256),'Unexpected mixture tokenizer or phase');
  const units=[m.validation,m.test,...(m.phase==='pretrain'?m.training:[m.train])];
  if(m.phase==='pretrain') check(m.training.length===20 && m.training.every((u,i)=>u.worker===i),'Expected exactly twenty ordered mixture assignments');
  check(units.every(x=>x?.spans?.length && /^[0-9]+$/.test(x.stats?.identity) &&
    /^[a-f0-9]{64}$/.test(x.stats?.sha256) && [x.stats.records,x.stats.targets,x.stats.bytes].every(n=>Number.isSafeInteger(n)&&n>0)),
    'Invalid mixture assignments or dataset facts');
  auditSelections(units);
  return m;
}
export async function materializeCoherence(m,role,out,tok,binary=bin) {
  const unit=role==='validation'||role==='test'||(role==='train'&&m.phase==='sft')?m[role]:
    m.phase==='pretrain'&&/^worker-\d+$/.test(role)?m.training[Number(role.slice(7))]:null;
  check(unit?.spans?.length,'Invalid data role');
  await mkdir(dirname(out),{recursive:true});
  await verifyLocalFile(tok,m.tokenizer);
  const lines=[];
  for(const r of unit.spans) {
    const b=Buffer.from(r.mask,'base64');
    check(b.length===Math.ceil((r.end-r.start)/8) && b.toString('base64')===r.mask,'Invalid row selection mask');
    const rows=await range(r.key,{path:r.path,bytes:r.bytes},r.start,r.end);
    let n=0;
    for(let i=0;i<rows.length;++i) if(picked(b,i)) {
      const text=m.phase==='pretrain'?document(r.key,rows[i]):conversation(r.key,rows[i])?.line;
      check(text,'Selected row no longer passes preparation');
      lines.push(text);++n;
    }
    check(n===r.count,'Selected row count changed');
  }
  const temporary=await mkdtemp(join(dirname(out),'.mixture-'));
  try {
    const built=join(temporary,'verified.ethdata');
    execFileSync(binary,['prepare','--phase',m.phase,'--context',String(m.context),'--input','-','--out',built,'--tokenizer',tok],
      {input:lines.join('\n')+'\n',stdio:['pipe','ignore','inherit']});
    const result={...datasetInfo(binary,tok,built),...await fileFacts(built)};
    check(result.sha256===unit.stats.sha256 && result.targets===unit.stats.targets && result.records===unit.stats.records &&
      result.identity===unit.stats.identity,'Prepared files differ from the audited tokenization');
    const {copyFile}=await import('node:fs/promises');
    await copyFile(built,out,1); // COPYFILE_EXCL
    return result;
  } finally { await rm(temporary,{recursive:true,force:true}); }
}
if(process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href) try {
  const [mode,a,b,c]=process.argv.slice(2);
  check((mode==='plan'&&a)||(mode==='materialize'&&a&&b&&c),'Usage: prepare-language-coherence.mjs plan REPORT_DIR | materialize MANIFEST ROLE OUTPUT');
  work=await mkdtemp(join(tmpdir(),'ethiel-coherence-'));
  if(mode==='plan') await plan(a);
  else {
    const m=JSON.parse(await readFile(a,'utf8')), tok=join(work,'tokenizer.ethtok');
    validateCoherence(m,m.phase); await tokenizer(tok);
    console.log(JSON.stringify(await materializeCoherence(m,b,c,tok)));
  }
} catch(e) {
  console.error(`::error title=Ethiel language mixture preparation failed::${phase}: ${e.message.split('\n')[0]}`);
  process.exitCode=1;
} finally {if(work) await rm(work,{recursive:true,force:true});}
