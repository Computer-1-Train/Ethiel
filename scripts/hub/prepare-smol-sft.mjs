// Read pinned original Parquet ranges; keep only small local prepared datasets.
import {execFileSync} from 'node:child_process';
import {mkdir, mkdtemp, rm, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {parquetMetadataAsync,parquetReadObjects} from 'hyparquet';
import {compressors} from 'hyparquet-compressors';
import {check,datasetInfo,digest,fileFacts,verifyLocalFile} from './dataset-metadata.mjs';
import {sourceFile} from './source-ranges.mjs';
import {Hub} from './transport.mjs';

const source={repo:'HuggingFaceTB/smol-smoltalk',revision:'f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc'};
const base={repo:'Nexuss0781/ethiel',revision:'284e1a77adb63b736c96967647930e9e45ea9a12',folder:'Ethiel-7B-351'};
const file=(path,bytes)=>({path:`data/${path}.parquet`,bytes});
const test=file('test-00000-of-00001',48177022);
const train=[229710350,230298184,230587255,231879938].map((bytes,i)=>file(`train-0000${i}-of-00004`,bytes));
const out=process.argv[2], bin='./build/ethiel', context=256, want={test:200,validation:500,train:5000};
const seen=new Set();
let work, phase='initialize';
function clean(messages) {
  if(!Array.isArray(messages) || messages.length<2 || messages.length>8) return null;
  let role='user', first;
  const lines=[];
  for(const [i,m] of messages.entries()) {
    if(typeof m?.content!=='string') return null;
    const text=m.content.normalize('NFC').trim();
    if(!text || text.length>4096 || /[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/u.test(text)) return null;
    if(i!==0 || m.role!=='system') {
      if(m.role!==role) return null;
      if(role==='user' && first===undefined) first=text;
      role=role==='user'?'assistant':'user';
    }
    lines.push(`${m.role}:${text.replace(/[\\\n\r\t]/g,x=>({'\\':'\\\\','\n':'\\n','\r':'\\r','\t':'\\t'}[x]))}`);
  }
  if(first===undefined || role!=='user') return null;
  return {line:lines.join('\t'),promptSha256:digest(first.normalize('NFKC').toLowerCase().replace(/\s+/gu,' ').trim())};
}
async function scanner(spec) {
  const input=await sourceFile(source,spec);
  const metadata=await parquetMetadataAsync(input,{initialFetchSize:8,geoparquet:false});
  const rows=Number(metadata.num_rows);
  check(Number.isSafeInteger(rows) && rows>0,'Invalid source row count');
  // Deterministic, spread-out traversal over bounded blocks, rather than just the first file/rows.
  const block=512, order=Array.from({length:Math.ceil(rows/block)},(_,i)=>i);
  let state=42;
  for(let i=order.length-1;i>0;--i) {
    state=(Math.imul(1664525,state)+1013904223)>>>0;
    const j=state%(i+1); [order[i],order[j]]=[order[j],order[i]];
  }
  return {async batch() {
    if(!order.length) return null;
    const start=order.pop()*block, end=Math.min(rows,start+block);
    const batch=await parquetReadObjects({file:input,metadata,rowStart:start,rowEnd:end,columns:['messages','source'],compressors,geoparquet:false});
    check(batch.length===end-start,'Incomplete SFT source range');
    return batch.map((r,i)=>({row:start+i,file:spec.path,category:r.source,...clean(r.messages)})).filter(r=>r.line);
  }};
}
async function gather(scanners,keys,tok,selection) {
  const entries=Object.fromEntries(keys.map(key=>[key,[]]));
  let k=0;
  while(k<keys.length) {
    let more=false;
    for(const scan of scanners) {
      const batch=await scan.batch();
      if(!batch) continue;
      more=true;
      if(!batch.length) continue;
      const lines=execFileSync(bin,['filter-sft','--tokenizer',tok,'--context',String(context)],
        {input:batch.map(r=>r.line).join('\n')+'\n',encoding:'utf8',maxBuffer:8*1024*1024});
      const allowed=new Set(lines.trimEnd().split('\n'));
      for(const r of batch) {
        if(!allowed.has(r.line) || seen.has(r.promptSha256)) continue;
        seen.add(r.promptSha256);
        const key=keys[k];
        entries[key].push(r.line);
        const {line,...meta}=r;
        selection[key].push({...meta,conversationSha256:digest(line)});
        if(entries[key].length===want[key] && ++k===keys.length) return entries;
      }
    }
    check(more,`Not enough unique short conversations for ${keys[k]}`);
  }
  return entries;
}
try {
  check(out,'Usage: node scripts/hub/prepare-smol-sft.mjs OUT_DIR');
  await mkdir(out,{recursive:true});
  work=await mkdtemp(join(tmpdir(),'ethiel-smol-sft-'));
  const tok=join(out,'tokenizer.ethtok'), hub=new Hub('model',base.repo,base.revision);
  const archive=await hub.json(`${base.folder}/archive.json`);
  check(archive?.parameters===351085056,'Unexpected base model archive');
  await hub.download(`${base.folder}/tokenizer.ethtok`,tok);
  await verifyLocalFile(tok,archive.files['tokenizer.ethtok']);
  // From the published test split take test and validation first. Exclude normalized first-user duplicates across all three splits.
  const selection={test:[],validation:[],train:[]};
  phase='select official test-source holdouts';
  const held=await gather([await scanner(test)],['test','validation'],tok,selection);
  phase='select training rows';
  const training=await gather(await Promise.all(train.map(scanner)),['train'],tok,selection);
  const subsets={};
  for(const [split,lines] of Object.entries({...held,...training})) {
    phase=`prepare ${split}`;
    const dest=join(out,`${split}.ethdata`);
    execFileSync(bin,['prepare','--phase','sft','--context',String(context),'--input','-','--out',dest,'--tokenizer',tok],
      {input:lines.join('\n')+'\n',stdio:['pipe','ignore','inherit']});
    const info=datasetInfo(bin,tok,dest);
    check(info.records===want[split] && info.phase==='sft','Prepared row count changed');
    subsets[split]={...info,...await fileFacts(dest)};
  }
  const manifest={schema:'ethiel.sft-pilot.v1',source,base,context,selectionSeed:42,
    deduplication:'NFKC, lowercase, whitespace-normalized first user prompt across all splits',subsets,
    tokenizer:await fileFacts(tok),baseCheckpoint:archive.files['checkpoint.ethckpt'],selection};
  await writeFile(join(out,'manifest.json'),JSON.stringify(manifest)+'\n');
  console.log(`::notice title=Ethiel SFT data prepared::${JSON.stringify({source,subsets,trainingStarted:false})}`);
} catch(e) {
  console.error(`::error title=Ethiel SFT data preparation failed::${phase}: ${e.message.split('\n')[0]}`);
  process.exitCode=1;
} finally { if(work) await rm(work,{recursive:true,force:true}); }
