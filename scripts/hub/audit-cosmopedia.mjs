// Read-only size, range I/O and native-token audit. Never loads or updates model weights.
import {listFiles} from '@huggingface/hub';
import {parquetReadObjects} from 'hyparquet';
import {compressors} from 'hyparquet-compressors';
import {execFileSync} from 'node:child_process';
import {mkdir,mkdtemp,rm,writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {check,datasetInfo,digest,verifyLocalFile} from './dataset-metadata.mjs';
import {httpParquet,sourceFooter} from './source-ranges.mjs';
import {Hub} from './transport.mjs';

const source={repo:'HuggingFaceTB/smollm-corpus',revision:'3ba9d605774198c5868892d7a8deda78031a781f',column:'text'};
const tokenizer={repo:'Nexuss0781/ethiel',revision:'284e1a77adb63b736c96967647930e9e45ea9a12',folder:'Ethiel-7B-351'};
const bins=20,sampleRows=2048,context=256,bin='./build/ethiel',out=process.argv[2];
let phase='list immutable inventory',work;
const sum=(xs,k)=>xs.reduce((n,x)=>n+x[k],0);
const tally=(m,k)=>m.set(k,(m.get(k)??0)+1);
const counts=m=>Object.fromEntries([...m.entries()].sort((a,b)=>b[1]-a[1]||a[0].localeCompare(b[0])));
try {
  check(out,'Usage: node scripts/hub/audit-cosmopedia.mjs REPORT_DIR');
  const files=[];
  for await(const f of listFiles({repo:{type:'dataset',name:source.repo},revision:source.revision,path:'cosmopedia-v2'})) {
    check(f.type==='file' && /^cosmopedia-v2\/train-\d{5}-of-00104\.parquet$/.test(f.path) &&
      Number.isSafeInteger(f.size) && f.size>0,'Unexpected dataset inventory entry');
    files.push({path:f.path,bytes:f.size});
  }
  files.sort((a,b)=>a.path.localeCompare(b.path));
  check(files.length===104 && new Set(files.map(f=>f.path)).size===104 && sum(files,'bytes')===122361137711,'Inventory does not match the pinned published dataset');
  await mkdir(out,{recursive:true});
  work=await mkdtemp(join(tmpdir(),'ethiel-cosmopedia-'));
  phase='verify the exact Ethiel tokenizer';
  const hub=new Hub('model',tokenizer.repo,tokenizer.revision), tok=join(work,'tokenizer.ethtok');
  const archive=await hub.json(`${tokenizer.folder}/archive.json`);
  await hub.download(`${tokenizer.folder}/tokenizer.ethtok`,tok);
  await verifyLocalFile(tok,archive.files['tokenizer.ethtok']);
  const parts=[], seen=new Set(), audience=new Map(), format=new Map(), seed=new Map();
  for(let i=0;i<bins;++i) {
    const spec=files[Math.floor((i+.5)*files.length/bins)];
    phase=`audit ${spec.path}`;
    const url=`https://huggingface.co/datasets/${source.repo}/resolve/${source.revision}/${spec.path}`;
    let networkBytes=0, calls=0;
    const reader=()=>{
      const remote=httpParquet(url,spec);
      return {byteLength:spec.bytes,async slice(start,end){const bytes=await remote.slice(start,end);networkBytes+=bytes.byteLength;++calls;return bytes;}};
    };
    const {file,metadata,rows}=await sourceFooter(source,spec,reader);
    const start=Math.floor((rows-sampleRows)*((i*53%101)+.5)/101), end=start+sampleRows;
    check(start>=0 && end<=rows,'Insufficient source rows');
    const raw=await parquetReadObjects({file,metadata,rowStart:start,rowEnd:end,
      columns:['text','token_length','audience','format','seed_data'],compressors,geoparquet:false});
    check(raw.length===sampleRows,'Unexpected sample row count');
    let mistralTargets=0, blanks=0, duplicates=0;
    const clean=[];
    for(const r of raw) {
      const text=typeof r.text==='string'?r.text.replace(/[\r\n]+/g,' ').trim():'';
      if(!text) {++blanks;continue;}
      const key=digest(text.replace(/\s+/gu,' '));
      if(seen.has(key)) {++duplicates;continue;}
      seen.add(key);
      clean.push(text);
      const tokens=Number(r.token_length);
      check(Number.isSafeInteger(tokens) && tokens>0,'Missing source token length');
      mistralTargets+=tokens;
      tally(audience,r.audience??'unknown'); tally(format,r.format??'unknown'); tally(seed,r.seed_data??'unknown');
    }
    const temp=join(work,'sample.ethdata');
    execFileSync(bin,['prepare','--phase','pretrain','--context',String(context),'--input','-','--out',temp,'--tokenizer',tok],
      {input:clean.join('\n')+'\n',stdio:['pipe','ignore','inherit']});
    const {records,targets}=datasetInfo(bin,tok,temp);
    await rm(temp);
    const part={worker:i,...spec,fileRows:rows,start,end,sourceRows:raw.length,acceptedRows:clean.length,blanks,duplicates,
      mreTokens:mistralTargets,ethielRecords:records,ethielTargets:targets,networkBytes,rangeRequests:calls};
    parts.push(part);
    console.log(JSON.stringify(part));
  }
  const sample={files:parts.length,sourceRows:sum(parts,'sourceRows'),acceptedRows:sum(parts,'acceptedRows'),
    exactDuplicates:sum(parts,'duplicates'),blankRows:sum(parts,'blanks'),mistralTokens:sum(parts,'mreTokens'),
    ethielRecords:sum(parts,'ethielRecords'),ethielTargets:sum(parts,'ethielTargets'),totalBytesRead:sum(parts,'networkBytes'),
    rangeRequests:sum(parts,'rangeRequests'),selectedFileBytes:sum(parts,'bytes'),
    workerTargetRange:[Math.min(...parts.map(p=>p.ethielTargets)),Math.max(...parts.map(p=>p.ethielTargets))],
    audience:counts(audience),format:counts(format),seed:counts(seed)};
  const report={source,tokenizer,context,inventory:{parquetFiles:files.length,fullFileBytes:sum(files,'bytes')},sample,parts,trainingStarted:false};
  await writeFile(join(out,'report.json'),JSON.stringify(report,null,2)+'\n');
  console.log(`::notice title=Cosmopedia v2 audit totals::${JSON.stringify({inventory:report.inventory,sample,trainingStarted:false})}`);
  console.log(`::notice title=Audited Cosmopedia v2 file indices::${JSON.stringify(parts.map(p=>[Number(p.path.match(/train-(\d+)/)[1]),p.start,p.end,p.ethielTargets]))}`);
} catch(e) {
  console.error(`::error title=Cosmopedia v2 data audit failed::${phase}: ${e.message.split('\n')[0]}`);
  process.exitCode=1;
} finally {if(work) await rm(work,{recursive:true,force:true});}
