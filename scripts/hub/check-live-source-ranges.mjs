// Read-only live smoke: all split footers, a few actual rows, no corpus upload.
import {mkdtemp, rm} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {Hub} from './transport.mjs';
import {check, datasetInfo} from './dataset-metadata.mjs';
import {buildRangeManifest} from './plan-source-ranges.mjs';
import {httpParquet, readAssignedRows} from './source-ranges.mjs';
import {spawnSync} from 'node:child_process';

const source={repo:'Salesforce/wikitext',revision:process.env.SOURCE_REVISION,column:'text'};
const manifest=await buildRangeManifest({source,prefix:'wikitext-103-v1',workers:20});
check(manifest.audit.trainingRows>=1000000,'Unexpected upstream dataset');
const file=manifest.files.train[0];
const start=Math.min(100,file.groups[0]-10), end=start+10;
check(start>=0,'Unexpected first row group');
const entry={ranges:[{path:file.path,rowStart:start,rowEnd:end,groupStart:0,groupEnd:1}]};
let requested=0;
const reader=(_s,spec)=>httpParquet(`https://huggingface.co/datasets/${source.repo}/resolve/${source.revision}/${spec.path}`,spec,
  (url,opt)=>{const [,a,b]=/^bytes=(\d+)-(\d+)$/.exec(opt.headers.Range); requested+=Number(b)-Number(a)+1; return fetch(url,opt);});
const lines=[];
for await(const text of readAssignedRows(manifest,entry,reader)) lines.push(text.replace(/[\r\n]+/g,' ').trim());
check(lines.length===10 && requested<file.bytes,'Expected ten rows and a partial file read');
const dir=await mkdtemp(join(tmpdir(),'ethiel-live-range-'));
try {
  const t=manifest.tokenizer,tok=join(dir,t.file),out=join(dir,'probe.ethdata');
  await new Hub('model',t.repo,t.revision).download(t.path,tok);
  const child=spawnSync('./build/ethiel',['prepare','--phase','pretrain','--tokenizer',tok,'--context','256','--input','-','--out',out],
    {input:lines.join('\n')+'\n',stdio:['pipe','inherit','inherit']});
  check(child.status===0,'C++ preprocessing of live rows failed');
  const info=datasetInfo('./build/ethiel',tok,out);
  console.log(`::notice title=Live Parquet source ranges verified::${manifest.audit.trainingRows} upstream rows planned across 20 shards; read 10 assigned rows, using ${requested} range bytes from a ${file.bytes}-byte Parquet file; produced ${info.records} local Ethiel records. No upload or training.`);
} finally {await rm(dir,{recursive:true,force:true});}
