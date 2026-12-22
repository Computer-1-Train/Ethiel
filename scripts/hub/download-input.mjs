import { pathToFileURL } from 'node:url';
import { dirname, join } from 'node:path';
import { mkdir, rm, rename } from 'node:fs/promises';
import {spawn} from 'node:child_process';
import {Readable} from 'node:stream';
import {pipeline} from 'node:stream/promises';
import {Hub} from './transport.mjs';
import {rangeManifestLimit, isRangeManifest, readAssignedRows, validateRanges} from './source-ranges.mjs';
import {validateCoherence,materializeCoherence} from './prepare-language-coherence.mjs';
import { openInputStore } from './input-store.mjs';
import { check, digest, hexHash, manifestLimit, manifestName, phaseOK, datasetRevision, validateManifest,
  verifyLocalFile, allocationFor, integer, datasetInfo } from './dataset-metadata.mjs';

export async function readManifest(data,phase,expected) {
  check(phaseOK(phase),'Expected phase pretrain or sft');
  const coherence=data.location.prefix==='inputs/language-coherence/v1';
  const blob=await data.blob(coherence?`${phase}.json`:`${phase}/${manifestName}`);
  const source=data.location.prefix==='inputs/source-ranges';
  check(blob && blob.size>0 && blob.size<=(source||coherence?rangeManifestLimit:manifestLimit),`Missing or invalid ${phase}/${manifestName}; prepare and upload a sealed dataset`);
  const text=await blob.text(), sha256=digest(text);
  if(expected!==undefined) check(hexHash(expected) && expected===sha256,'Dataset manifest differs from the pinned training plan');
  return {manifest:(coherence?validateCoherence:source?validateRanges:validateManifest)(JSON.parse(text),phase),sha256};
}
async function transfer(data,remote,local,facts) {
  const incoming=`${local}.incoming`;
  try {
    await data.download(remote,incoming);
    await verifyLocalFile(incoming,facts);
    await rename(incoming,local);
  } finally { await rm(incoming,{force:true}); }
}
export async function downloadTokenizer(data,manifest,tok) {
  const t=manifest.tokenizer;
  if(manifest.schema==='ethiel.language-mixture.v1') {
    await transfer(new Hub('model',t.repo,t.revision),`${t.folder}/tokenizer.ethtok`,tok,t);
    return;
  }
  await transfer(isRangeManifest(manifest)?new Hub('model',t.repo,t.revision):data,
    isRangeManifest(manifest)?t.path:t.file,tok,t);
}
async function materializeRange(manifest,entry,tok,path,bin) {
  await mkdir(dirname(path),{recursive:true});
  let rows=0;
  async function* lines() {
    for await(const text of readAssignedRows(manifest,entry)) {
      ++rows;
      // Each Parquet row is one document. Flatten embedded line breaks without
      // exposing source text to a shell or writing a second temporary corpus.
      yield text.replace(/[\r\n]+/g,' ').trim()+'\n';
    }
    check(rows===entry.sourceRows,'Range materialization did not cover all assigned rows');
  }
  const child=spawn(bin,['prepare','--phase','pretrain','--tokenizer',tok,'--context',String(manifest.context),
    '--input','-','--out',path],{stdio:['pipe','ignore','inherit']});
  const done=new Promise((resolve,reject)=>{
    child.once('error',reject);
    child.once('close',(code,signal)=>code===0?resolve():reject(new Error(`Prepare failed (${signal??code})`)));
  });
  try {await Promise.all([pipeline(Readable.from(lines()),child.stdin),done]);}
  catch(e) {child.kill(); await done.catch(()=>{}); throw e;}
}
// The same downloader is used by the worker, validation, held-out test and CLI.
export async function downloadInput({data,manifest,role,shard,tok,path,bin}) {
  check(['worker','validation','test'].includes(role),'Expected worker, validation or test download');
  if(manifest.schema==='ethiel.language-mixture.v1') {
    await downloadTokenizer(data,manifest,tok);
    const result=await materializeCoherence(manifest,role==='worker'?`worker-${shard}`:role,path,tok,bin);
    return {...result,file:role==='worker'?`worker-${shard}.ethdata`:`${role}.ethdata`};
  }
  const entry=role==='worker'?manifest.training[integer(shard,0,manifest.training.length-1,'shard')]:manifest[role];
  await downloadTokenizer(data,manifest,tok);
  const source=isRangeManifest(manifest);
  try {
    if(source) await materializeRange(manifest,entry,tok,path,bin);
    else await transfer(data,`${manifest.phase}/${entry.file}`,path,entry);
    const info=datasetInfo(bin,tok,path);
    check(info.phase===manifest.phase && info.context===manifest.context && (source || (info.records===entry.records &&
          info.targets===entry.targets && info.identity===entry.identity)),`Ethiel metadata mismatch: ${entry.file}`);
    if(source) return {...entry,...info};
  } catch(e) { await rm(path,{force:true}); throw e; }
  return entry;
}

if(process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href) {
  try {
    const [role,out]=process.argv.slice(2), {DATA_REVISION,PHASE,ROUND,WORKER,DATA_SHARD,DATA_MANIFEST_SHA256}=process.env;
    check(out && ['worker','validation','test'].includes(role),'Usage: node scripts/hub/download-input.mjs {worker|validation|test} OUT_DIR');
    check(datasetRevision(DATA_REVISION),'DATA_REVISION must be an immutable Hugging Face dataset commit SHA');
    const remote=openInputStore(DATA_REVISION);
    const {manifest,sha256}=await readManifest(remote,PHASE,DATA_MANIFEST_SHA256);
    let shard;
    if(role==='worker') {
      const w=integer(WORKER,0,manifest.training.length-1,'WORKER');
      const r=integer(ROUND??'1',1,100,'ROUND');
      shard=manifest.schema==='ethiel.language-mixture.v1'?w:allocationFor(manifest,process.env.MODEL_CHANNEL==='production'?1:r)[w].shard;
      if(DATA_SHARD!==undefined) check(integer(DATA_SHARD,0,manifest.training.length-1,'DATA_SHARD')===shard,'Worker/shard assignment mismatch');
    }
    const tok=join(out,'tokenizer.ethtok'), path=join(out,role==='worker'?'train.ethdata':`${role}.ethdata`);
    const entry=await downloadInput({data:remote,manifest,role,shard,tok,path,bin:process.env.ETHIEL_BINARY??'./build/ethiel'});
    console.log(JSON.stringify({role,source:remote.location,revision:DATA_REVISION,manifestSha256:sha256,tok,path,entry}));
  } catch(e) { console.error(e.message); process.exitCode=1; }
}
