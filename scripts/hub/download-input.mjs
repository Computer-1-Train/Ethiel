import { pathToFileURL } from 'node:url';
import { join } from 'node:path';
import { rm, rename } from 'node:fs/promises';
import { openInputStore } from './input-store.mjs';
import { check, digest, hexHash, manifestLimit, manifestName, phaseOK, datasetRevision, validateManifest,
  verifyLocalFile, allocationFor, integer, datasetInfo } from './dataset-metadata.mjs';

export async function readManifest(data,phase,expected) {
  check(phaseOK(phase),'Expected phase pretrain or sft');
  const blob=await data.blob(`${phase}/${manifestName}`);
  check(blob && blob.size>0 && blob.size<=manifestLimit,`Missing or invalid ${phase}/${manifestName}; prepare and upload a sealed dataset`);
  const text=await blob.text(), sha256=digest(text);
  if(expected!==undefined) check(hexHash(expected) && expected===sha256,'Dataset manifest differs from the pinned training plan');
  return {manifest:validateManifest(JSON.parse(text),phase),sha256};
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
  await transfer(data,manifest.tokenizer.file,tok,manifest.tokenizer);
}
// The same downloader is used by the worker, validation, held-out test and CLI.
export async function downloadInput({data,manifest,role,shard,tok,path,bin}) {
  check(['worker','validation','test'].includes(role),'Expected worker, validation or test download');
  const entry=role==='worker'?manifest.training[integer(shard,0,manifest.training.length-1,'shard')]:manifest[role];
  await downloadTokenizer(data,manifest,tok);
  await transfer(data,`${manifest.phase}/${entry.file}`,path,entry);
  try {
    const info=datasetInfo(bin,tok,path);
    check(info.phase===manifest.phase && info.context===manifest.context && info.records===entry.records &&
          info.targets===entry.targets && info.identity===entry.identity,`Ethiel metadata mismatch: ${entry.file}`);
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
      shard=allocationFor(manifest,process.env.MODEL_CHANNEL==='production'?1:r)[w].shard;
      if(DATA_SHARD!==undefined) check(integer(DATA_SHARD,0,manifest.training.length-1,'DATA_SHARD')===shard,'Worker/shard assignment mismatch');
    }
    const tok=join(out,'tokenizer.ethtok'), path=join(out,role==='worker'?'train.ethdata':`${role}.ethdata`);
    const entry=await downloadInput({data:remote,manifest,role,shard,tok,path,bin:process.env.ETHIEL_BINARY??'./build/ethiel'});
    console.log(JSON.stringify({role,source:remote.location,revision:DATA_REVISION,manifestSha256:sha256,tok,path,entry}));
  } catch(e) { console.error(e.message); process.exitCode=1; }
}
