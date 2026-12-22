// Back up the complete Stage 1 production bundle without changing models/.
import {listFiles} from '@huggingface/hub';
import {appendFile, mkdtemp, rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {check, datasetRevision, fileFacts, verifyLocalFile} from './dataset-metadata.mjs';
import {readManifest} from './download-input.mjs';
import {openInputStore} from './input-store.mjs';
import {rangeKey} from './source-ranges.mjs';
import {Hub} from './transport.mjs';

const repo='Nexuss0781/ethiel', revision='a117ef098c4469416f840d8dc5b898e5794a3a5a';
const manifestRevision='131c6d3c7eb8b8a36ab0e7be400f3883fb93a987';
const series='wikipedia-en-moe-stage01-block01', round=10, workers=20, parameters=351085056;
const roundPath=`checkpoints/${series}/pretrain/round-0010`;
const notice=(title,value)=>console.log(`::notice title=${title}::${JSON.stringify(value)}`);
let work, phase='verify Stage 1';
async function tree(ref,path) {
  const files=[];
  for await(const entry of listFiles({repo:{type:'model',name:repo},revision:ref,path,recursive:true,
    accessToken:process.env.HF_TOKEN})) {
    if(entry.type==='directory') continue;
    check(entry.type==='file' && entry.path.startsWith(`${path}/`) && entry.oid &&
      entry.path.slice(path.length+1).split('/').every(s=>/^[\w.-]+$/.test(s) && s!=='.' && s!=='..'),
      'Unexpected path in Hub tree');
    files.push({name:entry.path.slice(path.length+1),oid:entry.oid,size:entry.size});
  }
  return files.sort((a,b)=>a.name.localeCompare(b.name));
}
const equal=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
try {
  const source=new Hub('model',repo,revision), main=new Hub('model',repo), head=await main.snapshotModel();
  const release=await source.json('models/result.json'), live=await head.json('models/result.json');
  check(release?.series===series && release.round===round && release.workers===workers &&
    release.revision===manifestRevision && release.modelProfile==='moe-wikipedia' && equal(release,live),
    'The pinned Stage 1 release does not match current models/');
  const data=openInputStore(manifestRevision,{ETHIEL_INPUT_MODE:'source'});
  const {manifest,sha256}=await readManifest(data,'pretrain',release.manifestSha256);
  check(manifest.source.repo==='wikimedia/wikipedia' && manifest.training.length===workers,'Unexpected Stage 1 training manifest');
  phase='audit 20 completed worker token counts';
  const assignments=await source.json(`${roundPath}/allocation.json`);
  check(assignments?.series===series && assignments.round===round && assignments.revision===manifestRevision &&
    assignments.manifestSha256===sha256 && assignments.assignments?.length===workers,'Missing pinned round allocation');
  const shards=[];
  for(const entry of manifest.training) {
    const i=entry.id, a=assignments.assignments[i];
    check(a?.worker===i && a.shard===i && a.rangeKey===rangeKey(entry) && a.sourceRows===entry.sourceRows,
      `Shard ${i}: assignment does not match manifest`);
    const markerPath=`${roundPath}/worker-${String(i).padStart(2,'0')}/state.json`;
    const m=await source.json(markerPath);
    check(m?.done && m.phase==='pretrain' && m.series===series && m.round===round && m.step===release.workerSteps &&
      m.revision===manifestRevision && m.manifestSha256===sha256 && m.worker===i && m.dataShard===i &&
      m.rangeKey===a.rangeKey && /^\d+$/.test(m.dataset??'') && Number.isSafeInteger(m.records) && m.records>0 &&
      Number.isSafeInteger(m.weight) && m.weight>=m.records,
      `Shard ${i}: missing or mismatched completed worker token count`);
    shards.push({shard:i,articles:entry.sourceRows,records:m.records,trainingTargetTokens:m.weight,datasetIdentity:m.dataset,marker:markerPath});
  }
  const tokens=shards.reduce((n,s)=>n+s.trainingTargetTokens,0);
  check(Number.isSafeInteger(tokens) && tokens>0 && shards.reduce((n,s)=>n+s.articles,0)===manifest.audit.trainingRows,
    'Invalid aggregate Stage 1 training corpus totals');
  const folder=`Ethiel-${tokens}-351`;
  notice('Verified Stage 1 dataset token count',{folder,trainingTargetTokens:tokens,workers,manifestRevision});
  phase='download and verify current models bundle';
  const original=await tree(revision,'models');
  check(equal(original,await tree(head.revision,'models')),'Live models/ tree differs from the pinned release');
  const index=await source.json('models/model.safetensors.index.json');
  const weights=[...new Set(Object.values(index?.weight_map??{}))].sort();
  const expectedWeights=Array.from({length:workers},(_,i)=>`model-${String(i+1).padStart(5,'0')}-of-00020.safetensors`);
  check(index?.metadata?.total_size===parameters*4 && equal(weights,expectedWeights) &&
    ['checkpoint.ethckpt','tokenizer.ethtok','result.json','model.safetensors.index.json',...weights]
      .every(name=>original.some(f=>f.name===name)), 'The bundle is missing expected Stage 1 files');
  check(!original.some(f=>f.name==='archive.json'),'Archive metadata would overwrite a source file');
  work=await mkdtemp(join(tmpdir(),'ethiel-stage-one-archive-'));
  const uploads=[], hashes={};
  for(const [i,f] of original.entries()) {
    const local=join(work,`source-${i}`);
    await source.download(`models/${f.name}`,local);
    hashes[f.name]=await fileFacts(local);
    check(hashes[f.name].bytes===f.size,`File size differs from Hub tree: ${f.name}`);
    if(f.name==='checkpoint.ethckpt') await verifyLocalFile(local,release.checkpoint);
    if(f.name==='tokenizer.ethtok') await verifyLocalFile(local,manifest.tokenizer);
    uploads.push([`${folder}/${f.name}`,local]);
  }
  const archive={schema:'ethiel.model-archive.v1',folder,source:{repo,revision,path:'models/'},series,round,parameters,
    dataset:{manifestRevision,manifestSha256:sha256,source:manifest.source,trainingTargetTokens:tokens,
      definition:'Sum of supervised next-token targets in the 20 prepared Stage 1 training shards, including document EOS, excluding held-out data and unscored positions. Not tokens processed by the optimizer.',shards},
    files:hashes};
  phase='publish a separate archive and verify its bytes';
  const existing=await head.json(`${folder}/archive.json`);
  if(existing) check(equal(existing,archive),'An archive with different provenance already exists');
  else check(await head.blob(`${folder}/result.json`)===null,'Refusing to overwrite an existing archive folder');
  const archiveRevision=existing?head.revision:(await main.publish(`Back up Stage 1 model to ${folder}`,
    uploads,[`${folder}/archive.json`,archive],head.revision))?.commit?.oid;
  check(datasetRevision(archiveRevision),'Missing immutable archive revision');
  const pinned=new Hub('model',repo,archiveRevision);
  check(equal(await pinned.json(`${folder}/archive.json`),archive),'Archive metadata read-back failed');
  const copied=await tree(archiveRevision,folder);
  check(equal(copied.filter(f=>f.name!=='archive.json'),original),'The archive tree is not an exact copy of models/');
  for(const {name} of original) {
    const dest=join(work,'readback');
    await pinned.download(`${folder}/${name}`,dest);
    await verifyLocalFile(dest,{file:name,...hashes[name]});
    await rm(dest);
  }
  check(equal(await tree(archiveRevision,'models'),original),'models/ changed in the archive commit');
  const url=`https://huggingface.co/${repo}/tree/${archiveRevision}/${folder}`;
  const report={folder,trainingTargetTokens:tokens,sourceRevision:revision,archiveRevision,filesVerified:original.length,
    modelPathUnchanged:true,url};
  notice('Stage 1 model backup verified',report);
  if(process.env.GITHUB_STEP_SUMMARY) await appendFile(process.env.GITHUB_STEP_SUMMARY,
    `## Stage 1 model backup verified\n\n[${folder}](${url})\n\n`+
    `- ${tokens.toLocaleString('en-US')} supervised next-token targets in Stage 1 training data\n`+
    `- ${original.length} source files byte-verified from the immutable archive\n- Production \`models/\` unchanged\n`);
} catch(e) {
  console.error(`::error title=Stage 1 model backup failed::${phase}: ${e.message.split('\n')[0]}`);
  process.exitCode=1;
} finally { if(work) await rm(work,{recursive:true,force:true}); }
