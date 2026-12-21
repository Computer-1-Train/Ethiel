// Compute a no-overlap delta by Wikimedia page ID. Never upload article text.
import {mkdir,writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {buildRangeManifest} from './plan-source-ranges.mjs';
import {check,datasetRevision,digest,manifestName} from './dataset-metadata.mjs';
import {readManifest} from './download-input.mjs';
import {openInputStore} from './input-store.mjs';
import {makeAssignments,readAssignedRows,readPageIds,filteredRangeSchema,rangeManifestLimit,validateRanges} from './source-ranges.mjs';
import {Hub} from './transport.mjs';

const stageOneManifestRevision='131c6d3c7eb8b8a36ab0e7be400f3883fb93a987';
const stageOneModelRevision='a117ef098c4469416f840d8dc5b898e5794a3a5a';
const source={repo:'answerdotai/enwiki',revision:process.env.STAGE_TWO_SOURCE_REVISION,column:'md'};
const env={...process.env,ETHIEL_INPUT_MODE:'source'}, path=`pretrain/${manifestName}`;
const out=process.argv[2];
let stage='load pinned manifests';

async function concurrent(items,n,fn) {
  let next=0;
  await Promise.all(Array.from({length:Math.min(n,items.length)},async()=>{
    while(next<items.length) {const i=next++; await fn(items[i],i);}
  }));
}
async function readIds(m,f,column) {
  const ids=new Float64Array(f.rows);
  let i=0;
  for await(const id of readPageIds(m.source,f,column)) ids[i++]=id;
  check(i===f.rows,`The page ID scan did not cover ${f.path}`);
  return ids;
}

try {
  check(out && datasetRevision(source.revision),'Pass an output directory and immutable STAGE_TWO_SOURCE_REVISION');
  await mkdir(out,{recursive:true});
  const origin=openInputStore(stageOneManifestRevision,env);
  const {manifest:prior,sha256:stageOneManifestSha256}=await readManifest(origin,'pretrain');
  check(prior.source.repo==='wikimedia/wikipedia' && prior.audit.trainingRows===6407302,'Unexpected Stage 1 corpus');
  const ledgerPath='wikipedia/campaign.json', archived=`wikipedia/stage-02/${manifestName}`;
  const saved=await origin.blob(ledgerPath);
  check(saved,'Missing stage-1 campaign ledger');
  const campaign=JSON.parse(await saved.text());
  const published=await new Hub('model',origin.location.repo,stageOneModelRevision).json('models/result.json');
  check(published?.series==='wikipedia-en-moe-stage01-block01' && published.round===10 && published.modelProfile==='moe-wikipedia',
    'Cannot verify the published Stage 1 MoE block');
  stage='read candidate Parquet footers';
  const candidate=await buildRangeManifest({source,prefix:'data/articles',workers:20,heldOutRows:256,context:prior.context,tokenizer:prior.tokenizer});
  const priorFiles=[...prior.files.train,...prior.files.validation,...prior.files.test];
  const stageOne=new Set();
  stage='scan Stage 1 page IDs';
  await concurrent(priorFiles,16,async f=>{for(const id of await readIds(prior,f,'id')) stageOne.add(id);});
  console.log(`Stage 1 exclusion set: ${stageOne.size} distinct page IDs, including both holdouts`);
  const candidateIds=[];
  stage='scan candidate page IDs';
  await concurrent(candidate.files.train,12,async(f,i)=>{candidateIds[i]=await readIds(candidate,f,'page_id');});
  const accepted=new Set();
  stage='verify filtered assignment';
  let excludedStageOneRows=0,excludedDuplicateRows=0,candidateRows=0;
  for(const [i,f] of candidate.files.train.entries()) {
    const ids=candidateIds[i];
    const mask=Buffer.alloc(Math.ceil(f.rows/8));
    for(const [row,id] of ids.entries()) {
      ++candidateRows;
      if(stageOne.has(id)) ++excludedStageOneRows;
      else if(accepted.has(id)) ++excludedDuplicateRows;
      else {accepted.add(id); mask[row>>3]|=1<<(row&7);}
    }
    f.selected=mask.toString('base64');
  }
  const audit={method:'wikimedia-page-id',stageOneManifestRevision,stageOneManifestSha256,
    stageOneDistinctIds:stageOne.size,candidateRows,excludedStageOneRows,excludedDuplicateRows};
  check(excludedStageOneRows>0 && accepted.size>512,'The source-ID join returned implausible counts');
  const m=validateRanges({...candidate,schema:filteredRangeSchema,deduplication:audit,
    ...makeAssignments(candidate.files,20,256)},'pretrain');
  check(accepted.size===m.audit.trainingRows+512,'The filtered assignment and unique ID set disagree');
  // Recheck each selected row against immutable prior IDs and verify exact coverage in canonical assignments.
  let checked=0;
  const replay=new Set();
  for(const [i,f] of m.files.train.entries()) {
    const mask=Buffer.from(f.selected,'base64');
    for(const [row,id] of candidateIds[i].entries()) if(mask[row>>3] & (1<<(row&7))) {
      check(!stageOne.has(id) && !replay.has(id),'Page ID overlap in the selected bitmap');
      replay.add(id); ++checked;
    }
  }
  check(checked===accepted.size,'Not all eligible IDs were represented in the selection');
  const entries=[...m.training,m.validation,m.test];
  stage='probe filtered article ranges';
  await concurrent(entries,8,async entry=>{
    const r=entry.ranges[0]; let matches=0;
    for await(const text of readAssignedRows(m,{ranges:[{...r,rowEnd:r.rowStart+1,groupEnd:r.groupStart+1}]})) {
      check(typeof text==='string' && text.trim().length>0,'The selected article did not return prose'); ++matches;
    }
    check(matches===1,'Filtered range probe failed');
  });
  const text=JSON.stringify(m)+'\n';
  check(Buffer.byteLength(text)<=rangeManifestLimit,'Filtered metadata manifest exceeds its size limit');
  Object.assign(campaign.stages[0],{status:'first-block-complete-full-pass-unverified',latestVerifiedModelRevision:stageOneModelRevision});
  Object.assign(campaign.stages[1],{status:'manifest-ready-not-started',source:{...source,folder:'data/articles'},
    remainingRows:m.audit.trainingRows,remainingBytes:null,audit,coverage:m.audit,manifestSha256:digest(text),
    note:'Non-overlapping by stable Wikimedia page ID, including holdouts. No compressed-byte subtraction; the selection excludes rows inside source files.'});
  const ledger=JSON.stringify(campaign,null,2)+'\n';
  const store=openInputStore('main',env);
  const previous=await store.blob(archived);
  if(previous) check(digest(await previous.text())===digest(text),'Refusing to overwrite a different Stage 2 archive');
  await writeFile(join(out,'stage-two-manifest.json'),text);
  await writeFile(join(out,'campaign.json'),ledger);
  const files=[[path,text],[archived,text],[ledgerPath,ledger]];
  stage='publish and read back metadata';
  const write=await store.publish('Prepare disjoint English Wikipedia stage 2 metadata only',files.map(([p,t])=>[p,new Blob([t])]));
  const revision=write?.commit?.oid;
  check(datasetRevision(revision),'Missing immutable metadata commit');
  const pinned=openInputStore(revision,env);
  await readManifest(pinned,'pretrain',digest(text));
  for(const [p,t] of files.slice(1)) {
    const blob=await pinned.blob(p);
    check(blob && digest(await blob.text())===digest(t),'Stage 2 metadata read-back failed');
  }
  const report={revision,source,audit,coverage:m.audit,probeCount:entries.length,
    minRows:Math.min(...m.training.map(e=>e.sourceRows)),maxRows:Math.max(...m.training.map(e=>e.sourceRows)),trainingDispatched:false};
  await writeFile(join(out,'report.json'),JSON.stringify(report,null,2)+'\n');
  console.log(`::notice title=Stage 2 non-overlap verified::${JSON.stringify(report)}`);
} catch(error) {
  const reason=`${stage}: ${error.message}`.replace(/%/g,'%25').replace(/\r/g,'%0D').replace(/\n/g,'%0A');
  console.log(`::error title=Stage 2 metadata preparation failed::${reason}`);
  process.exitCode=1;
}
