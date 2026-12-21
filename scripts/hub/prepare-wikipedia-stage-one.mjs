// Prepare and publish pointers, not a copy of the Wikipedia corpus or any model weights.
import {mkdir, writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {buildRangeManifest} from './plan-source-ranges.mjs';
import {check, datasetRevision, digest, manifestName} from './dataset-metadata.mjs';
import {downloadTokenizer, readManifest} from './download-input.mjs';
import {openInputStore} from './input-store.mjs';
import {readAssignedRows, rangeManifestLimit} from './source-ranges.mjs';
import {Hub} from './transport.mjs';

const source={repo:'wikimedia/wikipedia',revision:'b04c8d1ceb2f5cd4588862100d08de323dccfbaa',column:'text'};
const folder='20231101.en';
const denseRevision='1709825d6f142872edecf6369cb07af2dddf00c4';
const env={...process.env,ETHIEL_INPUT_MODE:'source'};
const stage='wikipedia/stage-01';
const canonical=`pretrain/${manifestName}`;
const out=process.argv[2];

async function probe(manifest,entry) {
  const r=entry.ranges[0];
  const one={...r,rowEnd:r.rowStart+1,groupEnd:r.groupStart+1};
  let rows=0;
  for await(const text of readAssignedRows(manifest,{ranges:[one]})) {
    check(typeof text==='string','Parquet probe did not return the text column');
    ++rows;
  }
  check(rows===1,`Expected one assigned row from ${entry.file}`);
}

try {
  check(out,'Usage: node scripts/hub/prepare-wikipedia-stage-one.mjs REPORT_DIR');
  await mkdir(out,{recursive:true});
  const store=openInputStore('main',env);
  const dense=await new Hub('model',store.location.repo,denseRevision).json('models/result.json');
  check(dense?.series==='wikitext103-production-20261220' && dense.round===10 && dense.workers===20 &&
        (dense.modelProfile??'dense')==='dense','Pinned final dense production checkpoint metadata is missing');
  const m=await buildRangeManifest({source,prefix:folder,workers:20,context:256,heldOutRows:256});
  const parquetBytes=m.files.train.reduce((sum,f)=>sum+f.bytes,0);
  check(m.files.train.length===41 && parquetBytes===11630929031 && m.audit.trainingRows===6407302 && m.audit.rowGap===1,
    'The pinned stage-1 corpus differs from the verified English Wikipedia snapshot');
  // A real byte-range read from each assignment and hold-out, not an entire shard download.
  const entries=[...m.training,m.validation,m.test];
  for(const entry of entries) await probe(m,entry);
  const tmp=join(out,'..','stage-tokenizer.ethtok');
  await downloadTokenizer(store,m,tmp);
  const text=JSON.stringify(m)+'\n';
  check(Buffer.byteLength(text)<=rangeManifestLimit,'Manifest exceeds size limit');
  const ledger={schema:'ethiel.corpus-campaign.v1',campaign:'english-wikipedia-moe',corpusStages:2,stages:[
    {stage:1,status:'manifest-ready-not-started',source:{...source,folder},parquetBytes,files:m.files.train.length,
      coverage:m.audit,manifest:store.remotePath(`${stage}/${manifestName}`),manifestSha256:digest(text),
      modelProfile:'moe-wikipedia',initialization:'fresh-moe',priorDenseModelRevision:denseRevision},
    {stage:2,status:'pending-source-and-overlap-audit',source:null,remainingRows:null,remainingBytes:null,
      note:'Identify the remaining source and exclude stage-1 training and hold-out articles by stable page ID before assigning rows. Compressed sizes cannot be subtracted across snapshots.',
      initialization:'continue-from-stage-1-moe-checkpoint'}]};
  const ledgerText=JSON.stringify(ledger,null,2)+'\n';
  const stageFile=`${stage}/${manifestName}`, ledgerFile='wikipedia/campaign.json';
  const previous=await store.blob(stageFile);
  if(previous) check(digest(await previous.text())===digest(text),'Refusing to overwrite a different archived stage-1 assignment');
  const files=[[canonical,text],[stageFile,text],[ledgerFile,ledgerText]];
  const commit=await store.publish('Prepare English Wikipedia MoE stage 1: metadata only',files.map(([name,content])=>[name,new Blob([content])]));
  const revision=commit?.commit?.oid;
  check(datasetRevision(revision),'Expected an immutable Hub metadata commit');
  const pinned=openInputStore(revision,env);
  await readManifest(pinned,'pretrain',digest(text));
  for(const [name,content] of files.slice(1)) {
    const blob=await pinned.blob(name);
    check(blob && digest(await blob.text())===digest(content),`Hub read-back mismatch: ${name}`);
  }
  const report={revision,files:files.map(([name])=>store.remotePath(name)),probedAssignments:entries.length,
    workers:m.training.length,rowsPerWorker:[Math.min(...m.training.map(x=>x.sourceRows)),Math.max(...m.training.map(x=>x.sourceRows))],
    trainingRows:m.audit.trainingRows,parquetBytes,trained:false};
  await writeFile(join(out,'report.json'),JSON.stringify(report,null,2)+'\n');
  await writeFile(join(out,'campaign.json'),ledgerText);
  console.log(JSON.stringify(report));
  console.log(`::notice title=Verified stage-1 metadata revision::${revision}`);
  console.log(`::notice title=English Wikipedia stage 1 is prepared::${m.audit.trainingRows} training articles in 20 assignments; 22 live range probes; metadata only; no training dispatched.`);
} catch(e) {console.error(e.message); process.exitCode=1;}
