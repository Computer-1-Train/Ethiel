// Check a just-published dataset using the same downloader that the matrix uses.
import { mkdtemp, rm } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { openInputStore } from './input-store.mjs';
import { readManifest, downloadInput } from './download-input.mjs';
import { check, datasetRevision, integer, phaseOK } from './dataset-metadata.mjs';

let temp;
try {
  const [revision,phase,count]=process.argv.slice(2);
  check(datasetRevision(revision) && phaseOK(phase),'Usage: verify-input-revision.mjs DATASET_COMMIT {pretrain|sft} WORKERS');
  const workers=integer(count,2,20,'worker count');
  const data=openInputStore(revision);
  const {manifest,sha256}=await readManifest(data,phase);
  check(manifest.training.length===workers,'Unexpected number of shards in the published manifest');
  temp=await mkdtemp(join(tmpdir(),'ethiel-readiness-'));
  const tok=join(temp,'tokenizer.ethtok'), path=join(temp,'probe.ethdata'), bin=process.env.ETHIEL_BINARY??'./build/ethiel';
  for(const shard of manifest.training) {
    const entry=await downloadInput({data,manifest,role:'worker',shard:shard.id,tok,path,bin});
    console.log(`Read back worker ${shard.id}: ${entry.file}, ${entry.records} records, ${entry.targets} targets`);
  }
  for(const role of ['validation','test']) {
    const entry=await downloadInput({data,manifest,role,tok,path,bin});
    console.log(`Read back ${entry.file}: ${entry.records} records, ${entry.targets} targets`);
  }
  console.log(`Verified immutable ${phase} input ${data.location.repo}:${data.location.prefix || '/'} at ${revision} (manifest SHA-256 ${sha256})`);
} catch(e) { console.error(e.message); process.exitCode=1; }
finally { if(temp) await rm(temp,{recursive:true,force:true}); }
