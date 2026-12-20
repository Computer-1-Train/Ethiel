import { execFileSync } from 'node:child_process';
import { writeFile, rename } from 'node:fs/promises';
import { join } from 'node:path';
import { check, phaseOK, integer, fileFacts, datasetInfo, validateManifest, trainFile, manifestName } from './dataset-metadata.mjs';

try {
  const [phase,tok,dir,reference,n,gap]=process.argv.slice(2);
  check(phaseOK(phase) && tok && dir && reference,'Usage: seal-dataset.mjs PHASE TOKENIZER PHASE_DIR REFERENCE COUNT [MAX_TARGET_GAP]');
  const count=integer(n,2,20,'shard count');
  const bin=process.env.ETHIEL_BINARY ?? './build/ethiel';
  const args=['verify-shards','--tokenizer',tok,'--data',reference,'--dir',dir,'--count',String(count)];
  if(gap!==undefined) args.push('--max-target-gap',String(integer(gap,0,4294967295,'maximum target gap')));
  const audit=execFileSync(bin,args,{encoding:'utf8',stdio:['ignore','pipe','inherit']});
  const base=datasetInfo(bin,tok,reference);
  check(base.phase===phase,'Reference phase mismatch');
  async function data(file) {
    const path=join(dir,file), info=datasetInfo(bin,tok,path);
    check(info.phase===phase && info.context===base.context,`Unexpected phase or context in ${file}`);
    const {records,targets,identity}=info;
    return {file,records,targets,identity,...await fileFacts(path)};
  }
  const training=[];
  for(let id=0;id<count;++id) training.push({id,...await data(trainFile(id))});
  const rows=training.map(x=>x.records), tokens=training.map(x=>x.targets);
  const metadata=validateManifest({schema:'ethiel.dataset.v1',phase,context:base.context,
    tokenizer:{file:'tokenizer.ethtok',...await fileFacts(tok)},training,
    validation:await data('validation.ethdata'),test:await data('test.ethdata'),
    audit:{coverage:'exact-once',referenceIdentity:base.identity,records:base.records,targets:base.targets,
      recordGap:Math.max(...rows)-Math.min(...rows),targetGap:Math.max(...tokens)-Math.min(...tokens)}},phase);
  const target=join(dir,manifestName);
  await writeFile(`${target}.tmp`,JSON.stringify(metadata,null,2)+'\n',{flag:'wx'});
  await rename(`${target}.tmp`,target);
  await writeFile(join(dir,'train-shards-report.txt'),audit);
  process.stdout.write(audit);
  console.log(`Dataset manifest: ${target}`);
} catch(e) { console.error(e.message); process.exitCode=1; }
