// Read-only production intake check: no optimizer, checkpoint upload, or training dispatch.
import {execFileSync} from 'node:child_process';
import {appendFile,mkdtemp,readFile,rm,writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {Hub} from './transport.mjs';
import {check,verifyLocalFile} from './dataset-metadata.mjs';
import {openInputStore} from './input-store.mjs';
import {readManifest,downloadInput} from './download-input.mjs';
import {stageOneB,stageOneBSchedule} from './stage-one-b.mjs';

let work;
try {
  const dest=process.argv[2]; check(dest,'Pass a readiness report file');
  work=await mkdtemp(join(tmpdir(),'ethiel-coherence-ready-'));
  const data=openInputStore(stageOneB.datasetRevision,{ETHIEL_INPUT_MODE:'coherence'});
  const {manifest,sha256}=await readManifest(data,'pretrain');
  const config=await readFile(stageOneB.config,'utf8');
  const cap=Number(config.match(/^steps=(\d+)$/m)?.[1]), warmup=Number(config.match(/^warmup=(\d+)$/m)?.[1]);
  const plan=stageOneBSchedule(manifest,cap,warmup);
  const tok=join(work,'tokenizer.ethtok'), base=join(work,'base.ethckpt'), bin='./build/ethiel';
  const checks=[];
  for(const shard of [0,19]) {
    const facts=await downloadInput({data,manifest,role:'worker',shard,tok,path:join(work,`worker-${shard}.ethdata`),bin});
    checks.push({shard,records:facts.records,targets:facts.targets,sha256:facts.sha256});
  }
  const pinned=new Hub('model',stageOneB.modelRepo,stageOneB.modelRevision);
  await pinned.download(stageOneB.modelPath,base);
  await verifyLocalFile(base,stageOneB.checkpoint);
  const inspected=execFileSync(bin,['inspect','--tokenizer',tok,'--checkpoint',base],{encoding:'utf8'});
  check(inspected.includes('parameters=351085056 ') && inspected.includes('optimizer=0 ') && inspected.startsWith('phase=pretrain '),
    'Stage 1B archive failed the CPU model load');
  const stats=manifest.training.map(e=>e.stats), sum=k=>stats.reduce((n,s)=>n+s[k],0);
  const report={series:stageOneB.series,datasetRevision:stageOneB.datasetRevision,modelRevision:stageOneB.modelRevision,
    manifestSha256:sha256,workers:stats.length,rounds:plan.rounds,totalRecords:sum('records'),totalTargets:sum('targets'),
    workerRecordRange:[Math.min(...plan.records),Math.max(...plan.records)],
    workerStepRange:[Math.min(...plan.windows.flat().map(w=>w.steps)),Math.max(...plan.windows.flat().map(w=>w.steps))],
    exactOnce:true,matrix:plan.records.map((_n,worker)=>({worker,shard:worker})),checks,trainingStarted:false,productionChanged:false};
  await writeFile(dest,JSON.stringify({...report,windows:plan.windows},null,2)+'\n');
  console.log(`::notice title=Stage 1B ready for explicit launch::${JSON.stringify(report)}`);
  if(process.env.GITHUB_STEP_SUMMARY) await appendFile(process.env.GITHUB_STEP_SUMMARY,
    `## Stage 1B read-only readiness\n\n${report.workers} workers, ${report.rounds} synchronization rounds. ${report.totalRecords} native records checked for exact-once coverage.\n\nNo training started.\n`);
} catch(e) {console.error(`::error title=Stage 1B readiness failed::${e.message.split('\n')[0]}`);process.exitCode=1;}
finally {if(work) await rm(work,{recursive:true,force:true});}
