// Read-only CPU baseline for the final Stage 1 checkpoint before Stage 2 training.
import {execFileSync} from 'node:child_process';
import {appendFile, mkdir, mkdtemp, readFile, rm, writeFile} from 'node:fs/promises';
import {arch, availableParallelism, cpus, tmpdir, totalmem} from 'node:os';
import {join} from 'node:path';
import {performance} from 'node:perf_hooks';
import {check, verifyLocalFile} from './dataset-metadata.mjs';
import {downloadInput, readManifest} from './download-input.mjs';
import {openInputStore} from './input-store.mjs';
import {Hub} from './transport.mjs';

const repo='Nexuss0781/ethiel', revision='a117ef098c4469416f840d8dc5b898e5794a3a5a';
const stageOne='131c6d3c7eb8b8a36ab0e7be400f3883fb93a987';
const stageTwo='385b4e6ca7af0e1236ec4eca89418f50c6fe2899';
const env={ETHIEL_INPUT_MODE:'source'}, bin='./build/ethiel';
const out=process.argv[2];
let work, phase='initialize';
function notice(title,value) {
  console.log(`::notice title=${title}::${JSON.stringify(value)}`);
}
function timed(args) {
  const timing=join(work,'time.txt');
  const line=execFileSync('/usr/bin/time',['-f','%M %e','-o',timing,bin,...args],{
    encoding:'utf8',stdio:['ignore','pipe','inherit'],env:{...process.env,LC_ALL:'C'},
  }).trim();
  const fields=Object.fromEntries(line.split(/\s+/).filter(x=>x.includes('=')).map(x=>x.split('=')));
  return readFile(timing,'utf8').then(text=>{
    const [peakRssKiB,elapsedSeconds]=text.trim().split(/\s+/).map(Number);
    check(Number.isSafeInteger(peakRssKiB) && peakRssKiB>0 && Number.isFinite(elapsedSeconds) && elapsedSeconds>=0,'Invalid GNU time measurements');
    return {fields,peakRssKiB,elapsedSeconds};
  });
}
try {
  check(out,'Pass a report output directory');
  await mkdir(out,{recursive:true});
  work=await mkdtemp(join(tmpdir(),'ethiel-stage-one-bench-'));
  phase='verify production provenance';
  const model=new Hub('model',repo,revision), live=await new Hub('model',repo).snapshotModel();
  const release=await model.json('models/result.json'), head=await live.json('models/result.json');
  check(release?.series==='wikipedia-en-moe-stage01-block01' && release.round===10 &&
    release.modelProfile==='moe-wikipedia' && release.workers===20 && release.revision===stageOne &&
    head?.series===release.series && head.round===release.round && head.checkpoint?.sha256===release.checkpoint?.sha256,
    'The pinned Stage 1 checkpoint does not match the current production model');
  const checkpoint=join(work,'checkpoint.ethckpt'), tok=join(work,'tokenizer.ethtok');
  const prior=openInputStore(stageOne,env), next=openInputStore(stageTwo,env);
  const first=await readManifest(prior,'pretrain',release.manifestSha256), second=await readManifest(next,'pretrain');
  check(first.manifest.source.repo==='wikimedia/wikipedia' && second.manifest.source.repo==='answerdotai/enwiki' &&
    first.manifest.tokenizer.sha256===second.manifest.tokenizer.sha256,'Unexpected evaluation source or tokenizer');
  phase='download and verify native checkpoint';
  const start=performance.now();
  await model.download('models/checkpoint.ethckpt',checkpoint);
  const downloadSeconds=(performance.now()-start)/1000;
  await verifyLocalFile(checkpoint,release.checkpoint);
  await model.download('models/tokenizer.ethtok',tok);
  await verifyLocalFile(tok,first.manifest.tokenizer);
  phase='measure native checkpoint load';
  const t=['--checkpoint',checkpoint,'--tokenizer',tok];
  const load=await timed(['inspect',...t]);
  check(load.fields.parameters==='351085056' && load.fields.experts==='10' && load.fields.optimizer==='0',
    'Unexpected native checkpoint architecture or optimizer state');
  const runner={arch:arch(),cpu:cpus()[0]?.model,availableCpus:availableParallelism(),ramBytes:totalmem(),
    ompThreads:process.env.OMP_NUM_THREADS,openblasThreads:process.env.OPENBLAS_NUM_THREADS};
  const report={model:{repo,revision,productionHeadRevision:live.revision,series:release.series,round:release.round,
    checkpoint:release.checkpoint,downloadSeconds},runner,load,evaluations:[]};
  const save=()=>writeFile(join(out,'benchmark.json'),JSON.stringify(report,null,2)+'\n');
  await save();
  notice('Checkpoint download and peak RAM',{model:report.model,runner,peakRssKiB:load.peakRssKiB,elapsedSeconds:load.elapsedSeconds});
  for(const [stage,manifestRevision,data,{manifest,sha256}] of [[1,stageOne,prior,first],[2,stageTwo,next,second]]) {
    for(const split of ['validation','test']) {
      phase=`Stage ${stage} ${split}`;
      const path=join(work,`${stage}-${split}.ethdata`);
      const input=await downloadInput({data,manifest,role:split,tok,path,bin});
      const {fields,peakRssKiB,elapsedSeconds}=await timed(['eval',...t,'--data',path]);
      const nll=Number(fields.nll), perplexity=Number(fields.perplexity);
      check(Number(fields.records)===input.records && Number(fields.targets)===input.targets &&
        Number.isFinite(nll) && nll>0 && Number.isFinite(perplexity) && Math.abs(Math.log(perplexity)-nll)<1e-6,
        `Invalid or incomplete evaluation: ${phase}`);
      const item={stage,split,manifestRevision,manifestSha256:sha256,source:manifest.source,sourceRows:input.sourceRows,
        records:input.records,targets:input.targets,nll,perplexity,peakRssKiB,elapsedSeconds};
      report.evaluations.push(item);
      await save();
      notice(`${phase} perplexity`,item);
      await rm(path);
    }
  }
  if(process.env.GITHUB_STEP_SUMMARY) {
    const rows=report.evaluations.map(x=>`| ${x.stage} | ${x.split} | ${x.records} | ${x.targets} | ${x.nll} | ${x.perplexity} | ${(x.peakRssKiB/1048576).toFixed(2)} | ${x.elapsedSeconds} |`);
    await appendFile(process.env.GITHUB_STEP_SUMMARY,[
      '## Stage 1 native checkpoint CPU benchmark','',`Model: ${repo}@${revision} • round ${release.round}`,
      `Checkpoint: ${release.checkpoint.bytes} bytes; verified SHA-256; downloaded in ${downloadSeconds.toFixed(2)} s.`,
      `Load-only peak RSS: ${(load.peakRssKiB/1048576).toFixed(2)} GiB (${load.elapsedSeconds} s).`,'',
      '| Stage holdout | Split | Records | Target tokens | Mean NLL | Perplexity | Eval peak RSS (GiB) | Eval wall (s) |',
      '|---|---|---:|---:|---:|---:|---:|---:|',...rows,'',
      'Evaluation peak RSS includes native loading and scoring. No optimizer or training was run.','',
    ].join('\n'));
  }
} catch(e) {
  console.error(`::error title=Stage 1 benchmark failed::${phase}: ${e.message.split('\n')[0]}`);
  process.exitCode=1;
} finally { if(work) await rm(work,{recursive:true,force:true}); }
