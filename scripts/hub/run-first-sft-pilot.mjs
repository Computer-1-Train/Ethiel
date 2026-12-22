// One authorized CPU SFT segment; never promotes or modifies production models/.
import {execFileSync} from 'node:child_process';
import {appendFile,mkdir,readFile,writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {availableParallelism,cpus,totalmem} from 'node:os';
import {performance} from 'node:perf_hooks';
import {Hub} from './transport.mjs';
import {check,datasetRevision,fileFacts,verifyLocalFile} from './dataset-metadata.mjs';

const repo='Nexuss0781/ethiel', revision='284e1a77adb63b736c96967647930e9e45ea9a12', folder='Ethiel-7B-351';
const prefix='runs/wikipedia-stage-one-sft-pilot/sft', config='configs/wikipedia-sft-pilot.conf';
const [mode,data,work]=process.argv.slice(2);
const id=process.env.GITHUB_RUN_ID, attempt=process.env.GITHUB_RUN_ATTEMPT??'1';
const notice=(title,x)=>console.log(`::notice title=${title}::${JSON.stringify(x).replace(/%/g,'%25').replace(/\r/g,'%0D').replace(/\n/g,'%0A')}`);
let phase='check invocation';
try {
  check(['fit','persist'].includes(mode) && data && work && /^\d+$/.test(id??'') && /^\d+$/.test(attempt),'Expected CI pilot arguments');
  const remote=`${prefix}/run-${id}-attempt-${attempt}`;
  const archive=new Hub('model',repo,revision), tok=join(data,'tokenizer.ethtok');
  const base=join(work,'base.ethckpt'), pilot=join(work,'pilot'), summary=join(pilot,'report.json');
  if(mode==='fit') {
    await mkdir(pilot,{recursive:true});
    phase='verify pinned SFT artifact and base checkpoint';
    const manifest=JSON.parse(await readFile(join(data,'manifest.json'),'utf8'));
    const source=await archive.json(`${folder}/archive.json`);
    check(source?.parameters===351085056 && source.round===10 && manifest.base?.repo===repo && manifest.base?.revision===revision &&
      manifest.source?.repo==='HuggingFaceTB/smol-smoltalk' && manifest.source?.revision==='f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc' &&
      manifest.subsets?.train?.sha256==='be301005687a93f662c456bc4968fcb72d033629bb7e1ad4014f9f2e9f933e6d' &&
      manifest.subsets?.validation?.sha256==='c294539356237ea3ab1c7bcedb4f75fc3ef9b690c69aebecf3cebccefbff48fb',
      'The prepared artifact does not match the pinned pilot data');
    await verifyLocalFile(tok,source.files['tokenizer.ethtok']);
    const start=performance.now();
    await archive.download(`${folder}/checkpoint.ethckpt`,base);
    const checkpointDownloadSeconds=(performance.now()-start)/1000;
    await verifyLocalFile(base,source.files['checkpoint.ethckpt']);
    notice('Stage 1 SFT base verified',{revision,checkpoint:source.files['checkpoint.ethckpt'],checkpointDownloadSeconds});
    phase='run baseline and first 100 updates, then validate';
    const log=join(pilot,'runtime.tsv');
    execFileSync(process.execPath,['scripts/hub/control-sft-loss.mjs',data,base,config,pilot],{
      env:{...process.env,SFT_EVAL_EVERY:'100',SFT_MIN_DELTA:'0.01',SFT_PATIENCE:'3',SFT_MAX_CHECKS:'1',
        SFT_CHUNK_SECONDS:'0',SFT_TIME_LOG:log,LC_ALL:'C'},stdio:'inherit',
    });
    const state=JSON.parse(await readFile(join(pilot,'controller.json'),'utf8'));
    check(state.step===100 && state.history.length===2 && /^optimizer-[01]\.ethckpt$/.test(state.latest),'Unexpected fine-tuning handoff state');
    const runtime=(await readFile(log,'utf8')).trim().split('\n').map(line=>{
      const [operation,rss,wall]=line.split('\t');
      return {operation,peakRssKiB:Number(rss),elapsedSeconds:Number(wall)};
    });
    const report={model:{repo,revision,folder},run:{id,attempt,step:state.step,paused:true,bestStep:state.bestStep,
      assistantTokens:state.assistantTokens,validation:state.history,badChecks:state.badChecks},checkpointDownloadSeconds,
      runner:{cpu:cpus()[0]?.model,availableCpus:availableParallelism(),ramBytes:totalmem(),ompThreads:process.env.OMP_NUM_THREADS,
        openblasThreads:process.env.OPENBLAS_NUM_THREADS},runtime,samples:[],productionModelChanged:false,stageTwoStarted:false};
    await writeFile(summary,JSON.stringify(report,null,2)+'\n');
    notice('Stage 1 SFT first segment finished',{...report,samples:undefined});
    phase='spot-check actual base and fine-tuned answers';
    for(const prompt of ['Explain why the sky looks blue in two short sentences.','Write a friendly one-sentence invitation to a birthday party.']) {
      const answer=ckpt=>execFileSync('./build/ethiel',['chat','--tokenizer',tok,'--checkpoint',ckpt,
        '--prompt',prompt,'--max-new','48','--temperature','0','--seed','42'],{encoding:'utf8',stdio:['ignore','pipe','inherit']}).replace(/\n$/,'');
      const sample={prompt,base:answer(base),after100:answer(join(pilot,state.latest))};
      report.samples.push(sample);
      await writeFile(summary,JSON.stringify(report,null,2)+'\n');
      notice('Stage 1 SFT actual sample',sample);
    }
    const rows=state.history.map(x=>`| ${x.step} | ${x.assistantTokens} | ${x.trainNll??'—'} | ${x.valNll} |`);
    const phases=runtime.map(x=>`| ${x.operation} | ${x.elapsedSeconds} | ${(x.peakRssKiB/1048576).toFixed(2)} |`);
    await appendFile(process.env.GITHUB_STEP_SUMMARY,[
      '## Stage 1 conversational SFT: first segment','',
      '| Step | Assistant tokens processed | Train NLL | Validation NLL |','|---:|---:|---:|---:|',...rows,'',
      '| Process | Wall time (s) | Peak RSS (GiB) |','|---|---:|---:|',...phases,'',
      'Paused after the first full validation check. Test data was not scored; production weights were not changed.','',
    ].join('\n'));
  } else {
    phase='save a resumable handoff in an isolated Hugging Face run path';
    const report=JSON.parse(await readFile(summary,'utf8'));
    const s=JSON.parse(await readFile(join(pilot,'controller.json'),'utf8'));
    check(s.step===100 && /^optimizer-[01]\.ethckpt$/.test(s.latest) &&
      (s.bestFile===null || s.bestFile==='best-step-100.ethckpt'),'Unexpected output filenames; refusing upload');
    const store=new Hub('model',repo);
    const names=['controller.json','loss.csv','loss.svg','runtime.tsv','report.json',s.latest,...(s.bestFile?[s.bestFile]:[])];
    const checkpoints={};
    for(const name of [s.latest,...(s.bestFile?[s.bestFile]:[])]) checkpoints[name]=await fileFacts(join(pilot,name));
    const marker={schema:'ethiel.sft-handoff.v1',baseRevision:revision,preparedArtifactRun:'50906160454',
      firstSegment:report.run,checkpoints,productionModelChanged:false};
    const result=await store.publish(`Save isolated Stage 1 conversational SFT trial ${id}/${attempt}`,
      names.map(name=>[`${remote}/${name}`,join(pilot,name)]),[`${remote}/handoff.json`,marker]);
    const oid=result?.commit?.oid;
    check(datasetRevision(oid),'Hugging Face did not return the handoff revision');
    const saved=await new Hub('model',repo,oid).json(`${remote}/handoff.json`);
    check(JSON.stringify(saved)===JSON.stringify(marker),'Handoff marker read-back mismatch');
    const url=`https://huggingface.co/${repo}/tree/${oid}/${remote}`;
    notice('Stage 1 SFT resumable handoff',{revision:oid,url});
    await appendFile(process.env.GITHUB_STEP_SUMMARY,`\n[Isolated resumable checkpoint](${url})\n`);
  }
} catch(e) {
  console.error(`::error title=Stage 1 SFT trial failed::${phase}: ${e.message.split('\n')[0]}`);
  process.exitCode=1;
}
