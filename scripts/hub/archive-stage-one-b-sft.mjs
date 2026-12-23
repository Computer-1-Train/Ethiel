// Byte-for-byte archive of the experimental Stage 1B SFT candidate; never promotes models/.
import {listFiles} from '@huggingface/hub';
import {appendFile,mkdtemp,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {Hub} from './transport.mjs';
import {check,datasetRevision,fileFacts,verifyLocalFile} from './dataset-metadata.mjs';

const repo='Nexuss0781/ethiel', folder='Ethiel-351M-77M';
const sourceRevision='f1611fb7d8c49d4ac8ad7d50145faa9bdd7a31cd';
const sourcePath='runs/wikipedia-en-moe-stage01b-final-sft/sft/run-51253101683/window-03';
const sourceFile='best-step-5000.ethckpt';
const expected={bytes:1404340364,sha256:'acf3020a1492e643f30e3769874813a2dd88015413ac3cb93472e274ef5feb6e'};
const tokenizerRevision='284e1a77adb63b736c96967647930e9e45ea9a12', tokenizerPath='Ethiel-7B-351/tokenizer.ethtok';
const equal=(x,y)=>JSON.stringify(x)===JSON.stringify(y);
async function tree(revision,path,recursive=false) {
  const found=[];
  for await(const f of listFiles({repo:{type:'model',name:repo},revision,path,recursive,accessToken:process.env.HF_TOKEN}))
    found.push({path:f.path,type:f.type,oid:f.oid,bytes:f.size});
  return found.sort((a,b)=>a.path.localeCompare(b.path));
}
let phase='verify immutable source metadata', work;
try {
  const candidate=new Hub('model',repo,sourceRevision), archived=new Hub('model',repo,tokenizerRevision), target=new Hub('model',repo);
  const handoff=await candidate.json(`${sourcePath}/handoff.json`);
  check(handoff?.schema==='ethiel.stage1b-final-sft.v1' && handoff.finished && handoff.step===5000 && handoff.bestStep===5000 &&
    handoff.bestFile===sourceFile && handoff.assistantTokens===605497 && equal(handoff.files?.[sourceFile],expected), 'The pinned checkpoint is not the final SFT candidate');
  const sourceArchive=await archived.json('Ethiel-7B-351/archive.json');
  check(sourceArchive?.parameters===351085056 && sourceArchive.files?.['tokenizer.ethtok'],'Missing matching archived tokenizer');
  const head=await target.snapshotModel();
  const oldModels=await tree(head.revision,'models',true);
  check(oldModels.some(x=>x.path==='models/result.json'),'Missing production model metadata');
  const destinationExists=(await tree(head.revision,undefined)).some(x=>x.path===folder);
  work=await mkdtemp(join(tmpdir(),'ethiel-sft-copy-'));
  phase='download and verify checkpoint and tokenizer';
  const files={}, uploads=[];
  for(const [name,hub,remote,facts] of [['checkpoint.ethckpt',candidate,`${sourcePath}/${sourceFile}`,expected],
    ['tokenizer.ethtok',archived,tokenizerPath,sourceArchive.files['tokenizer.ethtok']]]) {
    const local=join(work,name);
    await hub.download(remote,local);
    await verifyLocalFile(local,{...facts,file:name});
    files[name]=await fileFacts(local);
    uploads.push([`${folder}/${name}`,local]);
  }
  const doc={schema:'ethiel.model-archive.v1',folder,status:'experimental-not-promoted',format:'Ethiel native weights-only checkpoint',
    parameters:351085056,nominalActiveParametersPerToken:77406720,
    source:{repo,revision:sourceRevision,path:`${sourcePath}/${sourceFile}`},
    tokenizer:{revision:tokenizerRevision,path:tokenizerPath},
    training:{stage:'Stage 1B whole-model SFT',steps:5000,assistantTargets:605497},files};
  phase='publish or verify an existing identical archive';
  let revision;
  if(destinationExists) {
    check(equal(await head.json(`${folder}/archive.json`),doc),'Refusing to overwrite a destination with different provenance');
    revision=head.revision;
  } else {
    const commit=await target.publish(`Archive final Stage 1B SFT weights as ${folder}`,
      uploads,[`${folder}/archive.json`,doc],head.revision);
    revision=commit?.commit?.oid;
  }
  check(datasetRevision(revision),'Missing immutable archive revision');
  phase='read back and hash the archived files';
  const verification=new Hub('model',repo,revision);
  check(equal(await verification.json(`${folder}/archive.json`),doc),'Archive provenance read-back mismatch');
  const copied=await tree(revision,folder,true);
  check(equal(copied.map(f=>f.path),Object.keys({...files,'archive.json':null}).map(f=>`${folder}/${f}`).sort((a,b)=>a.localeCompare(b))),
    'Unexpected files in the dedicated archive');
  for(const [name,facts] of Object.entries(files)) {
    const local=join(work,'readback');
    await verification.download(`${folder}/${name}`,local);
    await verifyLocalFile(local,{...facts,file:name});
    await rm(local);
  }
  check(equal(await tree(revision,'models',true),oldModels),'Production models/ changed in the archive commit');
  const url=`https://huggingface.co/${repo}/tree/${revision}/${folder}`;
  console.log(`::notice title=Stage 1B SFT archive verified::${JSON.stringify({folder,revision,url,files,modelsUnchanged:true})}`);
  if(process.env.GITHUB_STEP_SUMMARY) await appendFile(process.env.GITHUB_STEP_SUMMARY,
    `Archived and SHA-256 verified [${folder}](${url}). Original checkpoint and production models/ were not changed.\n`);
} catch(e) {
  console.error(`::error title=Stage 1B SFT archive failed::${phase}: ${e.message.split('\n')[0].replace(/https?:\/\/\S+/g,'[url]')}`);
  process.exitCode=1;
} finally {if(work) await rm(work,{recursive:true,force:true});}
