// Replace only this candidate's indexed export with a single file generated from its native weights.
import {commit,listFiles} from '@huggingface/hub';
import {execFileSync} from 'node:child_process';
import {openAsBlob} from 'node:fs';
import {appendFile,mkdtemp,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {Hub} from './transport.mjs';
import {check,datasetRevision,fileFacts,verifyLocalFile} from './dataset-metadata.mjs';

const repo='Nexuss0781/ethiel', folder='Ethiel-351M-77M';
const archiveRevision='afe972948e0358ee0f25102bd99c9c0264f5261c';
const indexedRevision='7dbf57daf7d04a2616d0e2c5dde1598a4e4bc82e';
const nativeSha='acf3020a1492e643f30e3769874813a2dd88015413ac3cb93472e274ef5feb6e';
const canonicalSha='1adb851a5e40aed41b614b6517f1cfcaf5ed8f20d677668358ff39ac5c8e1b2f';
const file='checkpoint.safetensors', marker='safetensors.json';
const sourceNames=['archive.json','checkpoint.ethckpt','tokenizer.ethtok'];
const remove=['model.safetensors.index.json',...Array.from({length:20},(_,i)=>`model-${String(i+1).padStart(5,'0')}-of-00020.safetensors`)];
const equal=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
const path=name=>`${folder}/${name}`;
async function tree(revision,prefix) {
  const found=[];
  for await(const f of listFiles({repo:{type:'model',name:repo},revision,path:prefix,recursive:true,accessToken:process.env.HF_TOKEN}))
    found.push({path:f.path,type:f.type,oid:f.oid,bytes:f.size});
  return found.sort((a,b)=>a.path.localeCompare(b.path));
}
const cli=args=>execFileSync('./build/ethiel',args,{encoding:'utf8',stdio:['ignore','pipe','inherit']}).trim();
let phase='verify initial and pinned state', work;
try {
  const target=new Hub('model',repo), head=await target.snapshotModel();
  const source=new Hub('model',repo,archiveRevision), previous=new Hub('model',repo,indexedRevision);
  const archive=await source.json(path('archive.json')), indexed=await previous.json(path(marker));
  check(archive?.folder===folder && archive.training?.steps===5000 && archive.parameters===351085056 &&
    archive.files?.['checkpoint.ethckpt']?.sha256===nativeSha && indexed?.source?.checkpointSha256===nativeSha &&
    indexed.canonical?.sha256===canonicalSha && indexed.shards===20 && equal(Object.keys(indexed.files).sort(),[...remove].sort()),
    'The pinned source or the indexed export does not match the final SFT checkpoint');
  const before=await tree(head.revision,folder), pinned=await tree(indexedRevision,folder), production=await tree(head.revision,'models');
  check(equal(before,pinned) && equal(before.map(f=>f.path).sort(),[...sourceNames,...remove,marker].map(path).sort()) &&
    production.some(f=>f.path==='models/result.json'),'Unexpected active folder contents; refusing to delete or overwrite files');
  work=await mkdtemp(join(tmpdir(),'ethiel-single-export-'));
  phase='export the single file directly from checkpoint.ethckpt';
  const native=join(work,'checkpoint.ethckpt'), tok=join(work,'tokenizer.ethtok'), out=join(work,file);
  for(const [name,dest] of [['checkpoint.ethckpt',native],['tokenizer.ethtok',tok]]) {
    await source.download(path(name),dest);
    await verifyLocalFile(dest,{...archive.files[name],file:name});
  }
  cli(['export','--tokenizer',tok,'--checkpoint',native,'--out',out]);
  await verifyLocalFile(out,{...indexed.canonical,file});
  const facts=await fileFacts(out);
  const doc={schema:'ethiel.single-safetensors.v1',folder,status:archive.status,dtype:'F32',file,bytes:facts.bytes,sha256:facts.sha256,
    parameters:archive.parameters,nominalActiveParametersPerToken:archive.nominalActiveParametersPerToken,tensors:indexed.tensors,
    source:{repo,revision:archiveRevision,path:path('checkpoint.ethckpt'),sha256:nativeSha},tokenizer:'tokenizer.ethtok',runtime:'Ethiel C++'};
  phase='atomically publish one file and remove its previous shards and index';
  const result=await commit({repo:{type:'model',name:repo},branch:'main',parentCommit:head.revision,
    accessToken:process.env.HF_TOKEN,title:`Replace indexed weights with one native-derived Safetensors file for ${folder}`,
    operations:[{operation:'addOrUpdate',path:path(file),content:await openAsBlob(out)},
      {operation:'addOrUpdate',path:path(marker),content:new Blob([JSON.stringify(doc)+'\n'])},
      ...remove.map(name=>({operation:'delete',path:path(name)}))]});
  const revision=result?.commit?.oid;
  check(datasetRevision(revision),'Missing immutable publication revision');
  phase='verify Hub read-back and inspect the single-file export';
  const published=new Hub('model',repo,revision), readback=join(work,'readback.safetensors');
  check(equal(await published.json(path(marker)),doc),'Metadata read-back mismatch');
  await published.download(path(file),readback);
  await verifyLocalFile(readback,{...facts,file});
  const fields=Object.fromEntries(cli(['inspect','--tokenizer',tok,'--checkpoint',readback]).split(/\s+/).map(s=>s.split('=')));
  check(fields.phase==='sft' && fields.step==='5000' && fields.optimizer==='0' && Number(fields.parameters)===archive.parameters,
    'Unexpected model or training phase in the single-file export');
  const after=await tree(revision,folder);
  check(equal(after.map(f=>f.path).sort(),[...sourceNames,file,marker].map(path).sort()) &&
    before.filter(f=>sourceNames.some(name=>f.path===path(name))).every(f=>after.some(a=>equal(a,f))) &&
    equal(await tree(revision,'models'),production),'Unexpected folder contents, archive change, or production change');
  const url=`https://huggingface.co/${repo}/tree/${revision}/${folder}`;
  console.log(`::notice title=Single Safetensors export verified::${JSON.stringify({url,revision,file,...facts,tensors:indexed.tensors,removed:remove.length,modelsUnchanged:true})}`);
  if(process.env.GITHUB_STEP_SUMMARY) await appendFile(process.env.GITHUB_STEP_SUMMARY,
    `[${folder}](${url}): exported one ${file} directly from the final native checkpoint, verified read-back, and removed the indexed bundle.\n`);
} catch(e) {
  console.error(`::error title=Single Safetensors publication failed::${phase}: ${e.message.split('\n')[0].replace(/https?:\/\/\S+/g,'[url]')}`);
  process.exitCode=1;
} finally {if(work) await rm(work,{recursive:true,force:true});}
