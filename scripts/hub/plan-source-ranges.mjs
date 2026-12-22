import {listFiles} from '@huggingface/hub';
import {readFile,writeFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import {Hub,repoName} from './transport.mjs';
import {check,datasetRevision,digest,integer,manifestName} from './dataset-metadata.mjs';
import {makeAssignments, rangeManifestLimit, rangeSchema, safeHubPath, sourceFooter, splits, validateRanges} from './source-ranges.mjs';
import {openInputStore,WIKITEXT_INPUT} from './input-store.mjs';

const pilotRevision='60e4ab33d6a7aefdf368f1b728aa1bf9e4c58dbc';
async function defaultTokenizer() {
  const repo=WIKITEXT_INPUT.repo, revision=pilotRevision;
  const hub=new Hub('model',repo,revision);
  const manifest=await hub.json(`${WIKITEXT_INPUT.prefix}/pretrain/${manifestName}`);
  check(manifest?.tokenizer,'Missing verified pilot tokenizer');
  return {...manifest.tokenizer,repo,revision,path:`${WIKITEXT_INPUT.prefix}/tokenizer.ethtok`};
}
async function discover(source,prefix) {
  if(prefix) safeHubPath(prefix);
  const result={train:[],validation:[],test:[]};
  for await(const f of listFiles({repo:{type:'dataset',name:source.repo},revision:source.revision,path:prefix||undefined,recursive:false})) {
    if(f.type!=='file') continue;
    const m=/^(train|validation|test)(?:-\d+(?:-of-\d+)?)?\.parquet$/.exec(f.path.split('/').at(-1));
    if(m) result[m[1]].push({path:f.path,bytes:f.lfs?.size??f.size});
  }
  return result;
}
export async function buildRangeManifest(spec) {
  const source={repo:repoName(spec.source?.repo),revision:spec.source.revision,column:spec.source.column??'text'};
  check(datasetRevision(source.revision),'Pass an immutable upstream dataset commit');
  check(/^[a-zA-Z_][\w-]*$/.test(source.column),'Invalid Parquet text column');
  const found=spec.files??await discover(source,spec.prefix??'');
  const files={};
  for(const split of splits) {
    files[split]=[];
    const list=[...(found[split]??[])].sort((a,b)=>a.path<b.path?-1:a.path>b.path?1:0);
    for(const item of list) {
      const f={path:safeHubPath(item.path),bytes:integer(item.bytes,9,Number.MAX_SAFE_INTEGER,'Parquet file length')};
      check(f.path.endsWith('.parquet'),'Expected Parquet file');
      const {rows,groups}=await sourceFooter(source,f);
      files[split].push({...f,rows,groups});
    }
  }
  const tokenizer=spec.tokenizer??await defaultTokenizer();
  const workers=integer(spec.workers??20,2,20,'workers'), heldOutRows=integer(spec.heldOutRows??0,0,Number.MAX_SAFE_INTEGER,'hold-out rows');
  return validateRanges({schema:rangeSchema,phase:'pretrain',context:integer(spec.context??256,2,100000,'context'),
    source,tokenizer,files,heldOutRows,...makeAssignments(files,workers,heldOutRows)},'pretrain');
}

if(process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href) {
  try {
    const [mode,path,out]=process.argv.slice(2);
    check(path && ((mode==='plan' && out)||mode==='publish'),'Usage: plan-source-ranges.mjs plan SOURCE_SPEC.json MANIFEST.json | publish MANIFEST.json');
    if(mode==='plan') {
      const m=await buildRangeManifest(JSON.parse(await readFile(path,'utf8')));
      const text=JSON.stringify(m)+'\n'; check(Buffer.byteLength(text)<=rangeManifestLimit,'Source manifest exceeds size limit');
      await writeFile(out,text,{flag:'wx'});
      console.log(JSON.stringify(m.audit));
    } else {
      const text=await readFile(path,'utf8'); check(Buffer.byteLength(text)<=rangeManifestLimit,'Source manifest exceeds size limit');
      validateRanges(JSON.parse(text),'pretrain');
      const env={...process.env,ETHIEL_INPUT_MODE:'source'};
      const dest=`pretrain/${manifestName}`;
      const store=openInputStore('main',env);
      const committed=await store.publish('Publish source Parquet range metadata only',[[dest,new Blob([text])]]);
      if(!process.env.ETHIEL_TEST_HUB) {
        const commit=committed?.commit?.oid;
        check(datasetRevision(commit),'Missing immutable manifest revision');
        const readBack=await openInputStore(commit,env).blob(dest);
        check(readBack && digest(await readBack.text())===digest(text),'Manifest read-back differs from the published plan');
        console.log(commit);
      }
    }
  } catch(e) {console.error(e.message); process.exitCode=1;}
}
