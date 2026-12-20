import { readdir } from 'node:fs/promises';
import { join } from 'node:path';
import { Hub, requireThat as check } from './transport.mjs';

try {
  const dir=process.argv[2]; check(dir,'Usage: node scripts/hub/upload-input.mjs STAGED_DIRECTORY');
  const hub=new Hub('dataset',process.env.HF_INPUT_REPO);
  const entries=new Set(await readdir(dir));
  check(entries.has('tokenizer.ethtok'),'Missing tokenizer.ethtok');
  const files=[['tokenizer.ethtok',join(dir,'tokenizer.ethtok')]];
  for(const phase of ['pretrain','sft']) if(entries.has(phase)) {
    const paths=(await readdir(join(dir,phase))).sort();
    check(paths.includes('validation.ethdata') && paths.includes('test.ethdata'),'Missing validation or test split');
    const workers=paths.filter(file=>/^train-\d{2}\.ethdata$/.test(file));
    check(workers.length>=2 && workers.length<=20 && workers.every((file,i)=>file===`train-${String(i).padStart(2,'0')}.ethdata`),
      'Prepared worker files must be consecutive, starting at train-00.ethdata');
    for(const file of [...workers,'validation.ethdata','test.ethdata']) files.push([`${phase}/${file}`,join(dir,phase,file)]);
  }
  check(files.length>1,'Missing prepared phase');
  await hub.ensureTracking();
  const result=await hub.publish('Upload staged Ethiel datasets',files);
  console.log(result?.commit?.oid ?? result?.commit?.id ?? JSON.stringify(result ?? {}));
} catch (e) {console.error(e.message); process.exitCode=1;}
