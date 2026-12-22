import {check} from './dataset-metadata.mjs';

export const stageOneB=Object.freeze({series:'wikipedia-en-moe-stage01b-coherence',
  datasetRevision:'358b84dfb565982d640a725fc0fdacd058417fcc',
  modelRepo:'Nexuss0781/ethiel',modelRevision:'284e1a77adb63b736c96967647930e9e45ea9a12',
  modelPath:'Ethiel-7B-351/checkpoint.ethckpt',config:'configs/stage-one-b-coherence.conf',
  checkpoint:{bytes:1404340364,sha256:'a8f89cff3d615380532e691b6c3031ee1cd6ff8dcf6fe47b8094207a81b72d9e'}});

export function stageOneBWindow(records,rounds,round) {
  check([records,rounds,round].every(Number.isSafeInteger) && records>=rounds && rounds>=1 && round>=1 && round<=rounds,
    'Invalid Stage 1B record schedule');
  const recordOffset=Math.floor(records*(round-1)/rounds);
  return {recordOffset,steps:Math.floor(records*round/rounds)-recordOffset};
}

export function stageOneBSchedule(manifest,cap,warmup) {
  const records=manifest.training.map(x=>x.stats.records);
  const rounds=Math.ceil(Math.max(...records)/cap);
  check(rounds>0 && rounds<=100,'Invalid number of Stage 1B rounds');
  const windows=Array.from({length:rounds},(_,i)=>records.map(n=>stageOneBWindow(n,rounds,i+1)));
  for(const [w,count] of records.entries()) {
    let prev=0;
    for(const entries of windows) {
      const {recordOffset,steps}=entries[w];
      check(recordOffset===prev && steps>=Math.max(1,warmup) && steps<=cap,'Stage 1B schedule has gaps or violates the worker step bounds');
      prev=recordOffset+steps;
    }
    check(prev===count,'Stage 1B schedule fails exact-once coverage');
  }
  return {rounds,records,windows};
}
