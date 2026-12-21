import {stat} from 'node:fs/promises';
import {parquetMetadataAsync, parquetReadObjects, parquetSchema, rowIndex, asyncBufferFromFile} from 'hyparquet';
import {compressors} from 'hyparquet-compressors';
import {Hub, repoName} from './transport.mjs';
import {check, datasetRevision, digest, hexHash, integer} from './dataset-metadata.mjs';

export const rangeSchema='ethiel.source-ranges.v1';
export const filteredRangeSchema='ethiel.source-ranges.v2';
export const isRangeManifest=m=>[rangeSchema,filteredRangeSchema].includes(m?.schema);
export const rangeManifestLimit=2*1024*1024;
export const splits=['train','validation','test'];
const sum=xs=>xs.reduce((a,b)=>a+b,0);
const fits=(v,min=1)=>Number.isSafeInteger(v) && v>=min;
export function safeHubPath(p) {
  check(typeof p==='string' && p.length<=512 && p.split('/').every(s=>/^[\w.-]+$/.test(s)&&s!=='.'&&s!=='..'),'Invalid Hub file path');
  return p;
}
export function isSelected(mask,row) { return (mask[row>>3] & (1<<(row&7)))!==0; }
function selectedRows(file) {
  if(file.selected===undefined) return null;
  check(typeof file.selected==='string','Missing source-row selection');
  const mask=Buffer.from(file.selected,'base64');
  check(mask.length===Math.ceil(file.rows/8) && mask.toString('base64')===file.selected &&
    (file.rows%8===0 || mask.at(-1)<(1<<(file.rows%8))), 'Invalid row selection bitmap');
  const rows=[];
  for(let i=0;i<file.rows;++i) if(isSelected(mask,i)) rows.push(i);
  return rows;
}
function fileRanges(files,start,end) {
  const result=[];
  let offset=0;
  for(const file of files) {
    const n=file.selectedRows?.length??file.rows;
    const first=Math.max(0,start-offset), last=Math.min(n,end-offset);
    if(last>first) {
      const rowStart=file.selectedRows?.[first]??first, rowEnd=(file.selectedRows?.[last-1]??(last-1))+1;
      let pos=0, groupStart=-1, groupEnd=0;
      for(const [i,n] of file.groups.entries()) {
        if(pos<rowEnd && pos+n>rowStart) {if(groupStart<0) groupStart=i; groupEnd=i+1;}
        pos+=n;
      }
      result.push({path:file.path,rowStart,rowEnd,groupStart,groupEnd});
    }
    offset+=n;
    if(offset>=end) break;
  }
  return result;
}
export function makeAssignments(files,workers,heldOutRows) {
  integer(workers,2,20,'workers');
  files=Object.fromEntries(splits.map(s=>[s,files[s].map(f=>({...f,selectedRows:selectedRows(f)}))]));
  const [total,valid,test]=splits.map(s=>sum(files[s].map(f=>f.selectedRows?.length??f.rows)));
  check([total,valid,test].every(Number.isSafeInteger),'Source row count is too large');
  const n=heldOutRows;
  check(n ? fits(n) && !valid && !test && total-2*n>=workers : total>=workers && valid>0 && test>0,
    'Require official validation and test files, or opt in to disjoint tail hold-outs on a train-only source');
  const train=total-2*n;
  const entry=(role,files,start,end,id)=>({...(id===undefined?{}:{id}),
    file:role==='train'?`train-${String(id).padStart(2,'0')}.ethdata`:`${role}.ethdata`,
    sourceRows:end-start,ranges:fileRanges(files,start,end)});
  let offset=0;
  const training=Array.from({length:workers},(_,i)=>{
    const last=offset+Math.floor(train/workers)+Number(i<train%workers);
    const e=entry('train',files.train,offset,last,i); offset=last; return e;
  });
  return {training,validation:n?entry('validation',files.train,train,train+n):entry('validation',files.validation,0,valid),
    test:n?entry('test',files.train,train+n,total):entry('test',files.test,0,test),
    audit:{coverage:'exact-once-source-rows',trainingRows:train,validationRows:n||valid,testRows:n||test,
      rowGap:Number(train%workers!==0),tokenBalance:'not-measured'}};
}
export function validateRanges(m,phase) {
  check(isRangeManifest(m) && m.phase==='pretrain' && phase==='pretrain','Source-range manifests support pretraining only');
  repoName(m.source?.repo);
  check(datasetRevision(m.source.revision) && /^[a-zA-Z_][\w-]*$/.test(m.source.column ?? ''),'Invalid pinned Parquet source');
  integer(m.context,2,100000,'context');
  const t=m.tokenizer;
  repoName(t?.repo);
  safeHubPath(t.path);
  check(t.file==='tokenizer.ethtok' && datasetRevision(t.revision) && fits(t.bytes) && hexHash(t.sha256),'Invalid pinned tokenizer');
  const paths=new Set();
  for(const split of splits) {
    check(Array.isArray(m.files?.[split]),'Missing file list');
    let previous='';
    for(const f of m.files[split]) {
      safeHubPath(f.path);
      check(f.path.endsWith('.parquet') && f.path>previous && !paths.has(f.path) && fits(f.bytes,9) && fits(f.rows) &&
        Array.isArray(f.groups) && f.groups.length>0 && f.groups.every(x=>fits(x)) && sum(f.groups)===f.rows,'Invalid or duplicate Parquet file metadata');
      check(m.schema===filteredRangeSchema?typeof f.selected==='string':f.selected===undefined,'Incorrect row selection format');
      paths.add(f.path); previous=f.path;
    }
  }
  check(fits(m.heldOutRows,0),'Invalid hold-out size');
  const canonical=makeAssignments(m.files,m.training?.length,m.heldOutRows);
  if(m.schema===filteredRangeSchema) {
    const d=m.deduplication, picked=canonical.audit.trainingRows+canonical.audit.validationRows+canonical.audit.testRows;
    check(d?.method==='wikimedia-page-id' && hexHash(d.stageOneManifestSha256) && datasetRevision(d.stageOneManifestRevision) &&
      fits(d.stageOneDistinctIds) && fits(d.candidateRows) && fits(d.excludedStageOneRows,0) && fits(d.excludedDuplicateRows,0) &&
      d.candidateRows===sum(m.files.train.map(f=>f.rows)) &&
      picked+d.excludedStageOneRows+d.excludedDuplicateRows===d.candidateRows,'Inconsistent page ID audit');
  }
  for(const k of ['training','validation','test','audit']) check(JSON.stringify(m[k])===JSON.stringify(canonical[k]),
    `Noncanonical ${k}: missing, duplicated, shifted, or overlapping source rows`);
  return m;
}
export const rangeKey=e=>digest(JSON.stringify(e.ranges));

function rangeResponse(res,start,end,spec) {
  const actual=/^bytes (\d+)-(\d+)\/(\d+)$/.exec(res.headers.get('content-range')??'');
  check(res.status===206 && actual && Number(actual[1])===start && Number(actual[2])===end-1 && Number(actual[3])===spec.bytes,
    `Source did not honor byte range for ${spec.path} (HTTP ${res.status}); refusing a full-file download`);
}
export function httpParquet(url,spec,request=fetch) {
  return {byteLength:spec.bytes,async slice(start,end=spec.bytes) {
    check(fits(start,0) && fits(end) && start<end && end<=spec.bytes && end-start<=256*1024*1024,'Unsafe Parquet byte request');
    for(let attempt=0; ; ++attempt) {
      let res;
      try {res=await request(url,{headers:{Range:`bytes=${start}-${end-1}`,'Accept-Encoding':'identity'},signal:AbortSignal.timeout(120000)});}
      catch(e) {if(attempt>=3) throw e;}
      if(res && (![408,429,500,502,503,504].includes(res.status) || attempt>=3)) {
        try {rangeResponse(res,start,end,spec);} catch(e) {await res.body?.cancel(); throw e;}
        const bytes=await res.arrayBuffer();
        check(bytes.byteLength===end-start,`Incomplete byte range for ${spec.path}`);
        return bytes;
      }
      await res?.body?.cancel();
      await new Promise(resolve=>setTimeout(resolve,1000*2**attempt));
    }
  }};
}
export async function sourceFile(source,spec) {
  if(process.env.ETHIEL_TEST_HUB) {
    const path=new Hub('dataset',source.repo,source.revision).path(spec.path);
    check((await stat(path)).size===spec.bytes,'Fixture Parquet size changed');
    return asyncBufferFromFile(path);
  }
  // Public immutable source; never send the model-write token to the data CDN.
  const url=`https://huggingface.co/datasets/${repoName(source.repo)}/resolve/${source.revision}/${safeHubPath(spec.path).split('/').map(encodeURIComponent).join('/')}`;
  return httpParquet(url,spec);
}
export async function sourceFooter(source,spec,reader=sourceFile) {
  const file=await reader(source,spec);
  // Fetch exactly the 8-byte trailer, then only the serialized footer.
  const metadata=await parquetMetadataAsync(file,{initialFetchSize:8,geoparquet:false});
  const col=parquetSchema(metadata).children.find(c=>c.element.name===source.column);
  check(col?.element.type==='BYTE_ARRAY' && (col.element.converted_type==='UTF8'||col.element.logical_type?.type==='STRING'),
    `Expected a string ${source.column} column in ${spec.path}`);
  const groups=metadata.row_groups.map(g=>Number(g.num_rows)), rows=Number(metadata.num_rows);
  check(fits(rows) && groups.every(g=>fits(g)) && sum(groups)===rows,`Invalid Parquet footer in ${spec.path}`);
  if(spec.rows!==undefined) check(spec.rows===rows && JSON.stringify(spec.groups)===JSON.stringify(groups),'Parquet row-group footer changed');
  return {file,metadata,rows,groups};
}
export async function* readAssignedRows(m,entry,reader=sourceFile) {
  const files=new Map(splits.flatMap(s=>m.files[s]).map(f=>[f.path,f]));
  for(const x of entry.ranges) {
    const spec=files.get(x.path);
    const mask=spec.selected===undefined?null:Buffer.from(spec.selected,'base64');
    const {file,metadata,groups}=await sourceFooter(m.source,spec,reader);
    let base=sum(groups.slice(0,x.groupStart));
    for(let i=x.groupStart;i<x.groupEnd;++i) {
      const rowStart=Math.max(base,x.rowStart), rowEnd=Math.min(base+groups[i],x.rowEnd);
      base+=groups[i];
      if(mask) {
        let first=rowStart;
        while(first<rowEnd && !isSelected(mask,first)) ++first;
        if(first===rowEnd) continue;
      }
      const rows=await parquetReadObjects({file,metadata,rowStart,rowEnd,columns:[m.source.column],
        includeRowIndex:true,compressors,geoparquet:false});
      check(rows.length===rowEnd-rowStart,`Unexpected row count in ${x.path}`);
      for(const [j,row] of rows.entries()) {
        const text=row[m.source.column];
        check(row[rowIndex]===rowStart+j && (typeof text==='string'||text===null),`Unexpected source row in ${x.path}`);
        if(!mask || isSelected(mask,rowStart+j)) yield text??'';
      }
    }
  }
}

// Scan only the stable page ID column, never the text column of either corpus.
export async function* readPageIds(source,spec,column,reader=sourceFile) {
  const {file,metadata,groups}=await sourceFooter(source,spec,reader);
  const col=parquetSchema(metadata).children.find(c=>c.element.name===column);
  check(col && ['BYTE_ARRAY','INT32','INT64'].includes(col.element.type),'Missing or unsupported page ID column');
  let rowStart=0;
  for(const groupRows of groups) {
    const rowEnd=rowStart+groupRows;
    const rows=await parquetReadObjects({file,metadata,rowStart,rowEnd,columns:[column],
      includeRowIndex:true,compressors,geoparquet:false});
    check(rows.length===groupRows,'Page ID scan omitted rows');
    for(const [i,row] of rows.entries()) {
      check(row[rowIndex]===rowStart+i,'Page ID scan row order changed');
      const id=row[column];
      check(['number','string','bigint'].includes(typeof id) && /^[1-9][0-9]*$/.test(String(id)) && fits(Number(id)),
        'Missing or invalid stable Wikipedia page ID');
      yield Number(id);
    }
    rowStart=rowEnd;
  }
}
