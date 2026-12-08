"""Predeclared continuation: select on validation, evaluate test only at the end."""
import argparse, hashlib, importlib.util, json, math, sys, time, traceback
from datetime import datetime, timezone
from pathlib import Path
import torch
import torch.nn.functional as F
import torchvision

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def save(path,value): path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
class Tee:
    def __init__(self,*streams): self.streams=streams
    def write(self,text):
        for s in self.streams: s.write(text); s.flush()
        return len(text)
    def flush(self):
        for s in self.streams:s.flush()
@torch.no_grad()
def evaluate(model,loader,device,classes):
    model.eval(); names=['quarter','half','full','ensemble']
    matrices={k:torch.zeros(4,4,dtype=torch.long) for k in names}; losses={k:0.0 for k in names}; n=0
    for x,y in loader:
        x,y=x.to(device),y.to(device); logits,_,_=model(x)
        for k,scores in zip(names,logits+[torch.stack(logits).mean(0)]):
            losses[k]+=F.cross_entropy(scores,y,reduction='sum').item()
            matrices[k]+=torch.bincount((y*4+scores.argmax(1)).cpu(),minlength=16).reshape(4,4)
        n+=y.numel()
    result={}
    for k in names:
        m=matrices[k].tolist(); per_class={}
        for i,cls in enumerate(classes):
            tp,support,predicted=m[i][i],sum(m[i]),sum(row[i] for row in m)
            p,r=tp/predicted if predicted else 0,tp/support if support else 0
            per_class[cls]={'support':support,'precision':p,'recall':r,'f1':2*p*r/(p+r) if p+r else 0}
        result[k]={'accuracy':sum(m[i][i] for i in range(4))/n,'loss':losses[k]/n,'sample_count':n,
                   'confusion_matrix':m,'per_class':per_class,'macro_f1':sum(v['f1'] for v in per_class.values())/4}
    return result

def run(opt):
    config={'experiment':'continuation_low_lr_rank01_final_head','planned_extra_epochs':6,
      'training_seed':20261207,'split_seed':42,'batch_size':32,'backbone_lr':3e-6,'new_layers_lr':1e-5,
      'weight_decay':5e-4,'rank_weight':0.1,'rank_margin':0.05,'decoder_channels':256,'fusion_dropout':0.1,
      'precision_training':'bfloat16 autocast','precision_evaluation':'float32',
      'optimizer':'AdamW, reset; not an exact optimizer-state resume','scheduler':'CosineAnnealingLR T_max=6 eta_min=0',
      'augmentation':'unchanged original script','primary_prediction':'full (final multi-scale fusion head)',
      'checkpoint_selection':'highest validation full-head accuracy; tie: lowest full-head validation CE; includes epoch 0',
      'test_rule':'selected checkpoint only after 6 planned epochs; report every head; no test-driven retries',
      'limitation':'Exploratory continuation on previously inspected test data with known cross-split duplicates; not independent confirmation or exact original-method reproduction.',
      'source_sha256':digest(opt.source),'initial_checkpoint_sha256':digest(opt.checkpoint),'runner_sha256':digest(__file__),
      'torch':str(torch.__version__),'torchvision':str(torchvision.__version__),'started_utc':datetime.now(timezone.utc).isoformat()}
    save(opt.out/'config.json',config)
    spec=importlib.util.spec_from_file_location('original_multiscale',opt.source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    torch.set_num_threads(4);module.set_seed(config['training_seed'])
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('CUDA bfloat16 required')
    device=torch.device('cuda');config['gpu']=torch.cuda.get_device_name()
    train,val,test,classes=module.build_dataloaders(opt.data,224,32,0,0.2,42)
    config['classes']=classes;config['split_sizes']={k:len(v.dataset) for k,v in [('train',train),('validation',val),('test',test)]}
    previous=json.loads(opt.audit_manifest.read_text(encoding='utf-8'))
    for row in previous:
        if digest(opt.data/row['path'])!=row['file_sha256']:raise RuntimeError('Dataset changed: '+row['path'])
    actual=[]
    for split,loader in [('train',train),('validation',val),('test',test)]:
        ds=loader.dataset;samples=[ds.dataset.samples[i] for i in ds.indices] if hasattr(ds,'indices') else ds.samples
        actual.extend((Path(p).relative_to(opt.data).as_posix(),label,split) for p,label in samples)
    if actual!=[(r['path'],r['label'],r['split']) for r in previous]:raise RuntimeError('Split membership changed')
    config['data_manifest_sha256']=digest(opt.audit_manifest);save(opt.out/'config.json',config)
    initial=torch.load(opt.checkpoint,map_location='cpu',weights_only=True)
    if classes!=initial['class_names']:raise RuntimeError('Class mismatch')
    model=module.MultiScaleViTMIMOUNet(4,pretrained=False,decoder_channels=256,fusion_dropout=0.1)
    model.load_state_dict(initial['model_state_dict'],strict=True);del initial;model.to(device)
    old,new=[],[]
    for name,p in model.named_parameters():(old if name.startswith('backbone.') else new).append(p)
    optimizer=torch.optim.AdamW([{'params':old,'lr':3e-6},{'params':new,'lr':1e-5}],weight_decay=5e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=6)
    initial_val=evaluate(model,val,device,classes)
    assert math.isclose(initial_val['full']['accuracy'],1110/1120,abs_tol=1e-12)
    assert math.isclose(initial_val['ensemble']['accuracy'],1109/1120,abs_tol=1e-12)
    best_key=(initial_val['full']['accuracy'],-initial_val['full']['loss']);best_epoch=0
    history=[{'epoch':0,'validation':initial_val}];best_path=opt.out/'best_model.pth'
    def keep(epoch,metrics):torch.save({'model_state_dict':model.state_dict(),'class_names':classes,'config':config,'best_epoch':epoch,'validation':metrics},best_path)
    keep(0,initial_val);save(opt.out/'history.json',history)
    print('INITIAL_VALIDATION '+json.dumps(initial_val),flush=True);global_start=time.monotonic()
    for epoch in range(1,7):
        model.train();totals={'loss':0.0,'ce':0.0,'rank':0.0,'correct':0,'n':0};start=time.monotonic();lrs=[g['lr'] for g in optimizer.param_groups]
        for i,(x,y) in enumerate(train,1):
            x,y=x.to(device),y.to(device);optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):outputs,_,_=model(x)
            logits=[h.float() for h in outputs];ce=model.multitask_loss(logits,y);rank=model.rank_loss(logits,y,margin=0.05);loss=ce+0.1*rank
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            loss.backward();optimizer.step();size=y.numel();totals['n']+=size
            totals['loss']+=loss.item()*size;totals['ce']+=ce.item()*size;totals['rank']+=rank.item()*size
            totals['correct']+=(logits[2].argmax(1)==y).sum().item()
            if i%20==0 or i==len(train):
                status={'status':'training','epoch':epoch,'batch':i,'batches':len(train),'elapsed_epoch_seconds':time.monotonic()-start,'best_epoch':best_epoch,'best_validation_accuracy':best_key[0]}
                save(opt.out/'status.json',status);print('PROGRESS '+json.dumps(status),flush=True)
        validation=evaluate(model,val,device,classes);key=(validation['full']['accuracy'],-validation['full']['loss'])
        if key>best_key:best_key,best_epoch=key,epoch;keep(epoch,validation)
        row={'epoch':epoch,'train_loss':totals['loss']/totals['n'],'train_ce':totals['ce']/totals['n'],'train_rank':totals['rank']/totals['n'],'train_full_accuracy':totals['correct']/totals['n'],'learning_rates':lrs,'validation':validation,'elapsed_seconds':time.monotonic()-start}
        history.append(row);save(opt.out/'history.json',history);scheduler.step();print('EPOCH_RESULT '+json.dumps(row),flush=True)
    best=torch.load(best_path,map_location='cpu',weights_only=True);model.load_state_dict(best['model_state_dict'],strict=True);final_val=best['validation'];del best
    print('Final test of validation-selected checkpoint; not used for further selection.',flush=True)
    final_test=evaluate(model,test,device,classes)
    report={'config':config,'best_epoch':best_epoch,'validation':final_val,'test':final_test,'elapsed_training_and_final_eval_seconds':time.monotonic()-global_start,
      'best_model_sha256':digest(best_path),'reference_validation_accuracy':0.9884,'reference_test_accuracy':0.95,
      'reference_thresholds_met':final_val['full']['accuracy']>=0.9884 and final_test['full']['accuracy']>=0.95,
      'comparison_note':'Primary rule differs from original ensemble; ensemble metrics also reported. Not a fresh independent test.'}
    save(opt.out/'results.json',report)
    save(opt.out/'status.json',{'status':'complete','best_epoch':best_epoch,'primary_validation':final_val['full']['accuracy'],'primary_test':final_test['full']['accuracy'],'reference_thresholds_met':report['reference_thresholds_met']})
    print('FINAL_RESULT '+json.dumps(report),flush=True)

def main():
    parser=argparse.ArgumentParser()
    for name in ['source','checkpoint','data','out','audit-manifest']:parser.add_argument('--'+name,required=True,type=Path)
    opt=parser.parse_args();opt.out.mkdir(parents=True,exist_ok=False);stdout,stderr=sys.stdout,sys.stderr
    with (opt.out/'run.log').open('w',encoding='utf-8',buffering=1) as stream:
        sys.stdout=Tee(stdout,stream);sys.stderr=Tee(stderr,stream)
        try:run(opt)
        except Exception as error:
            save(opt.out/'status.json',{'status':'failed','error':repr(error)});traceback.print_exc();raise
        finally:sys.stdout,sys.stderr=stdout,stderr
if __name__=='__main__':main()
