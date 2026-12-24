"""Four-step public-compiler mixed kernel probe on a dedicated 950PR."""
from pathlib import Path
import sys
import torch
import tilelang
sys.path.insert(0,str(Path(sys.argv[1]).resolve()/"src/tileops/kernels/ascend/moe"))
import down_post_mega as d

assert d.compiler_ready()
fn = d.make_down_post_megakernel(896,32,256,256,112,8,"float16","float16",8,128,128,128,2,896,False)
if "--offline" in sys.argv:
    from tvm import transform
    with transform.PassContext(opt_level=3,config=d._PASS_CFG):
        src = tilelang.lower(fn,target="ascend").kernel_source
    assert "__mix__(1, 2)" in src and "step < 4" in src
    print("PROBE_LOWER_OK")
    sys.exit(0)
import torch_npu
from benchmarks.ascend.runner import runtime_versions
device = torch.npu.get_device_name(0)
versions = runtime_versions(torch_npu.utils.get_cann_version)
print(device, versions, sys.version, torch.__version__, torch_npu.__version__, tilelang.__version__)
assert device=="Ascend950PR_9579" and torch.npu.device_count()==1
assert versions["DRIVER"]=="25.7.rc1.10" and all(versions[k]=="9.2.0" for k in ("CANN","RUNTIME","COMPILER","TOOLKIT","OPP"))
assert sys.version_info[:3]==(3,12,9) and torch.__version__=="2.13.0+cpu" and torch_npu.__version__=="2.13.0.rc1" and tilelang.__version__=="0.1.15"
prog = tilelang.compile(fn,target="ascend",out_idx=[],pass_configs=d._PASS_CFG)
torch.manual_seed(781)
W=(torch.randn(32,256,256)/16).half()
X=(torch.randn(896,256)/8).half()
for hot in (False,True):
    ids=torch.rand(112,32).topk(8).indices.int() if not hot else torch.arange(8,dtype=torch.int32).repeat(112,1)
    weights=torch.softmax(torch.randn(112,8),dim=-1)
    ends=ids.flatten().bincount(minlength=32).cumsum(0).int()
    order=ids.flatten().argsort(stable=True)
    inv=order.argsort().int()
    y=torch.empty_like(X)
    start=0
    for i,end in enumerate(ends.tolist()):
        y[start:end]=(X[start:end].float()@W[i].float().T).half()
        start=end
    ref=(y[inv.long()].reshape(112,8,256).float()*weights[:,:,None]).sum(1)
    args=[a.npu() for a in (X,W,torch.zeros(32,256,dtype=torch.float16),ends,ids,weights,inv)]
    ring=torch.empty((2,896,256),dtype=torch.float16,device="npu")
    out=torch.full((112,256),float("nan"),dtype=torch.float16,device="npu")
    prog(*args,ring,out)
    torch.npu.synchronize()
    actual=out.cpu().float()
    torch.testing.assert_close(actual,ref,rtol=0.005,atol=0.001)
    print("PROBE_OK",hot,"abs",(actual-ref).abs().max().item())
