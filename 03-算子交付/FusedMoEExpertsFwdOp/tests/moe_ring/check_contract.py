"""Regression checks on the 0.1.15 lowering boundary. No NPU is required."""
from pathlib import Path
import sys
import tilelang
from tvm import transform
from tvm import tirx as T

sys.path.insert(0,str(Path(sys.argv[1]).resolve()/"src/tileops/kernels/ascend/moe"))
import down_post_mega as d
from tilelang.ascend.transform import MoeRingExtract

fn = d.make_down_post_megakernel(896,32,256,256,112,8,"float16","float16",8,128,128,128,2,896,False)
def remove_fix(n):
    if isinstance(n,T.Evaluate) and isinstance(n.value,T.Call):
        call=n.value
        if (getattr(call.op, "name","").endswith("cross_core_wait_flag")
                and str(call.args[1].value)=="PIPE_FIX"):
            return T.Evaluate(0)
    return None
bad = fn.with_body(T.stmt_functor.ir_transform(fn.body,remove_fix,None,["tirx.Evaluate"]))
with transform.PassContext(opt_level=3, config=d._PASS_CFG):
    try:
        tilelang.lower(bad,target="ascend")
    except Exception as error:
        if "four boundary flags" not in str(error):
            raise
        print("PASS missing FIX barrier rejected")
    else:
        raise AssertionError("incomplete protocol accepted")
mod=tilelang.tvm.IRModule({"main":fn.without_attr("tl.moe_ring")})
original=mod["main"].body
unmodified, saved=MoeRingExtract(mod)
assert not saved and unmodified["main"].body.same_as(original)
print("PASS untagged functions unchanged")
