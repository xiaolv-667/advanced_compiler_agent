"""Schedule a single Cube step without exposing its barriers or manual Vector peer to reordering."""
from tvm import tirx as T


def _block(block, body, buffers):
    return T.SBlock(block.iter_vars, block.reads, block.writes, block.name_hint, body, block.init,
                    buffers, block.match_buffers, block.annotations)


def _loop(loop, body):
    return T.For(loop.loop_var, loop.min, loop.extent, loop.kind, body,
                 loop.thread_binding, loop.annotations, loop.step)


def extract_cube(mod):
    """Split the explicit ring protocol at its four cross-core boundaries."""
    saved = {}

    def split(node):
        if node.block.name_hint != "tilelang_root":
            return None
        block = node.block
        if not isinstance(block.body, T.SeqStmt) or len(block.body.seq) != 2:
            return None
        cube, vector = block.body.seq
        if (getattr(cube, "name_hint", "") != "CUBE" or getattr(vector, "name_hint", "") != "VECTOR"):
            return None
        init = list(cube.body.seq)
        step = init.pop()
        items = list(step.body.seq)
        flags = []
        def record(n):
            if isinstance(n, T.Call) and "cross_core" in getattr(n.op, "name", ""):
                flags.append(n)
        T.stmt_functor.post_order_visit(cube, record)
        if len(flags) != 4 or not all(isinstance(s, T.Evaluate) and s.value.same_as(f)
                                     for s, f in zip([items[0], *items[-3:]], flags)):
            raise ValueError("Expected one guarded Cube step with four boundary flags")
        for flag, (op, mode, pipe) in zip(flags, [("wait", 2, "PIPE_MTE2"), ("set", 0, "PIPE_FIX"),
                                                  ("wait", 0, "PIPE_FIX"), ("set", 2, "PIPE_FIX")]):
            if not (flag.op.name.endswith("cross_core_" + op + "_flag")
                    and int(flag.args[0]) == mode and flag.args[1].value == pipe):
                raise ValueError(f"Unexpected ring synchronization: {flag}")
        if not all(isinstance(i, T.BufferStore) and i.buffer.scope() == "local.var" for i in init):
            raise ValueError("Cube step may carry nonlocal state")
        saved[step.loop_var] = vector, items[0], items[-3:]
        # Keep step bound outside the scope AutoSchedule is allowed to transform.
        inner = _block(block, T.SeqStmt(init + items[1:-3]), [*block.alloc_buffers, *cube.alloc_buffers])
        return _loop(step, T.SBlockRealize(node.iter_values, node.predicate, inner))

    for gv, func in list(mod.functions.items()):
        if not func.attrs.get("tl.moe_ring", 0):
            continue
        body = T.stmt_functor.ir_transform(func.body, split, None, ["tirx.SBlockRealize"])
        if body.same_as(func.body):
            raise ValueError("MoE ring requires explicit CUBE and VECTOR scopes")
        mod.update_func(gv, func.with_body(body))
    return mod, saved


def stitch(mod, saved):
    if not saved:
        return mod
    def join(node):
        if node.loop_var not in saved:
            return None
        vector, wait, tail = saved.pop(node.loop_var)
        r = node.body
        block = r.block
        envelope = block.body
        cube = envelope.body if isinstance(envelope, T.AttrStmt) else envelope
        if not isinstance(cube, T.SBlock) or cube.name_hint != "CUBE":
            raise ValueError(f"Expected scheduled Cube, got {type(cube)}")
        step = _loop(node, T.SeqStmt([wait, cube.body, *tail]))
        both = T.SeqStmt([_block(cube, step, cube.alloc_buffers), vector])
        if isinstance(envelope, T.AttrStmt):
            both = T.AttrStmt(envelope.node, envelope.attr_key, envelope.value, both)
        return T.SBlockRealize(r.iter_values, r.predicate, _block(block, both, block.alloc_buffers))

    for gv, func in list(mod.functions.items()):
        body = T.stmt_functor.ir_transform(func.body, join, None, ["tirx.For"])
        if not body.same_as(func.body):
            mod.update_func(gv, func.with_body(body))
    if saved:
        raise ValueError("Scheduler did not preserve the protected step")
    return mod
