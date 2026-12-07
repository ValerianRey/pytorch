# mypy: allow-untyped-defs
# mypy: disable-error-code=arg-type
"""Implementation of the Muon optimizer."""

import math
from collections.abc import MutableMapping
from typing import cast, TYPE_CHECKING

import torch
from torch import Tensor

from .optimizer import (
    _default_to_fused_or_foreach,
    _disable_dynamo_if_unsupported,
    _foreach_doc,
    _functional_api_doc,
    _params_doc,
    _to_scalar,
    Optimizer,
    ParamsT,
)


if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor

__all__ = ["Muon", "muon"]

# Constants from Keller Jordan's Muon post: https://kellerjordan.github.io/posts/muon/
# github permlink: https://github.com/KellerJordan/Muon/blob/f90a42b28e00b8d9d2d05865fe90d9f39abcbcbd/muon.py#L16
EPS = 1e-7
DEFAULT_A = 3.4445
DEFAULT_B = -4.7750
DEFAULT_C = 2.0315
DEFAULT_NS_STEPS = 5

# Limits of the batches of updates orthogonalized together by the multi-tensor
# implementation. Batching larger matrices was not faster on a GB200, and larger
# batches only add to the peak memory (a batch of 2**26 elements is 128 MiB in bf16).
_MAX_BATCHED_MATRIX_NUMEL = 2**23
_MAX_NS_BATCH_NUMEL = 2**26
# Min number of elements of the Gram matrices of an update (or of a batch of
# updates) for QuACK's symmetric kernel to replace mm / bmm. From this size, the
# kernel was 4% to 40% faster on a GB200; below, it can be slower.
_MIN_SYMMETRIC_GRAM_NUMEL = 2**24


def _use_symmetric_mm(ortho_update: Tensor) -> bool:
    # The Gram products of the Newton-Schulz iterations are symmetric, so the
    # symmetric kernel can skip the output tiles below the diagonal.
    m, n = ortho_update.shape[-2:]
    if not (
        type(ortho_update) is Tensor
        and ortho_update.is_cuda
        # Compiled code keeps mm / bmm: Inductor has its own lowering of X @ X.T
        # to this kernel, and the kernel is slower when called from compiled code.
        and not torch.compiler.is_compiling()
        # The kernel bypasses the dispatcher, so dispatch modes would miss it
        and torch._C._len_torch_dispatch_stack() == 0
        and m % 8 == 0
        and n % 8 == 0
        # The kernel was slower than bmm on smaller matrices
        and m >= 256
        and math.prod(ortho_update.shape[:-1]) * m >= _MIN_SYMMETRIC_GRAM_NUMEL
        and torch.cuda.get_device_capability(ortho_update.device)[0] == 10
    ):
        return False
    from torch._native import cutedsl_utils

    return (
        cutedsl_utils.runtime_available()
        and not cutedsl_utils.check_native_jit_disabled()
        and cutedsl_utils._version_is_ok()
        and torch.backends.python_native.cutedsl.enabled  # pyrefly: ignore[missing-attribute]
    )


def _newtonschulz_iterations(
    ortho_update: Tensor, ns_coefficients: tuple[float, float, float], ns_steps: int
) -> Tensor:
    a, b, c = ns_coefficients
    addmm = torch.addmm if ortho_update.ndim == 2 else torch.baddbmm
    tall = ortho_update.size(-2) > ortho_update.size(-1)
    if tall:
        ortho_update = ortho_update.mT
    symmetric_mm = None
    if _use_symmetric_mm(ortho_update):
        from torch._vendor.quack.gemm_interface import gemm_symmetric as symmetric_mm

        b, c = float(b), float(c)
    for _ in range(ns_steps):
        if symmetric_mm is not None:
            # gemm_symmetric returns a Tensor, unlike what its annotation says
            gram_matrix = cast(Tensor, symmetric_mm(ortho_update, ortho_update.mT))
            # gram_matrix @ gram_matrix is symmetric too
            gram_update = cast(
                Tensor,
                symmetric_mm(
                    gram_matrix, gram_matrix.mT, C=gram_matrix, alpha=c, beta=b
                ),
            )
        else:
            gram_matrix = ortho_update @ ortho_update.mT
            gram_update = addmm(gram_matrix, gram_matrix, gram_matrix, beta=b, alpha=c)
        ortho_update = addmm(ortho_update, gram_update, ortho_update, beta=a)
    return ortho_update.mT if tall else ortho_update


def _zeropower_via_newtonschulz(
    update: Tensor,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
) -> Tensor:
    """
    Newton-Schulz iteration to compute the zeroth power / orthogonalization of G. We opt to use a
    quintic iteration whose coefficients are selected to maximize the slope at zero. For the purpose
    of minimizing steps, it turns out to be empirically effective to keep increasing the slope at
    zero even beyond the point where the iteration no longer converges all the way to one everywhere
    on the interval. This iteration therefore does not produce UV^T but rather something like US'V^T
    where S' is diagonal with S_{ii}' ~ Uniform(0.5, 1.5), which turns out not to hurt model
    performance at all relative to UV^T, where USV^T = G is the SVD.

    Implementation reference: https://github.com/KellerJordan/Muon/blob/master/muon.py
    with suggestions by @jxbz, @leloykun, and @YouJiacheng.
    """
    if type(update) is not Tensor:
        gathered = _gathered_zeropower_via_newtonschulz(
            [update], ns_coefficients, ns_steps, eps
        )
        if gathered is not None:
            return gathered[0]
    ortho_update = update.to(dtype=torch.bfloat16, copy=True)
    # Ensure spectral norm is at most 1
    ortho_update.div_(ortho_update.norm().clamp(min=eps))
    return _newtonschulz_iterations(ortho_update, ns_coefficients, ns_steps)


def _gathered_zeropower_via_newtonschulz(
    updates: list[Tensor],
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
) -> list[Tensor] | None:
    """
    Orthogonalizes DTensor updates, or returns None if they are not supported.

    The Newton-Schulz iterations need whole matrices: on sharded DTensors, each of
    their matmuls issues collectives. Instead, the bf16 shards of the updates that
    have the same shape and placements are stacked and gathered with one collective
    per sharded mesh dim, every rank orthogonalizes the full updates like plain
    tensors, and keeps its own shards of the results.
    """
    if not torch.distributed.is_available():
        return None
    from torch.distributed.tensor import DTensor, Replicate, Shard

    groups: dict[tuple, list[int]] = {}
    for i, u in enumerate(updates):
        if type(u) is not DTensor:
            return None
        if any(type(p) not in (Shard, Replicate) for p in u.placements):
            return None
        mesh = u.device_mesh
        # from_local would move the shards to the mesh device
        if u.device.type != mesh.device_type:
            return None
        # The shards of a rank outside of the mesh are empty
        if mesh.get_coordinate() is not None:
            groups.setdefault((mesh, u.placements, u.shape), []).append(i)
    for (mesh, placements, shape), indices in groups.items():
        # The stacked updates have a leading batch dim, which shifts the shard dims
        batch_placements = tuple(
            Shard(p.dim + 1) if isinstance(p, Shard) else p for p in placements
        )
        size = max(1, _MAX_NS_BATCH_NUMEL // max(1, shape.numel()))
        for k in range(0, len(indices), size):
            chunk = indices[k : k + size]
            shards = [cast(DTensor, updates[i]).to_local() for i in chunk]
            local = shards[0].new_empty(
                (len(chunk), *shards[0].shape), dtype=torch.bfloat16
            )
            torch._foreach_copy_(local.unbind(), shards)
            del shards
            batch_shape = torch.Size((len(chunk), *shape))
            batch_stride = (shape.numel(), shape[1], 1)
            batch = DTensor.from_local(
                local, mesh, batch_placements, shape=batch_shape, stride=batch_stride
            )
            full = list(batch.full_tensor().unbind())
            full = _multi_tensor_zeropower_via_newtonschulz(
                full, ns_coefficients, ns_steps, eps
            )
            # Every rank has the full results, so nothing is communicated
            replicated = [Replicate()] * mesh.ndim
            batch = DTensor.from_local(torch.stack(full), mesh, replicated)
            del full
            batch = batch.redistribute(mesh, batch_placements)
            for i, x in zip(chunk, batch.unbind()):
                updates[i] = x
    return updates


def _owner_plan(
    shapes: list[torch.Size], world_size: int
) -> list[tuple[torch.Size, list[int], list[int]]]:
    """
    Assigns each update to the rank that orthogonalizes it, balancing the cost of
    the Newton-Schulz iterations over the ranks. Returns, for each shape, the
    indices of its updates and how many of them each rank owns, in rank order.
    """
    groups: dict[torch.Size, list[int]] = {}
    for i, shape in enumerate(shapes):
        groups.setdefault(shape, []).append(i)

    def cost(shape: torch.Size) -> int:
        m, n = sorted(shape)
        return m * m * (2 * n + m)

    loads = [0] * world_size
    plan = []
    for shape in sorted(groups, key=cost, reverse=True):
        counts = [0] * world_size
        for _ in groups[shape]:
            owner = loads.index(min(loads))
            counts[owner] += 1
            loads[owner] += cost(shape)
        plan.append((shape, groups[shape], counts))
    return plan


def _owner_layout(tensors: list[Tensor]) -> tuple["DeviceMesh", int] | None:
    """
    Returns the mesh and the sharded dim of DTensors that are all sharded along the
    same dim of a 1-D mesh, and None for other tensors.
    """
    # In grad mode, the local shards cannot be updated in place
    if not torch.distributed.is_available() or torch.is_grad_enabled():
        return None
    from torch.distributed.tensor import DTensor, Shard

    first = tensors[0]
    if type(first) is not DTensor:
        return None
    mesh, placements = first.device_mesh, first.placements
    if mesh.ndim != 1 or type(placements[0]) is not Shard:
        return None
    if mesh.get_coordinate() is None:
        return None
    for x in tensors:
        if type(x) is not DTensor or x.device_mesh != mesh:
            return None
        # The collectives of the mesh need the shards to be on its device
        if x.placements != placements or x.device.type != mesh.device_type:
            return None
        if type(x.to_local()) is not Tensor:
            return None
    return mesh, placements[0].dim


def _owned_zeropower_via_newtonschulz(
    updates: list[Tensor],
    shapes: list[torch.Size],
    mesh: "DeviceMesh",
    dim: int,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
) -> list[Tensor]:
    """
    Orthogonalizes updates of the given shapes from their local shards along ``dim``
    on a 1-D mesh, and returns the local shards of the results.

    Unlike :func:`_gathered_zeropower_via_newtonschulz`, each update is orthogonalized
    by a single rank, its owner. A first all-to-all sends every owner the bf16 shards
    of its updates, the owners orthogonalize their full updates like plain tensors,
    and a second all-to-all sends the shards of the results back.
    """
    from torch.distributed._functional_collectives import all_to_all_single, wait_tensor
    from torch.distributed.tensor import Shard

    world_size, rank = mesh.size(), mesh.get_local_rank()
    plan = _owner_plan(shapes, world_size)

    def layout(mine: bool) -> tuple[list[int], list[tuple[int, int, torch.Size]]]:
        # The layout of a buffer exchanged with the other ranks, as the number of
        # elements for each peer and the (peer, plan index, shape) of its blocks.
        # For each peer and each shape, a block stacks the shards that the peer
        # holds of the updates this rank owns if mine, else the shards that this
        # rank holds of the updates the peer owns.
        sizes, blocks = [0] * world_size, []
        for peer in range(world_size):
            owner, holder = (rank, peer) if mine else (peer, rank)
            for g, (shape, _, counts) in enumerate(plan):
                if counts[owner]:
                    local = list(shape)
                    local[dim] = Shard.local_shard_size_and_offset(
                        local[dim], world_size, holder
                    )[0]
                    blocks.append((peer, g, torch.Size((counts[owner], *local))))
                    sizes[peer] += blocks[-1][2].numel()
        return sizes, blocks

    def views(
        buffer: Tensor, blocks: list[tuple[int, int, torch.Size]]
    ) -> list[Tensor]:
        chunks = buffer.split([shape.numel() for _, _, shape in blocks])
        return [x.view(shape) for x, (_, _, shape) in zip(chunks, blocks)]

    theirs_sizes, theirs_blocks = layout(mine=False)
    mine_sizes, mine_blocks = layout(mine=True)
    theirs = updates[0].new_empty(sum(theirs_sizes), dtype=torch.bfloat16)
    group = mesh.get_group()

    # The owners of the updates of a shape take them in rank order
    taken = [0] * len(plan)
    indices = []
    for _, g, shape in theirs_blocks:
        indices.extend(plan[g][1][taken[g] : taken[g] + shape[0]])
        taken[g] += shape[0]
    dsts = [x for block in views(theirs, theirs_blocks) for x in block.unbind()]
    torch._foreach_copy_(dsts, [updates[i] for i in indices])
    del dsts
    # Views of an unwaited collective would make every op on them wait for it
    mine = wait_tensor(all_to_all_single(theirs, mine_sizes, theirs_sizes, group))
    del theirs

    parts: list[list[Tensor]] = [[] for _ in plan]
    for (_, g, _), block in zip(mine_blocks, views(mine, mine_blocks)):
        parts[g].append(block)
    full = [x for p in parts if p for x in torch.cat(p, dim=dim + 1).unbind()]
    del parts
    full = _multi_tensor_zeropower_via_newtonschulz(
        full, ns_coefficients, ns_steps, eps
    )

    owned = {}
    for g, (_, _, counts) in enumerate(plan):
        if counts[rank]:
            owned[g] = torch.stack(full[: counts[rank]])
            del full[: counts[rank]]
    for (peer, g, shape), block in zip(mine_blocks, views(mine, mine_blocks)):
        offset = Shard.local_shard_size_and_offset(plan[g][0][dim], world_size, peer)[1]
        block.copy_(owned[g].narrow(dim + 1, offset, shape[dim + 1]))
    del owned
    theirs = wait_tensor(all_to_all_single(mine, theirs_sizes, mine_sizes, group))

    shards = [x for block in views(theirs, theirs_blocks) for x in block.unbind()]
    for i, x in zip(indices, shards):
        updates[i] = x
    return updates


def _multi_tensor_zeropower_via_newtonschulz(
    updates: list[Tensor],
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
) -> list[Tensor]:
    """
    Multi-tensor version of :func:`_zeropower_via_newtonschulz`.

    Updates of at most ``_MAX_BATCHED_MATRIX_NUMEL`` elements that have the same
    shape, up to a transpose, are copied into bf16 batches of at most
    ``_MAX_NS_BATCH_NUMEL`` elements, which run the Newton-Schulz iterations with
    ``bmm`` / ``baddbmm``. DTensors are gathered first, see
    :func:`_gathered_zeropower_via_newtonschulz`. Other tensor subclasses are not
    batched.

    To keep the peak memory low, the entries of ``updates`` are replaced in place as
    soon as their successors are computed, so that they can be freed.
    """
    if any(type(u) is not Tensor for u in updates):
        gathered = _gathered_zeropower_via_newtonschulz(
            updates, ns_coefficients, ns_steps, eps
        )
        if gathered is not None:
            return gathered
        for i, u in enumerate(updates):
            updates[i] = _zeropower_via_newtonschulz(u, ns_coefficients, ns_steps, eps)
        return updates

    shapes = [u.shape for u in updates]
    tall = [m > n for m, n in shapes]
    batch_indices: dict[tuple[int, int], list[int]] = {}
    for i, shape in enumerate(shapes):
        batch_indices.setdefault((min(shape), max(shape)), []).append(i)
    batches = []
    for (m, n), indices in batch_indices.items():
        numel = m * n
        batched = 0 < numel <= _MAX_BATCHED_MATRIX_NUMEL
        size = max(1, _MAX_NS_BATCH_NUMEL // numel) if batched else 1
        for k in range(0, len(indices), size):
            chunk = indices[k : k + size]
            batch = updates[chunk[0]].new_empty(len(chunk), m, n, dtype=torch.bfloat16)
            srcs = [updates[i].mT if tall[i] else updates[i] for i in chunk]
            torch._foreach_copy_(batch.unbind(), srcs)
            del srcs
            for j, i in enumerate(chunk):
                updates[i] = batch[j]
            norms = torch.linalg.vector_norm(batch, dim=(1, 2), keepdim=True)
            batch.div_(norms.clamp_(min=eps))
            batches.append((batch, chunk))
    while batches:
        batch, chunk = batches.pop()
        # A single matrix runs faster with mm / addmm than with bmm / baddbmm.
        single = len(chunk) == 1
        out = _newtonschulz_iterations(
            batch[0] if single else batch, ns_coefficients, ns_steps
        )
        for i, x in zip(chunk, [out] if single else out.unbind()):
            updates[i] = x.mT if tall[i] else x
    return updates


def _adjust_lr(lr: float, adjust_lr_fn: str | None, param_shape: torch.Size) -> float:
    """Default learning rate adjustment used by Muon."""
    A, B = param_shape[:2]

    if adjust_lr_fn is None or adjust_lr_fn == "original":
        # pyrefly: ignore [no-matching-overload]
        adjusted_ratio = math.sqrt(max(1, A / B))
    elif adjust_lr_fn == "match_rms_adamw":
        adjusted_ratio = 0.2 * math.sqrt(max(A, B))
    elif adjust_lr_fn == "spectral_unclamped":
        adjusted_ratio = math.sqrt(A / B)
    else:
        adjusted_ratio = 1.0
    return lr * adjusted_ratio


class Muon(Optimizer):
    def __init__(
        self,
        params: ParamsT,
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_coefficients: tuple[float, float, float] = (DEFAULT_A, DEFAULT_B, DEFAULT_C),
        eps: float = EPS,
        ns_steps: int = DEFAULT_NS_STEPS,
        adjust_lr_fn: str | None = None,
        *,
        foreach: bool | None = None,
        dtensor_mode: str = "duplicated",
    ) -> None:
        if isinstance(lr, Tensor) and lr.numel() != 1:
            raise ValueError("Tensor lr must be 1-element")
        if not 0.0 <= lr:
            raise ValueError(f"Learning rate should be >= 0 but is: {lr}")
        if not 0.0 <= momentum:
            raise ValueError(f"momentum should be >= 0 but is: {momentum}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"weight decay should be >= 0 but is: {weight_decay}")
        if adjust_lr_fn is not None and adjust_lr_fn not in [
            "original",
            "match_rms_adamw",
            "spectral_unclamped",
        ]:
            raise ValueError(
                f"Adjust learning rate function {adjust_lr_fn} is not supported"
            )

        if dtensor_mode not in ("duplicated", "owner"):
            raise ValueError(f"DTensor mode {dtensor_mode} is not supported")

        defaults = {
            "lr": lr,
            "weight_decay": weight_decay,
            "momentum": momentum,
            "nesterov": nesterov,
            "ns_coefficients": ns_coefficients,
            "eps": eps,
            "ns_steps": ns_steps,
            "adjust_lr_fn": adjust_lr_fn,
            "foreach": foreach,
            "dtensor_mode": dtensor_mode,
        }
        super().__init__(params, defaults)

        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError(
                        f"Muon only supports 2D parameters whereas we found a parameter with size: {p.size()}"
                    )

    def __setstate__(self, state):
        super().__setstate__(state)
        # Backfill defaults for flags introduced after the original release so
        # that state dicts saved by older versions of Muon load cleanly.
        for group in self.param_groups:
            group.setdefault("foreach", None)
            group.setdefault("dtensor_mode", "duplicated")

    def _init_group(
        self,
        group: MutableMapping,
        params_with_grad: list[Tensor],
        grads: list[Tensor],
        muon_momentum_bufs: list[Tensor],
    ) -> bool:
        for p in group["params"]:
            if p.grad is None:
                continue

            if torch.is_complex(p):
                raise RuntimeError("Muon does not support complex parameters")
            if p.grad.is_sparse:
                raise RuntimeError("Muon does not support sparse gradients")

            params_with_grad.append(p)
            grads.append(p.grad)

            state = self.state[p]

            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(
                    p.grad, memory_format=torch.preserve_format
                )
            muon_momentum_bufs.append(state["momentum_buffer"])

        return False  # has_complex

    @torch.no_grad()
    def step(self, closure=None):
        """Performs a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            momentum = group["momentum"]

            params_with_grad: list[Tensor] = []
            grads: list[Tensor] = []
            muon_momentum_bufs: list[Tensor] = []

            has_complex = self._init_group(
                group,
                params_with_grad,
                grads,
                muon_momentum_bufs,
            )

            muon(
                params_with_grad,
                grads,
                muon_momentum_bufs,
                foreach=group["foreach"],
                dtensor_mode=group["dtensor_mode"],
                lr=lr,
                weight_decay=weight_decay,
                momentum=momentum,
                nesterov=group["nesterov"],
                ns_coefficients=group["ns_coefficients"],
                eps=group["eps"],
                ns_steps=group["ns_steps"],
                adjust_lr_fn=group["adjust_lr_fn"],
                has_complex=has_complex,
            )
        return loss


Muon.__doc__ = (
    r"""Implements Muon algorithm.

    .. math::
       \begin{aligned}
            &\rule{110mm}{0.4pt} \\
            &\textbf{input}      : \gamma \text{ (lr)},\ \lambda \text{ (weight decay)},\
               \mu \text{ (momentum)},\ \textit{nesterov}\in\{True,False\},\\
            &\hspace{13mm}(a,b,c)\ \text{ (NS coefficients)},\
               \varepsilon \text{ (epsilon)},\ k \text{ (NS steps)},\
               \theta_0 \text{ (params)},\ f(\theta) \text{ (objective)} \\
            &\textbf{initialize} : B_0 \leftarrow 0 \text{ (momentum buffer)} \\[-1.ex]
            &\rule{110mm}{0.4pt} \\
            &\textbf{for}\ t=1\ \textbf{to}\ \ldots\ \textbf{do} \\[0.25ex]
            &\hspace{5mm} g_t \leftarrow \nabla_{\theta} f_t(\theta_{t-1}) \\[0.25ex]
            &\hspace{5mm} B_t \leftarrow \mu B_{t-1} + g_t \\[0.25ex]
            &\hspace{5mm} \widetilde{B}_t \leftarrow
                \begin{cases}
                   g_t + \mu B_t, & \text{if nesterov}=True \\
                   B_t,           & \text{if nesterov}=False
                \end{cases} \\[1.0ex]
            &\hspace{5mm} O_t \leftarrow \mathrm{NS}^{(a,b,c)}_{k}\!\big(\widetilde{B}_t;\ \varepsilon\big) \\[0.5ex]
            &\hspace{5mm} \theta_t \leftarrow \theta_{t-1} - \gamma\,\lambda\,\theta_{t-1}
               \quad\text{(decoupled weight decay)} \\[0.25ex]

            &\hspace{5mm} \gamma \leftarrow \mathrm{AdjustLR}\!\big(\gamma;\ \mathrm{shape}\!\big(\theta_t \big) \big) \\[0.25ex]
            &\hspace{5mm} \theta_t \leftarrow \theta_t - \gamma\, O_t \\
            &\rule{110mm}{0.4pt} \\[-1.ex]
            &\mathbf{return}\ \theta_t \\[-1.ex]
            &\rule{110mm}{0.4pt}s
       \end{aligned}

    Here, :math:`\mathrm{NS}^{(a,b,c)}_{k}(\cdot;\varepsilon)` denotes :math:`k` iterations of the
    Newton–Schulz orthogonalization operator parameterized by coefficients :math:`(a,b,c)`
    with numerical stabilization :math:`\varepsilon`.

    The purpose for :math:`\mathrm{AdjustLR}\!\big(\gamma;\ \mathrm{shape}\!\big(\theta_t \big) \big)`
    is to make the orthogonalized update scale consistently across rectangular matrices.

    Keller's original implementation scales the update by :math:`\sqrt{\max\!\left(1, \frac{A}{B}\right)}`,
    where :math:`A` and :math:`B` are dimensions of the matrix being optimized, which represent fan-out
    and fan-in for a Linear weight matrix.

    Moonshot's implementation focuses on matching :math:`RMS` of AdamW. The adjustment is computed as:
    :math:`\gamma \leftarrow {0.2}\gamma\,\sqrt{\max\!\left({A}, {B}\right)}`
    The method is adopted from `Muon is Scalable for LLM Training`_. Research
    results show that with this adjustment Muon can directly reuse the learning rate
    and weight decay tuned for AdamW.

    Jeremy Bernstein in `Deriving Muon`_ proposes a scaling condition on the spectral norm, which
    scales the update by :math:`\sqrt{\frac{A}{B}}`. This is similar to the Keller's "original"
    implementation but removes clamping down to 1.

    We provide these options for the learning rate adjustment: "original", which follows Keller's
    implementation, "match_rms_adamw", which refers to Moonshot's implementation, and "spectral_unclamped",
    which matches Bernstein's implementation. If `adjust_lr_fn` is not specified, the default is "original".

    For further details regarding the algorithm we refer to `Muon: An optimizer for hidden layers in neural networks`_,
    `Muon is Scalable for LLM Training`_, and `Deriving Muon`_.
    """
    + rf"""
    Args:
        {_params_doc}. Note that Muon is an optimizer for 2D parameters of neural network hidden layers. Other
            parameters, such as bias, and embedding, should be optimized by a standard method such as AdamW.
        lr (float, Tensor, optional): learning rate (default: 1e-3).
        weight_decay (float, optional): weight decay (L2 penalty). (default: 0.1)
        momentum (float, optional): momentum factor (default: 0.95)
        nesterov (bool, optional): enables Nesterov momentum. Only applicable
            when momentum is non-zero
        ns_coefficients (tuple of three floats, optional): coefficients \(a,b,c\) for the
            Newton–Schulz orthogonalization polynomial (default: ({DEFAULT_A}, {DEFAULT_B}, {DEFAULT_C}))
        eps (float, optional): term added to the denominator for numerical stability. (default: {EPS})
        ns_steps (int, optional): number of Newton–Schulz iteration steps. (default: {DEFAULT_NS_STEPS})
        adjust_lr_fn (str, optional): function to adjust learning rate. One of "original", "match_rms_adamw", and "spectral_unclamped".
            If not specified, we will default to use "original". (default: None)
        {_foreach_doc}. The Newton-Schulz iterations may be batched over parameters
            that have the same shape, up to a transpose, so the results can differ
            slightly from those of the for-loop implementation, and depend on which
            parameters are batched together.
        dtensor_mode (str, optional): how the updates of :class:`~torch.distributed.tensor.DTensor`
            parameters are orthogonalized. With "duplicated", every rank gathers the full updates and
            orthogonalizes all of them. With "owner", each update is orthogonalized by a single rank,
            which gets its shards from the other ranks and sends them the shards of the result. "owner"
            needs the multi-tensor implementation and parameters sharded along the same dim of a 1-D
            mesh, and falls back to "duplicated" otherwise. (default: "duplicated")

    .. note::
        In eager mode, on CUDA devices of compute capability 10.x where CuTeDSL is
        usable (``nvidia-cutlass-dsl`` and ``apache-tvm-ffi`` installed at a
        supported version), the Gram products of large updates use a symmetric
        CuTeDSL kernel, which is compiled on first use. Setting
        ``torch.backends.python_native.cutedsl.enabled = False`` disables it.

    .. note::
        With ``dtensor_mode="duplicated"``,
        :class:`~torch.distributed.tensor.DTensor` updates with ``Shard`` or
        ``Replicate`` placements are all-gathered in bf16 and orthogonalized in full
        on every rank. Each rank keeps its own shards of the results.

    Example:
        >>> # xdoctest: +SKIP
        >>> # Muon only supports 2D params; use a standard optimizer
        >>> # such as AdamW for biases, embeddings, and other non-2D
        >>> # parameters.
        >>> muon_params = [
        ...     p for p in model.parameters() if p.ndim == 2
        ... ]
        >>> other_params = [
        ...     p for p in model.parameters() if p.ndim != 2
        ... ]
        >>> optim_muon = torch.optim.Muon(
        ...     muon_params, lr=0.02, momentum=0.95
        ... )
        >>> optim_adamw = torch.optim.AdamW(
        ...     other_params, lr=3e-4, weight_decay=0.01
        ... )
        >>> optim_muon.zero_grad()
        >>> optim_adamw.zero_grad()
        >>> loss_fn(model(input), target).backward()
        >>> optim_muon.step()
        >>> optim_adamw.step()

    .. _Muon\: An optimizer for hidden layers in neural networks:
        https://kellerjordan.github.io/posts/muon/
    .. _Muon is Scalable for LLM Training:
        https://arxiv.org/pdf/2502.16982
    .. _Deriving Muon:
        https://jeremybernste.in/writing/deriving-muon

    """
)


def _single_tensor_muon(
    params: list[Tensor],
    grads: list[Tensor],
    muon_momentum_bufs: list[Tensor],
    *,
    lr: float,
    weight_decay: float,
    momentum: float,
    nesterov: bool,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
    adjust_lr_fn: str | None,
    has_complex: bool,
    dtensor_mode: str = "duplicated",
) -> None:
    lr = _to_scalar(lr)
    if has_complex:
        raise ValueError("Complex parameters are not supported")

    for i, param in enumerate(params):
        grad = grads[i]
        if grad.ndim != 2:
            raise ValueError("Param gradient must be a 2D matrix")

        buf = muon_momentum_bufs[i]
        buf.lerp_(grad, 1 - momentum)
        update = grad.lerp(buf, momentum) if nesterov else buf
        if update.ndim != 2:
            raise ValueError("Muon update must be a 2D matrix")

        update = _zeropower_via_newtonschulz(update, ns_coefficients, ns_steps, eps)

        adjusted_lr = _adjust_lr(lr, adjust_lr_fn, param.shape)

        param.mul_(1 - lr * weight_decay)
        param.add_(update, alpha=-adjusted_lr)


def _multi_tensor_muon(
    params: list[Tensor],
    grads: list[Tensor],
    muon_momentum_bufs: list[Tensor],
    *,
    lr: float,
    weight_decay: float,
    momentum: float,
    nesterov: bool,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
    adjust_lr_fn: str | None,
    has_complex: bool,
    dtensor_mode: str = "duplicated",
) -> None:
    lr = _to_scalar(lr)
    if has_complex:
        raise ValueError("Complex parameters are not supported")
    if not params:
        return
    for g in grads:
        if g.ndim != 2:
            raise ValueError("Param gradient must be a 2D matrix")

    grouped_tensors = Optimizer._group_tensors_by_device_and_dtype(
        [params, grads, muon_momentum_bufs]  # type: ignore[list-item]
    )
    for (device_params_, device_grads_, device_bufs_), _ in grouped_tensors.values():
        device_params = cast(list[Tensor], device_params_)
        device_grads = cast(list[Tensor], device_grads_)
        device_bufs = cast(list[Tensor], device_bufs_)

        shapes = [p.shape for p in device_params]
        layout = None
        if dtensor_mode == "owner":
            layout = _owner_layout(device_params + device_grads + device_bufs)
        if layout is not None:
            # The step runs on the local shards: the DTensor ops and the DTensors
            # of the results would cost more than the step on many parameters
            device_params = [cast("DTensor", p).to_local() for p in device_params]
            device_grads = [cast("DTensor", g).to_local() for g in device_grads]
            device_bufs = [cast("DTensor", b).to_local() for b in device_bufs]

        torch._foreach_lerp_(device_bufs, device_grads, 1 - momentum)
        if nesterov:
            updates = list(torch._foreach_lerp(device_grads, device_bufs, momentum))
        else:
            updates = list(device_bufs)

        ns_args = (ns_coefficients, ns_steps, eps)
        if layout is not None:
            updates = _owned_zeropower_via_newtonschulz(
                updates, shapes, *layout, *ns_args
            )
        else:
            updates = _multi_tensor_zeropower_via_newtonschulz(updates, *ns_args)

        torch._foreach_mul_(device_params, 1 - lr * weight_decay)

        # Group the add by shape: the adjusted lr depends on the shape, and
        # _foreach_add_ takes a single alpha per call.
        add_groups: dict[torch.Size, list[int]] = {}
        for i, shape in enumerate(shapes):
            add_groups.setdefault(shape, []).append(i)
        for shape, indices in add_groups.items():
            group_params = [device_params[i] for i in indices]
            group_updates = [updates[i] for i in indices]
            adjusted_lr = _adjust_lr(lr, adjust_lr_fn, shape)
            torch._foreach_add_(group_params, group_updates, alpha=-adjusted_lr)


@_disable_dynamo_if_unsupported(single_tensor_fn=_single_tensor_muon)
def muon(
    params: list[Tensor],
    grads: list[Tensor],
    muon_momentum_bufs: list[Tensor],
    *,
    foreach: bool | None = None,
    lr: float,
    weight_decay: float,
    momentum: float,
    nesterov: bool,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
    adjust_lr_fn: str | None,
    has_complex: bool,
    dtensor_mode: str = "duplicated",
) -> None:
    if ns_steps >= 100:
        raise ValueError(
            "Number of steps must be less than 100 for computational efficiency"
        )
    if len(ns_coefficients) != 3:
        raise ValueError("Coefficients must be a tuple of exactly 3 values")
    if dtensor_mode not in ("duplicated", "owner"):
        raise ValueError(f"DTensor mode {dtensor_mode} is not supported")

    if foreach is None:
        _, foreach = _default_to_fused_or_foreach(
            params, differentiable=False, use_fused=False
        )

    if foreach and torch.jit.is_scripting():
        raise RuntimeError("torch.jit.script not supported with foreach optimizers")

    func = _multi_tensor_muon if foreach else _single_tensor_muon

    func(
        params,
        grads,
        muon_momentum_bufs,
        lr=lr,
        weight_decay=weight_decay,
        momentum=momentum,
        nesterov=nesterov,
        ns_coefficients=ns_coefficients,
        ns_steps=ns_steps,
        eps=eps,
        adjust_lr_fn=adjust_lr_fn,
        has_complex=has_complex,
        dtensor_mode=dtensor_mode,
    )


muon.__doc__ = _functional_api_doc.format(optimizer="Muon")
