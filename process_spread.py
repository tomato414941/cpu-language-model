"""Shared-memory multi-process microbatch parallelism for CPU training.

Each worker process pins to a disjoint slice of CPU cores, shares model weights and buffers in POSIX shared
memory (zero per-step weight broadcast), and writes gradients into pre-allocated shared buffers that the parent
reduces in deterministic order before stepping the optimizer.
"""
import os
import signal
import traceback

import torch

from count_table import CountTable
from gpt import GPT, SPARSE

_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def partition_microbatches(accumulation, batch, processes):
    """Return (splits_per_mb, sub_batch, chunks_per_worker) for dividing an update across `processes` workers."""
    if processes < 2:
        raise ValueError(f"--processes must be at least 2 for multi-process spread, got {processes}")
    if accumulation < 1 or batch < 1:
        raise ValueError(f"accumulation ({accumulation}) and batch ({batch}) must be >= 1")
    if accumulation % processes == 0:
        return 1, batch, accumulation // processes
    if processes % accumulation == 0:
        splits = processes // accumulation
        if batch % splits == 0:
            return splits, batch // splits, 1
    raise ValueError(
        f"--processes {processes} must divide accumulation ({accumulation}) "
        f"or be a multiple of accumulation dividing accumulation * batch ({accumulation * batch})"
    )


def _assign_cores(processes, threads_per_process=None):
    """Partition available CPU cores into disjoint contiguous slices for `processes` workers."""
    if hasattr(os, "sched_getaffinity"):
        cores = sorted(os.sched_getaffinity(0))
    else:
        cores = list(range(os.cpu_count() or 1))
    n_cores = len(cores)
    if n_cores >= processes:
        result = []
        for i in range(processes):
            core_slice = cores[i * n_cores // processes : (i + 1) * n_cores // processes]
            threads = threads_per_process if threads_per_process is not None else max(1, len(core_slice))
            result.append((core_slice, threads))
        return result
    threads = threads_per_process if threads_per_process is not None else 1
    return [(None, threads) for _ in range(processes)]


def _bind_shared_state(model, param_tensors, buffer_tensors, requires_grad_flags):
    """Replace meta-device parameters and buffers on `model` with parent's shared-memory tensors."""
    for prefix, module in model.named_modules():
        head = f"{prefix}." if prefix else ""
        for attr in list(module._parameters.keys()):
            if module._parameters[attr] is None:
                continue
            full = head + attr
            module._parameters[attr] = torch.nn.Parameter(
                param_tensors[full], requires_grad=requires_grad_flags[full]
            )
        for attr in list(module._buffers.keys()):
            if module._buffers[attr] is None:
                continue
            full = head + attr
            module._buffers[attr] = buffer_tensors[full]


def _worker_main(
    worker_id,
    core_ids,
    threads,
    config,
    param_tensors,
    buffer_tensors,
    requires_grad_flags,
    dense_names,
    dense_offsets,
    sparse_names,
    count_table_dir,
    shm,
    conn,
):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        if core_ids and hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, core_ids)
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)

        with torch.device("meta"):
            worker_model = GPT(config)
        _bind_shared_state(worker_model, param_tensors, buffer_tensors, requires_grad_flags)
        if count_table_dir is not None:
            worker_model.count = CountTable(count_table_dir, mmap=True)
        worker_model.train()

        param_map = dict(worker_model.named_parameters())
        dense_params = [param_map[name] for name in dense_names]
        sparse_params = [param_map[name] for name in sparse_names]

        dense_grad_row = shm["dense_grad"][worker_id] if dense_params else None
        has_grad = shm["dense_has_grad"][worker_id] if dense_params else None
        for idx, (param, (off, end)) in enumerate(zip(dense_params, dense_offsets)):
            param.grad = dense_grad_row[off:end].view_as(param)
            param.register_post_accumulate_grad_hook(lambda _p, i=idx: has_grad.__setitem__(i, 1))

        x_buf = shm["x"][worker_id]
        y_buf = shm["y"][worker_id]
        w_buf = shm["weights"][worker_id]
        loss_buf = shm["loss"]
        sparse_idx_bufs = shm["sparse_idx"]
        sparse_val_bufs = shm["sparse_val"]
        sparse_nnz_buf = shm["sparse_nnz"]
        chunks_per_worker = x_buf.size(0)

        conn.send("ready")

        while True:
            try:
                msg = conn.recv()
            except EOFError:
                break
            if msg is None:
                break

            if dense_grad_row is not None:
                dense_grad_row.zero_()
                has_grad.zero_()
            for sp in sparse_params:
                sp.grad = None

            worker_loss = 0.0
            for c in range(chunks_per_worker):
                weight = float(w_buf[c].item())
                if weight == 0.0:
                    continue
                loss = worker_model(x_buf[c], y_buf[c]) * weight
                loss.backward()
                worker_loss += float(loss.item())
            loss_buf[worker_id] = worker_loss

            for s_idx, sp in enumerate(sparse_params):
                if sp.grad is None:
                    sparse_nnz_buf[s_idx, worker_id] = 0
                else:
                    grad = sp.grad.coalesce()
                    nnz = int(grad._nnz())
                    cap = sparse_idx_bufs[s_idx].size(1)
                    if nnz > cap:
                        raise RuntimeError(
                            f"sparse gradient nnz ({nnz}) exceeded shared buffer capacity ({cap}) "
                            f"for {sparse_names[s_idx]}"
                        )
                    if nnz > 0:
                        sparse_idx_bufs[s_idx][worker_id, :nnz].copy_(grad.indices()[0])
                        sparse_val_bufs[s_idx][worker_id, :nnz].copy_(grad.values())
                    sparse_nnz_buf[s_idx, worker_id] = nnz
                    sp.grad = None

            conn.send("ok")
    except BaseException:
        try:
            conn.send(("err", traceback.format_exc()))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        conn.close()


class ProcessSpread:
    """Persistent pool of worker processes that computes microbatch gradients in shared memory."""

    def __init__(
        self,
        model,
        processes,
        accumulation,
        batch,
        length,
        count_table_dir=None,
        threads_per_process=None,
    ):
        self.processes = int(processes)
        self.accumulation = int(accumulation)
        self.batch = int(batch)
        self.length = int(length)
        self.splits_per_mb, self.sub_batch, self.chunks_per_worker = partition_microbatches(
            self.accumulation, self.batch, self.processes
        )
        if model.config.count_table and count_table_dir is None:
            raise ValueError("count_table_dir is required when model.config.count_table is True")

        self._closed = False
        self._conns = []
        self._procs = []

        model.share_memory()

        trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        dense_entries = [(name, p) for name, p in trainable if not name.startswith(SPARSE)]
        sparse_entries = [(name, p) for name, p in trainable if name.startswith(SPARSE)]

        dense_names = [name for name, _ in dense_entries]
        sparse_names = [name for name, _ in sparse_entries]

        dense_offsets = []
        self._dense_layout = []
        offset = 0
        dense_dtype = dense_entries[0][1].dtype if dense_entries else torch.float32
        for name, p in dense_entries:
            if p.dtype != dense_dtype:
                raise TypeError(
                    f"ProcessSpread requires uniform dtype across dense parameters; "
                    f"got {p.dtype} for {name} vs {dense_dtype}"
                )
            end = offset + p.numel()
            dense_offsets.append((offset, end))
            self._dense_layout.append((p, offset, end))
            offset = end
        self._total_dense = offset
        self._sparse_entries = sparse_entries

        if self._total_dense > 0:
            self._dense_grad = torch.zeros((self.processes, self._total_dense), dtype=dense_dtype).share_memory_()
            self._dense_has_grad = torch.zeros((self.processes, len(dense_entries)), dtype=torch.uint8).share_memory_()
            self._parent_dense_grad = torch.empty(self._total_dense, dtype=dense_dtype)
        else:
            self._dense_grad = None
            self._dense_has_grad = None
            self._parent_dense_grad = None

        n_tables = max(1, len(model.config.pair_buckets))
        max_nnz = self.chunks_per_worker * n_tables * self.sub_batch * self.length
        self._sparse_idx = []
        self._sparse_val = []
        for name, p in sparse_entries:
            if p.ndim != 2:
                raise ValueError(f"sparse parameter {name} must be 2D, got shape {tuple(p.shape)}")
            self._sparse_idx.append(torch.zeros((self.processes, max_nnz), dtype=torch.int64).share_memory_())
            self._sparse_val.append(
                torch.zeros((self.processes, max_nnz, p.size(1)), dtype=p.dtype).share_memory_()
            )
        self._sparse_nnz = torch.zeros((len(sparse_entries), self.processes), dtype=torch.int64).share_memory_()

        self._x = torch.zeros(
            (self.processes, self.chunks_per_worker, self.sub_batch, self.length), dtype=torch.int64
        ).share_memory_()
        self._y = torch.zeros(
            (self.processes, self.chunks_per_worker, self.sub_batch, self.length), dtype=torch.int64
        ).share_memory_()
        self._weights = torch.zeros((self.processes, self.chunks_per_worker), dtype=torch.float64).share_memory_()
        self._loss = torch.zeros(self.processes, dtype=torch.float64).share_memory_()

        shm = dict(
            dense_grad=self._dense_grad,
            dense_has_grad=self._dense_has_grad,
            sparse_idx=self._sparse_idx,
            sparse_val=self._sparse_val,
            sparse_nnz=self._sparse_nnz,
            x=self._x,
            y=self._y,
            weights=self._weights,
            loss=self._loss,
        )

        param_tensors = {name: p.detach() for name, p in model.named_parameters(remove_duplicate=False)}
        requires_grad_flags = {name: p.requires_grad for name, p in model.named_parameters(remove_duplicate=False)}
        buffer_tensors = {name: b.detach() for name, b in model.named_buffers(remove_duplicate=False)}

        assignments = _assign_cores(self.processes, threads_per_process=threads_per_process)
        mp = torch.multiprocessing.get_context("spawn")
        saved_env = {key: os.environ.get(key) for key in _THREAD_ENV_VARS}
        try:
            for worker_id, (core_ids, threads) in enumerate(assignments):
                parent_conn, child_conn = mp.Pipe(duplex=True)
                for key in _THREAD_ENV_VARS:
                    os.environ[key] = str(threads)
                proc = mp.Process(
                    target=_worker_main,
                    args=(
                        worker_id,
                        core_ids,
                        threads,
                        model.config,
                        param_tensors,
                        buffer_tensors,
                        requires_grad_flags,
                        dense_names,
                        dense_offsets,
                        sparse_names,
                        str(count_table_dir) if count_table_dir is not None else None,
                        shm,
                        child_conn,
                    ),
                    daemon=True,
                )
                proc.start()
                child_conn.close()
                self._conns.append(parent_conn)
                self._procs.append(proc)
        except BaseException:
            self.close()
            raise
        finally:
            for key, val in saved_env.items():
                if val is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = val

        try:
            for worker_id, conn in enumerate(self._conns):
                self._await(worker_id, conn, expected="ready")
        except BaseException:
            self.close()
            raise

    def _await(self, worker_id, conn, expected):
        try:
            reply = conn.recv()
        except EOFError as error:
            raise RuntimeError(f"ProcessSpread worker {worker_id} exited unexpectedly") from error
        if reply == expected:
            return
        if isinstance(reply, tuple) and len(reply) == 2 and reply[0] == "err":
            raise RuntimeError(f"ProcessSpread worker {worker_id} failed:\n{reply[1]}")
        raise RuntimeError(f"ProcessSpread worker {worker_id} returned unexpected reply: {reply!r}")

    def __call__(self, microbatches):
        if self._closed:
            raise RuntimeError("ProcessSpread pool is closed")
        if len(microbatches) != self.accumulation:
            raise ValueError(f"expected {self.accumulation} microbatches, got {len(microbatches)}")

        expected_shape = (self.batch, self.length)
        for m, (xm, ym) in enumerate(microbatches):
            if tuple(xm.shape) != expected_shape or tuple(ym.shape) != expected_shape:
                raise ValueError(
                    f"microbatch {m} has shape ({tuple(xm.shape)}, {tuple(ym.shape)}), expected {expected_shape}"
                )
            valid_mb = int((ym != -1).sum().item())
            if self.splits_per_mb == 1:
                w_idx = m // self.chunks_per_worker
                c_idx = m % self.chunks_per_worker
                self._x[w_idx, c_idx].copy_(xm)
                self._y[w_idx, c_idx].copy_(ym)
                self._weights[w_idx, c_idx] = (1.0 / self.accumulation) if valid_mb > 0 else 0.0
            else:
                for s in range(self.splits_per_mb):
                    w_idx = m * self.splits_per_mb + s
                    xs = xm[s * self.sub_batch : (s + 1) * self.sub_batch]
                    ys = ym[s * self.sub_batch : (s + 1) * self.sub_batch]
                    valid_sub = int((ys != -1).sum().item())
                    self._x[w_idx, 0].copy_(xs)
                    self._y[w_idx, 0].copy_(ys)
                    self._weights[w_idx, 0] = (
                        valid_sub / (valid_mb * self.accumulation) if (valid_mb > 0 and valid_sub > 0) else 0.0
                    )

        try:
            for conn in self._conns:
                conn.send("step")
            for worker_id, conn in enumerate(self._conns):
                self._await(worker_id, conn, expected="ok")
        except BaseException:
            self.close()
            raise

        if self._total_dense > 0:
            torch.sum(self._dense_grad, dim=0, out=self._parent_dense_grad)
            any_has = self._dense_has_grad.any(dim=0).tolist()
            for (param, off, end), has in zip(self._dense_layout, any_has):
                param.grad = self._parent_dense_grad[off:end].view_as(param) if has else None

        for s_idx, (_, param) in enumerate(self._sparse_entries):
            idx_parts = []
            val_parts = []
            for w_idx in range(self.processes):
                nnz = int(self._sparse_nnz[s_idx, w_idx].item())
                if nnz > 0:
                    idx_parts.append(self._sparse_idx[s_idx][w_idx, :nnz])
                    val_parts.append(self._sparse_val[s_idx][w_idx, :nnz])
            if idx_parts:
                indices = torch.cat(idx_parts, dim=0).unsqueeze(0)
                values = torch.cat(val_parts, dim=0)
                param.grad = torch.sparse_coo_tensor(
                    indices, values, size=param.shape, dtype=param.dtype
                ).coalesce()
            else:
                param.grad = None

        return float(self._loss.sum().item())

    def close(self):
        if self._closed:
            return
        self._closed = True
        for conn in self._conns:
            try:
                conn.send(None)
            except (BrokenPipeError, EOFError, OSError):
                pass
            try:
                conn.close()
            except OSError:
                pass
        for proc in self._procs:
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
        self._conns.clear()
        self._procs.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
