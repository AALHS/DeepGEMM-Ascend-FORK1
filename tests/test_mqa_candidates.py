"""Ascend checks for the dual-output MQA source layer."""
import pytest
import torch

import deep_gemm
from bench_paged_mqa_logits_topk import make_case as paged_case
from test_mqa_logits_topk import check_indices, make_case


def check_outputs(tokens, blocks, scores, lengths, size):
    check_indices(tokens, scores, lengths, 512)
    assert (tokens.cpu()[:, 1:] >= tokens.cpu()[:, :-1]).all()
    for ids, row, length in zip(blocks.cpu(), scores.float().cpu(), lengths.cpu().tolist()):
        count = (length + size - 1) // size
        valid = min(count, ids.numel())
        assert (ids[valid:] == -1).all()
        if count == 0:
            continue
        idx = ids[:valid].long()
        assert idx[0] >= 0 and idx[-1] == count - 1
        assert (idx[1:] > idx[:-1]).all()
        padded = torch.full((count * size,), -torch.inf)
        padded[:length] = row[:length]
        maxima = padded.view(count, size).amax(1).clamp_max(torch.finfo(torch.bfloat16).max)
        maxima[-1] = torch.inf
        torch.testing.assert_close(maxima[idx].sort().values, maxima.topk(valid).values.flip(0), atol=0, rtol=0)


@pytest.mark.parametrize("rows,keys,size,width", [
    (17, 1031, 8, 8),
    (13, 4099, 16, 256),
    (129, 100352, 8, 2048),
    (9, 262144, 8, 4096),
])
def test_dense_candidates(rows, keys, size, width):
    torch.manual_seed(1234)
    args, lengths = make_case(rows, keys, 32, 128, 512, fp4=True, ragged=True)
    blocks = torch.full((rows, width), -7, dtype=torch.int32, device="npu")
    scores = deep_gemm.fp8_fp4_mqa_logits(*args)
    tokens = deep_gemm.fp8_fp4_mqa_logits_topk(*args, topk=512, candidate_blocks=blocks, candidate_block_size=size)
    check_outputs(tokens, blocks, scores, lengths, size)


@pytest.mark.parametrize("page,size", [(128, 8), (64, 16)])
def test_paged_candidates(page, size):
    contexts = [0] * 6 + [0, 1, 7, 512, 513, 1025] + list(range(65531, 65537)) * 14
    args, lengths = paged_case(96, 65536, 32, 128, True, page, False, 6, contexts)
    blocks = torch.full((96, 2048), -7, dtype=torch.int32, device="npu")
    scores = deep_gemm.fp8_fp4_paged_mqa_logits(*args)
    tokens = deep_gemm.fp8_fp4_paged_mqa_logits_topk(*args, topk=512, candidate_blocks=blocks, candidate_block_size=size)
    check_outputs(tokens, blocks, scores, lengths, size)


def test_invalid_candidate_output():
    args, _ = make_case(8, 1024, 32, 128, 512, fp4=True)
    for out in [torch.empty(8, 8, device="npu"), torch.empty(7, 8, device="npu", dtype=torch.int32),
                torch.empty(8, 9, device="npu", dtype=torch.int32), torch.empty(8, 8, device="npu", dtype=torch.int32).T]:
        with pytest.raises(RuntimeError):
            deep_gemm.fp8_fp4_mqa_logits_topk(*args, topk=512, candidate_blocks=out, candidate_block_size=8)
