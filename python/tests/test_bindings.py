import os
import struct

import pytest

import fastnn as fn


def on_cuda(tensor):
    try:
        return tensor.to("cuda")
    except ValueError:
        pytest.skip("no CUDA device")


def test_gelu_forward():
    act = fn.GELU()
    x = fn.Tensor([-2.0, -1.0, 0.0, 1.0, 2.0], [5])
    y = act.forward(x)
    assert y.shape() == [5]
    assert y.to_vec()[0] < y.to_vec()[4]
    assert y.to_vec()[2] == 0.0
    act.train()
    act.eval()
    act.to("cpu")


def test_leaky_relu_forward():
    act = fn.LeakyReLU(0.1)
    x = fn.Tensor([-2.0, -1.0, 0.0, 1.0, 2.0], [5])
    y = act.forward(x)
    assert y.to_vec() == pytest.approx([-0.2, -0.1, 0.0, 1.0, 2.0], abs=1e-5)
    act.train()
    act.eval()
    act.to("cpu")


def test_sigmoid_forward():
    act = fn.Sigmoid()
    x = fn.Tensor([0.0, 1.0, -1.0], [3])
    y = act.forward(x)
    assert abs(y.to_vec()[0] - 0.5) < 1e-6
    assert y.to_vec()[1] > 0.5
    assert y.to_vec()[2] < 0.5


def test_silu_forward():
    act = fn.SiLU()
    x = fn.Tensor([0.0, 1.0, -1.0], [3])
    y = act.forward(x)
    assert abs(y.to_vec()[0]) < 1e-6
    assert y.to_vec()[1] > 0.0
    assert y.to_vec()[2] < 0.0


def test_softmax_forward():
    act = fn.Softmax()
    x = fn.Tensor([1.0, 2.0, 3.0], [3])
    y = act.forward(x)
    assert abs(sum(y.to_vec()) - 1.0) < 1e-5
    assert all(v > 0 for v in y.to_vec())
    assert y.to_vec()[2] > y.to_vec()[1] > y.to_vec()[0]


def test_tanh_forward():
    act = fn.Tanh()
    x = fn.Tensor([0.0, 1.0, -1.0], [3])
    y = act.forward(x)
    assert abs(y.to_vec()[0]) < 1e-6
    assert y.to_vec()[1] > 0.0
    assert y.to_vec()[2] < 0.0


def test_conv1d_forward():
    conv = fn.Conv1d(3, 4, kernel=3, stride=1, padding=1)
    x = fn.Tensor.randn([2, 3, 10])
    y = conv.forward(x)
    assert y.shape() == [2, 4, 10]
    conv.train()
    conv.eval()
    conv.to("cpu")


def test_conv1d_causal():
    conv = fn.Conv1d.causal(3, 4, kernel=3, dilation=1)
    x = fn.Tensor.randn([2, 3, 10])
    y = conv.forward(x)
    assert y.shape() == [2, 4, 10]


def test_conv_transpose1d_forward():
    conv = fn.ConvTranspose1d(3, 4, kernel=3, stride=2, padding=1)
    x = fn.Tensor.randn([2, 3, 10])
    y = conv.forward(x)
    assert y.shape() == [2, 4, 19]


def test_conv_transpose2d_forward():
    conv = fn.ConvTranspose2d(3, 4, kernel=3, stride=2, padding=1)
    x = fn.Tensor.randn([2, 3, 8, 8])
    y = conv.forward(x)
    assert y.shape() == [2, 4, 15, 15]


def test_conv_transpose2d_output_size():
    conv = fn.ConvTranspose2d(3, 4, kernel=3, stride=2, padding=1)
    h, w = conv.output_size(8, 8)
    assert h == 15 and w == 15


def test_positional_encoding_forward():
    pe = fn.PositionalEncoding(dim=8, max_len=16)
    x = fn.Tensor.zeros([2, 5, 8])
    y = pe.forward(x)
    assert y.shape() == [2, 5, 8]
    assert any(v != 0.0 for v in y.to_vec())


def test_multihead_attention_forward():
    mha = fn.MultiHeadAttention(embed_dim=8, heads=2, dropout=0.0)
    x = fn.Tensor.randn([2, 4, 8])
    y = mha.forward(x)
    assert y.shape() == [2, 4, 8]


def test_multihead_attention_attend():
    mha = fn.MultiHeadAttention(embed_dim=8, heads=2, dropout=0.0)
    q = fn.Tensor.randn([2, 3, 8])
    k = fn.Tensor.randn([2, 5, 8])
    v = fn.Tensor.randn([2, 5, 8])
    y = mha.attend(q, k, v, causal=False)
    assert y.shape() == [2, 3, 8]


def test_multihead_attention_attend_causal():
    mha = fn.MultiHeadAttention(embed_dim=8, heads=2, dropout=0.0)
    q = fn.Tensor.randn([2, 3, 8])
    k = fn.Tensor.randn([2, 5, 8])
    v = fn.Tensor.randn([2, 5, 8])
    y = mha.attend(q, k, v, causal=True)
    assert y.shape() == [2, 3, 8]


def test_multihead_attention_attend_masked():
    mha = fn.MultiHeadAttention(embed_dim=8, heads=2, dropout=0.0)
    q = fn.Tensor.randn([2, 3, 8])
    k = fn.Tensor.randn([2, 5, 8])
    v = fn.Tensor.randn([2, 5, 8])
    mask = fn.Tensor([1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0], [2, 5])
    y = mha.attend_masked(q, k, v, causal=False, key_mask=mask)
    assert y.shape() == [2, 3, 8]


def test_multihead_attention_train_eval():
    mha = fn.MultiHeadAttention(embed_dim=8, heads=2, dropout=0.1)
    mha.train()
    mha.eval()
    mha.to("cpu")


def test_multihead_attention_parameters():
    mha = fn.MultiHeadAttention(embed_dim=8, heads=2, dropout=0.0)
    params = mha.parameters()
    assert len(params) > 0


def test_kv_cache():
    cache = fn.KvCache()
    assert cache.len() == 0
    assert cache.is_empty()
    cache.clear()


def test_stack_cache():
    cache = fn.StackCache(3)
    assert cache.len() == 0
    assert cache.is_empty()
    cache.clear()


def test_lstm_forward():
    lstm = fn.LSTM(input_size=8, hidden_size=16)
    x = fn.Tensor.randn([2, 5, 8])
    y = lstm.forward(x)
    assert y.shape() == [2, 5, 16]


def test_lstm_run():
    lstm = fn.LSTM(input_size=8, hidden_size=16)
    x = fn.Tensor.randn([2, 5, 8])
    h0 = fn.Tensor.zeros([2, 16])
    c0 = fn.Tensor.zeros([2, 16])
    output, h, c = lstm.run(x, h0, c0)
    assert output.shape() == [2, 5, 16]
    assert h.shape() == [2, 16]
    assert c.shape() == [2, 16]


def test_lstm_run_no_initial():
    lstm = fn.LSTM(input_size=8, hidden_size=16)
    x = fn.Tensor.randn([2, 5, 8])
    output, h, c = lstm.run(x)
    assert output.shape() == [2, 5, 16]
    assert h.shape() == [2, 16]
    assert c.shape() == [2, 16]


def test_gru_forward():
    gru = fn.GRU(input_size=8, hidden_size=16)
    x = fn.Tensor.randn([2, 5, 8])
    y = gru.forward(x)
    assert y.shape() == [2, 5, 16]


def test_gru_run():
    gru = fn.GRU(input_size=8, hidden_size=16)
    x = fn.Tensor.randn([2, 5, 8])
    h0 = fn.Tensor.zeros([2, 16])
    output, h = gru.run(x, h0)
    assert output.shape() == [2, 5, 16]
    assert h.shape() == [2, 16]


def test_gru_run_no_initial():
    gru = fn.GRU(input_size=8, hidden_size=16)
    x = fn.Tensor.randn([2, 5, 8])
    output, h = gru.run(x)
    assert output.shape() == [2, 5, 16]
    assert h.shape() == [2, 16]


def test_transformer_block_encoder():
    block = fn.TransformerBlock.encoder(model_dim=8, heads=2, hidden_dim=16, dropout=0.0)
    x = fn.Tensor.randn([2, 4, 8])
    y = block.forward(x)
    assert y.shape() == [2, 4, 8]


def test_transformer_block_causal():
    block = fn.TransformerBlock.causal(model_dim=8, heads=2, hidden_dim=16, dropout=0.0)
    x = fn.Tensor.randn([2, 4, 8])
    y = block.forward(x)
    assert y.shape() == [2, 4, 8]


def test_transformer_block_forward_masked():
    block = fn.TransformerBlock.encoder(model_dim=8, heads=2, hidden_dim=16, dropout=0.0)
    x = fn.Tensor.randn([2, 4, 8])
    mask = fn.Tensor([1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0], [2, 4])
    y = block.forward_masked(x, mask)
    assert y.shape() == [2, 4, 8]


def test_transformer_stack_encoder():
    stack = fn.TransformerStack.encoder(model_dim=8, heads=2, hidden_dim=16, layers=2, dropout=0.0)
    x = fn.Tensor.randn([2, 4, 8])
    y = stack.forward(x)
    assert y.shape() == [2, 4, 8]
    assert stack.len() == 2
    assert not stack.is_empty()


def test_transformer_stack_causal():
    stack = fn.TransformerStack.causal(model_dim=8, heads=2, hidden_dim=16, layers=2, dropout=0.0)
    x = fn.Tensor.randn([2, 4, 8])
    y = stack.forward(x)
    assert y.shape() == [2, 4, 8]


def test_transformer_stack_new_cache():
    stack = fn.TransformerStack.causal(model_dim=8, heads=2, hidden_dim=16, layers=2, dropout=0.0)
    cache = stack.new_cache()
    assert isinstance(cache, fn.StackCache)
    assert cache.len() == 0


def test_transformer_stack_forward_cached():
    stack = fn.TransformerStack.causal(model_dim=8, heads=2, hidden_dim=16, layers=2, dropout=0.0)
    cache = stack.new_cache()
    x = fn.Tensor.randn([2, 1, 8])
    y = stack.forward_cached(x, cache)
    assert y.shape() == [2, 1, 8]


def test_transformer_decoder_block():
    block = fn.TransformerDecoderBlock(model_dim=8, heads=2, hidden_dim=16, dropout=0.0)
    target = fn.Tensor.randn([2, 4, 8])
    memory = fn.Tensor.randn([2, 6, 8])
    y = block.decode(target, memory)
    assert y.shape() == [2, 4, 8]


def test_transformer_decoder_block_masked():
    block = fn.TransformerDecoderBlock(model_dim=8, heads=2, hidden_dim=16, dropout=0.0)
    target = fn.Tensor.randn([2, 4, 8])
    memory = fn.Tensor.randn([2, 6, 8])
    mask = fn.Tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0] * 2, [2, 6])
    y = block.decode_masked(target, memory, mask)
    assert y.shape() == [2, 4, 8]


def test_transformer_decoder():
    decoder = fn.TransformerDecoder(model_dim=8, heads=2, hidden_dim=16, layers=2, dropout=0.0)
    target = fn.Tensor.randn([2, 4, 8])
    memory = fn.Tensor.randn([2, 6, 8])
    y = decoder.decode(target, memory)
    assert y.shape() == [2, 4, 8]


def test_transformer_decoder_masked():
    decoder = fn.TransformerDecoder(model_dim=8, heads=2, hidden_dim=16, layers=2, dropout=0.0)
    target = fn.Tensor.randn([2, 4, 8])
    memory = fn.Tensor.randn([2, 6, 8])
    mask = fn.Tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0] * 2, [2, 6])
    y = decoder.decode_masked(target, memory, mask)
    assert y.shape() == [2, 4, 8]


def test_transformer_run():
    model = fn.Transformer(
        model_dim=8, heads=2, hidden_dim=16, encoder_layers=2, decoder_layers=2, dropout=0.0
    )
    source = fn.Tensor.randn([2, 4, 8])
    target = fn.Tensor.randn([2, 4, 8])
    y = model.run(source, target)
    assert y.shape() == [2, 4, 8]


def test_transformer_run_masked():
    model = fn.Transformer(
        model_dim=8, heads=2, hidden_dim=16, encoder_layers=2, decoder_layers=2, dropout=0.0
    )
    source = fn.Tensor.randn([2, 4, 8])
    target = fn.Tensor.randn([2, 4, 8])
    source_mask = fn.Tensor([1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0], [2, 4])
    y = model.run_masked(source, target, source_mask)
    assert y.shape() == [2, 4, 8]


def test_transformer_forward():
    model = fn.Transformer(
        model_dim=8, heads=2, hidden_dim=16, encoder_layers=2, decoder_layers=2, dropout=0.0
    )
    x = fn.Tensor.randn([2, 4, 8])
    y = model.forward(x)
    assert y.shape() == [2, 4, 8]


def test_sampler_greedy():
    sampler = fn.Sampler.greedy()
    logits = fn.Tensor([1.0, 5.0, 0.5, 2.0], [4])
    idx = sampler.sample(logits)
    assert idx == 1


def test_sampler_temperature():
    sampler = fn.Sampler()
    sampler.temperature(0.5)
    logits = fn.Tensor([1.0, 5.0, 0.5, 2.0], [4])
    idx = sampler.sample(logits)
    assert 0 <= idx < 4


def test_sampler_top_k():
    sampler = fn.Sampler()
    sampler.top_k(2)
    logits = fn.Tensor([1.0, 5.0, 0.5, 2.0], [4])
    idx = sampler.sample(logits)
    assert idx in (1, 3)


def test_sampler_top_p():
    sampler = fn.Sampler()
    sampler.top_p(0.5)
    logits = fn.Tensor([1.0, 5.0, 0.5, 2.0], [4])
    idx = sampler.sample(logits)
    assert 0 <= idx < 4


def test_sampler_repetition_penalty():
    sampler = fn.Sampler()
    sampler.repetition_penalty(2.0)
    logits = fn.Tensor([1.0, 5.0, 0.5, 2.0], [4])
    idx = sampler.sample_with_history(logits, [1])
    assert 0 <= idx < 4


def test_sampler_temperature_zero_is_greedy():
    sampler = fn.Sampler()
    sampler.temperature(0.0)
    logits = fn.Tensor([1.0, 5.0, 0.5, 2.0], [4])
    assert sampler.sample(logits) == 1


def test_beam_search_width_1_is_greedy():
    def step(ids):
        last = ids[-1]
        logits = [0.0, 0.0, 0.0]
        logits[(last + 1) % 3] = 2.0
        return logits

    beam = fn.BeamSearch(1)
    result = beam.decode([0], 3, step)
    assert result == [1, 2, 0]


def test_beam_search_width_2():
    def step(ids):
        last = ids[-1]
        logits = [0.0, 0.0, 0.0]
        logits[(last + 1) % 3] = 2.0
        logits[last] = 1.0
        return logits

    beam = fn.BeamSearch(2)
    result = beam.decode([0], 3, step)
    assert len(result) <= 3


def test_beam_search_eos_stops_early():
    def step(ids):
        return [0.0, 2.0, 0.0]

    beam = fn.BeamSearch(2)
    beam.eos(1)
    result = beam.decode([0], 5, step)
    assert result == []


def test_beam_search_length_penalty():
    def step(ids):
        return [1.0, 2.0, 0.0]

    beam = fn.BeamSearch(2)
    beam.length_penalty(1.0)
    result = beam.decode([0], 3, step)
    assert len(result) <= 3


def test_accuracy():
    preds = fn.Tensor([0.1, 0.9, 0.8, 0.2, 0.3, 0.7], [3, 2])
    targets = [1, 0, 1]
    assert fn.accuracy(preds, targets) == 1.0

    targets2 = [0, 0, 1]
    assert abs(fn.accuracy(preds, targets2) - 2 / 3) < 1e-6


def test_top_k_accuracy():
    preds = fn.Tensor([0.1, 0.9, 0.0, 0.8, 0.1, 0.1, 0.3, 0.3, 0.4], [3, 3])
    targets = [1, 0, 2]
    assert fn.top_k_accuracy(preds, targets, k=1) == 1.0
    assert fn.top_k_accuracy(preds, targets, k=2) == 1.0

    preds2 = fn.Tensor([0.9, 0.1, 0.0, 0.1, 0.9, 0.0, 0.1, 0.2, 0.7], [3, 3])
    targets2 = [1, 0, 2]
    assert fn.top_k_accuracy(preds2, targets2, k=1) == pytest.approx(1 / 3, abs=1e-5)


def test_confusion_matrix():
    cm = fn.ConfusionMatrix(3)
    assert cm.num_classes() == 3
    assert cm.total() == 0

    preds = fn.Tensor([0.1, 0.9, 0.8, 0.2], [2, 2])
    cm.add(preds, [1, 0])
    assert cm.total() == 2
    matrix = cm.matrix()
    assert matrix == [[1, 0, 0], [0, 1, 0], [0, 0, 0]]

    assert abs(cm.precision(0) - 1.0) < 1e-6
    assert abs(cm.recall(0) - 1.0) < 1e-6
    assert abs(cm.f1(0) - 1.0) < 1e-6
    assert cm.macro_f1() >= 0.0
    assert cm.macro_precision() >= 0.0
    assert cm.macro_recall() >= 0.0


def test_confusion_matrix_out_of_range():
    cm = fn.ConfusionMatrix(2)
    with pytest.raises(ValueError):
        cm.precision(2)
    with pytest.raises(ValueError):
        cm.recall(2)
    with pytest.raises(ValueError):
        cm.f1(2)


def test_contrastive_loss():
    a = fn.Tensor([1.0, 0.0], [1, 2])
    b = fn.Tensor([1.0, 0.0], [1, 2])
    loss = fn.contrastive(a, b, [1.0], 1.0)
    assert loss.item() >= 0.0

    a2 = fn.Tensor([1.0, 0.0], [1, 2])
    b2 = fn.Tensor([0.0, 1.0], [1, 2])
    loss2 = fn.contrastive(a2, b2, [0.0], 1.0)
    assert loss2.item() >= 0.0


def test_triplet_margin_loss():
    anchor = fn.Tensor([1.0, 0.0], [1, 2])
    positive = fn.Tensor([1.0, 0.0], [1, 2])
    negative = fn.Tensor([0.0, 1.0], [1, 2])
    loss = fn.triplet_margin(anchor, positive, negative, 1.0)
    assert loss.item() >= 0.0


def test_cosine_embedding_loss():
    a = fn.Tensor([1.0, 0.0], [1, 2])
    b = fn.Tensor([1.0, 0.0], [1, 2])
    loss = fn.cosine_embedding(a, b, [1.0], 0.0)
    assert loss.item() >= 0.0


def test_margin_ranking_loss():
    x1 = fn.Tensor([0.9], [1])
    x2 = fn.Tensor([0.1], [1])
    loss = fn.margin_ranking(x1, x2, [1.0], 0.0)
    assert loss.item() >= 0.0


def test_info_nce_loss():
    queries = fn.Tensor([1.0, 0.0, 0.0, 1.0], [2, 2])
    keys = fn.Tensor([1.0, 0.0, 0.0, 1.0], [2, 2])
    loss = fn.info_nce(queries, keys, 0.5)
    assert loss.item() >= 0.0


def test_lookahead_construction_and_lr():
    params = fn.Linear(4, 3).parameters()
    inner = fn.Adam(params, lr=0.01)
    lookahead = fn.Lookahead(inner, k=3, alpha=0.5)
    assert abs(lookahead.lr() - 0.01) < 1e-6
    lookahead.set_lr(0.02)
    assert abs(lookahead.lr() - 0.02) < 1e-6


def test_lookahead_training_step():
    fn.manual_seed(42)
    model = fn.Sequential()
    model.add(fn.Linear(4, 8))
    model.add(fn.ReLU())
    model.add(fn.Linear(8, 3))
    params = model.parameters()
    inner = fn.SGD(params, 0.1, 0.0, 0.0, 0.0, False)
    lookahead = fn.Lookahead(inner, k=2, alpha=0.5)

    x = fn.Tensor.randn([4, 4])
    targets = [0, 1, 2, 0]

    initial_weights = [p.value().to_vec() for p in params]

    for _step_idx in range(6):
        lookahead.zero_grad()
        logits = model.forward(x)
        loss = fn.cross_entropy(logits, targets)
        loss.backward()
        lookahead.step()

    final_weights = [p.value().to_vec() for p in params]
    changed = any(
        any(abs(a - b) > 1e-6 for a, b in zip(wa, wb))
        for wa, wb in zip(initial_weights, final_weights)
    )
    assert changed, "Lookahead should update weights over training steps"


def test_lookahead_invalid_k():
    params = fn.Linear(4, 3).parameters()
    inner = fn.SGD(params, 0.1, 0.0, 0.0, 0.0, False)
    with pytest.raises(ValueError):
        fn.Lookahead(inner, k=0, alpha=0.5)


def test_lookahead_invalid_alpha():
    params = fn.Linear(4, 3).parameters()
    inner = fn.SGD(params, 0.1, 0.0, 0.0, 0.0, False)
    with pytest.raises(ValueError):
        fn.Lookahead(inner, k=3, alpha=1.5)


class _ConstantSchedule:
    def __init__(self, lr):
        self.lr = lr

    def lr_at(self, step):
        return self.lr


def test_warmup_lr_at():
    inner = _ConstantSchedule(0.1)
    schedule = fn.Warmup(inner, steps=5)

    assert abs(schedule.lr_at(0) - 0.1 * 1 / 5) < 1e-6
    assert abs(schedule.lr_at(1) - 0.1 * 2 / 5) < 1e-6
    assert abs(schedule.lr_at(2) - 0.1 * 3 / 5) < 1e-6
    assert abs(schedule.lr_at(3) - 0.1 * 4 / 5) < 1e-6
    assert abs(schedule.lr_at(4) - 0.1 * 5 / 5) < 1e-6

    assert abs(schedule.lr_at(5) - 0.1) < 1e-6
    assert abs(schedule.lr_at(100) - 0.1) < 1e-6


def test_warmup_repr():
    inner = _ConstantSchedule(0.1)
    schedule = fn.Warmup(inner, steps=5)
    assert "Warmup" in repr(schedule)


def test_detect_anomaly_normal():
    def good_fn():
        return 42

    assert fn.detect_anomaly(good_fn) == 42


def test_detect_anomaly_propagates_python_error():
    def bad_fn():
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        fn.detect_anomaly(bad_fn)


def test_no_grad_returns_result():
    def my_fn():
        return 42

    result = fn.no_grad(my_fn)
    assert result == 42


def _make_model():
    model = fn.Sequential()
    model.add(fn.Linear(4, 8))
    model.add(fn.ReLU())
    model.add(fn.Linear(8, 3))
    return model


def test_save_training_and_load_training(tmp_path):
    path = str(tmp_path / "training.fdl")
    model = _make_model()
    optimizer = fn.Adam(model.parameters(), lr=0.001)
    x = fn.Tensor.randn([4, 4])
    targets = [0, 1, 2, 0]
    optimizer.zero_grad()
    fn.cross_entropy(model.forward(x), targets).backward()
    optimizer.step()

    fn.save_training_py(model, optimizer, 42, path)
    assert os.path.exists(path)

    model2 = _make_model()
    optimizer2 = fn.Adam(model2.parameters(), lr=0.001)
    step = fn.load_training_py(model2, optimizer2, path)
    assert step == 42

    for a, b in zip(model.parameters(), model2.parameters()):
        assert a.value().to_vec() == b.value().to_vec()

    # The next update must also match: this checks Adam's moments and bias-correction
    # step were restored, not merely the model weights.
    for current_model, current_optimizer in ((model, optimizer), (model2, optimizer2)):
        current_optimizer.zero_grad()
        fn.cross_entropy(current_model.forward(x), targets).backward()
        current_optimizer.step()
    for a, b in zip(model.parameters(), model2.parameters()):
        assert a.value().to_vec() == b.value().to_vec()


def test_load_training_missing_step_raises(tmp_path):
    path = str(tmp_path / "weights.fdl")
    model = _make_model()
    fn.save(model, path)

    model2 = _make_model()
    optimizer2 = fn.Adam(model2.parameters(), lr=0.001)
    with pytest.raises(RuntimeError):
        fn.load_training_py(model2, optimizer2, path)


def test_save_safetensors_and_load(tmp_path):
    path = str(tmp_path / "model.safetensors")
    model = _make_model()
    fn.save_safetensors_py(model, path)
    assert os.path.exists(path)

    model2 = _make_model()
    loaded, missing, unexpected = fn.load_safetensors_py(model2, path)
    assert len(missing) == 0, f"missing: {missing}"
    assert len(unexpected) == 0, f"unexpected: {unexpected}"
    assert len(loaded) > 0

    for a, b in zip(model.parameters(), model2.parameters()):
        assert a.value().to_vec() == b.value().to_vec()


def test_load_safetensors_renamed(tmp_path):
    path = str(tmp_path / "model.safetensors")
    model = _make_model()
    fn.save_safetensors_py(model, path)

    model2 = _make_model()
    loaded, missing, unexpected = fn.load_safetensors_renamed_py(model2, path, [])
    assert len(missing) == 0, f"missing: {missing}"
    assert len(unexpected) == 0, f"unexpected: {unexpected}"
    assert len(loaded) > 0


def test_save_safetensors_file_is_binary_safetensors(tmp_path):
    path = str(tmp_path / "model.safetensors")
    model = _make_model()
    fn.save_safetensors_py(model, path)

    with open(path, "rb") as f:
        header_len = int.from_bytes(f.read(8), "little")
        header = f.read(header_len)
    assert b'"dtype":"F32"' in header


def test_dropout_eval_is_identity():
    dropout = fn.Dropout(0.5)
    x = fn.Tensor([1.0, 2.0, 3.0, 4.0], [4])

    dropout.eval()
    for _ in range(5):
        assert dropout.forward(x).to_vec() == pytest.approx(x.to_vec())

    dropout.train()
    dropout.eval()
    assert dropout.forward(x).to_vec() == pytest.approx(x.to_vec())


def test_batchnorm2d_eval_uses_running_statistics():
    batchnorm = fn.BatchNorm2d(1)
    batchnorm.eval()

    first = fn.Tensor([1.0, 3.0], [2, 1, 1, 1])
    different_batch = fn.Tensor([1.0, 100.0], [2, 1, 1, 1])

    first_output = batchnorm.forward(first).to_vec()
    different_output = batchnorm.forward(different_batch).to_vec()

    # The first sample must not depend on the other samples in eval mode.
    assert first_output[0] == pytest.approx(different_output[0], abs=1e-6)


def test_embedding_rejects_invalid_ids():
    embedding = fn.Embedding(vocab=8, dim=4)

    for invalid in (-1.0, 1.5, float("nan"), float("inf"), 8.0):
        with pytest.raises(ValueError, match="embedding id"):
            embedding.forward(fn.Tensor([invalid], [1]))


def test_lstm_run_with_only_initial_h():
    lstm = fn.LSTM(input_size=3, hidden_size=4)
    x = fn.Tensor.randn([2, 3, 3])
    h0 = fn.Tensor.ones([2, 4])

    output, h, c = lstm.run(x, initial_h=h0)
    assert output.shape() == [2, 3, 4]
    assert h.shape() == [2, 4]
    assert c.shape() == [2, 4]


def test_lstm_run_with_only_initial_c():
    lstm = fn.LSTM(input_size=3, hidden_size=4)
    x = fn.Tensor.randn([2, 3, 3])
    c0 = fn.Tensor.ones([2, 4])

    output, h, c = lstm.run(x, initial_c=c0)
    assert output.shape() == [2, 3, 4]
    assert h.shape() == [2, 4]
    assert c.shape() == [2, 4]


def test_no_grad_disables_parameter_gradients():
    model = fn.Linear(3, 2)
    params = model.parameters()
    x = fn.Tensor.randn([1, 3])

    loss = fn.no_grad(lambda: model.forward(x).sum())
    loss.backward()

    assert all(param.grad() is None for param in params)


def test_detect_anomaly_catches_non_finite_gradients():
    layer = fn.Linear(1, 1)
    weight, bias = layer.parameters()
    weight.set_value(fn.Tensor([-1.0], [1, 1]))
    bias.set_value(fn.Tensor([0.0], [1]))

    def bad_backward():
        # The negative output keeps the Sqrt backward rule on the autograd graph.
        layer.forward(fn.Tensor([1.0], [1, 1])).sqrt().sum().backward()

    with pytest.raises(RuntimeError, match="anomaly"):
        fn.detect_anomaly(bad_backward)


def test_dataloader_shuffle_uses_manual_seed_and_keeps_pairs_aligned():
    inputs = fn.Tensor(
        [value for i in range(12) for value in (float(i), float(i + 100))],
        [12, 2],
    )
    targets = fn.Tensor([float(i) for i in range(12)], [12, 1])
    loader = fn.DataLoader(inputs, targets, batch_size=3)
    loader.shuffle(True)

    fn.manual_seed(1234)
    first = list(loader.iter())
    first_inputs = [value for x, _ in first for value in x.to_vec()]
    first_targets = [value for _, y in first for value in y.to_vec()]

    fn.manual_seed(1234)
    second = list(loader.iter())
    second_inputs = [value for x, _ in second for value in x.to_vec()]
    second_targets = [value for _, y in second for value in y.to_vec()]

    assert first_inputs == second_inputs
    assert first_targets == second_targets
    assert first_targets != list(map(float, range(12)))
    assert first_targets == [value - 100.0 for value in first_inputs[1::2]]


def test_load_safetensors_renamed_uses_file_key_then_model_key(tmp_path):
    path = str(tmp_path / "renamed.safetensors")
    source = fn.Sequential()
    source.add(fn.Linear(4, 3))
    fn.save_safetensors_py(source, path)

    target = fn.Sequential()
    target.add(fn.ReLU())
    target.add(fn.Linear(4, 3))

    loaded, missing, unexpected = fn.load_safetensors_renamed_py(
        target,
        path,
        [("0.weight", "1.weight"), ("0.bias", "1.bias")],
    )
    assert set(loaded) == {"1.weight", "1.bias"}
    assert missing == []
    assert unexpected == []
    for source_param, target_param in zip(source.parameters(), target.parameters()):
        assert source_param.value().to_vec() == target_param.value().to_vec()


def test_loaders_preserve_model_device(tmp_path):
    on_cuda(fn.Tensor.zeros([1]))

    path = str(tmp_path / "model.fdl")
    source = _make_model()
    fn.save(source, path)

    target = _make_model()
    target.to("cuda")
    fn.load(target, path)
    assert all(param.value().is_cuda() for param in target.parameters())

    safe_path = str(tmp_path / "model.safetensors")
    fn.save_safetensors_py(source, safe_path)
    target_safe = _make_model()
    target_safe.to("cuda")
    loaded, missing, unexpected = fn.load_safetensors_py(target_safe, safe_path)
    assert loaded
    assert missing == []
    assert unexpected == []
    assert all(param.value().is_cuda() for param in target_safe.parameters())


def test_fdl_roundtrip_preserves_batchnorm_running_buffers(tmp_path):
    path = str(tmp_path / "batchnorm.fdl")
    model = fn.Sequential()
    batchnorm = fn.BatchNorm2d(1)
    model.add(batchnorm)
    x = fn.Tensor([1.0, 3.0, 5.0, 7.0], [4, 1, 1, 1])
    batchnorm.forward(x)

    expected = batchnorm.named_buffers()
    fn.save(model, path)

    restored_bn = fn.BatchNorm2d(1)
    restored = fn.Sequential()
    restored.add(restored_bn)
    fn.load(restored, path)

    for (name_a, value_a), (name_b, value_b) in zip(expected, restored_bn.named_buffers()):
        assert name_a == name_b
        assert value_a.to_vec() == value_b.to_vec()

    safe_path = str(tmp_path / "batchnorm.safetensors")
    fn.save_safetensors_py(model, safe_path)
    restored_safe_bn = fn.BatchNorm2d(1)
    restored_safe = fn.Sequential()
    restored_safe.add(restored_safe_bn)
    loaded, missing, unexpected = fn.load_safetensors_py(restored_safe, safe_path)
    assert missing == []
    assert unexpected == []
    assert len(loaded) == 4  # gamma, beta, running_mean, running_var
    for (_, expected_value), (_, restored_value) in zip(expected, restored_safe_bn.named_buffers()):
        assert expected_value.to_vec() == restored_value.to_vec()


def _write_legacy_fdl(path, params):
    with open(path, "wb") as checkpoint:
        checkpoint.write(struct.pack("<III", 0x46444C00, 1, len(params)))
        for index, param in enumerate(params):
            name = str(index).encode("utf-8")
            shape = param.shape()
            values = param.value().to_vec()
            checkpoint.write(struct.pack("<I", len(name)))
            checkpoint.write(name)
            checkpoint.write(struct.pack("<I", len(shape)))
            checkpoint.write(struct.pack("<" + "I" * len(shape), *shape))
            checkpoint.write(struct.pack("<" + "f" * len(values), *values))


def test_load_accepts_legacy_numeric_fdl_parameter_keys(tmp_path):
    path = str(tmp_path / "legacy.fdl")
    source = _make_model()
    _write_legacy_fdl(path, source.parameters())

    target = _make_model()
    fn.load(target, path)
    for source_param, target_param in zip(source.parameters(), target.parameters()):
        assert source_param.value().to_vec() == target_param.value().to_vec()


def test_load_rejects_missing_model_parameter_key(tmp_path):
    path = str(tmp_path / "incomplete.fdl")
    source = _make_model()
    _write_legacy_fdl(path, source.parameters()[:-1])

    target = _make_model()
    with pytest.raises(RuntimeError, match="no parameter"):
        fn.load(target, path)


def test_sequential_named_parameters_match_rust_paths():
    model = _make_model()
    names = [name for name, _ in model.named_parameters()]
    assert names == ["0.weight", "0.bias", "2.weight", "2.bias"]


def test_load_training_rejects_different_optimizer_type(tmp_path):
    path = str(tmp_path / "adam.fdl")
    model = _make_model()
    adam = fn.Adam(model.parameters(), lr=0.001)
    fn.save_training_py(model, adam, 3, path)

    other_model = _make_model()
    sgd = fn.SGD(other_model.parameters(), 0.1, 0.0, 0.0, 0.0, False)
    with pytest.raises(RuntimeError, match="optimizer does not match"):
        fn.load_training_py(other_model, sgd, path)


def test_training_checkpoint_preserves_large_u64_step(tmp_path):
    path = str(tmp_path / "large-step.fdl")
    model = _make_model()
    optimizer = fn.Adam(model.parameters(), lr=0.001)
    expected_step = 16_777_217  # first integer not exactly representable by F32

    fn.save_training_py(model, optimizer, expected_step, path)

    restored_model = _make_model()
    restored_optimizer = fn.Adam(restored_model.parameters(), lr=0.001)
    assert fn.load_training_py(restored_model, restored_optimizer, path) == expected_step


def test_embedding_lookup_rejects_out_of_range_ids():
    embedding = fn.Embedding(vocab=4, dim=2)
    with pytest.raises(ValueError, match="embedding id"):
        embedding.lookup([0, 4])


def test_dataset_and_loader_reject_scalar_tensors():
    scalar = fn.Tensor([1.0], [])
    rows = fn.Tensor([1.0, 2.0], [2])
    with pytest.raises(ValueError, match="batch dimension"):
        fn.TensorDataset(scalar, rows)
    with pytest.raises(ValueError, match="batch dimension"):
        fn.DataLoader(scalar, rows, batch_size=1)


def test_fdl_load_shape_error_does_not_partially_mutate_model(tmp_path):
    path = str(tmp_path / "source.fdl")
    source = fn.Sequential()
    source.add(fn.Linear(4, 3))
    source.add(fn.Linear(3, 2))
    fn.save(source, path)

    target = fn.Sequential()
    target.add(fn.Linear(4, 3))
    target.add(fn.Linear(3, 5))
    before = [param.value().to_vec() for param in target.parameters()]

    with pytest.raises(RuntimeError, match="shape mismatch"):
        fn.load(target, path)

    after = [param.value().to_vec() for param in target.parameters()]
    assert after == before


def test_training_load_optimizer_mismatch_does_not_mutate_model(tmp_path):
    path = str(tmp_path / "adam.fdl")
    source = _make_model()
    fn.save_training_py(source, fn.Adam(source.parameters(), lr=0.001), 3, path)

    target = _make_model()
    before = [param.value().to_vec() for param in target.parameters()]
    optimizer = fn.SGD(target.parameters(), 0.1, 0.0, 0.0, 0.0, False)
    with pytest.raises(RuntimeError, match="optimizer does not match"):
        fn.load_training_py(target, optimizer, path)
    assert [param.value().to_vec() for param in target.parameters()] == before


def test_safetensors_load_shape_error_does_not_partially_mutate_model(tmp_path):
    path = str(tmp_path / "source.safetensors")
    source = fn.Sequential()
    source.add(fn.Linear(4, 3))
    source.add(fn.Linear(3, 2))
    fn.save_safetensors_py(source, path)

    target = fn.Sequential()
    target.add(fn.Linear(4, 3))
    target.add(fn.Linear(3, 5))
    before = [param.value().to_vec() for param in target.parameters()]

    with pytest.raises(RuntimeError, match="shape mismatch"):
        fn.load_safetensors_py(target, path)

    after = [param.value().to_vec() for param in target.parameters()]
    assert after == before


def test_tensor_dataset_get_drops_batch_dimension():
    dataset = fn.TensorDataset(
        fn.Tensor([float(i) for i in range(24)], [2, 3, 4]),
        fn.Tensor([0.0, 1.0], [2]),
    )
    x, y = dataset.get(1)
    assert x.shape() == [3, 4]
    assert x.to_vec() == list(map(float, range(12, 24)))
    assert y.shape() == [1]
    assert y.to_vec() == [1.0]
    assert dataset.input_shape() == [3, 4]
    assert dataset.target_shape() == [1]


def test_dataloader_iter_is_lazy_and_reiterable():
    inputs = fn.Tensor([float(i) for i in range(10)], [10, 1])
    targets = fn.Tensor([float(i) for i in range(10)], [10, 1])
    loader = fn.DataLoader(inputs, targets, batch_size=4)

    epoch = loader.iter()
    assert not isinstance(epoch, list)
    first_x, first_y = next(epoch)
    assert first_x.shape() == [4, 1]
    assert first_y.to_vec() == [0.0, 1.0, 2.0, 3.0]
    remaining = list(epoch)
    assert [len(x.to_vec()) for x, _ in remaining] == [4, 2]
    assert next(iter(loader.iter()))[0].to_vec() == [0.0, 1.0, 2.0, 3.0]


def test_lookahead_exposes_inner_parameters_and_roundtrips_checkpoint(tmp_path):
    path = str(tmp_path / "lookahead.fdl")
    model = _make_model()
    optimizer = fn.Lookahead(fn.Adam(model.parameters(), lr=0.001), k=3, alpha=0.5)
    x = fn.Tensor.randn([4, 4])
    targets = [0, 1, 2, 0]

    assert len(optimizer.parameters()) == len(model.parameters())
    for _ in range(2):
        optimizer.zero_grad()
        fn.cross_entropy(model.forward(x), targets).backward()
        optimizer.step()

    fn.save_training_py(model, optimizer, 17, path)

    restored_model = _make_model()
    restored_optimizer = fn.Lookahead(
        fn.Adam(restored_model.parameters(), lr=0.001), k=3, alpha=0.5
    )
    assert fn.load_training_py(restored_model, restored_optimizer, path) == 17

    for original, restored in zip(model.parameters(), restored_model.parameters()):
        assert original.value().to_vec() == restored.value().to_vec()

    for current_model, current_optimizer in (
        (model, optimizer),
        (restored_model, restored_optimizer),
    ):
        current_optimizer.zero_grad()
        fn.cross_entropy(current_model.forward(x), targets).backward()
        current_optimizer.step()
    for original, restored in zip(model.parameters(), restored_model.parameters()):
        assert original.value().to_vec() == restored.value().to_vec()


def test_batch_exposes_tensors_and_validates_labels():
    inputs = fn.Tensor([1.0, 2.0, 3.0, 4.0], [2, 2])
    targets = fn.Tensor([0.0, 1.0], [2, 1])
    batch = fn.Batch(inputs, targets)

    assert batch.inputs.shape() == [2, 2]
    assert batch.targets.shape() == [2, 1]
    assert batch.len() == 2
    assert batch.labels() == [0, 1]

    for invalid in (-1.0, 1.5, float("nan"), float("inf")):
        bad_batch = fn.Batch(inputs, fn.Tensor([invalid, 0.0], [2, 1]))
        with pytest.raises(ValueError, match="batch label"):
            bad_batch.labels()


def test_batch_rejects_incompatible_batch_dimensions():
    inputs = fn.Tensor([1.0, 2.0], [2, 1])
    targets = fn.Tensor([0.0, 1.0, 2.0], [3, 1])
    with pytest.raises(ValueError, match="Batch:"):
        fn.Batch(inputs, targets)


def test_load_training_rejects_optimizer_state_shape_mismatch(tmp_path):
    path = str(tmp_path / "optimizer-shape-mismatch.fdl")
    source = _make_model()
    source_optimizer = fn.Adam(source.parameters(), lr=0.001)
    x = fn.Tensor.randn([4, 4])
    targets = [0, 1, 2, 0]
    source_optimizer.zero_grad()
    fn.cross_entropy(source.forward(x), targets).backward()
    source_optimizer.step()
    fn.save_training_py(source, source_optimizer, 5, path)

    target = _make_model()
    before = [param.value().to_vec() for param in target.parameters()]

    incompatible = fn.Sequential()
    incompatible.add(fn.Linear(5, 8))
    incompatible.add(fn.ReLU())
    incompatible.add(fn.Linear(8, 3))
    optimizer = fn.Adam(incompatible.parameters(), lr=0.001)

    with pytest.raises(RuntimeError, match=r"optimizer state .* shape mismatch"):
        fn.load_training_py(target, optimizer, path)

    assert [param.value().to_vec() for param in target.parameters()] == before


def test_training_checkpoint_restores_optimizer_learning_rate(tmp_path):
    path = str(tmp_path / "optimizer-lr.fdl")
    source = _make_model()
    optimizer = fn.Adam(source.parameters(), lr=0.001)
    optimizer.set_lr(0.025)
    fn.save_training_py(source, optimizer, 12, path)

    restored_model = _make_model()
    restored_optimizer = fn.Adam(restored_model.parameters(), lr=0.5)
    assert fn.load_training_py(restored_model, restored_optimizer, path) == 12
    assert restored_optimizer.lr() == pytest.approx(0.025)


def test_training_checkpoint_restores_lookahead_inner_learning_rate(tmp_path):
    path = str(tmp_path / "lookahead-lr.fdl")
    source = _make_model()
    optimizer = fn.Lookahead(fn.Adam(source.parameters(), lr=0.001), k=3, alpha=0.5)
    optimizer.set_lr(0.025)
    fn.save_training_py(source, optimizer, 12, path)

    restored_model = _make_model()
    restored_optimizer = fn.Lookahead(fn.Adam(restored_model.parameters(), lr=0.5), k=3, alpha=0.5)
    assert fn.load_training_py(restored_model, restored_optimizer, path) == 12
    assert restored_optimizer.lr() == pytest.approx(0.025)


def test_load_training_rejects_different_optimizer_hyperparameters(tmp_path):
    path = str(tmp_path / "optimizer-config.fdl")
    source = _make_model()
    source_optimizer = fn.AdamW(source.parameters(), 0.001, 0.8, 0.95, 1e-6, 0.03)
    fn.save_training_py(source, source_optimizer, 9, path)

    target = _make_model()
    before = [param.value().to_vec() for param in target.parameters()]
    incompatible_optimizer = fn.AdamW(target.parameters(), 0.5, 0.8, 0.95, 1e-6, 0.01)
    with pytest.raises(RuntimeError, match="hyperparameters do not match"):
        fn.load_training_py(target, incompatible_optimizer, path)

    assert [param.value().to_vec() for param in target.parameters()] == before


def test_metrics_raise_value_error_for_invalid_inputs():
    predictions = fn.Tensor([0.1, 0.9, 0.8, 0.2], [2, 2])
    with pytest.raises(ValueError, match="2-D"):
        fn.accuracy(fn.Tensor([0.1, 0.9], [2]), [1, 0])
    with pytest.raises(ValueError, match="batch"):
        fn.accuracy(fn.Tensor([], [0, 2]), [])
    with pytest.raises(ValueError, match="targets"):
        fn.accuracy(predictions, [1])
    with pytest.raises(ValueError, match="outside"):
        fn.accuracy(predictions, [1, 2])
    with pytest.raises(ValueError, match="k must be"):
        fn.top_k_accuracy(predictions, [1, 0], 0)
    with pytest.raises(ValueError, match="k must be"):
        fn.top_k_accuracy(predictions, [1, 0], 3)
    with pytest.raises(ValueError, match="num_classes"):
        fn.ConfusionMatrix(0)
    matrix = fn.ConfusionMatrix(2)
    with pytest.raises(ValueError, match="predictions have"):
        matrix.add(fn.Tensor([0.1, 0.9, 0.2, 0.8, 0.1, 0.9], [2, 3]), [1, 2])
    with pytest.raises(ValueError, match="outside"):
        matrix.add(predictions, [0, 2])


def test_metric_losses_raise_value_error_for_invalid_inputs():
    a = fn.Tensor([1.0, 0.0], [1, 2])
    b = fn.Tensor([0.0, 1.0], [1, 2])
    with pytest.raises(ValueError, match="targets"):
        fn.cosine_embedding(a, b, [], 0.0)
    with pytest.raises(ValueError, match="only -1 or 1"):
        fn.cosine_embedding(a, b, [0.0], 0.0)
    with pytest.raises(ValueError, match="shape mismatch"):
        fn.triplet_margin(a, fn.Tensor([1.0, 2.0, 3.0], [1, 3]), b, 1.0)
    with pytest.raises(ValueError, match="margin must be finite"):
        fn.triplet_margin(a, b, b, float("inf"))
    with pytest.raises(ValueError, match="scores"):
        fn.margin_ranking(a, b, [], 0.0)
    with pytest.raises(ValueError, match="only -1 or 1"):
        fn.margin_ranking(fn.Tensor([1.0], [1]), fn.Tensor([0.0], [1]), [0.0], 0.0)
    with pytest.raises(ValueError, match="only 0 or 1"):
        fn.contrastive(a, b, [-1.0], 1.0)
    with pytest.raises(ValueError, match="temperature"):
        fn.info_nce(a, b, 0.0)
    with pytest.raises(ValueError, match="temperature"):
        fn.info_nce(a, b, float("nan"))


def test_losses_raise_value_error_for_invalid_inputs():
    prediction = fn.Tensor([0.2, 0.8], [2])
    target = fn.Tensor([0.0, 1.0], [2])
    with pytest.raises(ValueError, match="delta"):
        fn.huber(prediction, target, 0.0)
    with pytest.raises(ValueError, match="delta"):
        fn.huber(prediction, target, float("nan"))
    with pytest.raises(ValueError, match="2-D"):
        fn.nll(prediction, [0, 1])
    with pytest.raises(ValueError, match="targets"):
        fn.nll(fn.Tensor([0.1, 0.9, 0.8, 0.2], [2, 2]), [0])
    with pytest.raises(ValueError, match="outside"):
        fn.nll(fn.Tensor([0.1, 0.9, 0.8, 0.2], [2, 2]), [0, 2])
    with pytest.raises(ValueError, match="gamma"):
        fn.focal_bce_with_logits(prediction, target, -1.0, 0.25)
    with pytest.raises(ValueError, match="alpha"):
        fn.focal_bce_with_logits(prediction, target, 2.0, 1.5)


def test_tensor_shape_ops_reject_invalid_ranges():
    matrix = fn.Tensor([1.0, 2.0, 3.0, 4.0], [2, 2])
    with pytest.raises(ValueError, match="expected 1"):
        matrix.squeeze(0)
    with pytest.raises(ValueError, match="exceeds axis"):
        matrix.narrow(0, 1, 2)
    with pytest.raises(ValueError, match="overflows"):
        matrix.narrow(0, 1, 2 ** (8 * struct.calcsize("P")) - 1)


def test_tensor_cat_and_stack_validate_shapes_and_axes():
    a = fn.Tensor([1.0, 2.0], [1, 2])
    b = fn.Tensor([3.0, 4.0], [1, 2])
    assert fn.Tensor.cat([a, b], 0).shape() == [2, 2]
    assert fn.Tensor.stack([a, b], 0).shape() == [2, 1, 2]
    with pytest.raises(ValueError, match="axis"):
        fn.Tensor.cat([a, b], 2)
    with pytest.raises(ValueError, match="axis"):
        fn.Tensor.stack([a, b], 4)
    with pytest.raises(ValueError, match="incompatible shape"):
        fn.Tensor.cat([a, fn.Tensor([1.0, 2.0, 3.0], [1, 3])], 0)
    with pytest.raises(ValueError, match="expected"):
        fn.Tensor.stack([a, fn.Tensor([1.0, 2.0, 3.0], [1, 3])], 0)


def test_lstm_rejects_invalid_initial_state_shapes():
    lstm = fn.LSTM(input_size=3, hidden_size=4)
    x = fn.Tensor.randn([2, 3, 3])
    with pytest.raises(ValueError, match="initial_h must have shape"):
        lstm.run(x, initial_h=fn.Tensor.zeros([2, 3]))
    with pytest.raises(ValueError, match="initial_c must have shape"):
        lstm.run(x, initial_c=fn.Tensor.zeros([1, 4]))


def test_empty_dataloader_iteration_is_safe():
    inputs = fn.Tensor([], [0, 2])
    targets = fn.Tensor([], [0, 1])
    loader = fn.DataLoader(inputs, targets, batch_size=4)
    assert list(loader.iter()) == []
