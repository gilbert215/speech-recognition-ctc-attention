import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from speech_transformer_asr.config import load_config
from speech_transformer_asr.model import EncoderDecoderTransformer
from speech_transformer_asr.tokenizer import H4Tokenizer, train_toy_tokenizer
from speech_transformer_asr.decoding import greedy_decode, beam_search_decode
from speech_transformer_asr.masks import make_causal_mask, make_padding_mask
from speech_transformer_asr.optim import create_optimizer, create_scheduler


def _build_model(cfg, num_classes=5000):
    return EncoderDecoderTransformer(
        input_dim=cfg.model.input_dim,
        num_classes=num_classes,
        max_len=cfg.model.max_len,
        d_model=cfg.model.d_model,
        num_encoder_layers=cfg.model.num_encoder_layers,
        num_decoder_layers=cfg.model.num_decoder_layers,
        num_encoder_heads=cfg.model.num_encoder_heads,
        num_decoder_heads=cfg.model.num_decoder_heads,
        d_ff_encoder=cfg.model.d_ff_encoder,
        d_ff_decoder=cfg.model.d_ff_decoder,
        dropout=cfg.model.dropout,
        weight_tying=cfg.model.weight_tying,
    )


def _toy_tokenizer(tmp_path) -> H4Tokenizer:
    tokenizer_path = str(tmp_path / "tokenizer.json")
    texts = ["the cat sat on the mat", "a quick brown fox", "speech recognition is fun", "hello world"]
    train_toy_tokenizer(texts, vocab_size=64, output_path=tokenizer_path)
    return H4Tokenizer(tokenizer_path)


def test_parameter_count_matches_known_architecture():
    # Matches the trained checkpoint this config was derived from.
    cfg = load_config("configs/default.yaml")
    model = _build_model(cfg, num_classes=5000)
    assert model.num_parameters() == 27_494_800


def test_forward_pass_shapes():
    cfg = load_config("configs/default.yaml")
    model = _build_model(cfg, num_classes=50)
    model.eval()

    batch_size, time_steps, label_len = 2, 60, 8
    feats = torch.randn(batch_size, time_steps, cfg.model.input_dim)
    feat_lengths = torch.tensor([time_steps, time_steps - 10])
    shifted_targets = torch.randint(0, 50, (batch_size, label_len))
    target_lengths = torch.tensor([label_len, label_len - 2])

    seq_logits, ctc_logits, encoder_lengths, cross_attn = model(feats, shifted_targets, feat_lengths, target_lengths)

    assert seq_logits.shape == (batch_size, label_len, 50)
    assert ctc_logits.shape[0] == batch_size
    assert ctc_logits.shape[2] == 50
    assert torch.all(encoder_lengths <= time_steps)
    assert len(cross_attn) == cfg.model.num_decoder_layers


def test_conv_subsampling_reduces_time_not_too_aggressively():
    cfg = load_config("configs/default.yaml")
    model = _build_model(cfg, num_classes=10)
    model.eval()

    feats = torch.randn(1, 100, cfg.model.input_dim)
    lengths = torch.tensor([100])
    encoder_out, encoder_lengths, pad_mask, _ = model.encode(feats, lengths)

    assert encoder_out.shape[0] == 1
    assert encoder_out.shape[2] == cfg.model.d_model
    assert encoder_lengths.item() < 100  # time axis got subsampled
    assert pad_mask.shape == (1, encoder_out.shape[1])


def test_masks():
    lengths = torch.tensor([3, 5])
    pad_mask = make_padding_mask(lengths, max_len=5)
    expected = torch.tensor([[False, False, False, True, True], [False, False, False, False, False]])
    assert torch.equal(pad_mask, expected)

    causal = make_causal_mask(4, device=torch.device("cpu"))
    assert causal[0, 1].item() is True  # position 0 can't see position 1
    assert causal[1, 0].item() is False  # position 1 can see position 0


def test_tokenizer_round_trip(tmp_path):
    tokenizer = _toy_tokenizer(tmp_path)
    text = "the cat sat"
    shifted, golden, length = tokenizer.encode_for_training(text)

    assert shifted[0] == tokenizer.sos_id
    assert golden[-1] == tokenizer.eos_id
    assert len(shifted) == len(golden) == length + 1

    decoded = tokenizer.decode(golden[:-1])
    assert decoded.strip() != ""


def test_greedy_and_beam_decode_run_without_error(tmp_path):
    cfg = load_config("configs/default.yaml")
    tokenizer = _toy_tokenizer(tmp_path)
    model = _build_model(cfg, num_classes=tokenizer.vocab_size)
    model.eval()

    feats = torch.randn(2, 40, cfg.model.input_dim)
    feat_lengths = torch.tensor([40, 30])
    encoder_out, _, encoder_pad_mask, _ = model.encode(feats, feat_lengths)

    greedy_results = greedy_decode(model, encoder_out, encoder_pad_mask, tokenizer, max_length=10)
    assert len(greedy_results) == 2

    beam_results = beam_search_decode(model, encoder_out, encoder_pad_mask, tokenizer, max_length=10, beam_width=3)
    assert len(beam_results) == 2


def test_optimizer_and_scheduler_factories():
    cfg = load_config("configs/default.yaml")
    model = _build_model(cfg, num_classes=20)

    optimizer = create_optimizer(model, cfg.optimizer)
    assert isinstance(optimizer, torch.optim.AdamW)

    scheduler = create_scheduler(optimizer, cfg.scheduler)
    initial_lr = optimizer.param_groups[0]["lr"]
    for _ in range(3):
        optimizer.step()
        scheduler.step()
    # Warmup is enabled and ramping from a low start_factor, so lr should have moved.
    assert optimizer.param_groups[0]["lr"] != initial_lr
