"""HuggingFace Llama safetensors loader: rotate-half RoPE is mapped onto the core's interleaved pairs by permuting the rows
of wq / wk, so the float reference must reproduce the HF implementation."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
st_torch = pytest.importorskip("safetensors.torch")

from opentalas.transformer.model import FloatModel, load_hf_llama


def test_hf_loader_matches_transformers(tmp_path):
    hf = dict(architectures=["LlamaForCausalLM"], model_type="llama", hidden_size=32, intermediate_size=48,
              num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2, vocab_size=50, rms_norm_eps=1e-5,
              rope_theta=100000, max_position_embeddings=64, tie_word_embeddings=True, hidden_act="silu")
    (tmp_path / "config.json").write_text(json.dumps(hf))
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(transformers.LlamaConfig(**hf)).eval()
    sd = {k: v.contiguous() for k, v in model.state_dict().items() if k != "lm_head.weight"}
    st_torch.save_file(sd, str(tmp_path / "model.safetensors"))
    cfg, w = load_hf_llama(tmp_path)
    assert (cfg.dim, cfg.head_dim, cfg.n_kv_heads, cfg.rope_theta) == (32, 8, 2, 100000.0)
    ids = [3, 17, 4, 49, 0, 22, 8]
    with torch.no_grad():
        ref = model(torch.tensor([ids])).logits[0].numpy()
    fm = FloatModel(cfg, w)
    cache = fm.new_cache()
    mine = np.array([fm.step(t, p, cache) for p, t in enumerate(ids)])
    assert np.abs(mine - ref).max() < 1e-4
