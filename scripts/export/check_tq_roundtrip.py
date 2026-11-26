#!/usr/bin/env python3
"""Üç değerli ağırlıkların llama.cpp'ye kayıpsız aktarıldığını sınar (G-02).

Akış:
  rastgele küçük Llama -> doğrusal katmanlara absmean üç değerlemesi
  (tensör başına tek ölçek, QW = clip(round(W/a), -1, 1), W' = QW * a)
  -> HF klasörü -> convert_hf_to_gguf.py (F16) -> llama-quantize (TQ2_0, TQ1_0)
  -> gguf-py ile geri okuma -> W' ile karşılaştırma.

Ayrıca her GGUF'taki tensör tiplerini kontrol eder: doğrusal katmanlardan biri
beklenen tipte değilse (ör. boyut 256'nın katı değil diye sessizce Q4_0'a
düştüyse, bkz. PLAN B-2) betik hata verir.

Kullanım (depo kökünden, env.sh/env.fish yüklüyken):
  python scripts/export/check_tq_roundtrip.py
  python scripts/export/check_tq_roundtrip.py --tokenizer-dir tokenizer --keep out/rt

Çıkış kodu: 0 = bütün biçimlerde fark tam 0 ve tensör tipleri doğru; 1 = hata.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
LINEAR_SUFFIXES = (
    "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
    "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
)
HF_LINEARS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--llama-dir", type=Path,
                   default=Path(os.environ.get("LLAMA_CPP_DIR", REPO_ROOT / "third_party" / "llama.cpp")),
                   help="llama.cpp kaynak klasörü (varsayılan: $LLAMA_CPP_DIR ya da third_party/llama.cpp)")
    p.add_argument("--tokenizer-dir", type=Path, default=None,
                   help="Projenin tokenizer klasörü (tokenizer.model + tokenizer_config.json). "
                        "Verilmezse ve tokenizer/ yoksa geçici küçük bir SentencePiece modeli eğitilir.")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--intermediate", type=int, default=768)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--types", default="TQ2_0,TQ1_0", help="Sınanacak llama-quantize tipleri")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--keep", type=Path, default=None, help="Ara dosyaları bu klasörde bırak")
    return p.parse_args()


def find_tool(llama_dir: Path, name: str) -> str:
    for cand in (llama_dir / "build" / "bin" / name, shutil.which(name)):
        if cand and Path(cand).is_file():
            return str(cand)
    sys.exit(f"HATA: {name} bulunamadı ({llama_dir}/build/bin ya da PATH). setup.sh çalıştırıldı mı?")


def run(cmd: list[str]) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        sys.stderr.write(res.stdout[-3000:] + res.stderr[-3000:])
        sys.exit(f"HATA: komut başarısız: {' '.join(cmd[:3])} ...")


def find_sp_model(tok_dir: Path) -> Path | None:
    """tokenizer.model ya da klasördeki tek *.model (ör. tinystories_bpe4096.model)."""
    if (tok_dir / "tokenizer.model").is_file():
        return tok_dir / "tokenizer.model"
    models = sorted(tok_dir.glob("*.model"))
    return models[0] if len(models) == 1 else None


def prepare_tokenizer(args: argparse.Namespace, work: Path) -> Path:
    """SentencePiece model dosyasının yolunu döndürür; tokenizer_config.json yanında olmalı."""
    tok_dir = args.tokenizer_dir
    if tok_dir is None and (REPO_ROOT / "tokenizer").is_dir() and find_sp_model(REPO_ROOT / "tokenizer"):
        tok_dir = REPO_ROOT / "tokenizer"
    if tok_dir is not None:
        model = find_sp_model(tok_dir)
        if model is None:
            sys.exit(f"HATA: {tok_dir} içinde tek bir *.model bulunamadı")
        if not (tok_dir / "tokenizer_config.json").is_file():
            sys.exit(f"HATA: {tok_dir}/tokenizer_config.json yok (başa boşluk eklenmesin diye gerekli, D-09)")
        return model

    # Geçici tokenizer: yalnızca aktarımı sınamak için; sözlük boyutu doğrusal
    # katmanları etkilemez.
    import sentencepiece as spm

    out = work / "tmp_tokenizer"
    out.mkdir(parents=True)
    rng = np.random.default_rng(args.seed)
    words = ["once", "upon", "a", "time", "there", "was", "little", "girl", "named", "lily",
             "she", "loved", "to", "play", "in", "the", "park", "with", "her", "dog", "and", "cat"]
    corpus = out / "corpus.txt"
    corpus.write_text("\n".join(" ".join(rng.choice(words, 12)) for _ in range(2000)) + "\n")
    spm.SentencePieceTrainer.train(
        input=str(corpus), model_prefix=str(out / "tokenizer"), vocab_size=256,
        model_type="bpe", character_coverage=1.0, num_threads=1, minloglevel=2,
        bos_id=1, eos_id=2, unk_id=0, pad_id=-1, hard_vocab_limit=False,
    )
    (out / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "LlamaTokenizer", "add_bos_token": True, "add_eos_token": False,
        "add_prefix_space": False, "legacy": False,
    }, indent=2))
    return out / "tokenizer.model"


def absmean_ternary(w: torch.Tensor) -> torch.Tensor:
    """W' = clip(round(W/a), -1, 1) * a; a fp16'da temsil edilebilir seçilir ki
    F16 GGUF'a yazarken ek yuvarlama olmasın."""
    alpha = w.abs().mean().clamp_min(1e-8).to(torch.float16).to(torch.float32)
    q = torch.clamp(torch.round(w / alpha), -1, 1)
    return q * alpha


def rope_permute(w: np.ndarray, n_head: int) -> np.ndarray:
    """convert_hf_to_gguf (conversion/llama.py, LlamaModel.permute) q/k satırlarını
    RoPE düzeni için yeniden sıralar; karşılaştırma için aynısı uygulanır."""
    return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def build_model(args: argparse.Namespace, sp_model: Path, hf_dir: Path) -> tuple[dict[str, np.ndarray], int]:
    import sentencepiece as spm
    from transformers import LlamaConfig, LlamaForCausalLM

    sp = spm.SentencePieceProcessor(model_file=str(sp_model))
    torch.manual_seed(args.seed)
    cfg = LlamaConfig(
        architectures=["LlamaForCausalLM"], vocab_size=sp.vocab_size(), hidden_size=args.hidden,
        intermediate_size=args.intermediate, num_hidden_layers=args.layers,
        num_attention_heads=args.heads, num_key_value_heads=args.heads, max_position_embeddings=512,
        tie_word_embeddings=False, bos_token_id=sp.bos_id(), eos_token_id=sp.eos_id(),
    )
    model = LlamaForCausalLM(cfg).eval()

    expected: dict[str, np.ndarray] = {}
    hf2gguf = {"q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v", "o_proj": "attn_output",
               "gate_proj": "ffn_gate", "up_proj": "ffn_up", "down_proj": "ffn_down"}
    with torch.no_grad():
        for name, mod in model.named_modules():
            leaf = name.rsplit(".", 1)[-1]
            if leaf in HF_LINEARS:
                mod.weight.copy_(absmean_ternary(mod.weight))
                layer = int(name.split(".")[2])
                w = mod.weight.numpy().copy()
                if leaf == "q_proj":
                    w = rope_permute(w, cfg.num_attention_heads)
                elif leaf == "k_proj":
                    w = rope_permute(w, cfg.num_key_value_heads)
                expected[f"blk.{layer}.{hf2gguf[leaf]}.weight"] = w

    model.save_pretrained(hf_dir, safe_serialization=True)
    # convert_hf_to_gguf sentencepiece tokenizer'ı ve (başa boşluk eklenmesin diye)
    # tokenizer_config.json'u bu klasörden okur (PLAN D-09; check_llamacpp_tokens.py ile aynı).
    shutil.copy2(sp_model, hf_dir / "tokenizer.model")
    shutil.copy2(sp_model.parent / "tokenizer_config.json", hf_dir / "tokenizer_config.json")
    return expected, sp.vocab_size()


def main() -> int:
    args = parse_args()
    for d in (args.hidden, args.intermediate):
        if d % 256:
            print(f"UYARI: {d} 256'nın katı değil; TQ tipleri bu tensörlerde Q4_0'a düşecek (B-2).")

    convert = args.llama_dir / "convert_hf_to_gguf.py"
    if not convert.is_file():
        sys.exit(f"HATA: {convert} yok")
    quantize = find_tool(args.llama_dir, "llama-quantize")

    import gguf  # llama.cpp/gguf-py (setup.sh -e ile kurar)
    from gguf.quants import dequantize

    tmp = None
    if args.keep:
        work = args.keep
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
    else:
        tmp = tempfile.TemporaryDirectory(prefix="tq_roundtrip_")
        work = Path(tmp.name)

    try:
        sp_model = prepare_tokenizer(args, work)
        hf_dir = work / "hf"
        expected, vocab = build_model(args, sp_model, hf_dir)
        f16 = work / "model-f16.gguf"
        run([sys.executable, str(convert), str(hf_dir), "--outtype", "f16", "--outfile", str(f16)])

        ok = True
        print(f"model: d={args.hidden}, ffn={args.intermediate}, katman={args.layers}, sözlük={vocab}; "
              f"{len(expected)} doğrusal tensör")
        for qtype in [t.strip().upper() for t in args.types.split(",") if t.strip()]:
            out = work / f"model-{qtype.lower()}.gguf"
            # Embedding ve çıkış katmanı açıkça F16: burada yalnızca doğrusal katmanlar sınanıyor.
            run([quantize, "--token-embedding-type", "f16", "--output-tensor-type", "f16",
                 str(f16), str(out), qtype])

            reader = gguf.GGUFReader(str(out))
            want = gguf.GGMLQuantizationType[qtype]
            max_diff, wrong_type, seen = 0.0, [], 0
            for t in reader.tensors:
                if not t.name.endswith(LINEAR_SUFFIXES):
                    continue
                seen += 1
                if t.tensor_type != want:
                    wrong_type.append(f"{t.name}={t.tensor_type.name}")
                got = dequantize(t.data, t.tensor_type).reshape(expected[t.name].shape)
                max_diff = max(max_diff, float(np.abs(got.astype(np.float32) - expected[t.name]).max()))

            passed = not wrong_type and seen == len(expected) and max_diff == 0.0
            ok &= passed
            print(f"  {qtype:6s} {out.stat().st_size / 1024:8.1f} KiB  tensör={seen}  "
                  f"maks. fark={max_diff:.3g}  {'TAMAM' if passed else 'HATA'}")
            if wrong_type:
                print("    beklenmeyen tensör tipi: " + ", ".join(wrong_type))
        print("sonuç: " + ("geri okuma kayıpsız" if ok else "FARK VAR"))
        return 0 if ok else 1
    finally:
        if tmp is not None:
            tmp.cleanup()


if __name__ == "__main__":
    sys.exit(main())
