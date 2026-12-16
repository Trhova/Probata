"""Extract the frozen per-protein embeddings the search stages consume.

This is the only stage that needs a GPU. It reads sequences from FASTA, runs each through
one frozen encoder at its pinned revision, pools the final layer over residues, and writes
the encoder's array and the shared row axis into one vector store. Every other stage reads
that store on CPU. ``probata/embeddings.py`` documents the store's layout; run this script
once per encoder with the same sequence files, so all four arrays share one axis.

Encoders, revisions and native handling:

====================  ==========================================  ==============================
Encoder               Checkpoint and revision                     Residues
====================  ==========================================  ==============================
``ESM-1b_650M``       author ``esm1b_t33_650M_UR50S.pt``,          batch converter, drop BOS and
                      SHA-256 ``0569754e...83a8b1``                EOS, float32, at most 1,022
``ProtT5_XL_encoder`` ``Rostlab/prot_t5_xl_half_uniref50-enc``     space-joined residues, EOS
                      revision ``94a6abc029ae...``                 dropped, float16 encoder
``ESM-C_6B``          ``biohub/ESMC-6B`` revision                  attention mask without special
                      ``af1602ba7406f521b11bf8f81d52af378cde09e4`` tokens, bfloat16 encoder
``ProstT5``           ``Rostlab/ProstT5`` revision                 ``<AA2fold>`` prefix dropped,
                      ``d7d097d5bf9a993ab8f68488b4681d6ca70db9e5`` float16 encoder, at most 1,022
====================  ==========================================  ==============================

``U``, ``Z``, ``O`` and ``B`` become ``X`` for the two T5 encoders, which have no token for
them; the sequence hash still identifies the original sequence. Sequences longer than an
encoder's native context are unsupported rather than truncated, and the background excludes
every protein that is unsupported for any encoder, which is how the 100,000-protein core
becomes the 96,244-protein shared background.

Pooling is the mean over residues of the final layer, accumulated in float64 and stored as
float32. The store holds the mean; the published mean-plus-max array concatenates the
residue maximum, and the search stages use the mean half of it.

``--targets`` and ``--background`` are the benchmark's catalogue and background sequences.
``--bank`` is the external fitting and validation set the fitted stage needs; without it
the store carries no bank and only the direct and sequence stages can run. A sequence
listed in more than one file takes the first role of ``target``, ``bank``, ``background``.

    python scripts/extract_embeddings.py --encoder ESM-C_6B \\
        --targets probata.fasta --background background.fasta.gz --bank bank.fasta \\
        --cache ~/.cache/huggingface --out vectors/
"""

import argparse
import gzip
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from probata.embeddings import ROLES  # noqa: E402

#: Width of the pooled mean vector and the native residue limit, per encoder.
ENCODERS = {
    "ESM-1b_650M": dict(
        checkpoint="author-distributed esm1b_t33_650M_UR50S.pt",
        pin="0569754efaff7dcb7e068c27367bc73f10afb4b450ea30aac30d9bc60783a8b1",
        pin_kind="file_sha256", width=1280, maximum_length=1022, substitutions=False),
    "ProtT5_XL_encoder": dict(
        checkpoint="Rostlab/prot_t5_xl_half_uniref50-enc",
        pin="94a6abc029ae13029317b140b7424e012bf8dfbf",
        pin_kind="revision", width=1024, maximum_length=4096, substitutions=True),
    "ESM-C_6B": dict(
        checkpoint="biohub/ESMC-6B",
        pin="af1602ba7406f521b11bf8f81d52af378cde09e4",
        pin_kind="revision", width=2560, maximum_length=2046, substitutions=False),
    "ProstT5": dict(
        checkpoint="Rostlab/ProstT5",
        pin="d7d097d5bf9a993ab8f68488b4681d6ca70db9e5",
        pin_kind="revision", width=1024, maximum_length=1022, substitutions=True),
}
SUBSTITUTED = "UZOB"


class Unsupported(ValueError):
    """A sequence the encoder cannot cover without truncation."""


def sequence_sha256(sequence):
    return hashlib.sha256(sequence.encode()).hexdigest()


def read_fasta(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    name, chunks = None, []
    with opener(path, "rt") as handle:
        for line in handle:
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(chunks)
                name, chunks = line[1:].split()[0], []
            elif line.strip():
                chunks.append(line.strip())
    if name is not None:
        yield name, "".join(chunks)


def write_axis(path, ids, role_of):
    """Write or confirm ``ids.tsv``, the row axis every encoder's array shares."""
    lines = ["sequence_sha256\trole"] + [f"{h}\t{role_of[h]}" for h in ids]
    text = "\n".join(lines) + "\n"
    if path.is_file() and path.read_text() != text:
        raise ValueError("A store holds one row axis; the existing ids.tsv differs from "
                         "these sequences. Extract every encoder from the same files.")
    path.write_text(text)
    return text


def pool_mean(residues, length, width):
    """Mean over residues in float64, stored as float32."""
    array = np.asarray(residues)
    if array.shape != (length, width) or not np.isfinite(array).all():
        raise ValueError("Residue array shape or finiteness differs from the sequence")
    mean = array.astype(np.float64).mean(axis=0).astype(np.float32)
    if not np.isfinite(mean).all() or np.linalg.norm(mean) == 0:
        raise ValueError("Pooled vector cannot support cosine retrieval")
    return mean


def load_encoder(name, cache=None, checkpoint=None, device="cuda"):
    """Return ``encode(sequence) -> residue array`` for one pinned frozen encoder."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Extraction needs a CUDA device; the other stages run on CPU")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    settings = ENCODERS[name]

    def snapshot():
        from huggingface_hub import snapshot_download

        path = Path(snapshot_download(repo_id=settings["checkpoint"], revision=settings["pin"],
                                      cache_dir=cache, allow_patterns=["*.json", "*.safetensors",
                                                                       "*.bin", "*.model", "*.txt"]))
        if path.name != settings["pin"]:
            raise ValueError("Resolved snapshot is not the pinned revision")
        return path

    if name == "ESM-1b_650M":
        import argparse as _argparse
        import esm

        if checkpoint is None:
            raise ValueError("ESM-1b needs the author checkpoint path")
        digest = hashlib.sha256()
        with Path(checkpoint).open("rb") as handle:
            for block in iter(lambda: handle.read(8 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != settings["pin"]:
            raise ValueError("Author ESM-1b checkpoint bytes differ from the pin")
        torch.serialization.add_safe_globals([_argparse.Namespace])
        model, alphabet = esm.pretrained.load_model_and_alphabet_local(checkpoint)
        model = model.float().to(device).eval()
        model.requires_grad_(False)
        converter = alphabet.get_batch_converter()

        def encode(sequence):
            if len(sequence) > settings["maximum_length"]:
                raise Unsupported("Native ESM-1b context exceeded")
            _, _, tokens = converter([("query", sequence)])
            if (tokens.shape != (1, len(sequence) + 2) or int(tokens[0, 0]) != alphabet.cls_idx
                    or int(tokens[0, -1]) != alphabet.eos_idx
                    or tokens[0, 1:-1].tolist() != [alphabet.get_idx(a) for a in sequence]):
                raise ValueError("ESM-1b residue token map differs")
            with torch.inference_mode():
                output = model(tokens.to(device), repr_layers=[33], return_contacts=False)
            return output["representations"][33][0, 1:-1].cpu().numpy()

        return encode, dict(alphabet="fair-esm author alphabet", precision="float32")

    if name == "ESM-C_6B":
        from transformers import AutoModel, AutoTokenizer

        path = snapshot()
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModel.from_pretrained(path, local_files_only=True, use_safetensors=True,
                                          dtype=torch.bfloat16,
                                          low_cpu_mem_usage=True).to(device).eval()
        if model.config.hidden_size != 2560 or model.config.num_hidden_layers != 80:
            raise ValueError("ESM-C architecture differs from the pinned revision")
        model.requires_grad_(False)

        def encode(sequence):
            if len(sequence) > settings["maximum_length"]:
                raise Unsupported("Declared ESM-C context exceeded")
            tokens = tokenizer([sequence], padding=True, return_tensors="pt",
                               return_special_tokens_mask=True, truncation=False)
            special = tokens.pop("special_tokens_mask").to(device)
            tokens = {k: v.to(device) for k, v in tokens.items()}
            valid = tokens["attention_mask"].bool() & ~special.bool()
            if (int(valid.sum()) != len(sequence)
                    or tokens["input_ids"][valid].tolist()
                    != tokenizer.convert_tokens_to_ids(list(sequence))):
                raise ValueError("ESM-C residue token map differs")
            with torch.inference_mode():
                hidden = model(**tokens).last_hidden_state
            return hidden[0, valid[0]].float().cpu().numpy()

        return encode, dict(precision="bfloat16")

    from transformers import T5EncoderModel, T5Tokenizer

    path = snapshot()
    tokenizer = T5Tokenizer.from_pretrained(path, do_lower_case=False, local_files_only=True,
                                            legacy=True)
    model = T5EncoderModel.from_pretrained(path, dtype=torch.float16,
                                           local_files_only=True).to(device).eval()
    if model.config.d_model != 1024:
        raise ValueError("T5 encoder width differs from the pinned revision")
    model.requires_grad_(False)
    prefix = tokenizer.convert_tokens_to_ids("<AA2fold>") if name == "ProstT5" else None

    def encode(sequence):
        if len(sequence) > settings["maximum_length"]:
            raise Unsupported("Declared T5 encoder limit exceeded")
        native = "".join("X" if a in SUBSTITUTED else a for a in sequence.upper())
        text = " ".join(native)
        if name == "ProstT5":
            text = "<AA2fold> " + text
        tokens = tokenizer([text], add_special_tokens=True, padding="longest",
                           return_tensors="pt", truncation=False).to(device)
        offset = 1 if name == "ProstT5" else 0
        if int(tokens.attention_mask.sum()) != len(sequence) + 1 + offset:
            raise ValueError("T5 residue or special-token count differs")
        if name == "ProstT5" and int(tokens.input_ids[0, 0]) != prefix:
            raise ValueError("ProstT5 prefix token differs")
        if int(tokens.input_ids[0, len(sequence) + offset]) != tokenizer.eos_token_id:
            raise ValueError("T5 end-of-sequence token is not where the residues end")
        expected = [tokenizer(a, add_special_tokens=False).input_ids for a in native]
        if (any(len(v) != 1 for v in expected)
                or tokens.input_ids[0, offset:offset + len(sequence)].tolist()
                != [v[0] for v in expected]):
            raise ValueError("T5 amino-acid token identities differ")
        with torch.inference_mode():
            hidden = model(**tokens).last_hidden_state
        return hidden[0, offset:offset + len(sequence)].float().cpu().numpy()

    return encode, dict(precision="float16", prefix=prefix)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoder", required=True, choices=sorted(ENCODERS))
    parser.add_argument("--targets", required=True, type=Path, help="catalogue sequences")
    parser.add_argument("--background", required=True, type=Path, help="background sequences")
    parser.add_argument("--bank", type=Path, help="external fitting and validation sequences")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cache", type=Path, help="Hugging Face cache directory")
    parser.add_argument("--checkpoint", type=Path, help="author ESM-1b weight file")
    args = parser.parse_args()

    settings = ENCODERS[args.encoder]
    sequences, role_of = {}, {}
    for role, path in (("target", args.targets), ("bank", args.bank),
                       ("background", args.background)):
        if path is None:
            continue
        for _, sequence in read_fasta(path):
            # The sequence hash is the protein's identity throughout the benchmark;
            # FASTA names may be accessions and are not used as keys. Residues are hashed
            # exactly as the file gives them, so the case must match the release's.
            digest = sequence_sha256(sequence)
            sequences.setdefault(digest, sequence)
            role_of.setdefault(digest, role)
    ids = sorted(sequences)
    row_of = {digest: position for position, digest in enumerate(ids)}
    counts = {role: sum(1 for h in ids if role_of[h] == role) for role in ROLES}
    print(f"{len(ids)} distinct sequences: "
          + ", ".join(f"{counts[role]} {role}" for role in ROLES), flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    write_axis(args.out / "ids.tsv", ids, role_of)
    array = np.lib.format.open_memmap(args.out / (args.encoder + ".npy"), mode="w+",
                                      dtype=np.float32, shape=(len(ids), settings["width"]))
    encode, runtime = load_encoder(args.encoder, args.cache, args.checkpoint)
    started = time.monotonic()
    unsupported, done = [], 0
    for digest in sorted(ids, key=lambda h: (len(sequences[h]), h)):
        sequence = sequences[digest]
        try:
            residues = encode(sequence)
        except Unsupported as reason:
            unsupported.append(dict(sequence_sha256=digest, length=len(sequence),
                                    reason=str(reason)))
            continue
        array[row_of[digest]] = pool_mean(residues, len(sequence), settings["width"])
        done += 1
        if done % 500 == 0:
            print(json.dumps(dict(encoded=done, unsupported=len(unsupported),
                                  seconds=round(time.monotonic() - started))), flush=True)
    array.flush()
    import torch

    receipt = dict(encoder=args.encoder, checkpoint=settings["checkpoint"], pin=settings["pin"],
                   pin_kind=settings["pin_kind"], width=settings["width"],
                   maximum_length=settings["maximum_length"],
                   pooling="final_residue_float64_to_float32",
                   substitutions="UZOB->X" if settings["substitutions"] else "none",
                   sequences=len(ids), roles=counts, encoded=done, unsupported=unsupported,
                   axis_sha256=hashlib.sha256("\n".join(ids).encode()).hexdigest(),
                   runtime=dict(runtime, python=platform.python_version(),
                                numpy=np.__version__, torch=torch.__version__,
                                device=torch.cuda.get_device_name()),
                   seconds=time.monotonic() - started)
    (args.out / (args.encoder + ".extraction.json")).write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: v for k, v in receipt.items() if k != "unsupported"}, indent=2))
    if unsupported:
        print(f"{len(unsupported)} sequences exceed the native context and have no vector; "
              f"the shared background excludes every protein unsupported by any encoder.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
