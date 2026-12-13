"""Compare exact fixed-transcript paths with the production single-history search."""
from dataclasses import replace
from pathlib import Path
import numpy as np
from asr.align import build_graph, viterbi
from asr.audio import load_audio
from asr.decoder import BOS, EOS, StreamingDecoder
from asr.model import ASRModel

ROOT = Path("data/ruls-pilot")


def forced(text, frames, model, phones=None):
    words = text.split()
    if phones is None:
        pronunciations = [model.lexicon.prons[w] for w in words]
        assert all(len(p) == 1 for p in pronunciations)
        phones = [p[0] for p in pronunciations]
    acoustic = model.acoustic
    p2i = acoustic.phone_to_id
    ids = [[p2i[ph] for ph in seq] for seq in phones]
    cfg = model.decoder_cfg
    g = build_graph(ids, acoustic.sil_id, acoustic.trans_self, cfg.sil_prob)
    # Match StreamingDecoder's start probabilities and final word exit.
    # Its final silence can end in any of the three states without an exit cost.
    g.init_lp[[0,3]] = np.log([cfg.sil_prob, 1-cfg.sil_prob])
    g.final[-3:] = True
    emissions = frames[:,g.pid].astype(float)
    emissions[-1,-4] += np.log1p(-np.clip(acoustic.trans_self[g.pid[-4]],1e-4,1-1e-4))
    path, score = viterbi(g, emissions)
    if path is None:
        raise ValueError(f"No complete alignment for {text}")
    raw = frames[np.arange(len(path)),g.pid[path]].sum(dtype=float)
    hist = [BOS,BOS]
    lm = 0
    for w in words+[EOS]:
        lm += model.lm.logprob(w,hist)
        hist = [hist[-1],w]
    return [round(float(x),2) for x in (raw,score,cfg.lm_scale*lm,score+cfg.lm_scale*lm+cfg.word_penalty*len(words))]


def main():
    MODEL = ASRModel.load("models/ru-gmm-multireader", lm_bin="models/voxforge-ru/voxforge_ru.lm.bin")
    for line in (ROOT/'speaker-comparison/validation.tsv').read_text(encoding='utf8').splitlines():
        file,ref,hyp = line.split('\t')
        if not file.endswith(('-142.wav','-1228.wav')):
            continue
        wav = load_audio(str(ROOT/file),16000)
        fe = MODEL.recognizer().fe
        blocks = [fe.accept(wav[i:i+1600]) for i in range(0,len(wav),1600)]
        blocks.append(fe.flush())
        frames = np.concatenate([MODEL.scorer.log_likelihoods(x) for x in blocks if len(x)])
        print(file,len(frames),flush=True)
        for text in [ref,hyp]:
            print(text,forced(text, frames, MODEL),flush=True)
        for beam,ends in [(250,40),(float('inf'),40),(250,12000),(float('inf'),12000)]:
            decoder = StreamingDecoder(MODEL.tree,MODEL.lm,replace(MODEL.decoder_cfg,beam=beam,max_word_ends=ends))
            decoder.advance(frames)
            text = decoder.finalize().text
            if (beam,ends)==(250,40):
                assert text == hyp
            print(beam,ends,text,forced(text,frames, MODEL),flush=True)


if __name__=='__main__':
    main()

