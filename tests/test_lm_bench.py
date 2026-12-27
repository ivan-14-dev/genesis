import os

from genesis import family
from genesis.bench import lm


def _book(root, repo, number, words):
    os.makedirs(os.path.join(root, repo))
    paras = [f"{words[i % len(words)]} est parti vers la ville, puis il est revenu le soir avec du pain." * 2
             for i in range(60)]
    text = "Licence en tête\r\n\r\n*** START OF THIS PROJECT GUTENBERG EBOOK X ***\r\n\r\n" + \
        "\r\n\r\n".join(paras) + "\r\n\r\n*** END OF THIS PROJECT GUTENBERG EBOOK X ***\r\nLicence en pied\r\n"
    with open(os.path.join(root, repo, f"{number}-8.txt"), "w", encoding="latin-1") as fh:
        fh.write(text)


def test_licence_text_is_dropped_and_books_split_in_reading_order(tmp_path):
    root = str(tmp_path)
    for repo, number, _ in lm.BOOKS:
        _book(root, repo, number, ["Jean", "Hélène", "Étienne"])
    data = lm.load(root)
    assert len(data["train"]) == 5 * 48 and len(data["dev"]) == 5 * 6 and len(data["test"]) == 5 * 6
    assert not any("Licence" in p or "***" in p for split in data.values() for p in split)
    assert "Hélène" in " ".join(data["train"])


def test_quick_run_scores_every_model_in_bits_per_byte(tmp_path):
    root = str(tmp_path)
    for repo, number, _ in lm.BOOKS:
        _book(root, repo, number, ["Jean", "Marie"])
    res = lm.run(root, quick=True, extra=False)
    s = res["summary"]
    for k in ("zlib", "unigram", "ngram_before", "ngram_after", "gpt_before", "gpt_after"):
        assert 0 < s[k] < 9, k
    assert s["ngram_after"] < s["unigram"]
    assert res["models"]["gpt_after"]["sample"].startswith(lm.PROMPT)
    mix = res["mixture"]  # token-by-token scoring agrees with each model's own evaluation
    assert abs(mix["check_gpt_alone"] - s["gpt_after"]) < 1e-3
    assert abs(mix["check_ngram_alone"] - s["ngram_after"]) < 1e-3
    assert s["mixed_after"] <= min(s["gpt_after"], s["ngram_after"]) + 0.05
    # a quick run is not a measurement: the family ignores it
    assert "language" not in family.scores({"suites": {"lm": res}})


def test_lower_bits_per_byte_is_progress_for_the_family():
    def rep(bpb):
        return {"suites": {"lm": {"split": "test", "quick": False, "bytes": {"test": 100},
                                  "summary": {"gpt_after": bpb}}}}
    assert family.compare(rep(2.0), rep(1.9))["ok"]
    assert family.compare(rep(1.9), rep(2.0))["regressions"] == ["language"]


def test_training_only_books_never_reach_the_scored_splits(tmp_path):
    root = str(tmp_path)
    for repo, number, _ in lm.BOOKS:
        _book(root, repo, number, ["Jean"])
    for repo, number, _ in lm.EXTRA_BOOKS:
        _book(root, repo, number, ["Zorglub"])
    base, more = lm.load(root), lm.load(root, extra=True)
    assert more["dev"] == base["dev"] and more["test"] == base["test"]
    assert len(more["train"]) == len(base["train"]) + 60 * len(lm.EXTRA_BOOKS)
    assert not any("Zorglub" in p for p in more["dev"] + more["test"])
