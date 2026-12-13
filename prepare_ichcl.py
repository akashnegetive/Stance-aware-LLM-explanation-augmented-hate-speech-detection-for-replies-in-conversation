"""Turn ICHCL (HASOC 2021 subtask 2: conversational hate speech in code-mixed Hindi-English) into parent -> reply pairs.

The official training zip is AES-encrypted; the password comes from HASOC (research use only, no sharing). It is read
from an environment variable (on Kaggle: the secret HASOC_PASSWORD), never from the command line, and the data is never
committed to this repository.

Each conversation is a tweet (post) with comments, and replies to comments; every tweet is labelled
HOF (hate / offensive / profane, including support for hate in the parent) or NONE.
Pairs:
  comment -> context = the post
  reply   -> context = the post and the comment it answers
  (posts have no parent and are skipped)
Labels: HOF -> 0 hate, NONE -> 1 neutral (ICHCL has no counter-speech class).
The official test labels are not public, so train / val / test are made from the official training data, split by
conversation (all pairs of one post stay in one split), about 70 / 15 / 15 of the pairs, fixed seed.

Output (same format as the Yu et al. data): <out_dir>/gold/{train,val,test}.jsonl with
  idx, label, context, target, level ("comment" / "reply"), conv_id, topic

Example (Kaggle):
  python prepare_ichcl.py --download --out_dir /kaggle/working/ichcl_data
"""

import argparse
import collections
import io
import json
import os
import random
import sys
import urllib.request

ZIP_URL = "https://raw.githubusercontent.com/hasocfire/hasocfire.github.io/master/hasoc/2021/files/ICHCL_train.zip"
LABELS = {"HOF": 0, "NONE": 1}


def read_zip(raw, password):
    try:
        import pyzipper
    except ImportError:
        sys.exit("pyzipper is needed for the AES-encrypted HASOC zip: pip install pyzipper")
    convs = {}
    with pyzipper.AESZipFile(io.BytesIO(raw)) as z:
        z.setpassword(password.encode())
        names = [n for n in z.namelist() if n.endswith(("data.json", "labels.json"))]
        if not names:
            sys.exit("no data.json / labels.json found in the zip")
        try:
            z.read(names[0])
        except RuntimeError as e:
            sys.exit(f"WRONG PASSWORD: the zip could not be opened ({e}). Check the HASOC_PASSWORD secret.")
        for n in names:
            parts = n.split("/")
            topic, conv = parts[-3], parts[-2]
            convs.setdefault(conv, {"topic": topic})[parts[-1]] = json.loads(z.read(n).decode("utf-8"))
    return convs


def make_pairs(conv_id, c):
    d, lab = c["data.json"], c["labels.json"]
    post = d["tweet"].strip()
    out = []
    for com in d.get("comments", []):
        out.append({"conv_id": conv_id, "topic": c["topic"], "level": "comment", "context": post,
                    "target": com["tweet"].strip(), "label": LABELS[lab[com["tweet_id"]]]})
        for rep in com.get("replies", []):
            out.append({"conv_id": conv_id, "topic": c["topic"], "level": "reply",
                        "context": f"{post}\n[reply to the comment:] {com['tweet'].strip()}",
                        "target": rep["tweet"].strip(), "label": LABELS[lab[rep["tweet_id"]]]})
    return out


def split(pairs_by_conv, seed, fractions=(0.70, 0.15, 0.15)):
    convs = sorted(pairs_by_conv)
    random.Random(seed).shuffle(convs)
    total = sum(len(v) for v in pairs_by_conv.values())
    splits, names, i, done = {"train": [], "val": [], "test": []}, ["train", "val", "test"], 0, 0
    goal = fractions[0] * total
    for conv in convs:
        if i < 2 and done >= goal:
            i += 1
            goal += fractions[i] * total
        splits[names[i]].extend(pairs_by_conv[conv])
        done += len(pairs_by_conv[conv])
    return splits


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zip", default="", help="path to ICHCL_train.zip (or use --download)")
    p.add_argument("--download", action="store_true", help=f"download the official zip from {ZIP_URL}")
    p.add_argument("--password_env", default="HASOC_PASSWORD", help="environment variable that holds the zip password")
    p.add_argument("--out_dir", default="data/ichcl/data")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    password = os.environ.get(args.password_env, "")
    if not password:
        sys.exit(f"set the zip password in the environment variable {args.password_env} (Kaggle: Add-ons -> Secrets)")
    if args.download:
        with urllib.request.urlopen(ZIP_URL, timeout=120) as r:
            raw = r.read()
    elif args.zip:
        raw = open(args.zip, "rb").read()
    else:
        sys.exit("give --zip or --download")

    convs = read_zip(raw, password)
    print(f"PASSWORD OK: {len(convs)} conversations read")
    by_conv = {cid: make_pairs(cid, c) for cid, c in convs.items() if "data.json" in c and "labels.json" in c}
    splits = split(by_conv, args.seed)

    os.makedirs(os.path.join(args.out_dir, "gold"), exist_ok=True)
    print("| split | conversations | pairs | hate (HOF) | neutral (NONE) | comments | replies |")
    print("|---|---|---|---|---|---|---|")
    for name, ps in splits.items():
        with open(os.path.join(args.out_dir, "gold", f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for i, x in enumerate(ps):
                f.write(json.dumps({"idx": i, **x}, ensure_ascii=False) + "\n")
        lab = collections.Counter(x["label"] for x in ps)
        lev = collections.Counter(x["level"] for x in ps)
        print(f"| {name} | {len({x['conv_id'] for x in ps})} | {len(ps)} | {lab[0]} | {lab[1]} | "
              f"{lev['comment']} | {lev['reply']} |")
    print("topics:", dict(collections.Counter(c["topic"] for c in convs.values())))


if __name__ == "__main__":
    main()
