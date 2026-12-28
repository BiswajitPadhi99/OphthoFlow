import os
import pandas as pd
import paths

def main():
    df = pd.read_csv(paths.MASTER_CSV)
    os.makedirs(paths.DATA_DIR, exist_ok=True)
    counts = {}
    for split, out in (("train", paths.TRAIN_CSV), ("val", paths.VAL_CSV), ("test", paths.TEST_CSV)):
        sub = df[df["split"] == split].reset_index(drop=True)
        sub.to_csv(out, index=False)
        counts[split] = len(sub)
    dropped = int((~df["split"].isin(["train", "val", "test"])).sum())
    print(f"train={counts['train']} val={counts['val']} test={counts['test']} dropped={dropped}")

if __name__ == "__main__":
    main()
