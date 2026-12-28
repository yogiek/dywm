"""
make_splits.py -- create (once) and print all split manifests: every domain x every seed (common.SEEDS),
60/20/20, stratified per class; HAM10000 grouped by lesion_id. Run this BEFORE any training and check:
  * every class has >= 1 image in val and test for every domain and seed
  * class sets are identical across the domains of each case

  python make_splits.py
"""
import common as C


def main():
    ok = True
    for case, doms in C.CASES.items():
        print(f"\n######## CASE {case} ########")
        cls_sets = {}
        for d in doms:
            for s in C.SEEDS:
                # creates splits/<domain>_s<seed>.json if missing, otherwise loads and verifies it
                man = C.get_split(d, s, verbose=True)
                cls_sets[d] = tuple(man["classes"])
                if s == C.SEEDS[0]:
                    grp = f" (grouped by {man['grouped_by']})" if man["grouped_by"] else ""
                    print(f"\n {d} [{C.DOMAINS[d]['name']}]{grp}")
                    print(f"   {'class':<14}{'train':>7}{'val':>7}{'test':>7}")
                    for c in man["classes"]:
                        n = [man["counts"][x].get(c, 0) for x in ("train", "val", "test")]
                        flag = "  <-- WARNING" if min(n[1:]) == 0 else ""
                        print(f"   {c:<14}{n[0]:>7}{n[1]:>7}{n[2]:>7}{flag}")
                for c in man["classes"]:
                    if man["counts"]["val"].get(c, 0) == 0 or man["counts"]["test"].get(c, 0) == 0:
                        ok = False
                        print(f"   [WARN] seed {s}: class {c} missing in val/test of {d}")
        if len(set(cls_sets.values())) != 1:
            ok = False
            print(f" [WARN] class sets differ across domains of {case}: {cls_sets}")
    print("\nAll splits OK." if ok else "\nSome warnings above -- please check.")


if __name__ == "__main__":
    main()
