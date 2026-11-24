"""predictor_long.py 와 같다. --extra_train 규칙에 evenlt<N> 을 더했다: 번호가 짝수이고 N 보다 작은 episode 를 학습에 넣는다.
예: smaller:evenlt8 = smaller_episode_00000, 00002, 00004, 00006 (4개). smaller:evenlt2 = smaller_episode_00000 (1개).

usage (cwd = 레포 루트, env sourced): python <this> <predictor_long.py 와 같은 인자>
"""
import os, re, sys

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "repro", "colab"))
import predictor_long as PL


def pick(names, rules):
    """predictor_long.pick 과 같고 evenlt<N> 규칙만 더했다"""
    train, held = [], {}
    for i, n in enumerate(names):
        g = n.split("_episode")[0] if "_episode" in n and not n.startswith("episode") else "all"
        num = int(re.search(r"(\d+)", n.split("episode")[-1]).group(1))
        rule = rules.get(g, "none")
        use = rule == "all" or (rule == "even" and num % 2 == 0) or (rule == "odd" and num % 2 == 1)
        if rule.startswith("mod"):  # e.g. mod4=0.1: number % 4 in {0, 1}
            m, rs = rule[3:].split("=")
            use = num % int(m) in {int(r) for r in rs.split(".")}
        if rule.startswith("evenlt"):  # e.g. evenlt8: even numbers below 8
            use = num % 2 == 0 and num < int(rule[6:])
        if use:
            train.append(i)
        else:
            held.setdefault(g, []).append(i)
    return train, held


PL.pick = pick

if __name__ == "__main__":
    PL.main()
