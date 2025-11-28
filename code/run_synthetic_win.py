import os

# Synthetic 실험용 파라미터 조합
drop_list = [0, 0.5, 0.9]           # straggler 비율
mu_list = [0, 1]                    # FedProx μ=0 → FedAvg, μ>0 → FedProx
rounds = 200

# 출력 폴더
log_dir = "synthetic_results"
os.makedirs(log_dir, exist_ok=True)

def run_cmd(cmd, filename):
    print(f"\n[RUN] {filename}")
    with open(os.path.join(log_dir, filename), "w") as f:
        p = os.popen(cmd)
        out = p.read()
        print(out)
        f.write(out)

# FedAvg(mu=0) + FedProx(mu>0)
for drop in drop_list:
    # FedAvg (mu=0)
    cmd_fedavg = f"python fedprox_all.py --dataset synthetic --mu 0 --drop_percent {drop} --rounds {rounds}"
    run_cmd(cmd_fedavg, f"fedavg_drop{drop}.txt")

    # FedProx (mu=1)
    cmd_fedprox = f"python fedprox_all.py --dataset synthetic --mu 1 --drop_percent {drop} --rounds {rounds}"
    run_cmd(cmd_fedprox, f"fedprox_drop{drop}_mu1.txt")

print("\n=== Synthetic 모든 실험 완료 ===")
