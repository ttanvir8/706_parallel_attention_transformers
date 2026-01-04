import argparse
import time
import math
import random
import inspect
from dataclasses import dataclass
import sys, getopt
from os import getcwd, path
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.cpp_extension import load
from torch.profiler import profile, record_function, ProfilerActivity

NUM_THREADS=8
torch.set_num_threads(NUM_THREADS)

ispc_path = getcwd() + "/module_ispc.o"
if not path.exists(ispc_path): ispc_path = ""

print("\nCompiling code into a PyTorch module...\n\n")
mr = load(name="custom_module", sources=["module.cpp"],  extra_cflags=["-mavx", "-O3", "-fopenmp"], extra_ldflags=[ispc_path])
correctness_error_message = "\n-------------------------------------------\n YOUR ATTENTION PRODUCED INCORRECT RESULTS"

class CustomAttention(nn.Module):
    def __init__(self, Q,K,V, B, H, N, d, bc=256, br=256):
        super(nn.Module, self).__init__()
        self.Q=Q
        self.K=K
        self.V=V
        self.bc=bc
        self.br=br
        self.B=B
        self.H=H
        self.N=N
        self.d=d

    #part 1
    def myUnfusedAttention(self):
        with record_function("MANNUAL_PARALLEL - NAIVE ATTENTION"):
            temp = torch.zeros((self.N, self.N))
            out = mr.myNaiveAttention(self.Q, self.K, self.V, temp, self.B, self.H, self.N, self.d)
        return out

    #part 2
    def myUnfusedAttentionBlocked(self):
        with record_function("MANNUAL_PARALLEL - BLOCKED MATMUL + UNFUSED SOFTMAX"):
            temp = torch.zeros((self.N, self.N))
            out = mr.myUnfusedAttentionBlocked(self.Q, self.K, self.V, temp, self.B, self.H, self.N, self.d)
        return out 

    #part 3
    def myFusedAttention(self):
        with record_function("MANNUAL_PARALLEL - FUSED ATTENTION"):
            temp = torch.zeros((NUM_THREADS, self.N))
            out = mr.myFusedAttention(self.Q, self.K, self.V, temp, self.B, self.H, self.N, self.d)
        return out

    #part 4
    def myFlashAttention(self):
        d = self.d
        Qi = torch.zeros((self.br, self.d))
        Kj = torch.zeros((self.bc, self.d))
        Vj = torch.zeros((self.bc, self.d))
        Sij = torch.zeros((self.br, self.bc))
        Pij = torch.zeros((self.br, self.bc))
        PV = torch.zeros((self.br, d))
        Oi = torch.zeros((self.br, d))
        L = torch.zeros((self.N))
        Lnew = torch.zeros((self.br))
        Lij = torch.zeros((self.br))
        Li = torch.zeros((self.br))

        with record_function("MANNUAL_PARALLEL - FLASH ATTENTION"):
            out = mr.myFlashAttention(self.Q, self.K, self.V, Qi, Kj, Vj, Sij, Pij, PV, Oi, L, Li, Lij, Lnew, self.bc, self.br, self.B, self.H, self.N, self.d)
        return out

# generates dummy matrices
def createQKVSimple(N,d,B,H):
    Q = torch.empty(B,H,N,d)
    K = torch.empty(B,H,d,N)
    V = torch.empty(B,H,N,d)
    for b in range(B):
        for h in range(H):
            for i in range(N):
                for j in range(d):
                    Q[b][h][i][j] = 0.0002 * i + 0.0001 * j
                    K[b][h][j][i] = 0.0006 * i + 0.0003 * j
                    V[b][h][i][j] = 0.00015 * i + 0.0008 * j
    K=K.transpose(-2,-1)
    return Q,K,V

def badSoftmax(Q, K, V):
    QK = Q @ K.transpose(-2,-1)
    #compute softmax of QK^T
    QKSoftmax = F.softmax(QK, dim=3)
    QKV = QKSoftmax @ V   
    return QKV

def run_test_and_profile(func, func_name, timer_key):
    start = time.time()
    with profile(activities=[ProfilerActivity.CPU],
            profile_memory=True, record_shapes=True) as prof:
        result = func()
    end = time.time()
    exec_time = end - start
    
    print(f"\n----- {func_name.upper()} -----")
    print("Execution Time: ", exec_time)
    print(prof.key_averages().table(sort_by="cpu_memory_usage", row_limit=10))
    
    # Extract specific stats if needed
    r = prof.key_averages()
    for rr in r:
        if rr.key == timer_key:
            print(f"{timer_key} statistics:")
            print(f"cpu time: {rr.cpu_time / 1000.0}ms")
            print(f"mem usage: {rr.cpu_memory_usage} bytes")
            
    return result

def genericTest(N, d, B, H, test_name, my_manual_func_name, my_manual_timer_key):
    print(f"Running {test_name}\n")
    Q,K,V = createQKVSimple(N,d,B,H)
    
    # 1. Run PyTorch Baseline
    print("----- RUNNING PYTORCH BASELINE -----\n")
    def pytorch_run():
        with record_function("PYTORCH - BASELINE"):
            return badSoftmax(Q, K, V)
            
    pytorch_out = run_test_and_profile(pytorch_run, "PyTorch Baseline", "PYTORCH - BASELINE")
    
    # 2. Run my_manual Implementation
    print("\n----- RUNNING MANNUAL_PARALLEL IMPLEMENTATION -----\n")
    attentionModulemy_manual = CustomAttention(Q,K,V, B, H, N, d)
    
    # Get the my_manual function
    my_manual_func = getattr(attentionModulemy_manual, my_manual_func_name)
    
    my_manual_out = run_test_and_profile(my_manual_func, "my_manual Implementation", my_manual_timer_key)
    
    # 3. Verify Correctness
    is_correct = torch.allclose(pytorch_out, my_manual_out, atol=1e-4)
    print(f"\nCorrectness Check (my_manual == PyTorch): {is_correct}")
    if not is_correct:
        print(correctness_error_message)

def part0Test(N, d, B, H):
    print("Running part 0 test: Pytorch Matmul + Softmax")
    Q,K,V = createQKVSimple(N,d,B,H)
    print("----- RUNNING PYTORCH BASELINE -----\n")
    def pytorch_run():
        with record_function("PYTORCH - BASELINE"):
            return badSoftmax(Q, K, V)
    run_test_and_profile(pytorch_run, "PyTorch Baseline", "PYTORCH - BASELINE")

def part1Test(N, d, B, H):
    genericTest(N, d, B, H, "Part 1 Test: Naive Unfused Attention", "myUnfusedAttention", "MANNUAL_PARALLEL - NAIVE ATTENTION")

def part2Test(N, d, B, H):
    genericTest(N, d, B, H, "Part 2 Test: Unfused Attention with Blocked Matmul", "myUnfusedAttentionBlocked", "MANNUAL_PARALLEL - BLOCKED MATMUL + UNFUSED SOFTMAX")

def part3Test(N, d, B, H):
    genericTest(N, d, B, H, "Part 3 Test: Fused Attention", "myFusedAttention", "MANNUAL_PARALLEL - FUSED ATTENTION")

def part4Test(N, d, B, H, bc, br):
    print(f"Running Part 4 Test: Flash Attention (bc={bc}, br={br})\n")
    Q,K,V = createQKVSimple(N,d,B,H)
    
    # 1. Run PyTorch Baseline
    print("----- RUNNING PYTORCH BASELINE -----\n")
    def pytorch_run():
        with record_function("PYTORCH - BASELINE"):
            return badSoftmax(Q, K, V)
    pytorch_out = run_test_and_profile(pytorch_run, "PyTorch Baseline", "PYTORCH - BASELINE")
    
    # 2. Run my_manual Implementation
    print("\n----- RUNNING MANNUAL_PARALLEL IMPLEMENTATION -----\n")
    attentionModulemy_manual = CustomAttention(Q,K,V, B, H, N, d, bc, br)
    
    my_manual_out = run_test_and_profile(attentionModulemy_manual.myFlashAttention, "my_manual Implementation", "MANNUAL_PARALLEL - FLASH ATTENTION")
    
    # 3. Verify Correctness
    is_correct = torch.allclose(pytorch_out, my_manual_out, atol=1e-4)
    print(f"\nCorrectness Check (my_manual == PyTorch): {is_correct}")
    if not is_correct:
        print(correctness_error_message)

def compareAll(N, d, B, H, bc, br):
    print(f"Running All Comparisons (N={N}, d={d}, B={B}, H={H})\n")
    Q,K,V = createQKVSimple(N,d,B,H)
    
    results = []

    # Helper to run and time a function
    def run_and_time(func, name):
        start = time.time()
        func()
        end = time.time()
        return (end - start) * 1000 # to ms

    # 1. PyTorch Baseline
    print("Running PyTorch Baseline...")
    def pytorch_run():
        return badSoftmax(Q, K, V)
    
    # Warmup
    pytorch_run()
    
    # Timing
    t_pytorch = run_and_time(pytorch_run, "PyTorch")
    results.append({"name": "PyTorch Baseline", "time": t_pytorch, "speedup": 1.0})
    pytorch_out = pytorch_run()
    
    # Variable to store Naive time for relative speedup calculation
    t_naive = -1

    # 2. Part 1: Naive
    print("Running Part 1: Naive...")
    attentionModule = CustomAttention(Q,K,V, B, H, N, d, bc, br)
    
    # Warmup
    attentionModule.myUnfusedAttention()
    
    t_part1 = run_and_time(attentionModule.myUnfusedAttention, "Part 1")
    t_naive = t_part1
    out_part1 = attentionModule.myUnfusedAttention()
    is_correct_part1 = torch.allclose(pytorch_out, out_part1, atol=1e-4)
    results.append({"name": "Part 1: Naive", "time": t_part1, "speedup": t_pytorch/t_part1, "correct": is_correct_part1})

    # 3. Part 2: Blocked
    print("Running Part 2: Blocked...")
    # Warmup
    attentionModule.myUnfusedAttentionBlocked()
    
    t_part2 = run_and_time(attentionModule.myUnfusedAttentionBlocked, "Part 2")
    out_part2 = attentionModule.myUnfusedAttentionBlocked()
    is_correct_part2 = torch.allclose(pytorch_out, out_part2, atol=1e-4)
    results.append({"name": "Part 2: Blocked", "time": t_part2, "speedup": t_pytorch/t_part2, "correct": is_correct_part2})

    # 4. Part 3: Fused
    print("Running Part 3: Fused...")
    try:
        # Warmup
        attentionModule.myFusedAttention()
        
        t_part3 = run_and_time(attentionModule.myFusedAttention, "Part 3")
        out_part3 = attentionModule.myFusedAttention()
        is_correct_part3 = torch.allclose(pytorch_out, out_part3, atol=1e-4)
        results.append({"name": "Part 3: Fused", "time": t_part3, "speedup": t_pytorch/t_part3, "correct": is_correct_part3})
    except Exception as e:
         results.append({"name": "Part 3: Fused", "time": -1, "speedup": 0, "correct": False, "error": True})


    # 5. Part 4: Flash
    print("Running Part 4: Flash...")
    try:
        # Warmup
        attentionModule.myFlashAttention()
        
        t_part4 = run_and_time(attentionModule.myFlashAttention, "Part 4")
        out_part4 = attentionModule.myFlashAttention()
        is_correct_part4 = torch.allclose(pytorch_out, out_part4, atol=1e-4)
        results.append({"name": "Part 4: Flash", "time": t_part4, "speedup": t_pytorch/t_part4, "correct": is_correct_part4})
    except Exception as e:
        results.append({"name": "Part 4: Flash", "time": -1, "speedup": 0, "correct": False, "error": True})


    # Print Table
    print("\n" + "="*105)
    print(f"{'Implementation':<25} | {'Time (ms)':<15} | {'Speedup (PyTorch)':<20} | {'Speedup (Naive)':<20} | {'Correct':<10}")
    print("-" * 105)
    for res in results:
        time_str = f"{res['time']:.3f}" if res['time'] != -1 else "N/A"
        speedup_str = f"{res['speedup']:.2f}x" if res['time'] != -1 else "N/A"
        
        # Calculate Speedup vs Naive
        if res['time'] != -1 and t_naive != -1:
             speedup_naive = t_naive / res['time']
             speedup_naive_str = f"{speedup_naive:.2f}x"
        else:
             speedup_naive_str = "N/A"

        correct_str = str(res.get('correct', 'N/A'))
        if res.get('error'): correct_str = "Error"
        print(f"{res['name']:<25} | {time_str:<15} | {speedup_str:<20} | {speedup_naive_str:<20} | {correct_str:<10}")
    print("="*105 + "\n")

def main():

    d=32
    B=1
    H=4
    
    parser = argparse.ArgumentParser()
    parser.add_argument("testname", default="part0", help="name of test to run: part0, part1, part2, part3, part4, 4Daccess, all")
    parser.add_argument("-m", "--model", default="shakes128", help="name of model to use: shakes128, shakes1024, shakes2048, kayvon")
    parser.add_argument("--inference", action="store_true", default=False, help="run gpt inference")
    parser.add_argument("-bc",  default="256", help="Flash Attention Bc Size")
    parser.add_argument("-br", default="256", help="Flash Attention Br Size")
    parser.add_argument("-N", default="1024", help="Flash Attention Br Size")

    args = parser.parse_args()

    if args.model == "shakes128":
        N = 128
        model_filename = "out-shakespeare-char2048Good"
    elif args.model == "shakes256":
        N = 256
        model_filename = "out-shakespeare-char2048Good"
    elif args.model == "shakes1024":
        N = 1024
        model_filename = "out-shakespeare-char2048Good"
    elif args.model == "shakes2048":
        N = 2048
        model_filename = "out-shakespeare-char2048Good"
    else:
        print("Unknown model name: %s" % args.model)
        return
    
    if args.inference == False:
        N = int(args.N)
        if args.testname == "part0":
            part0Test(N, d, B, H)
        elif args.testname == "part1":
            part1Test(N, d, B, H)
        elif args.testname == "part2":
            part2Test(N, d, B, H)
        elif args.testname == "part3":
            part3Test(N, d, B, H)
        elif args.testname == "part4":
            part4Test(N, d, B, H, int(args.bc), int(args.br))
        elif args.testname == "4Daccess":
            accessTest(1, 2, 4, 4)
        elif args.testname == "all":
            for n in [128, 256, 512, 1024, 2048]:
                compareAll(n, d, B, H, int(args.bc), int(args.br))
        else:
            print("Unknown test name: %s" % args.testname)
    else:
        print("Running inference using dnn model %s" % (args.model))
        from sample import run_sample
        run_sample(N, model_filename, args.testname)

        
if __name__ == "__main__":
    main()
