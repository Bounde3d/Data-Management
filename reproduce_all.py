#!/usr/bin/env python3
import os
import sys
import subprocess
import argparse
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def run_step(step_name, command):
    print("\n=========================================================")
    print(f" EXECUTION STEP: {step_name}")
    print(f" Command: {' '.join(command)}")
    print("=========================================================")
    t0 = time.time()
    res = subprocess.run(command, cwd=SCRIPT_DIR)
    elapsed = time.time() - t0
    if res.returncode != 0:
        print(f"[ERROR] Step '{step_name}' failed with return code {res.returncode}")
        sys.exit(res.returncode)
    print(f"[SUCCESS] Step '{step_name}' finished in {elapsed:.2f} seconds.")

def main():
    parser = argparse.ArgumentParser(description="Master Reproduction Script")
    parser.add_argument("--tag", type=str, default="v1.0-final", help="Git release tag")
    args = parser.parse_args()
    
    print("=========================================================================")
    print(f"   STARTING MASTER REPRODUCIBILITY SUITE FOR MAC5043 CASE STUDY REPORT   ")
    print(f"   Repository Tag: {args.tag} | Target Entity: MTPSA                       ")
    print("=========================================================================")
    
    python_bin = sys.executable
    
    run_step("1. Ingestion & HMAC SHA-256 Pseudonymisation", [python_bin, os.path.join(SCRIPT_DIR, "scripts", "01_pseudonymize_etl.py")])
    run_step("2. Visual Anonymisation Pipeline (body_pixel_s8)", [python_bin, os.path.join(SCRIPT_DIR, "scripts", "02_anonymize_eval.py"), "--config", "body_pixel_s8"])
    run_step("3. Re-ID Evaluation & Empirical Leakage Benchmark", [python_bin, os.path.join(SCRIPT_DIR, "scripts", "03_eval_reid.py"), "--model", "osnet_x1_0"])
    run_step("4. Throughput, Latency & Memory Profiling", [python_bin, os.path.join(SCRIPT_DIR, "scripts", "04_bench_latency.py"), "--queries", "1000"])
    run_step("5. Automated Statutory Compliance Verification", [python_bin, os.path.join(SCRIPT_DIR, "scripts", "05_verify_legal.py"), "--all-tests"])
    
    print("\n=========================================================================")
    print(" [ALL REPRODUCIBILITY STEPS COMPLETED SUCCESSFULLY]                      ")
    print(" All tables, quantitative metrics, and legal compliance logs regenerated.")
    print("=========================================================================\n")

if __name__ == "__main__":
    main()
