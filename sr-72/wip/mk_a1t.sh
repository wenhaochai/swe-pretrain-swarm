# exp_a1t = exp_a1 + the 200-step in-run A/B (a1, g1, g1, a1) before the clock, 100 clocked steps, no smoke
set -e
cd /workspace
rm -rf exp_a1t && cp -r exp_a1 exp_a1t && rm -rf exp_a1t/__pycache__
sed -i 's/ap.add_argument("--ab_steps", type=int, default=30,/ap.add_argument("--ab_steps", type=int, default=200,/; s/ap.add_argument("--max_steps", type=int, default=0,/ap.add_argument("--max_steps", type=int, default=100,/; s/ap.add_argument("--a1_bench", type=int, default=1,/ap.add_argument("--a1_bench", type=int, default=0,/' exp_a1t/train.py
grep -n 'default=200,\|"--max_steps", type=int, default=100\|"--a1_bench", type=int, default=0' exp_a1t/train.py
echo '{"test_time_adaptation": false}' > exp_a1t/budget.json
