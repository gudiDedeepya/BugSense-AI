"""Create deterministic hand-built tests and three C++ solutions per problem."""

from __future__ import annotations

import json
import random
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CORRECT = ROOT / "data" / "correct"
TESTS = ROOT / "data" / "tests"
INPUTS = TESTS / "handbuilt_inputs"
SEED = 20261215


SOLUTIONS = {
    "hb_ovf_sum_big": (
        r"""
int main() {
  int n;
  cin >> n;
  vector<long long> a(n);
  for (int i = 0; i < n; ++i) cin >> a[i];
  long long sum = 0;
  for (int i = 0; i < n; ++i) sum += a[i];
  cout << sum << '\n';
}
""",
        r"""
int main() {
  int n;
  cin >> n;
  static long long values[100005];
  int i = 0;
  while (i < n) cin >> values[i++];
  long long answer = 0;
  i = 0;
  while (i < n) answer += values[i++];
  cout << answer << '\n';
}
""",
        r"""
int main() {
  int n;
  cin >> n;
  long long answer = 0, value;
  for (int i = 0; i < n; ++i) {
    cin >> value;
    answer += value;
  }
  cout << answer << '\n';
}
""",
    ),
    "hb_ovf_sum_squares": (
        r"""
int main() {
  int n;
  cin >> n;
  vector<long long> values(n);
  for (int i = 0; i < n; ++i) cin >> values[i];
  long long answer = 0;
  for (int i = 0; i < n; ++i) answer += values[i] * values[i];
  cout << answer << '\n';
}
""",
        r"""
long long square(long long value) { return value * value; }
int main() {
  int n;
  cin >> n;
  long long answer = 0, value;
  while (n--) {
    cin >> value;
    answer += square(value);
  }
  cout << answer << '\n';
}
""",
        r"""
int main() {
  int n;
  cin >> n;
  vector<long long> a(n);
  int i = 0;
  while (i < n) cin >> a[i++];
  long long total = 0;
  for (long long value : a) total += value * value;
  cout << total << '\n';
}
""",
    ),
    "hb_ovf_mulmod": (
        r"""
int main() {
  int t;
  cin >> t;
  while (t--) {
    long long a, b, m;
    cin >> a >> b >> m;
    cout << (a * b) % m << '\n';
  }
}
""",
        r"""
long long multiply_mod(long long a, long long b, long long mod) {
  return (a * b) % mod;
}
int main() {
  int t;
  cin >> t;
  for (int i = 0; i < t; ++i) {
    long long x, y, mod;
    cin >> x >> y >> mod;
    cout << multiply_mod(x, y, mod) << '\n';
  }
}
""",
        r"""
int main() {
  int t;
  cin >> t;
  while (t > 0) {
    --t;
    long long a, b, m;
    cin >> a >> b >> m;
    long long product = a * b;
    cout << product % m << '\n';
  }
}
""",
    ),
    "hb_ovf_triangular": (
        r"""
int main() {
  int t;
  cin >> t;
  while (t--) {
    long long n;
    cin >> n;
    cout << n * (n + 1) / 2 << '\n';
  }
}
""",
        r"""
long long triangular(long long n) {
  if (n % 2 == 0) return (n / 2) * (n + 1);
  return n * ((n + 1) / 2);
}
int main() {
  int t;
  cin >> t;
  for (int i = 0; i < t; ++i) {
    long long n;
    cin >> n;
    cout << triangular(n) << '\n';
  }
}
""",
        r"""
int main() {
  int t;
  cin >> t;
  while (t > 0) {
    --t;
    long long n;
    cin >> n;
    long long result = n * (n + 1) / 2;
    cout << result << '\n';
  }
}
""",
    ),
    "hb_ovf_total_area": (
        r"""
int main() {
  int n;
  cin >> n;
  vector<pair<long long, long long>> rectangles(n);
  for (int i = 0; i < n; ++i) cin >> rectangles[i].first >> rectangles[i].second;
  long long total = 0;
  for (int i = 0; i < n; ++i) total += rectangles[i].first * rectangles[i].second;
  cout << total << '\n';
}
""",
        r"""
long long area(long long width, long long height) { return width * height; }
int main() {
  int n;
  cin >> n;
  long long total = 0;
  while (n--) {
    long long w, h;
    cin >> w >> h;
    total += area(w, h);
  }
  cout << total << '\n';
}
""",
        r"""
int main() {
  int n;
  cin >> n;
  long long answer = 0, w, h;
  for (int i = 0; i < n; ++i) {
    cin >> w >> h;
    answer += w * h;
  }
  cout << answer << '\n';
}
""",
    ),
    "hb_ovf_powmod": (
        r"""
long long power_mod(long long base, long long exponent, long long mod) {
  long long result = 1 % mod;
  base %= mod;
  while (exponent > 0) {
    if (exponent & 1LL) result = result * base % mod;
    base = base * base % mod;
    exponent >>= 1;
  }
  return result;
}
int main() {
  int t;
  cin >> t;
  while (t--) {
    long long base, exponent, mod;
    cin >> base >> exponent >> mod;
    cout << power_mod(base, exponent, mod) << '\n';
  }
}
""",
        r"""
int main() {
  int t;
  cin >> t;
  for (int i = 0; i < t; ++i) {
    long long base, exponent, mod;
    cin >> base >> exponent >> mod;
    long long answer = 1 % mod;
    for (long long e = exponent; e > 0; e /= 2) {
      if (e % 2) answer = answer * base % mod;
      base = base * base % mod;
    }
    cout << answer << '\n';
  }
}
""",
        r"""
long long mod_pow(long long b, long long e, long long m) {
  long long out = 1 % m;
  for (; e; e >>= 1, b = b * b % m)
    if (e & 1LL) out = out * b % m;
  return out;
}
int main() {
  int t;
  cin >> t;
  while (t > 0) {
    --t;
    long long b, e, m;
    cin >> b >> e >> m;
    cout << mod_pow(b, e, m) << '\n';
  }
}
""",
    ),
    "hb_ovf_dot_product": (
        r"""
int main() {
  int n;
  cin >> n;
  vector<long long> a(n), b(n);
  for (int i = 0; i < n; ++i) cin >> a[i];
  for (int i = 0; i < n; ++i) cin >> b[i];
  long long dot = 0;
  for (int i = 0; i < n; ++i) dot += a[i] * b[i];
  cout << dot << '\n';
}
""",
        r"""
int main() {
  int n;
  cin >> n;
  static long long left[100005], right[100005];
  for (int i = 0; i < n; ++i) cin >> left[i];
  int j = 0;
  while (j < n) cin >> right[j++];
  long long result = 0;
  for (int i = n - 1; i >= 0; --i) result += left[i] * right[i];
  cout << result << '\n';
}
""",
        r"""
int main() {
  int n;
  cin >> n;
  long long answer = 0;
  vector<long long> first(n);
  for (long long &value : first) cin >> value;
  for (int i = 0; i < n; ++i) {
    long long value;
    cin >> value;
    answer += first[i] * value;
  }
  cout << answer << '\n';
}
""",
    ),
    "hb_ovf_max_pair_sum": (
        r"""
int main() {
  int n;
  cin >> n;
  vector<long long> a(n);
  for (int i = 0; i < n; ++i) cin >> a[i];
  sort(a.begin(), a.end(), greater<long long>());
  cout << a[0] + a[1] << '\n';
}
""",
        r"""
int main() {
  int n;
  cin >> n;
  long long largest = LLONG_MIN, second = LLONG_MIN;
  while (n--) {
    long long value;
    cin >> value;
    if (value >= largest) {
      second = largest;
      largest = value;
    } else if (value > second) {
      second = value;
    }
  }
  cout << largest + second << '\n';
}
""",
        r"""
int main() {
  int n;
  cin >> n;
  priority_queue<long long> top;
  for (int i = 0; i < n; ++i) {
    long long value;
    cin >> value;
    top.push(value);
  }
  long long first = top.top();
  top.pop();
  cout << first + top.top() << '\n';
}
""",
    ),
    "hb_rst_count_positive": (
        r"""
int main() {
  int t;
  cin >> t;
  long long count = 0;
  while (t--) {
    count = 0;
    int n;
    cin >> n;
    for (int i = 0; i < n; ++i) {
      int x;
      cin >> x;
      if (x > 0) ++count;
    }
    cout << count << '\n';
  }
}
""",
        r"""
long long positives = -1;
int main() {
  int t;
  cin >> t;
  while (t > 0) {
    --t;
    positives = 0;
    int n;
    cin >> n;
    int i = 0, value;
    while (i++ < n) {
      cin >> value;
      if (value > 0) positives++;
    }
    cout << positives << '\n';
  }
}
""",
        r"""
int main() {
  int t;
  cin >> t;
  long long answer = 0;
  for (int tc = 0; tc < t; ++tc) {
    answer = 0;
    int n;
    cin >> n;
    vector<int> values(n);
    for (int &value : values) cin >> value;
    for (int value : values) answer += value > 0;
    cout << answer << '\n';
  }
}
""",
    ),
    "hb_rst_max_value": (
        r"""
int main() {
  int t;
  cin >> t;
  long long best = LLONG_MIN;
  while (t--) {
    best = LLONG_MIN;
    int n;
    cin >> n;
    for (int i = 0; i < n; ++i) {
      long long x;
      cin >> x;
      if (x > best) best = x;
    }
    cout << best << '\n';
  }
}
""",
        r"""
long long maximum_value;
int main() {
  int tests;
  cin >> tests;
  while (tests--) {
    maximum_value = numeric_limits<long long>::lowest();
    int length;
    cin >> length;
    int index = 0;
    while (index < length) {
      long long value;
      cin >> value;
      maximum_value = max(maximum_value, value);
      ++index;
    }
    cout << maximum_value << '\n';
  }
}
""",
        r"""
long long get_maximum(const vector<long long> &values) {
  long long answer = LLONG_MIN;
  for (size_t i = 0; i < values.size(); ++i)
    if (values[i] > answer) answer = values[i];
  return answer;
}
int main() {
  int t;
  cin >> t;
  long long best = 0;
  while (t > 0) {
    --t;
    best = LLONG_MIN;
    int n;
    cin >> n;
    vector<long long> data(n);
    for (long long &x : data) cin >> x;
    best = get_maximum(data);
    cout << best << '\n';
  }
}
""",
    ),
    "hb_rst_distinct_count": (
        r"""
int main() {
  int t;
  cin >> t;
  vector<int> frequency(1001, 0);
  while (t--) {
    fill(frequency.begin(), frequency.end(), 0);
    int n;
    cin >> n;
    for (int i = 0; i < n; ++i) {
      int x;
      cin >> x;
      ++frequency[x];
    }
    int distinct = 0;
    for (int value = 1; value <= 1000; ++value)
      if (frequency[value] > 0) ++distinct;
    cout << distinct << '\n';
  }
}
""",
        r"""
static int frequency[1001];
int main() {
  int t;
  cin >> t;
  while (t > 0) {
    --t;
    memset(frequency, 0, sizeof(frequency));
    int n, distinct = 0;
    cin >> n;
    for (int i = 0; i < n; ++i) {
      int value;
      cin >> value;
      if (frequency[value]++ == 0) ++distinct;
    }
    cout << distinct << '\n';
  }
}
""",
        r"""
int main() {
  int t;
  cin >> t;
  vector<int> freq(1001);
  for (int tc = 0; tc < t; ++tc) {
    fill(freq.begin(), freq.end(), 0);
    int n;
    cin >> n;
    int seen = 0;
    while (n--) {
      int x;
      cin >> x;
      if (freq[x] == 0) ++seen;
      ++freq[x];
    }
    cout << seen << '\n';
  }
}
""",
    ),
    "hb_rst_even_collect": (
        r"""
int main() {
  int t;
  cin >> t;
  vector<int> even;
  long long sum = 0;
  while (t--) {
    even.clear();
    sum = 0;
    int n;
    cin >> n;
    for (int i = 0; i < n; ++i) {
      int x;
      cin >> x;
      if (x % 2 == 0) even.push_back(x);
    }
    for (int x : even) sum += x;
    cout << sum << ' ' << even.size() << '\n';
  }
}
""",
        r"""
int main() {
  int t;
  cin >> t;
  vector<long long> collected;
  long long total = 0;
  while (t > 0) {
    --t;
    collected.clear();
    total = 0;
    int n;
    cin >> n;
    while (n--) {
      long long value;
      cin >> value;
      if (value % 2 == 0) collected.push_back(value);
    }
    for (size_t i = 0; i < collected.size(); ++i) total += collected[i];
    cout << total << ' ' << collected.size() << '\n';
  }
}
""",
        r"""
int main() {
  int t;
  cin >> t;
  long long sum = 123;
  vector<int> evens;
  for (int tc = 0; tc < t; ++tc) {
    sum = 0;
    evens.clear();
    int n;
    cin >> n;
    vector<int> data(n);
    for (int &x : data) cin >> x;
    for (int x : data)
      if ((x & 1) == 0) {
        evens.push_back(x);
        sum += x;
      }
    cout << sum << ' ' << evens.size() << '\n';
  }
}
""",
    ),
    "hb_rst_array_sum": (
        r"""
int main() {
  int t;
  cin >> t;
  long long sum = 0;
  while (t--) {
    sum = 0;
    int n;
    cin >> n;
    for (int i = 0; i < n; ++i) {
      long long x;
      cin >> x;
      sum += x;
    }
    cout << sum << '\n';
  }
}
""",
        r"""
long long total;
int main() {
  int tests;
  cin >> tests;
  while (tests > 0) {
    --tests;
    total = 0;
    int n, index = 0;
    cin >> n;
    while (index < n) {
      long long value;
      cin >> value;
      total += value;
      ++index;
    }
    cout << total << '\n';
  }
}
""",
        r"""
int main() {
  int t;
  cin >> t;
  long long running = -999;
  for (int test = 0; test < t; ++test) {
    running = 0;
    int n;
    cin >> n;
    vector<long long> numbers(n);
    for (long long &number : numbers) cin >> number;
    for (size_t i = 0; i < numbers.size(); ++i) running += numbers[i];
    cout << running << '\n';
  }
}
""",
    ),
    "hb_rst_is_sorted": (
        r"""
int main() {
  int t;
  cin >> t;
  bool sorted = true;
  while (t--) {
    sorted = true;
    int n, previous, current;
    cin >> n >> previous;
    for (int i = 1; i < n; ++i) {
      cin >> current;
      if (current < previous) sorted = false;
      previous = current;
    }
    cout << (sorted ? "YES" : "NO") << '\n';
  }
}
""",
        r"""
bool nondecreasing;
int main() {
  int t;
  cin >> t;
  while (t > 0) {
    --t;
    nondecreasing = true;
    int n;
    cin >> n;
    vector<int> values(n);
    for (int &x : values) cin >> x;
    for (int i = 1; i < n; ++i)
      if (values[i - 1] > values[i]) nondecreasing = false;
    cout << (nondecreasing ? "YES\n" : "NO\n");
  }
}
""",
        r"""
int main() {
  int tests;
  cin >> tests;
  bool good = false;
  while (tests--) {
    good = true;
    int n, last;
    cin >> n >> last;
    int position = 1;
    while (position < n) {
      int value;
      cin >> value;
      good = good && (last <= value);
      last = value;
      ++position;
    }
    if (good) cout << "YES\n";
    else cout << "NO\n";
  }
}
""",
    ),
    "hb_rst_longest_run": (
        r"""
int main() {
  int t;
  cin >> t;
  int best = 0, current = 0, previous = 0;
  while (t--) {
    best = 0;
    current = 0;
    int n;
    cin >> n;
    for (int i = 0; i < n; ++i) {
      int value;
      cin >> value;
      if (i == 0 || value != previous) current = 1;
      else ++current;
      previous = value;
      if (current > best) best = current;
    }
    cout << best << '\n';
  }
}
""",
        r"""
int main() {
  int t;
  cin >> t;
  int longest = 0, run = 0, prior = 0;
  while (t > 0) {
    --t;
    longest = 0;
    run = 0;
    int n;
    cin >> n;
    vector<int> a(n);
    for (int &x : a) cin >> x;
    for (int i = 0; i < n; ++i) {
      if (i == 0 || a[i] != prior) run = 1;
      else ++run;
      prior = a[i];
      longest = max(longest, run);
    }
    cout << longest << '\n';
  }
}
""",
        r"""
int main() {
  int t;
  cin >> t;
  int best = -1, length = -1, last = 0;
  for (int tc = 0; tc < t; ++tc) {
    best = 0;
    length = 0;
    int n;
    cin >> n;
    int i = 0;
    while (i < n) {
      int x;
      cin >> x;
      if (i == 0 || x != last) length = 1;
      else length++;
      last = x;
      if (length > best) best = length;
      ++i;
    }
    cout << best << '\n';
  }
}
""",
    ),
    "hb_rst_mode_count": (
        r"""
int main() {
  int t;
  cin >> t;
  vector<int> frequency(1001, 0);
  int best = 0;
  while (t--) {
    fill(frequency.begin(), frequency.end(), 0);
    best = 0;
    int n;
    cin >> n;
    for (int i = 0; i < n; ++i) {
      int x;
      cin >> x;
      ++frequency[x];
      if (frequency[x] > best) best = frequency[x];
    }
    cout << best << '\n';
  }
}
""",
        r"""
static int counts[1001];
int main() {
  int t;
  cin >> t;
  while (t > 0) {
    --t;
    memset(counts, 0, sizeof(counts));
    int n, most = 0;
    cin >> n;
    while (n--) {
      int value;
      cin >> value;
      ++counts[value];
    }
    for (int value = 1; value <= 1000; ++value)
      most = max(most, counts[value]);
    cout << most << '\n';
  }
}
""",
        r"""
int main() {
  int t;
  cin >> t;
  vector<int> freq(1001);
  int answer = 0;
  for (int tc = 0; tc < t; ++tc) {
    fill(freq.begin(), freq.end(), 0);
    answer = 0;
    int n;
    cin >> n;
    for (int i = 0; i < n; ++i) {
      int x;
      cin >> x;
      answer = max(answer, ++freq[x]);
    }
    cout << answer << '\n';
  }
}
""",
    ),
}


def source_file(body: str) -> str:
    """Wrap a standalone solution body with common C++ headers."""
    return "#include <bits/stdc++.h>\nusing namespace std;\n" + body.strip() + "\n"


def input_for(name: str, cases: list[list[int]]) -> str:
    """Format arrays as a multi-case input."""
    lines = [str(len(cases))]
    for values in cases:
        lines.append(str(len(values)))
        lines.append(" ".join(map(str, values)))
    return "\n".join(lines) + "\n"


def make_overflow_inputs(name: str, rng: random.Random) -> list[str]:
    """Build twelve inputs, with eight large-arithmetic cases."""
    inputs: list[str] = []
    for index in range(12):
        large = index < 8
        if name == "hb_ovf_sum_big":
            values = [1_000_000_000] * (3 + index % 8) if large else [rng.randint(0, 100)]
            data = f"{len(values)}\n" + " ".join(map(str, values)) + "\n"
        elif name == "hb_ovf_sum_squares":
            values = [1_000_000] * (4 + index % 5) if large else [rng.randint(0, 20)]
            data = f"{len(values)}\n" + " ".join(map(str, values)) + "\n"
        elif name == "hb_ovf_mulmod":
            triples = (
                [(1_000_000_000, 999_999_937, 1_000_000_007)] * 3
                if large
                else [(rng.randint(0, 50), rng.randint(0, 50), rng.randint(1, 97))]
            )
            data = f"{len(triples)}\n" + "".join(f"{a} {b} {m}\n" for a, b, m in triples)
        elif name == "hb_ovf_triangular":
            values = [1_000_000_000, 999_999_999, 987_654_321] if large else [rng.randint(0, 50)]
            data = f"{len(values)}\n" + "\n".join(map(str, values)) + "\n"
        elif name == "hb_ovf_total_area":
            rectangles = [(1_000_000_000, 1_000_000_000)] * (3 if large else 1)
            data = f"{len(rectangles)}\n" + "".join(f"{w} {h}\n" for w, h in rectangles)
        elif name == "hb_ovf_powmod":
            triples = (
                [(1_000_000_000, 1_000_000_000, 1_000_000_007)] * 3
                if large
                else [(rng.randint(0, 20), rng.randint(0, 20), rng.randint(1, 97))]
            )
            data = f"{len(triples)}\n" + "".join(f"{b} {e} {m}\n" for b, e, m in triples)
        elif name == "hb_ovf_dot_product":
            length = 4 if large else 1
            left = [1_000_000] * length if large else [rng.randint(0, 20)]
            right = [999_999] * length if large else [rng.randint(0, 20)]
            data = f"{length}\n" + " ".join(map(str, left)) + "\n" + " ".join(map(str, right)) + "\n"
        elif name == "hb_ovf_max_pair_sum":
            values = [2_000_000_000, 1_999_999_999, 1] if large else [2, 1]
            data = f"{len(values)}\n" + " ".join(map(str, values)) + "\n"
        else:
            raise ValueError(f"Unknown overflow problem: {name}")
        inputs.append(data)
    return inputs


def make_reset_inputs(name: str, rng: random.Random) -> list[str]:
    """Build twelve multi-case inputs whose adjacent cases expose stale state."""
    patterns = {
        "hb_rst_count_positive": [[8, 7, 6, 5, 4, 3], [-1, -2, -3], [0, 1, 0, -1]],
        "hb_rst_max_value": [[1_000_000_000] * 5, [-9, -8, -7], [-100, -1]],
        "hb_rst_distinct_count": [list(range(1, 11)), [7, 7, 7, 7], [1, 2, 1, 2]],
        "hb_rst_even_collect": [[2, 4, 6, 8, 10], [1, 3, 5, 7], [-2, 0, 5]],
        "hb_rst_array_sum": [[1_000_000_000] * 4, [-1, -2], [0, 0, 0]],
        "hb_rst_is_sorted": [[3, 1, 2, 4], [1, 2, 3, 4], [9, 8]],
        "hb_rst_longest_run": [[5] * 12, list(range(10, 18)), [2, 2, 3, 3, 3]],
        "hb_rst_mode_count": [[1] * 9 + [2, 3], list(range(1, 9)), [4, 4, 5, 5, 5]],
    }
    values = patterns[name]
    inputs = []
    for case_number in range(12):
        cases = []
        for offset in range(6):
            seq = list(values[(case_number + offset) % len(values)])
            if case_number % 3 == 1 and offset >= 2:
                extra = rng.randint(1, 1000) if name in {
                    "hb_rst_distinct_count",
                    "hb_rst_mode_count",
                } else rng.randint(-5, 5)
                seq.append(extra)
            cases.append(seq)
        inputs.append(input_for(name, cases))
    return inputs


def compile_solution(source: str, executable: Path, source_path: Path) -> str:
    """Compile one solution and return compiler warnings, if any."""
    source_path.write_text(source, encoding="utf-8")
    result = subprocess.run(
        ["g++", "-O2", "-std=c++17", "-Wall", "-Wextra", str(source_path), "-o", str(executable)],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise RuntimeError(f"Compilation failed for {source_path.name}:\n{result.stderr}")
    return result.stderr.strip()


def run_solution(executable: Path, test_input: str, problem: str) -> str:
    """Run a newly compiled solution on a generated input."""
    result = subprocess.run(
        [str(executable)],
        input=test_input,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            f"{problem} exited with {result.returncode}:\n{result.stderr}\nInput:\n{test_input}"
        )
    return result.stdout


def ensure_new_paths(problems: list[str]) -> None:
    """Refuse to overwrite any existing hand-built output."""
    targets = []
    for problem in problems:
        targets.extend(CORRECT / problem / f"sol_{index:02}.cpp" for index in range(1, 4))
        targets.append(TESTS / f"{problem}.json")
        targets.extend(INPUTS / problem / f"input_{index:02}.txt" for index in range(1, 13))
    existing = [path for path in targets if path.exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite existing files:\n" + "\n".join(map(str, existing)))


def main() -> None:
    rng = random.Random(SEED)
    problems = list(SOLUTIONS)
    ensure_new_paths(problems)

    tests_by_problem: dict[str, list[str]] = {}
    for problem in problems:
        if problem.startswith("hb_ovf_"):
            tests_by_problem[problem] = make_overflow_inputs(problem, rng)
        else:
            tests_by_problem[problem] = make_reset_inputs(problem, rng)

    warnings: list[tuple[str, str]] = []
    with tempfile.TemporaryDirectory(prefix="handbuilt-") as temporary:
        temp = Path(temporary)
        binaries: dict[str, list[Path]] = {}
        for problem, bodies in SOLUTIONS.items():
            binaries[problem] = []
            for index, body in enumerate(bodies, start=1):
                exe = temp / f"{problem}_{index}.exe"
                warning = compile_solution(source_file(body), exe, temp / f"{problem}_{index}.cpp")
                if warning:
                    warnings.append((f"{problem}/sol_{index:02}.cpp", warning))
                binaries[problem].append(exe)

        json_data: dict[str, list[dict[str, str]]] = {}
        for problem, test_inputs in tests_by_problem.items():
            entries = []
            for test_input in test_inputs:
                if len(test_input.encode("utf-8")) >= 20 * 1024:
                    raise ValueError(f"Input for {problem} exceeds 20 KB")
                expected = run_solution(binaries[problem][0], test_input, problem)
                for exe in binaries[problem][1:]:
                    actual = run_solution(exe, test_input, problem)
                    if actual != expected:
                        raise AssertionError(
                            f"Solutions disagree for {problem}.\nInput:\n{test_input}"
                            f"\nExpected:\n{expected!r}\nActual:\n{actual!r}"
                        )
                entries.append({"input": test_input, "output": expected})
            json_data[problem] = entries

    for problem, bodies in SOLUTIONS.items():
        solution_dir = CORRECT / problem
        solution_dir.mkdir(parents=True, exist_ok=True)
        for index, body in enumerate(bodies, start=1):
            (solution_dir / f"sol_{index:02}.cpp").write_text(source_file(body), encoding="utf-8")
        input_dir = INPUTS / problem
        input_dir.mkdir(parents=True, exist_ok=True)
        for index, test_input in enumerate(tests_by_problem[problem], start=1):
            (input_dir / f"input_{index:02}.txt").write_text(test_input, encoding="utf-8")
        (TESTS / f"{problem}.json").write_text(
            json.dumps(json_data[problem], indent=2) + "\n", encoding="utf-8"
        )

    print("Problem | Solutions | Tests written | Agreement")
    print("--------|-----------|---------------|----------")
    for problem in problems:
        print(f"{problem} | 3 | 12 | all 3 agree on all tests")
    if warnings:
        print("\nCompiler warnings:")
        for filename, warning in warnings:
            print(f"{filename}:\n{warning}")
    else:
        print("\nCompiler warnings: none")


if __name__ == "__main__":
    main()
