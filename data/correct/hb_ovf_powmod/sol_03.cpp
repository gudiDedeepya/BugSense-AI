#include <bits/stdc++.h>
using namespace std;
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
