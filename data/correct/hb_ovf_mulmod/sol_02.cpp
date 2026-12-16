#include <bits/stdc++.h>
using namespace std;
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
