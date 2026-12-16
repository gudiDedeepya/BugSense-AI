#include <bits/stdc++.h>
using namespace std;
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
