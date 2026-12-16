#include <bits/stdc++.h>
using namespace std;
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
