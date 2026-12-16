#include <bits/stdc++.h>
using namespace std;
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
