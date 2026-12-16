#include <bits/stdc++.h>
using namespace std;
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
