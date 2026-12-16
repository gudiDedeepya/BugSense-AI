#include <bits/stdc++.h>
using namespace std;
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
