#include <bits/stdc++.h>
using namespace std;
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
